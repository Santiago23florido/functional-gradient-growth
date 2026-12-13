"""Matrix-free k-step (Preconditioned) Krylov CGLS functional projection in O(kP).

Computes an approximate projection of the functional gradient r = grad_f L(f)
onto the neural tangent space range(J_theta) via k <= k_max steps of Conjugate
Gradient for Least Squares (Hestenes & Stiefel, 1952; Bjorck, 1996):

    u^(k) = argmin_{u in K_k(M^{-1} J^T J, M^{-1} J^T r)}
            || J_theta u - r ||_B^2 + damping * <u, M u>.

Key properties:
- Strictly O(P) memory: never forms J, J^T J, or J J^T.
- Optional O(P) Jacobi preconditioner M_t ~= diag(J_t^T J_t) estimated via a
  single Rademacher VJP probe (Bekas et al., 2007) + EMA, equilibrating layer
  scales across Conv2d/Linear/readout blocks without leaving range(J_theta).
- Because range(J M^{-1/2}) == range(J), Lemma 2.1, Theorem 2.3, and the exact
  additive growth identity cos^2(Q_k) + Delta A_l(alpha) hold unchanged.
- Returns the exact orthonormal Krylov basis Q_k and orthogonal unexplained
  residual rho = r - P_{Q_k} r so structural growth optimizes the exact same
  Hilbert objective cos^2(., r).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import torch
from torch import nn
from torch.func import functional_call, jvp

from scalable_fgd.losses import (
    LossKind,
    functional_gradient,
    functional_loss,
    hilbert_inner,
    hilbert_sq_norm,
)

PrecondMode = Literal["none", "jacobi_block", "jacobi_diag"]


class JacobiPreconditioner:
    """O(P) online diagonal/block-diagonal Jacobi preconditioner M_t ~= diag(J_t^T J_t).

    Uses unbiased Rademacher VJP probes h = J^T xi with xi_ic in {-sqrt(m), +sqrt(m)},
    which satisfy E[h_p^2] = ||J_{:, p}||_B^2 = (J^T J)_{p, p} exactly.
    Automatically handles parameter shape changes after structural growth.
    """

    def __init__(
        self,
        mode: PrecondMode = "jacobi_diag",
        *,
        ema_decay: float = 0.9,
        blend_block: float = 0.35,
        floor_rel: float = 1e-2,
        floor_abs: float = 1e-6,
        init_probes: int = 4,
        seed: int = 0,
    ) -> None:
        if mode not in ("none", "jacobi_block", "jacobi_diag"):
            raise ValueError(f"Unsupported preconditioner mode: {mode!r}")
        self.mode: PrecondMode = mode
        self.ema_decay = float(ema_decay)
        self.blend_block = float(blend_block)
        self.floor_rel = float(floor_rel)
        self.floor_abs = float(floor_abs)
        self.init_probes = max(1, int(init_probes))
        self._gen = torch.Generator(device="cpu").manual_seed(int(seed) + 7919)
        self._ema: dict[str, torch.Tensor] = {}
        self._steps: dict[str, int] = {}

    def needs_init(self, names: tuple[str, ...], params: tuple[torch.Tensor, ...]) -> bool:
        for name, p in zip(names, params):
            cur = self._ema.get(name)
            if cur is None or cur.shape != p.shape or cur.device != p.device:
                return True
        return False

    def sample_rademacher(self, template: torch.Tensor) -> torch.Tensor:
        """Sample xi with entries in {-sqrt(m), +sqrt(m)} so E[(J^T xi)^2] = diag(J^T J)."""
        m = max(1, int(template.shape[0]))
        signs = torch.randint(0, 2, template.shape, generator=self._gen, dtype=torch.int8)
        xi = (signs.to(dtype=template.dtype) * 2.0 - 1.0) * math.sqrt(float(m))
        return xi.to(device=template.device)

    def update(
        self,
        names: tuple[str, ...],
        params: tuple[torch.Tensor, ...],
        sq_est: tuple[torch.Tensor, ...],
    ) -> None:
        for name, p, est in zip(names, params, sq_est):
            cur = self._ema.get(name)
            if cur is None or cur.shape != p.shape or cur.device != p.device:
                self._ema[name] = est.detach().clone()
                self._steps[name] = 1
            else:
                cur.mul_(self.ema_decay).add_(est.detach(), alpha=1.0 - self.ema_decay)
                self._steps[name] = self._steps.get(name, 1) + 1

    def get_diag_and_inv(
        self,
        names: tuple[str, ...],
        params: tuple[torch.Tensor, ...],
    ) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
        m_diag: list[torch.Tensor] = []
        m_inv: list[torch.Tensor] = []
        for name, p in zip(names, params):
            ema = self._ema[name]
            step = self._steps.get(name, 1)
            bias_corr = 1.0 - (self.ema_decay ** step)
            v_hat = ema / max(bias_corr, 1e-8)
            block_mean = float(v_hat.mean().item())
            block_mean_safe = max(block_mean, self.floor_abs)

            if self.mode == "jacobi_block":
                d = torch.full_like(p, block_mean_safe)
            else:
                floor_val = max(self.floor_rel * block_mean_safe, self.floor_abs)
                d = (1.0 - self.blend_block) * v_hat + self.blend_block * block_mean_safe
                d = d.clamp_min(floor_val)

            m_diag.append(d)
            m_inv.append(1.0 / d)
        return tuple(m_diag), tuple(m_inv)


@dataclass(frozen=True)
class KrylovResult:
    """Output of a k-step matrix-free (Preconditioned) Krylov functional projection."""

    updates: tuple[torch.Tensor, ...]
    velocity: torch.Tensor
    residual: torch.Tensor
    unexplained: torch.Tensor
    basis: torch.Tensor
    k_used: int
    cos2_history: tuple[float, ...]
    cos2: float
    r_sq_norm: float
    g_sq_norm: float
    dot_rg: float
    u_sq_norm: float
    rayleigh: float
    loss_value: float
    jvp_calls: int
    vjp_calls: int
    damping_quad: float = 0.0


def _param_dot(
    a: tuple[torch.Tensor, ...], b: tuple[torch.Tensor, ...]
) -> torch.Tensor:
    total = torch.zeros((), device=a[0].device, dtype=a[0].dtype)
    for x, y in zip(a, b):
        total = total + (x * y).sum()
    return total


def _param_mul(
    a: tuple[torch.Tensor, ...], b: tuple[torch.Tensor, ...]
) -> tuple[torch.Tensor, ...]:
    return tuple(x * y for x, y in zip(a, b))


def _param_add_scaled(
    a: tuple[torch.Tensor, ...], alpha: float | torch.Tensor, b: tuple[torch.Tensor, ...]
) -> tuple[torch.Tensor, ...]:
    return tuple(x + alpha * y for x, y in zip(a, b))


def krylov_functional_projection(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    loss_kind: LossKind = "mse",
    *,
    k_max: int = 5,
    c_min: float = 0.25,
    k_min: int = 1,
    damping: float = 0.0,
    preconditioner: JacobiPreconditioner | None = None,
    update_preconditioner: bool = True,
    eps: float = 1e-12,
) -> KrylovResult:
    """Run up to `k_max` matrix-free (P)CGLS iterations on `min_u ||J u - r||_B^2 + damping <u, M u>`.

    Stops early once `j >= k_min` and `cos^2(J u^(j), r) >= c_min`.
    """
    if k_max < 1:
        raise ValueError(f"k_max must be >= 1, got {k_max}")

    named_params = tuple((n, p) for n, p in model.named_parameters() if p.requires_grad)
    names = tuple(n for n, _ in named_params)
    params = tuple(p for _, p in named_params)
    buffers = {n: b.detach() for n, b in model.named_buffers()}
    m = max(1, int(x.shape[0]))
    inv_m = 1.0 / float(m)

    was_training = model.training
    model.eval()
    jvp_calls = 0
    vjp_calls = 0

    try:
        # Build one reverse autograd graph on this batch for all VJP calls.
        outputs = model(x)
        with torch.no_grad():
            loss_val = float(functional_loss(outputs.detach(), y, loss_kind).item())
            r = functional_gradient(outputs.detach(), y, loss_kind).detach()
            r_sq_t = hilbert_sq_norm(r)
            r_sq = float(r_sq_t.item())

        zero_u = tuple(torch.zeros_like(p) for p in params)
        zero_g = torch.zeros_like(r)
        empty_basis = r.new_zeros((0, *r.shape))

        if not (r_sq > eps and torch.isfinite(r_sq_t)):
            return KrylovResult(
                updates=zero_u,
                velocity=zero_g,
                residual=r,
                unexplained=r.clone(),
                basis=empty_basis,
                k_used=0,
                cos2_history=(),
                cos2=0.0,
                r_sq_norm=r_sq,
                g_sq_norm=0.0,
                dot_rg=0.0,
                u_sq_norm=0.0,
                rayleigh=0.0,
                loss_value=loss_val,
                jvp_calls=0,
                vjp_calls=0,
            )

        primal_dict = {name: p.detach() for name, p in named_params}

        def _f_call(state: dict[str, torch.Tensor]) -> torch.Tensor:
            return functional_call(model, {**state, **buffers}, (x,))

        def _apply_j(vec: tuple[torch.Tensor, ...]) -> torch.Tensor:
            nonlocal jvp_calls
            jvp_calls += 1
            tangents = {name: v.detach() for name, v in zip(names, vec)}
            _, out_tangent = jvp(_f_call, (primal_dict,), (tangents,))
            return out_tangent.detach()

        def _apply_jt(w: torch.Tensor, *, retain_graph: bool = True) -> tuple[torch.Tensor, ...]:
            nonlocal vjp_calls
            vjp_calls += 1
            grads = torch.autograd.grad(
                outputs,
                params,
                grad_outputs=w.detach() * inv_m,
                retain_graph=retain_graph,
                allow_unused=True,
            )
            return tuple(
                torch.zeros_like(p) if g is None else g.detach()
                for p, g in zip(params, grads)
            )

        # Optional O(P) Jacobi preconditioner update via Rademacher VJP probe(s)
        # on the exact same forward graph.
        use_precond = preconditioner is not None and preconditioner.mode != "none"
        m_diag: tuple[torch.Tensor, ...] | None = None
        m_inv: tuple[torch.Tensor, ...] | None = None
        if use_precond:
            assert preconditioner is not None
            needs_init = preconditioner.needs_init(names, params)
            if update_preconditioner or needs_init:
                n_probes = preconditioner.init_probes if needs_init else 1
                sq_acc = tuple(torch.zeros_like(p) for p in params)
                for _ in range(n_probes):
                    xi = preconditioner.sample_rademacher(r)
                    h = _apply_jt(xi, retain_graph=True)
                    sq_acc = tuple(acc + g_h * g_h for acc, g_h in zip(sq_acc, h))
                sq_mean = tuple(acc / float(n_probes) for acc in sq_acc)
                preconditioner.update(names, params, sq_mean)
            m_diag, m_inv = preconditioner.get_diag_and_inv(names, params)

        # Initialize (P)CGLS: u_0 = 0, rho_0 = r, s_0 = J^T r, z_0 = M^{-1} s_0, p_0 = z_0.
        u = zero_u
        g = zero_g
        rho = r.clone()
        s = _apply_jt(rho, retain_graph=(k_max > 1))
        z = _param_mul(m_inv, s) if m_inv is not None else s
        p = z
        gamma = float(_param_dot(s, z).item())

        basis_vectors: list[torch.Tensor] = []
        cos2_history: list[float] = []
        k_used = 0

        if gamma > eps:
            for step in range(1, k_max + 1):
                q = _apply_j(p)
                q_sq = float(hilbert_sq_norm(q).item())
                denom = q_sq
                if damping > 0.0:
                    if m_diag is not None:
                        p_m_p = float(_param_dot(p, _param_mul(m_diag, p)).item())
                    else:
                        p_m_p = float(_param_dot(p, p).item())
                    denom = denom + damping * p_m_p
                if not (denom > eps and torch.isfinite(torch.tensor(denom))):
                    break

                alpha = gamma / denom
                u = _param_add_scaled(u, alpha, p)
                g = g + alpha * q
                rho = rho - alpha * q
                k_used = step

                # Double-pass Modified Gram-Schmidt orthonormalization in H_B.
                q_orth = q.clone()
                for _ in range(2):
                    for e_prev in basis_vectors:
                        coeff = hilbert_inner(q_orth, e_prev)
                        q_orth = q_orth - coeff * e_prev
                q_orth_norm = float(torch.sqrt(hilbert_sq_norm(q_orth).clamp_min(0.0)).item())
                if q_orth_norm > 1e-10:
                    basis_vectors.append(q_orth / q_orth_norm)

                dot_rg = float(hilbert_inner(r, g).item())
                g_sq = float(hilbert_sq_norm(g).item())
                if g_sq > eps and dot_rg > 0.0:
                    cos2_step = min(1.0, max(0.0, (dot_rg * dot_rg) / (r_sq * g_sq)))
                else:
                    cos2_step = 0.0
                cos2_history.append(cos2_step)

                if step >= k_min and cos2_step >= c_min:
                    break
                if step == k_max:
                    break

                # Residual-side normal gradient for next M-conjugate direction.
                s = _apply_jt(rho, retain_graph=(step < k_max - 1))
                if damping > 0.0:
                    m_u = _param_mul(m_diag, u) if m_diag is not None else u
                    s = _param_add_scaled(s, -damping, m_u)
                z = _param_mul(m_inv, s) if m_inv is not None else s
                gamma_new = float(_param_dot(s, z).item())
                if not (gamma_new > eps):
                    break
                beta = gamma_new / gamma
                p = _param_add_scaled(z, beta, p)
                gamma = gamma_new

        # Exact orthogonal projection of r onto Q_k^perp so rho is strictly
        # orthogonal to every basis vector even under float32 roundoff.
        if basis_vectors:
            basis = torch.stack(basis_vectors, dim=0)
            unexplained = r.clone()
            for _ in range(2):
                for e_vec in basis_vectors:
                    unexplained = unexplained - hilbert_inner(unexplained, e_vec) * e_vec
        else:
            basis = empty_basis
            unexplained = r.clone()

        dot_rg = float(hilbert_inner(r, g).item())
        g_sq = float(hilbert_sq_norm(g).item())
        u_sq = float(_param_dot(u, u).item())
        if damping > 0.0:
            u_m_u = (
                float(_param_dot(u, _param_mul(m_diag, u)).item())
                if m_diag is not None
                else u_sq
            )
            damping_quad = float(damping) * max(u_m_u, 0.0)
        else:
            damping_quad = 0.0
        cos2 = min(1.0, max(0.0, (dot_rg * dot_rg) / (r_sq * g_sq))) if (g_sq > eps and dot_rg > 0.0) else 0.0
        rayleigh = g_sq / u_sq if u_sq > eps else 0.0
    finally:
        model.train(was_training)

    return KrylovResult(
        updates=u,
        velocity=g,
        residual=r,
        unexplained=unexplained,
        basis=basis,
        k_used=k_used,
        cos2_history=tuple(cos2_history),
        cos2=cos2,
        r_sq_norm=r_sq,
        g_sq_norm=g_sq,
        dot_rg=dot_rg,
        u_sq_norm=u_sq,
        rayleigh=rayleigh,
        loss_value=loss_val,
        jvp_calls=jvp_calls,
        vjp_calls=vjp_calls,
        damping_quad=damping_quad,
    )
