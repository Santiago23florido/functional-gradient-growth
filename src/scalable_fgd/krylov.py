"""Matrix-free k-step Krylov (CGLS) functional projection in O(kP) time and O(P) memory.

Computes an approximate projection of the functional gradient r = grad_f L(f)
onto the neural tangent space range(J_theta) via k <= k_max steps of Conjugate
Gradient for Least Squares (Hestenes & Stiefel, 1952):

    u^(k) = argmin_{u in K_k(J^T J, J^T r)} || J_theta u - r ||_B^2.

Key properties:
- Strictly O(P) memory: never forms J, J^T J, or J J^T.
- Uses 1 forward-mode JVP (`torch.func.jvp`) + 1 reverse-mode VJP per step.
- Monotonically increases cos^2(J_theta u^(k), r) at every step.
- Implicit spectral regularization (Nemirovskii, 1986; Hansen, 1998): small
  k_max prevents inverting near-zero singular values, keeping ||u|| well-scaled
  and using at most k_max << M degrees of freedom (no P >= M interpolation).
- Returns the exact orthonormal Krylov basis Q_k and orthogonal unexplained
  residual rho = r - P_{Q_k} r so structural growth optimizes the exact same
  Hilbert objective cos^2(., r).
"""

from __future__ import annotations

from dataclasses import dataclass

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


@dataclass(frozen=True)
class KrylovResult:
    """Output of a k-step matrix-free Krylov functional projection."""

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


def _param_dot(
    a: tuple[torch.Tensor, ...], b: tuple[torch.Tensor, ...]
) -> torch.Tensor:
    total = torch.zeros((), device=a[0].device, dtype=a[0].dtype)
    for x, y in zip(a, b):
        total = total + (x * y).sum()
    return total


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
    eps: float = 1e-12,
) -> KrylovResult:
    """Run up to `k_max` matrix-free CGLS iterations on `min_u ||J u - r||_B^2`.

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

        # Initialize CGLS: u_0 = 0, rho_0 = r, s_0 = J^T r, p_0 = s_0.
        u = zero_u
        g = zero_g
        rho = r.clone()
        s = _apply_jt(rho, retain_graph=(k_max > 1))
        p = s
        gamma = float(_param_dot(s, s).item())

        basis_vectors: list[torch.Tensor] = []
        cos2_history: list[float] = []
        k_used = 0

        if gamma > eps:
            for step in range(1, k_max + 1):
                q = _apply_j(p)
                q_sq = float(hilbert_sq_norm(q).item())
                denom = q_sq
                if damping > 0.0:
                    denom = denom + damping * float(_param_dot(p, p).item())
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

                # Residual-side gradient for next conjugate direction.
                s = _apply_jt(rho, retain_graph=(step < k_max - 1))
                if damping > 0.0:
                    s = _param_add_scaled(s, -damping, u)
                gamma_new = float(_param_dot(s, s).item())
                if not (gamma_new > eps):
                    break
                beta = gamma_new / gamma
                p = _param_add_scaled(s, beta, p)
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
    )
