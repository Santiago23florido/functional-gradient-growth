"""Unified Krylov-orthogonal structural growth and unbiased U-statistic stopping.

Implements:
1. `propose_incoming_direction`: O(P) local hook-based GradMax SVD + nonlinear
   probe screening on the exact Krylov-orthogonal unexplained residual
   `rho = r - P_{Q_k} r` (supports both `GrowableMLP` and `GrowableConvNet`).
2. `score_orthogonal_expansion`: exact scale-invariant additive alignment score
   (Lemma 2.2):
       Delta A_l(alpha) = ||B_l(alpha)^T rho||_F^4 / (||r||_B^2 ||g_{new,perp}||_B^2)
   satisfying the exact unification identity:
       cos^2(P_{span(Q_k, g_new)} r, r) = cos^2(Q_k) + Delta A_l(alpha).
3. `evaluate_population_u_stat`: unbiased order-2 U-statistic and strictly
   disjoint-pair Student-t statistic T_l (Theorem 3.1) on held-out mini-batch
   pairs for budget-free stopping.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import torch
from torch import nn
import torch.nn.functional as F
from torch.func import functional_call, jvp
from torch.nn.grad import conv2d_weight

from scalable_fgd.losses import (
    LossKind,
    functional_gradient,
    hilbert_inner,
    hilbert_sq_norm,
)
from scalable_fgd.models import GrowableConvNet, GrowableMLP

GrowableModel = GrowableMLP | GrowableConvNet


@dataclass(frozen=True)
class ExpansionCandidateScore:
    """Unified Krylov-orthogonal expansion diagnostics for one candidate layer."""

    layer_idx: int
    num_new: int
    delta_alignment: float
    raw_gradmax_norm: float
    perp_grad_norm: float
    g_new_sq_norm: float
    g_perp_sq_norm: float
    orthogonality_ratio: float
    param_cost: int
    score_per_param: float
    max_func_preservation_err: float


@dataclass(frozen=True)
class UStatResult:
    """Unbiased population expansion energy and jackknife Student-t test (Theorem 3.1)."""

    layer_idx: int
    num_pairs: int
    pair_mean: float
    pair_std: float
    pair_t_stat: float
    u_stat_full: float
    jackknife_se: float
    t_stat: float
    avg_grad_sq_norm: float
    snr: float
    pair_values: tuple[float, ...]


def _outgoing_param_name(model: GrowableModel, layer_idx: int) -> str:
    if isinstance(model, GrowableMLP):
        return f"layers.{layer_idx + 1}.weight"
    if isinstance(model, GrowableConvNet):
        if layer_idx + 1 < len(model.convs):
            return f"convs.{layer_idx + 1}.weight"
        return "head.weight"
    raise TypeError(f"Unsupported growable model type: {type(model).__name__}")


def _layer_weight_scale(layer: nn.Module) -> float:
    weight = layer.weight.detach()
    flat = weight.reshape(weight.shape[0], -1)
    norms = flat.norm(dim=1)
    if norms.numel() == 0:
        return 1.0
    med = float(norms.median().item())
    return max(med, 0.5)


def _normalize_rows(mat: torch.Tensor, scale: float, eps: float = 1e-12) -> torch.Tensor:
    norms = mat.norm(dim=-1, keepdim=True).clamp_min(eps)
    return (mat / norms) * scale


def _propose_linear_layer(
    model: GrowableMLP,
    layer_idx: int,
    a_in: torch.Tensor,
    g_out: torch.Tensor,
    num_new: int,
    n_random_probes: int,
    seed: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Propose diverse multi-scale `(alpha, bias)` for `GrowableMLP.layers[layer_idx]`."""
    in_layer = model.layers[layer_idx]
    fan_in = int(in_layer.in_features)
    device = a_in.device
    dtype = a_in.dtype
    scale = _layer_weight_scale(in_layer)
    scale_mults = (0.5, 1.0, 2.0, 4.0)

    # GradMax cross-covariance M = g_out^T a_in in R^{fan_out x fan_in}.
    m_mat = g_out.transpose(0, 1) @ a_in
    svd_dirs: list[torch.Tensor] = []
    if torch.isfinite(m_mat).all() and float(m_mat.norm().item()) > eps:
        try:
            _, svals, vh = torch.linalg.svd(m_mat, full_matrices=False)
            for idx in range(min(int(vh.shape[0]), max(num_new, 4))):
                if float(svals[idx].item()) > eps:
                    svd_dirs.append(vh[idx].detach())
        except RuntimeError:
            pass

    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 97 * (layer_idx + 1))

    # Build a rich multi-scale candidate bank (SVD directions + multi-scale nonlinear probes).
    cand_alphas: list[torch.Tensor] = []
    cand_biases: list[torch.Tensor] = []

    for v in svd_dirs[: max(2, num_new)]:
        for mult in scale_mults:
            w = _normalize_rows(v.unsqueeze(0), scale * mult, eps).squeeze(0)
            cand_alphas.append(w)
            cand_biases.append(torch.zeros((), device=device, dtype=dtype))
            proj = a_in @ w
            med_proj = float(proj.median().item())
            cand_alphas.append(w.clone())
            cand_biases.append(torch.tensor(-med_proj, device=device, dtype=dtype))

    total_rand = max(int(n_random_probes), num_new * 4)
    if total_rand > 0:
        n_per_scale = max(2, (total_rand + len(scale_mults) - 1) // len(scale_mults))
        for mult in scale_mults:
            rand_w = torch.randn((n_per_scale, fan_in), generator=gen, dtype=dtype).to(device)
            rand_w = _normalize_rows(rand_w, scale * mult, eps)
            projs = a_in @ rand_w.transpose(0, 1)
            q_idx = torch.randint(0, max(1, a_in.shape[0]), (n_per_scale,), generator=gen)
            rand_b = -projs[q_idx.to(device), torch.arange(n_per_scale, device=device)]
            for idx in range(n_per_scale):
                cand_alphas.append(rand_w[idx])
                cand_biases.append(rand_b[idx])

    if not cand_alphas:
        w_fb = torch.randn((num_new, fan_in), generator=gen, dtype=dtype).to(device)
        return _normalize_rows(w_fb, scale, eps), torch.zeros(num_new, device=device, dtype=dtype)

    alpha_bank = torch.stack(cand_alphas, dim=0)  # (C, fan_in)
    bias_bank = torch.stack(cand_biases, dim=0)   # (C,)

    with torch.no_grad():
        pre = a_in @ alpha_bank.transpose(0, 1) + bias_bank.unsqueeze(0)  # (m, C)
        act = model.activation(pre)                                        # (m, C)

        if num_new == 1:
            act_norms = act.norm(dim=0).clamp_min(eps)
            grad_omega = g_out.transpose(0, 1) @ act
            scores = grad_omega.norm(dim=0) / act_norms
            best_idx = int(torch.argmax(scores).item())
            return (
                alpha_bank[best_idx : best_idx + 1].detach(),
                bias_bank[best_idx : best_idx + 1].detach(),
            )

        # Orthogonal Matching Pursuit (OMP)-style diverse selection on post-activations
        # so multi-neuron proposals and omnibus probe banks span distinct nonlinear features.
        c_total = int(act.shape[1])
        act_res = act.clone()
        chosen_indices: list[int] = []
        used_mask = torch.zeros(c_total, dtype=torch.bool, device=device)

        for _ in range(min(num_new, c_total)):
            act_norms = act_res.norm(dim=0).clamp_min(eps)
            grad_omega = g_out.transpose(0, 1) @ act_res
            scores = grad_omega.norm(dim=0) / act_norms
            scores = scores.masked_fill(used_mask, -1.0)
            best_idx = int(torch.argmax(scores).item())
            if float(scores[best_idx].item()) < 0.0:
                break
            chosen_indices.append(best_idx)
            used_mask[best_idx] = True

            # Orthogonalize remaining activation columns against the chosen feature.
            e_col = act_res[:, best_idx]
            e_norm = float(e_col.norm().item())
            if e_norm > eps:
                e_unit = e_col / e_norm
                proj_coeffs = e_unit @ act_res
                act_res = act_res - torch.outer(e_unit, proj_coeffs)

    while len(chosen_indices) < num_new:
        chosen_indices.append(len(chosen_indices) % int(alpha_bank.shape[0]))

    idx_t = torch.tensor(chosen_indices, dtype=torch.long, device=device)
    return alpha_bank[idx_t].detach(), bias_bank[idx_t].detach()


def _propose_conv_layer(
    model: GrowableConvNet,
    layer_idx: int,
    a_in: torch.Tensor,
    g_out: torch.Tensor,
    num_new: int,
    n_random_probes: int,
    seed: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Propose `(alpha, bias)` for `GrowableConvNet.convs[layer_idx]` using `a_in` and `g_out`."""
    conv = model.convs[layer_idx]
    c_in = int(conv.in_channels)
    kH, kW = conv.kernel_size
    patch_dim = c_in * kH * kW
    device = a_in.device
    dtype = a_in.dtype
    scale = _layer_weight_scale(conv)
    is_last_conv = layer_idx == len(model.convs) - 1

    # Build GradMax linear cross-covariance M in R^{c_out_next x (c_in * kH * kW)}.
    with torch.no_grad():
        if is_last_conv:
            # Global average pooling maps (m, c_new, H, W) -> (m, c_new), feeding head.
            patches = F.unfold(a_in, kernel_size=conv.kernel_size, padding=conv.padding)
            patches_mean = patches.mean(dim=-1)  # (m, patch_dim)
            m_mat = g_out.transpose(0, 1) @ patches_mean
        else:
            # Average pooling commutes linearly with conv2d; align spatial grid with g_out.
            a_pool = F.avg_pool2d(a_in, kernel_size=2, stride=2)
            patches = F.unfold(a_pool, kernel_size=conv.kernel_size, padding=conv.padding)
            m_batch, c_nxt, h2, w2 = g_out.shape
            g_flat = g_out.reshape(m_batch, c_nxt, h2 * w2)
            if patches.shape[-1] == g_flat.shape[-1]:
                m_mat = torch.einsum("mcn,mdn->cd", g_flat, patches)
            else:
                m_mat = g_flat.mean(dim=-1).transpose(0, 1) @ patches.mean(dim=-1)

    svd_dirs: list[torch.Tensor] = []
    if torch.isfinite(m_mat).all() and float(m_mat.norm().item()) > eps:
        try:
            _, svals, vh = torch.linalg.svd(m_mat, full_matrices=False)
            for idx in range(min(int(vh.shape[0]), max(num_new, 3))):
                if float(svals[idx].item()) > eps:
                    svd_dirs.append(vh[idx].detach())
        except RuntimeError:
            pass

    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 131 * (layer_idx + 1))

    def _conv_candidate_grad_norm(w_flat: torch.Tensor, b_scalar: torch.Tensor) -> float:
        w_4d = w_flat.reshape(1, c_in, kH, kW)
        b_1d = b_scalar.reshape(1)
        h = model.activation(F.conv2d(a_in, w_4d, b_1d, padding=conv.padding))
        if is_last_conv:
            pooled = h.mean(dim=(-2, -1))  # (m, 1)
            denom = float(pooled.norm().clamp_min(eps).item())
            grad_omega = g_out.transpose(0, 1) @ pooled  # (num_classes, 1)
            return float(grad_omega.norm().item()) / denom
        h_pool = F.avg_pool2d(h, kernel_size=2, stride=2)
        denom = float(h_pool.norm().clamp_min(eps).item())
        nxt = model.convs[layer_idx + 1]
        grad_omega = conv2d_weight(
            h_pool,
            (int(nxt.out_channels), 1, nxt.kernel_size[0], nxt.kernel_size[1]),
            g_out,
            padding=nxt.padding,
        )
        return float(grad_omega.norm().item()) / denom

    candidates: list[tuple[torch.Tensor, torch.Tensor]] = []
    for v in svd_dirs[: max(2, num_new)]:
        for mult in (0.5, 1.0, 2.0):
            w = _normalize_rows(v.unsqueeze(0), scale * mult, eps).squeeze(0)
            candidates.append((w, torch.zeros((), device=device, dtype=dtype)))

    n_rand_conv = max(int(n_random_probes), num_new * 3)
    if n_rand_conv > 0:
        for mult in (0.5, 1.0, 2.0):
            n_m = max(2, (n_rand_conv + 2) // 3)
            rand_w = torch.randn((n_m, patch_dim), generator=gen, dtype=dtype).to(device)
            rand_w = _normalize_rows(rand_w, scale * mult, eps)
            rand_b = (0.25 * torch.randn((n_m,), generator=gen, dtype=dtype)).to(device)
            for idx in range(n_m):
                candidates.append((rand_w[idx], rand_b[idx]))

    scored: list[tuple[float, torch.Tensor, torch.Tensor]] = []
    with torch.no_grad():
        for w_cand, b_cand in candidates:
            sc = _conv_candidate_grad_norm(w_cand, b_cand)
            scored.append((sc, w_cand, b_cand))
    scored.sort(key=lambda item: item[0], reverse=True)

    chosen_w: list[torch.Tensor] = []
    chosen_b: list[torch.Tensor] = []
    for _, w_cand, b_cand in scored:
        w_unit = w_cand / w_cand.norm().clamp_min(eps)
        too_close = any(
            abs(float((w_unit * (prev / prev.norm().clamp_min(eps))).sum().item())) > 0.85
            for prev in chosen_w
        )
        if not too_close:
            chosen_w.append(w_cand)
            chosen_b.append(b_cand)
            if len(chosen_w) >= num_new:
                break

    while len(chosen_w) < num_new:
        w_extra = torch.randn((1, patch_dim), generator=gen, dtype=dtype).to(device)
        chosen_w.append(_normalize_rows(w_extra, scale, eps).squeeze(0))
        chosen_b.append(torch.zeros((), device=device, dtype=dtype))

    alpha = torch.stack(chosen_w, dim=0).reshape(num_new, c_in, kH, kW)
    bias = torch.stack(chosen_b, dim=0)
    return alpha.detach(), bias.detach()


def propose_incoming_direction(
    model: GrowableModel,
    layer_idx: int,
    x: torch.Tensor,
    rho: torch.Tensor,
    *,
    num_new: int = 1,
    n_random_probes: int = 24,
    seed: int = 0,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Propose incoming `(alpha, bias)` for `layer_idx` targeting unexplained residual `rho`.

    Uses a single forward + backward hook pass (O(P) time and memory).
    """
    if not 0 <= layer_idx < model.growable_layer_count:
        raise IndexError(f"Invalid layer_idx {layer_idx} for {model.growable_layer_count} growable layers")
    if num_new < 1:
        raise ValueError(f"num_new must be >= 1, got {num_new}")

    in_layer = model.incoming_layer(layer_idx)
    out_layer = model.outgoing_layer(layer_idx)
    m = max(1, int(x.shape[0]))
    captured: dict[str, torch.Tensor] = {}

    def _in_fwd_hook(_mod: nn.Module, inp: tuple[torch.Tensor, ...], _out: torch.Tensor) -> None:
        captured["a_in"] = inp[0].detach()

    def _out_fwd_hook(_mod: nn.Module, _inp: tuple[torch.Tensor, ...], out_t: torch.Tensor) -> None:
        captured["z_out"] = out_t

    was_training = model.training
    model.eval()
    h_in = in_layer.register_forward_hook(_in_fwd_hook)
    h_out = out_layer.register_forward_hook(_out_fwd_hook)
    try:
        out = model(x)
        z_out = captured["z_out"]
        # Exact d<rho, f(x)>_B / d(z_out) without relying on full_backward_hook.
        g_out = torch.autograd.grad(
            out,
            (z_out,),
            grad_outputs=rho.detach() / float(m),
            retain_graph=False,
        )[0].detach()
    finally:
        h_in.remove()
        h_out.remove()
        model.train(was_training)

    a_in = captured["a_in"]

    if isinstance(model, GrowableMLP):
        return _propose_linear_layer(
            model, layer_idx, a_in, g_out, num_new, n_random_probes, seed, eps
        )
    if isinstance(model, GrowableConvNet):
        return _propose_conv_layer(
            model, layer_idx, a_in, g_out, num_new, n_random_probes, seed, eps
        )
    raise TypeError(f"Unsupported growable model type: {type(model).__name__}")


def score_orthogonal_expansion(
    model: GrowableModel,
    layer_idx: int,
    alpha: torch.Tensor,
    bias: torch.Tensor | None,
    x: torch.Tensor,
    r: torch.Tensor,
    rho: torch.Tensor,
    basis_Q: torch.Tensor,
    *,
    eps: float = 1e-12,
) -> ExpansionCandidateScore:
    """Compute the exact scale-invariant Krylov-orthogonal alignment gain Delta A_l(alpha).

    Evaluates:
      1. v_{new,perp} = B_l(alpha)^T rho   (1 backward on expanded clone, omega_new = 0)
      2. g_new        = B_l(alpha) v_perp  (1 JVP wrt ONLY omega_new)
      3. g_{new,perp} = g_new - Q_k (Q_k^T g_new)  (exact MGS orthogonalization in H_B)
      4. Delta A_l    = ||v_{new,perp}||_F^4 / (||r||_B^2 ||g_{new,perp}||_B^2)

    Satisfies the exact additive identity:
      cos^2(P_{span(Q_k, g_new)} r, r) = cos^2(P_{Q_k} r, r) + Delta A_l(alpha).
    """
    m = max(1, int(x.shape[0]))
    inv_m = 1.0 / float(m)
    r_sq = float(hilbert_sq_norm(r.detach()).item())

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            base_out = model(x)

        expanded, old_w, new_w = model.clone_with_expansion(layer_idx, alpha, bias=bias)
        expanded.eval()
        num_new = new_w - old_w
        param_cost = model.layer_parameter_cost(layer_idx, num_new=num_new)

        out_layer = expanded.outgoing_layer(layer_idx)
        out_weight = out_layer.weight
        out_weight_name = _outgoing_param_name(expanded, layer_idx)

        out_exp = expanded(x)
        max_pres_err = float((out_exp.detach() - base_out).abs().max().item())

        grad_rho_full = torch.autograd.grad(
            out_exp,
            (out_weight,),
            grad_outputs=rho.detach() * inv_m,
            retain_graph=True,
        )[0]
        v_perp = grad_rho_full[:, old_w:new_w].detach()

        grad_r_full = torch.autograd.grad(
            out_exp,
            (out_weight,),
            grad_outputs=r.detach() * inv_m,
            retain_graph=False,
        )[0]
        v_raw = grad_r_full[:, old_w:new_w].detach()

        v_perp_sq = float((v_perp * v_perp).sum().item())
        v_perp_norm = math.sqrt(max(v_perp_sq, 0.0))
        v_raw_norm = float(v_raw.norm().item())

        if v_perp_sq <= 1e-30 or r_sq <= eps:
            return ExpansionCandidateScore(
                layer_idx=layer_idx,
                num_new=num_new,
                delta_alignment=0.0,
                raw_gradmax_norm=v_raw_norm,
                perp_grad_norm=v_perp_norm,
                g_new_sq_norm=0.0,
                g_perp_sq_norm=0.0,
                orthogonality_ratio=0.0,
                param_cost=param_cost,
                score_per_param=0.0,
                max_func_preservation_err=max_pres_err,
            )

        # Single JVP strictly wrt the newly inserted outgoing weights omega_new,
        # using unit-norm direction v_hat = v_perp / ||v_perp||_F to prevent
        # float32 ||B_l||^4 underflow in deep ConvNets.
        v_hat = v_perp / v_perp_norm
        named_params = tuple((n, p) for n, p in expanded.named_parameters() if p.requires_grad)
        primal_dict = {n: p.detach() for n, p in named_params}
        buffers = {n: b.detach() for n, b in expanded.named_buffers()}
        tangent_dict: dict[str, torch.Tensor] = {}
        for n, p in named_params:
            t = torch.zeros_like(p)
            if n == out_weight_name:
                t[:, old_w:new_w].copy_(v_hat)
            tangent_dict[n] = t

        def _f_exp(state: dict[str, torch.Tensor]) -> torch.Tensor:
            return functional_call(expanded, {**state, **buffers}, (x,))

        _, g_hat_new = jvp(_f_exp, (primal_dict,), (tangent_dict,))
        g_hat_new = g_hat_new.detach()
        g_hat_new_sq = float(hilbert_sq_norm(g_hat_new).item())

        # Double-pass Modified Gram-Schmidt orthogonalization against Krylov basis Q_k.
        g_hat_perp = g_hat_new.clone()
        if basis_Q.ndim >= 2 and basis_Q.shape[0] > 0:
            for _ in range(2):
                for j in range(basis_Q.shape[0]):
                    q_j = basis_Q[j]
                    coeff = hilbert_inner(g_hat_perp, q_j)
                    g_hat_perp = g_hat_perp - coeff * q_j

        g_hat_perp_sq = float(hilbert_sq_norm(g_hat_perp).item())
        orth_ratio = (g_hat_perp_sq / g_hat_new_sq) if g_hat_new_sq > 1e-30 else 0.0

        if g_hat_perp_sq > 1e-30 and g_hat_perp_sq > 1e-10 * max(g_hat_new_sq, 1e-30):
            # Exact additive alignment gain:
            #   ||v_perp||^4 / (||r||^2 ||B_l v_perp,perp||^2) == ||v_perp||^2 / (||r||^2 ||g_hat_perp||^2).
            delta_align = v_perp_sq / (r_sq * g_hat_perp_sq)
            delta_align = min(1.0, max(0.0, delta_align))
        else:
            delta_align = 0.0

        return ExpansionCandidateScore(
            layer_idx=layer_idx,
            num_new=num_new,
            delta_alignment=delta_align,
            raw_gradmax_norm=v_raw_norm,
            perp_grad_norm=v_perp_norm,
            g_new_sq_norm=g_hat_new_sq * v_perp_sq,
            g_perp_sq_norm=g_hat_perp_sq * v_perp_sq,
            orthogonality_ratio=orth_ratio,
            param_cost=param_cost,
            score_per_param=delta_align / float(max(1, param_cost)),
            max_func_preservation_err=max_pres_err,
        )
    finally:
        model.train(was_training)


@dataclass(frozen=True)
class FunctionalUStatResult:
    """Architecture-agnostic RFF functional residual U-statistic (Theorem 3.1 + Rahimi-Recht)."""

    num_pairs: int
    num_features: int
    u_stat_full: float
    jackknife_se: float
    t_stat: float
    pair_t_stat: float
    residual_sq_norm: float
    effect_size: float
    snr: float


def _u_stat_from_chunks(
    chunk_grads: Sequence[torch.Tensor],
    *,
    eps: float = 1e-15,
) -> tuple[float, float, float, float, float, float, float, tuple[float, ...]]:
    """Shared Hoeffding (1948) / Arvesen (1969) / Efron-Stein (1981) order-2 U-stat engine."""
    k_total = len(chunk_grads)
    if k_total < 4 or k_total % 2 != 0:
        raise ValueError(f"Expected an even number >= 4 of disjoint chunks, got {k_total}")
    num_pairs = k_total // 2

    pair_vals: list[float] = []
    sum_g: torch.Tensor | None = None
    sum_g_sq = 0.0
    for j in range(num_pairs):
        ga = chunk_grads[2 * j]
        gb = chunk_grads[2 * j + 1]
        pair_vals.append(float((ga * gb).sum().item()))
        sum_g = (ga + gb) if sum_g is None else (sum_g + ga + gb)
        sum_g_sq += float((ga * ga).sum().item()) + float((gb * gb).sum().item())

    assert sum_g is not None
    z_tensor = torch.tensor(pair_vals, dtype=torch.float64)
    pair_mean = float(z_tensor.mean().item())
    pair_std = float(z_tensor.std(unbiased=True).item())

    if pair_std > eps * max(1.0, abs(pair_mean)):
        pair_t_stat = pair_mean / (pair_std / math.sqrt(float(num_pairs)))
    elif pair_mean > 0.0:
        pair_t_stat = 1e6
    elif pair_mean < 0.0:
        pair_t_stat = -1e6
    else:
        pair_t_stat = 0.0

    sum_g_sq_norm = float((sum_g * sum_g).sum().item())
    num_full = sum_g_sq_norm - sum_g_sq
    u_stat_full = num_full / float(k_total * (k_total - 1))
    avg_grad_sq = sum_g_sq / float(k_total)
    snr = u_stat_full / max(avg_grad_sq, eps)

    denom_loo = float((k_total - 1) * (k_total - 2))
    u_loo_vals: list[float] = []
    for g_a in chunk_grads:
        g_a_sq = float((g_a * g_a).sum().item())
        dot_a_rest = float((g_a * sum_g).sum().item()) - g_a_sq
        u_loo_vals.append((num_full - 2.0 * dot_a_rest) / denom_loo)

    u_loo_t = torch.tensor(u_loo_vals, dtype=torch.float64)
    u_loo_mean = float(u_loo_t.mean().item())
    var_jack = ((k_total - 1.0) / float(k_total)) * float(
        ((u_loo_t - u_loo_mean) ** 2).sum().item()
    )
    jackknife_se = math.sqrt(max(var_jack, 0.0))

    if jackknife_se > eps * max(1.0, abs(u_stat_full)):
        t_stat = u_stat_full / jackknife_se
    elif u_stat_full > 0.0:
        t_stat = 1e6
    elif u_stat_full < 0.0:
        t_stat = -1e6
    else:
        t_stat = 0.0

    return (
        pair_mean,
        pair_std,
        pair_t_stat,
        u_stat_full,
        jackknife_se,
        t_stat,
        avg_grad_sq,
        tuple(pair_vals),
    )


def evaluate_population_u_stat(
    model: GrowableModel,
    layer_idx: int,
    alpha: torch.Tensor,
    bias: torch.Tensor | None,
    batch_pairs: Sequence[tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]],
    loss_kind: LossKind = "mse",
    *,
    eps: float = 1e-15,
) -> UStatResult:
    """Evaluate unbiased order-2 U-statistic and disjoint-pair Student-t test (Theorem 3.1).

    `batch_pairs` must contain `M >= 2` disjoint pairs `((x_a, y_a), (x_b, y_b))`
    of held-out / i.i.d. mini-batches independent of the proposal batch used to
    construct `(alpha, bias)`.
    """
    num_pairs = len(batch_pairs)
    if num_pairs < 2:
        raise ValueError(f"evaluate_population_u_stat requires at least 2 disjoint pairs, got {num_pairs}")

    was_training = model.training
    model.eval()
    try:
        expanded, old_w, new_w = model.clone_with_expansion(layer_idx, alpha, bias=bias)
        expanded.eval()
        out_weight = expanded.outgoing_layer(layer_idx).weight

        def _grad_omega(xb: torch.Tensor, yb: torch.Tensor) -> torch.Tensor:
            out = expanded(xb)
            r_b = functional_gradient(out.detach(), yb, loss_kind).detach()
            m_b = max(1, int(xb.shape[0]))
            grad_full = torch.autograd.grad(
                out,
                (out_weight,),
                grad_outputs=r_b / float(m_b),
                retain_graph=False,
            )[0]
            return grad_full[:, old_w:new_w].detach()

        chunk_grads: list[torch.Tensor] = []
        for (xa, ya), (xb, yb) in batch_pairs:
            chunk_grads.append(_grad_omega(xa, ya))
            chunk_grads.append(_grad_omega(xb, yb))

        (
            pair_mean,
            pair_std,
            pair_t_stat,
            u_stat_full,
            jackknife_se,
            t_stat,
            avg_grad_sq,
            pair_vals,
        ) = _u_stat_from_chunks(chunk_grads, eps=eps)
        snr = u_stat_full / max(avg_grad_sq, eps)

        return UStatResult(
            layer_idx=layer_idx,
            num_pairs=num_pairs,
            pair_mean=pair_mean,
            pair_std=pair_std,
            pair_t_stat=pair_t_stat,
            u_stat_full=u_stat_full,
            jackknife_se=jackknife_se,
            t_stat=t_stat,
            avg_grad_sq_norm=avg_grad_sq,
            snr=snr,
            pair_values=pair_vals,
        )
    finally:
        model.train(was_training)


@torch.no_grad()
def evaluate_functional_residual_u_stat(
    model: nn.Module,
    batch_pairs: Sequence[tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]],
    loss_kind: LossKind = "mse",
    *,
    num_features: int = 128,
    bandwidth_mults: Sequence[float] = (0.25, 0.5, 1.0, 2.0),
    ref_residual_sq_norm: float | None = None,
    seed: int = 0,
    eps: float = 1e-15,
) -> FunctionalUStatResult:
    """Architecture-agnostic RFF functional conditional-moment U-statistic test.

    Tests H_0: E[r(x) | x] == 0 directly in H_D using multi-scale Random Fourier
    Features phi(x) (Rahimi & Recht, 2007; Gretton et al., 2012) and the exact
    order-2 jackknife U-statistic (Arvesen, 1969; Efron & Stein, 1981).

    Cost is strictly O(N * D) forward-only (zero backward passes). Unlike
    first-order omega_new=0 probes, this cannot be attenuated by narrow
    downstream architectural bottlenecks.
    """
    num_pairs = len(batch_pairs)
    if num_pairs < 2:
        raise ValueError(f"Need at least 2 disjoint pairs, got {num_pairs}")

    was_training = model.training
    model.eval()
    try:
        chunks: list[tuple[torch.Tensor, torch.Tensor]] = []
        for a, b in batch_pairs:
            chunks.append(a)
            chunks.append(b)

        flat_xs = [xb.reshape(xb.shape[0], -1) for xb, _ in chunks]
        all_x = torch.cat(flat_xs, dim=0)
        device = all_x.device
        dtype = all_x.dtype
        in_dim = int(all_x.shape[1])

        x_mean = all_x.mean(dim=0, keepdim=True)
        x_std = all_x.std(dim=0, keepdim=True).clamp_min(1e-6)

        # Deterministic multi-scale RFF basis independent of labels y.
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 4242)
        n_scales = max(1, len(bandwidth_mults))
        per_scale = max(4, int(num_features) // n_scales)
        w_parts: list[torch.Tensor] = []
        for mult in bandwidth_mults:
            gamma = max(float(mult) * math.sqrt(float(in_dim)), 1e-6)
            w_parts.append(torch.randn((in_dim, per_scale), generator=gen, dtype=dtype) / gamma)
        w_rff = torch.cat(w_parts, dim=1).to(device)
        d_eff = int(w_rff.shape[1])
        b_rff = (2.0 * math.pi * torch.rand((1, d_eff), generator=gen, dtype=dtype)).to(device)
        norm_factor = math.sqrt(2.0 / float(d_eff))

        chunk_embeddings: list[torch.Tensor] = []
        r_sq_acc = 0.0
        for (xb, yb), x_flat in zip(chunks, flat_xs):
            out = model(xb)
            r_b = functional_gradient(out, yb, loss_kind)
            r_sq_acc += float(hilbert_sq_norm(r_b).item())
            z_b = (x_flat - x_mean) / x_std
            phi_b = norm_factor * torch.cos(z_b @ w_rff + b_rff)  # (m_b, D)
            # Empirical embedding G_a = (1/m_a) sum_i r_i phi(x_i)^T in R^{c x D}.
            g_a = (r_b.transpose(0, 1) @ phi_b) / float(max(1, xb.shape[0]))
            chunk_embeddings.append(g_a)

        res_sq_norm = r_sq_acc / float(len(chunks))
        (
            _pair_mean,
            _pair_std,
            pair_t_stat,
            u_stat_full,
            jackknife_se,
            t_stat,
            avg_grad_sq,
            _pair_vals,
        ) = _u_stat_from_chunks(chunk_embeddings, eps=eps)
        snr = u_stat_full / max(avg_grad_sq, eps)
        denom_ref = ref_residual_sq_norm if (ref_residual_sq_norm is not None and ref_residual_sq_norm > eps) else res_sq_norm
        effect_size = max(u_stat_full, 0.0) / max(denom_ref, eps)

        return FunctionalUStatResult(
            num_pairs=num_pairs,
            num_features=d_eff,
            u_stat_full=u_stat_full,
            jackknife_se=jackknife_se,
            t_stat=t_stat,
            pair_t_stat=pair_t_stat,
            residual_sq_norm=res_sq_norm,
            effect_size=effect_size,
            snr=snr,
        )
    finally:
        model.train(was_training)


def evaluate_omnibus_layer_u_stat(
    model: GrowableModel,
    layer_idx: int,
    prop_x: torch.Tensor,
    rho: torch.Tensor,
    batch_pairs: Sequence[tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]],
    loss_kind: LossKind = "mse",
    *,
    num_probe: int = 8,
    seed: int = 0,
) -> UStatResult:
    """Omnibus block U-statistic test H_{0,l}: E[B_l(alpha_bank)^T r] == 0.

    Proposes `num_probe` diverse multi-scale incoming directions on the proposal
    batch `(prop_x, rho)` and evaluates the unbiased full order-2 U-statistic +
    Arvesen/Efron-Stein jackknife Student-t across all `num_probe` probes
    simultaneously on independent held-out `batch_pairs` (still K backwards total).
    """
    alpha_bank, bias_bank = propose_incoming_direction(
        model,
        layer_idx,
        prop_x,
        rho,
        num_new=num_probe,
        seed=seed,
    )
    return evaluate_population_u_stat(
        model,
        layer_idx,
        alpha_bank,
        bias_bank,
        batch_pairs,
        loss_kind=loss_kind,
    )
