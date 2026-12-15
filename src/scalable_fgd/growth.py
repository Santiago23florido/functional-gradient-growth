"""Unified Krylov-orthogonal structural growth (Lemma 2.2) & exact kernel U-stat stopping.

Three compact, architecture-agnostic O(P) primitives (zero dataset switches):
1. `propose_incoming_direction`: local hook-based SVD + multi-scale probe ranking
   targeting the exact Krylov-orthogonal unexplained residual `rho = r - P_{Q_k} r`.
2. `score_orthogonal_expansion`: exact scale-invariant additive alignment score
       Delta A_l(alpha) = ||v_perp||_F^2 / (||r||_B^2 ||g_hat_perp||_B^2)
   satisfying cos^2(P_{span(Q_k, g_new)} r, r) = cos^2(Q_k) + Delta A_l(alpha).
3. `evaluate_kernel_residual_u_stat`: single universal forward-only stopping test
   for H_0: E[r(x) | x] == 0 via exact multi-scale Gaussian RBF kernel order-2
   U-statistic (Gretton et al., 2012) with Arvesen (1969) / Efron-Stein (1981)
   leave-one-out jackknife variance.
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
    """Unbiased order-2 U-statistic and Arvesen/Efron-Stein jackknife Student-t test."""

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


@dataclass(frozen=True)
class KernelUStatResult:
    """Exact sample-level multi-scale RBF kernel residual U-statistic (forward-only)."""

    num_chunks: int
    num_samples: int
    u_stat_full: float
    jackknife_se: float
    t_stat: float
    residual_sq_norm: float
    effect_size: float
    snr: float
    best_scale: float = 0.0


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
    norms = weight.reshape(weight.shape[0], -1).norm(dim=1)
    return max(float(norms.median().item()), 0.5) if norms.numel() > 0 else 1.0


def _normalize_rows(mat: torch.Tensor, scale: float, eps: float = 1e-12) -> torch.Tensor:
    return (mat / mat.norm(dim=-1, keepdim=True).clamp_min(eps)) * scale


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
    """Propose incoming `(alpha, bias)` for `GrowableMLP.layers[layer_idx]`."""
    in_layer = model.layers[layer_idx]
    fan_in = int(in_layer.in_features)
    device, dtype = a_in.device, a_in.dtype
    scale = _layer_weight_scale(in_layer)
    scale_mults = (0.5, 1.0, 2.0)

    # GradMax cross-covariance M = g_out^T a_in in R^{fan_out x fan_in}.
    m_mat = g_out.transpose(0, 1) @ a_in
    svd_dirs: list[torch.Tensor] = []
    if torch.isfinite(m_mat).all() and float(m_mat.norm().item()) > eps:
        try:
            _, svals, vh = torch.linalg.svd(m_mat, full_matrices=False)
            for idx in range(min(int(vh.shape[0]), max(num_new, 3))):
                if float(svals[idx].item()) > eps:
                    svd_dirs.append(vh[idx].detach())
        except RuntimeError:
            pass

    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 97 * (layer_idx + 1))
    cand_w: list[torch.Tensor] = []
    cand_b: list[torch.Tensor] = []

    for v in svd_dirs[: max(2, num_new)]:
        for mult in scale_mults:
            w = _normalize_rows(v.unsqueeze(0), scale * mult, eps).squeeze(0)
            cand_w.append(w)
            cand_b.append(torch.zeros((), device=device, dtype=dtype))

    n_rand = max(int(n_random_probes), num_new * 3)
    per_scale = max(2, (n_rand + len(scale_mults) - 1) // len(scale_mults))
    for mult in scale_mults:
        rw = _normalize_rows(
            torch.randn((per_scale, fan_in), generator=gen, dtype=dtype).to(device),
            scale * mult,
            eps,
        )
        projs = a_in @ rw.transpose(0, 1)
        q_idx = torch.randint(0, max(1, a_in.shape[0]), (per_scale,), generator=gen).to(device)
        rb = -projs[q_idx, torch.arange(per_scale, device=device)]
        for i in range(per_scale):
            cand_w.append(rw[i])
            cand_b.append(rb[i])

    alpha_bank = torch.stack(cand_w, dim=0)
    bias_bank = torch.stack(cand_b, dim=0)

    with torch.no_grad():
        act = model.activation(a_in @ alpha_bank.transpose(0, 1) + bias_bank.unsqueeze(0))
        act_res = act.clone()
        chosen: list[int] = []
        used = torch.zeros(act.shape[1], dtype=torch.bool, device=device)
        for _ in range(min(num_new, int(act.shape[1]))):
            norms = act_res.norm(dim=0).clamp_min(eps)
            scores = (g_out.transpose(0, 1) @ act_res).norm(dim=0) / norms
            scores = scores.masked_fill(used, -1.0)
            best = int(torch.argmax(scores).item())
            chosen.append(best)
            used[best] = True
            e = act_res[:, best]
            e_n = float(e.norm().item())
            if e_n > eps:
                e_u = e / e_n
                act_res = act_res - torch.outer(e_u, e_u @ act_res)

    idx_t = torch.tensor(chosen, dtype=torch.long, device=device)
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
    """Propose incoming `(alpha, bias)` for `GrowableConvNet.convs[layer_idx]`."""
    conv = model.convs[layer_idx]
    c_in = int(conv.in_channels)
    kH, kW = conv.kernel_size
    patch_dim = c_in * kH * kW
    device, dtype = a_in.device, a_in.dtype
    scale = _layer_weight_scale(conv)
    is_last_conv = layer_idx == len(model.convs) - 1

    with torch.no_grad():
        if is_last_conv:
            patches = F.unfold(a_in, kernel_size=conv.kernel_size, padding=conv.padding).mean(dim=-1)
            m_mat = g_out.transpose(0, 1) @ patches
        else:
            a_pool = F.avg_pool2d(a_in, kernel_size=2, stride=2)
            patches = F.unfold(a_pool, kernel_size=conv.kernel_size, padding=conv.padding)
            m_b, c_nxt, h2, w2 = g_out.shape
            g_flat = g_out.reshape(m_b, c_nxt, h2 * w2)
            m_mat = (
                torch.einsum("mcn,mdn->cd", g_flat, patches)
                if patches.shape[-1] == g_flat.shape[-1]
                else g_flat.mean(dim=-1).transpose(0, 1) @ patches.mean(dim=-1)
            )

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

    def _conv_score(w_flat: torch.Tensor, b_scalar: torch.Tensor) -> float:
        h = model.activation(F.conv2d(a_in, w_flat.reshape(1, c_in, kH, kW), b_scalar.reshape(1), padding=conv.padding))
        if is_last_conv:
            pooled = h.mean(dim=(-2, -1))
            return float((g_out.transpose(0, 1) @ pooled).norm().item()) / float(pooled.norm().clamp_min(eps).item())
        h_pool = F.avg_pool2d(h, kernel_size=2, stride=2)
        nxt = model.convs[layer_idx + 1]
        grad_w = conv2d_weight(h_pool, (int(nxt.out_channels), 1, nxt.kernel_size[0], nxt.kernel_size[1]), g_out, padding=nxt.padding)
        return float(grad_w.norm().item()) / float(h_pool.norm().clamp_min(eps).item())

    candidates: list[tuple[torch.Tensor, torch.Tensor]] = []
    for v in svd_dirs[: max(2, num_new)]:
        for mult in (0.5, 1.0, 2.0):
            candidates.append((_normalize_rows(v.unsqueeze(0), scale * mult, eps).squeeze(0), torch.zeros((), device=device, dtype=dtype)))

    n_rand = min(12, max(int(n_random_probes), num_new * 2))
    rw = _normalize_rows(torch.randn((n_rand, patch_dim), generator=gen, dtype=dtype).to(device), scale, eps)
    rb = (0.25 * torch.randn((n_rand,), generator=gen, dtype=dtype)).to(device)
    for i in range(n_rand):
        candidates.append((rw[i], rb[i]))

    with torch.no_grad():
        scored = sorted(((_conv_score(w, b), w, b) for w, b in candidates), key=lambda t: t[0], reverse=True)

    chosen_w: list[torch.Tensor] = []
    chosen_b: list[torch.Tensor] = []
    for _, w, b in scored:
        wu = w / w.norm().clamp_min(eps)
        if not any(abs(float((wu * (p / p.norm().clamp_min(eps))).sum().item())) > 0.85 for p in chosen_w):
            chosen_w.append(w)
            chosen_b.append(b)
            if len(chosen_w) >= num_new:
                break

    while len(chosen_w) < num_new:
        chosen_w.append(_normalize_rows(torch.randn((1, patch_dim), generator=gen, dtype=dtype).to(device), scale, eps).squeeze(0))
        chosen_b.append(torch.zeros((), device=device, dtype=dtype))

    return torch.stack(chosen_w, dim=0).reshape(num_new, c_in, kH, kW).detach(), torch.stack(chosen_b, dim=0).detach()


def propose_incoming_direction(
    model: GrowableModel,
    layer_idx: int,
    x: torch.Tensor,
    rho: torch.Tensor,
    *,
    num_new: int = 1,
    n_random_probes: int = 12,
    seed: int = 0,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Propose incoming `(alpha, bias)` for `layer_idx` targeting unexplained residual `rho`."""
    if not 0 <= layer_idx < model.growable_layer_count:
        raise IndexError(f"Invalid layer_idx {layer_idx}")
    if num_new < 1:
        raise ValueError(f"num_new must be >= 1, got {num_new}")

    in_layer = model.incoming_layer(layer_idx)
    out_layer = model.outgoing_layer(layer_idx)
    m = max(1, int(x.shape[0]))
    captured: dict[str, torch.Tensor] = {}

    h_in = in_layer.register_forward_hook(lambda _m, inp, _o: captured.__setitem__("a_in", inp[0].detach()))
    h_out = out_layer.register_forward_hook(lambda _m, _i, out_t: captured.__setitem__("z_out", out_t))
    was_training = model.training
    model.eval()
    try:
        out = model(x)
        g_out = torch.autograd.grad(
            out, (captured["z_out"],), grad_outputs=rho.detach() / float(m), retain_graph=False
        )[0].detach()
    finally:
        h_in.remove()
        h_out.remove()
        model.train(was_training)

    if isinstance(model, GrowableMLP):
        return _propose_linear_layer(model, layer_idx, captured["a_in"], g_out, num_new, n_random_probes, seed, eps)
    if isinstance(model, GrowableConvNet):
        return _propose_conv_layer(model, layer_idx, captured["a_in"], g_out, num_new, n_random_probes, seed, eps)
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
    """Compute exact scale-invariant Krylov-orthogonal alignment gain Delta A_l(alpha)."""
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

        out_weight = expanded.outgoing_layer(layer_idx).weight
        out_weight_name = _outgoing_param_name(expanded, layer_idx)
        out_exp = expanded(x)
        max_pres_err = float((out_exp.detach() - base_out).abs().max().item())

        v_perp = torch.autograd.grad(
            out_exp, (out_weight,), grad_outputs=rho.detach() * inv_m, retain_graph=True
        )[0][:, old_w:new_w].detach()
        v_raw = torch.autograd.grad(
            out_exp, (out_weight,), grad_outputs=r.detach() * inv_m, retain_graph=False
        )[0][:, old_w:new_w].detach()

        v_perp_sq = float((v_perp * v_perp).sum().item())
        v_perp_norm = math.sqrt(max(v_perp_sq, 0.0))
        v_raw_norm = float(v_raw.norm().item())

        if v_perp_sq <= 1e-30 or r_sq <= eps:
            return ExpansionCandidateScore(
                layer_idx, num_new, 0.0, v_raw_norm, v_perp_norm, 0.0, 0.0, 0.0, param_cost, 0.0, max_pres_err
            )

        # Unit-normalized JVP strictly wrt omega_new (prevents ||B_l||^4 underflow).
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

        _, g_hat_new = jvp(
            lambda st: functional_call(expanded, {**st, **buffers}, (x,)),
            (primal_dict,),
            (tangent_dict,),
        )
        g_hat_new = g_hat_new.detach()
        g_hat_new_sq = float(hilbert_sq_norm(g_hat_new).item())

        g_hat_perp = g_hat_new.clone()
        if basis_Q.ndim >= 2 and basis_Q.shape[0] > 0:
            for _ in range(2):
                for j in range(basis_Q.shape[0]):
                    q_j = basis_Q[j]
                    g_hat_perp = g_hat_perp - hilbert_inner(g_hat_perp, q_j) * q_j

        g_hat_perp_sq = float(hilbert_sq_norm(g_hat_perp).item())
        orth_ratio = (g_hat_perp_sq / g_hat_new_sq) if g_hat_new_sq > 1e-30 else 0.0

        if g_hat_perp_sq > 1e-30 and g_hat_perp_sq > 1e-10 * max(g_hat_new_sq, 1e-30):
            delta_align = min(1.0, max(0.0, v_perp_sq / (r_sq * g_hat_perp_sq)))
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


def _jackknife_u_stat_from_gram(
    gram_k: torch.Tensor,
    *,
    eps: float = 1e-15,
) -> tuple[float, float, float, float]:
    """Exact Arvesen (1969) / Efron-Stein (1981) full order-2 U-stat from K x K chunk Gram matrix.

    `gram_k[a, b] = <mu_a, mu_b>` where mu_1, ..., mu_K are i.i.d. chunk embeddings.
    Returns `(u_stat_full, jackknife_se, t_stat, snr)`.
    """
    k_total = int(gram_k.shape[0])
    if k_total < 4:
        raise ValueError(f"Need at least 4 disjoint chunks, got {k_total}")
    gram = gram_k.to(dtype=torch.float64)
    diag = torch.diagonal(gram)
    total_sum = float(gram.sum().item())
    diag_sum = float(diag.sum().item())
    off_sum = total_sum - diag_sum
    u_full = off_sum / float(k_total * (k_total - 1))
    avg_diag = diag_sum / float(k_total)
    snr = u_full / max(avg_diag, eps)

    # Leave-one-out U_{(-a)} removes row a and col a from the symmetric Gram matrix.
    row_off = gram.sum(dim=1) - diag
    u_loo = (off_sum - 2.0 * row_off) / float((k_total - 1) * (k_total - 2))
    u_loo_mean = u_loo.mean()
    var_jack = ((k_total - 1.0) / float(k_total)) * float(((u_loo - u_loo_mean) ** 2).sum().item())
    jack_se = math.sqrt(max(var_jack, 0.0))

    if jack_se > eps * max(1.0, abs(u_full)):
        t_stat = u_full / jack_se
    elif u_full > 0.0:
        t_stat = 1e6
    elif u_full < 0.0:
        t_stat = -1e6
    else:
        t_stat = 0.0

    return u_full, jack_se, t_stat, snr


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
    """Layer-specific unbiased order-2 U-statistic on held-out mini-batch pairs."""
    num_pairs = len(batch_pairs)
    if num_pairs < 2:
        raise ValueError(f"Need at least 2 disjoint pairs, got {num_pairs}")

    was_training = model.training
    model.eval()
    try:
        expanded, old_w, new_w = model.clone_with_expansion(layer_idx, alpha, bias=bias)
        expanded.eval()
        out_weight = expanded.outgoing_layer(layer_idx).weight

        def _grad_omega(xb: torch.Tensor, yb: torch.Tensor) -> torch.Tensor:
            out = expanded(xb)
            r_b = functional_gradient(out.detach(), yb, loss_kind).detach()
            grad_full = torch.autograd.grad(
                out, (out_weight,), grad_outputs=r_b / float(max(1, xb.shape[0])), retain_graph=False
            )[0]
            return grad_full[:, old_w:new_w].detach().reshape(-1)

        vecs: list[torch.Tensor] = []
        pair_vals: list[float] = []
        for (xa, ya), (xb, yb) in batch_pairs:
            ga, gb = _grad_omega(xa, ya), _grad_omega(xb, yb)
            vecs.extend((ga, gb))
            pair_vals.append(float((ga * gb).sum().item()))

        mat = torch.stack(vecs, dim=0).to(dtype=torch.float64)
        gram_k = mat @ mat.transpose(0, 1)
        u_full, jack_se, t_stat, snr = _jackknife_u_stat_from_gram(gram_k, eps=eps)
        avg_grad_sq = float(torch.diagonal(gram_k).mean().item())

        z_t = torch.tensor(pair_vals, dtype=torch.float64)
        pair_mean = float(z_t.mean().item())
        pair_std = float(z_t.std(unbiased=True).item())
        pair_t = (
            pair_mean / (pair_std / math.sqrt(float(num_pairs)))
            if pair_std > eps * max(1.0, abs(pair_mean))
            else (1e6 if pair_mean > 0.0 else (-1e6 if pair_mean < 0.0 else 0.0))
        )

        return UStatResult(
            layer_idx=layer_idx,
            num_pairs=num_pairs,
            pair_mean=pair_mean,
            pair_std=pair_std,
            pair_t_stat=pair_t,
            u_stat_full=u_full,
            jackknife_se=jack_se,
            t_stat=t_stat,
            avg_grad_sq_norm=avg_grad_sq,
            snr=snr,
            pair_values=tuple(pair_vals),
        )
    finally:
        model.train(was_training)


@torch.no_grad()
def evaluate_kernel_residual_u_stat(
    model: nn.Module,
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    loss_kind: LossKind = "mse",
    *,
    num_chunks: int = 16,
    max_samples: int = 2048,
    bandwidth_mults: Sequence[float] = (0.2, 0.4, 0.8, 1.6),
    ref_residual_sq_norm: float | None = None,
    seed: int = 0,
    eps: float = 1e-15,
) -> KernelUStatResult:
    """Universal forward-only sample-level multi-scale RBF kernel U-statistic for H_0: E[r(x)|x] == 0.

    Uses the exact sample-level pairwise kernel matrix H_{ij}^{(b)} = k_b(x_i, x_j) <r_i, r_j>
    calibrated by the median pairwise distance (Gretton et al., 2012), taking the max Student-t
    statistic across bandwidth scales (Schrab et al., 2023) with exact Arvesen (1969) /
    Efron-Stein (1981) leave-one-out jackknife variance and kernel-sparsity-normalized effect size.
    Zero random chunking noise, zero backward passes, zero dataset-specific switches.
    """
    del num_chunks  # kept for backward-compatible signature; sample-level jackknife uses all n samples.
    n_total = int(val_x.shape[0])
    n_use = min(n_total, int(max_samples))
    if n_use < 16:
        raise ValueError(f"Validation set too small ({n_total}) for kernel U-statistic.")

    if n_use < n_total:
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 4242)
        perm = torch.randperm(n_total, generator=gen)[:n_use].to(val_x.device)
        x_sub = val_x[perm]
        y_sub = val_y[perm]
    else:
        x_sub = val_x
        y_sub = val_y

    was_training = model.training
    model.eval()
    try:
        out = model(x_sub)
        r = functional_gradient(out, y_sub, loss_kind).float()
        res_sq_norm = float(hilbert_sq_norm(r).item())
        if not (res_sq_norm > eps):
            return KernelUStatResult(
                num_chunks=n_use,
                num_samples=n_use,
                u_stat_full=0.0,
                jackknife_se=0.0,
                t_stat=0.0,
                residual_sq_norm=res_sq_norm,
                effect_size=0.0,
                snr=0.0,
                best_scale=0.0,
            )

        denom_ref = (
            ref_residual_sq_norm
            if (ref_residual_sq_norm is not None and ref_residual_sq_norm > eps)
            else res_sq_norm
        )

        # Standardize active features only (std > 1e-5) so constant pixels (e.g. MNIST borders) stay 0.
        x_flat = x_sub.reshape(n_use, -1).float()
        x_std = x_flat.std(dim=0, keepdim=True)
        z = torch.where(
            x_std > 1e-5,
            (x_flat - x_flat.mean(dim=0, keepdim=True)) / x_std.clamp_min(1e-5),
            torch.zeros_like(x_flat),
        )

        # Exact pairwise squared distances & median heuristic bandwidth (Gretton et al., 2012).
        sq_dists = torch.cdist(z, z, p=2.0).pow(2)
        triu_mask = torch.triu(torch.ones((n_use, n_use), dtype=torch.bool, device=sq_dists.device), diagonal=1)
        med_sq = float(torch.median(sq_dists[triu_mask]).clamp_min(1e-6).item())

        rr = r @ r.transpose(0, 1)
        inv_pairs = 1.0 / float(n_use * (n_use - 1))

        best_res: KernelUStatResult | None = None
        fallback_res: KernelUStatResult | None = None
        for mult in bandwidth_mults:
            scale = float(mult)
            k_mat = torch.exp(-sq_dists / max((scale * scale) * med_sq, 1e-8))
            k_off_mean = float((k_mat.sum() - torch.diagonal(k_mat).sum()).item()) * inv_pairs
            h_mat = k_mat * rr
            u_full, jack_se, t_stat, snr = _jackknife_u_stat_from_gram(h_mat, eps=eps)
            effect_size = max(u_full, 0.0) / max(max(k_off_mean, 1e-8) * denom_ref, eps)
            cand = KernelUStatResult(
                num_chunks=n_use,
                num_samples=n_use,
                u_stat_full=u_full,
                jackknife_se=jack_se,
                t_stat=t_stat,
                residual_sq_norm=res_sq_norm,
                effect_size=effect_size,
                snr=snr,
                best_scale=scale,
            )
            fallback_res = cand
            if k_off_mean < 1e-5:
                continue
            if best_res is None or cand.t_stat > best_res.t_stat:
                best_res = cand

        assert (best_res or fallback_res) is not None
        return best_res if best_res is not None else fallback_res  # type: ignore[return-value]
    finally:
        model.train(was_training)
