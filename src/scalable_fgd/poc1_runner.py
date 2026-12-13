"""PoC 1.6 validation suite: Jacobi-PCGLS + LM adaptive damping + RFF/Omnibus U-stat.

Goal: strictly match or outperform v1.0-aistats across ALL v1 benchmarks
(`smooth_sin` 0.9575±0.0038 @ 600p, `datB_facil` vs `datB_dificil` budget-free)
while maintaining O(P) scalability and beating AdamW on MNIST MLP (52.6k) and
growing MNIST ConvNet under Cross-Entropy.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import platform
import statistics
import subprocess
import time
from typing import Any

import torch
from torch import nn

from scalable_fgd.datasets import (
    DatasetSplits,
    load_mnist_splits,
    make_disjoint_pairs,
    make_smooth_sin_splits,
)
from scalable_fgd.growth import (
    ExpansionCandidateScore,
    GrowableModel,
    evaluate_functional_residual_u_stat,
    evaluate_omnibus_layer_u_stat,
    propose_incoming_direction,
    score_orthogonal_expansion,
)
from scalable_fgd.krylov import (
    JacobiPreconditioner,
    PrecondMode,
    krylov_functional_projection,
)
from scalable_fgd.losses import (
    LossKind,
    batch_accuracy,
    functional_gradient,
    functional_loss,
    hilbert_sq_norm,
)
from scalable_fgd.models import GrowableConvNet, GrowableMLP, count_parameters
from scalable_fgd.pullback import (
    AdaptiveDampingState,
    step_certified_pcgls,
)


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _reset_peak_mem(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def _peak_mem_mb(device: torch.device) -> float:
    if device.type == "cuda":
        return float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
    return 0.0


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    loss_kind: LossKind,
    *,
    batch_size: int = 2048,
    regression_tolerance: float = 0.1,
) -> tuple[float, float]:
    """Return `(mean_loss, accuracy)` over `(x, y)`."""
    was_training = model.training
    model.eval()
    n = int(x.shape[0])
    total_loss = 0.0
    total_acc = 0.0
    try:
        for start in range(0, n, batch_size):
            xb = x[start : start + batch_size]
            yb = y[start : start + batch_size]
            out = model(xb)
            m = int(xb.shape[0])
            total_loss += float(functional_loss(out, yb, loss_kind).item()) * m
            total_acc += (
                batch_accuracy(
                    out,
                    yb,
                    loss_kind=loss_kind,
                    regression_tolerance=regression_tolerance,
                )
                * m
            )
    finally:
        model.train(was_training)
    return total_loss / float(max(n, 1)), total_acc / float(max(n, 1))


@torch.no_grad()
def _dataset_residual_sq_norm(
    model: nn.Module, x: torch.Tensor, y: torch.Tensor, loss_kind: LossKind
) -> float:
    was_training = model.training
    model.eval()
    try:
        out = model(x)
        r = functional_gradient(out, y, loss_kind)
        return float(hilbert_sq_norm(r).item())
    finally:
        model.train(was_training)


def _iterate_minibatches(
    x: torch.Tensor,
    y: torch.Tensor,
    batch_size: int,
    gen: torch.Generator,
):
    n = int(x.shape[0])
    if batch_size >= n:
        yield x, y
        return
    perm = torch.randperm(n, generator=gen).to(x.device)
    for start in range(0, n, batch_size):
        idx = perm[start : start + batch_size]
        if idx.numel() < max(16, batch_size // 4) and start > 0:
            continue
        yield x[idx], y[idx]


def train_fixed_krylov_pullback(
    model: nn.Module,
    splits: DatasetSplits,
    loss_kind: LossKind,
    *,
    num_epochs: int,
    batch_size: int,
    k_max: int = 5,
    k_min: int = 1,
    c_min: float = 0.95,
    damping: float = 1e-2,
    adaptive_damping: bool = True,
    precond_mode: PrecondMode = "jacobi_diag",
    step_scale: float = 1.0,
    tau_pull: float = 0.5,
    seed: int = 0,
) -> dict[str, Any]:
    """Train a fixed model with pure (P)CGLS-Pullback FGD (+ optional LM adaptive damping)."""
    device = next(model.parameters()).device
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 101)
    precond = (
        JacobiPreconditioner(mode=precond_mode, seed=seed)
        if precond_mode != "none"
        else None
    )
    lm_state = AdaptiveDampingState(damping=damping) if adaptive_damping else None

    _reset_peak_mem(device)
    _sync_if_cuda(device)
    t0 = time.perf_counter()

    steps = 0
    accepted = 0
    bound_ok = 0
    cos2_sum = 0.0
    k_sum = 0
    eta_sum = 0.0
    defect_sum = 0.0
    backtracks_sum = 0

    for _ in range(num_epochs):
        for xb, yb in _iterate_minibatches(splits.train_x, splits.train_y, batch_size, gen):
            kres, pres = step_certified_pcgls(
                model,
                xb,
                yb,
                loss_kind=loss_kind,
                k_max=k_max,
                k_min=k_min,
                c_min=c_min,
                damping=damping,
                damping_state=lm_state,
                preconditioner=precond,
                tau_pull=tau_pull,
                step_scale=step_scale,
            )
            steps += 1
            cos2_sum += kres.cos2
            k_sum += kres.k_used
            if pres.bound_satisfied:
                bound_ok += 1
            if pres.accepted:
                accepted += 1
                eta_sum += pres.eta_applied
                defect_sum += pres.pullback_defect
                backtracks_sum += pres.backtracks

    _sync_if_cuda(device)
    elapsed = time.perf_counter() - t0
    peak_mb = _peak_mem_mb(device)

    tr_loss, tr_acc = evaluate_model(model, splits.train_x, splits.train_y, loss_kind)
    va_loss, va_acc = evaluate_model(model, splits.val_x, splits.val_y, loss_kind)
    te_loss, te_acc = evaluate_model(model, splits.test_x, splits.test_y, loss_kind)

    return {
        "params": count_parameters(model),
        "precond_mode": precond_mode,
        "adaptive_damping": adaptive_damping,
        "final_damping": lm_state.damping if lm_state is not None else damping,
        "steps": steps,
        "train_loss": tr_loss,
        "train_acc": tr_acc,
        "val_loss": va_loss,
        "val_acc": va_acc,
        "test_loss": te_loss,
        "test_acc": te_acc,
        "mean_cos2": cos2_sum / max(steps, 1),
        "mean_k_used": k_sum / max(steps, 1),
        "accept_rate": accepted / max(steps, 1),
        "bound_satisfied_rate": bound_ok / max(steps, 1),
        "mean_eta_applied": eta_sum / max(accepted, 1),
        "mean_pullback_defect": defect_sum / max(accepted, 1),
        "mean_backtracks": backtracks_sum / max(accepted, 1),
        "wall_seconds": elapsed,
        "peak_vram_mb": peak_mb,
    }


def train_fixed_adamw(
    model: nn.Module,
    splits: DatasetSplits,
    loss_kind: LossKind,
    *,
    num_epochs: int,
    batch_size: int,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    seed: int = 0,
) -> dict[str, Any]:
    """Fixed-architecture AdamW baseline for direct comparison."""
    device = next(model.parameters()).device
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 101)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    _reset_peak_mem(device)
    _sync_if_cuda(device)
    t0 = time.perf_counter()
    steps = 0

    model.train()
    for _ in range(num_epochs):
        for xb, yb in _iterate_minibatches(splits.train_x, splits.train_y, batch_size, gen):
            opt.zero_grad(set_to_none=True)
            out = model(xb)
            loss = functional_loss(out, yb, loss_kind)
            loss.backward()
            opt.step()
            steps += 1

    _sync_if_cuda(device)
    elapsed = time.perf_counter() - t0
    peak_mb = _peak_mem_mb(device)

    tr_loss, tr_acc = evaluate_model(model, splits.train_x, splits.train_y, loss_kind)
    va_loss, va_acc = evaluate_model(model, splits.val_x, splits.val_y, loss_kind)
    te_loss, te_acc = evaluate_model(model, splits.test_x, splits.test_y, loss_kind)

    return {
        "params": count_parameters(model),
        "steps": steps,
        "lr": lr,
        "train_loss": tr_loss,
        "train_acc": tr_acc,
        "val_loss": va_loss,
        "val_acc": va_acc,
        "test_loss": te_loss,
        "test_acc": te_acc,
        "wall_seconds": elapsed,
        "peak_vram_mb": peak_mb,
    }


def _aggregate_seed_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    keys = (
        "train_loss",
        "val_loss",
        "test_loss",
        "train_acc",
        "val_acc",
        "test_acc",
        "params",
        "mean_cos2",
        "accept_rate",
        "bound_satisfied_rate",
        "wall_seconds",
    )
    summary: dict[str, Any] = {"num_seeds": len(runs)}
    for k in keys:
        vals = [float(r[k]) for r in runs if k in r]
        if vals:
            summary[f"{k}_mean"] = statistics.fmean(vals)
            summary[f"{k}_std"] = statistics.stdev(vals) if len(vals) > 1 else 0.0
    summary["runs"] = runs
    return summary


def run_poc_1a(
    device: torch.device,
    smooth_splits: DatasetSplits,
    mnist_flat: DatasetSplits | None,
    mnist_conv: DatasetSplits | None,
) -> dict[str, Any]:
    """PoC 1A: Fixed-damping PCGLS vs LM-Adaptive PCGLS (zero AdamW) vs AdamW."""
    print("\n" + "=" * 72, flush=True)
    print("PoC 1A: Jacobi-PCGLS + LM Adaptive Damping (Zero AdamW) vs AdamW", flush=True)
    print("=" * 72, flush=True)

    results: dict[str, Any] = {}

    # 1A.1 smooth_sin N=1024 fixed 4-16-16-16-1 (641 params), SELU, MSE, 3 seeds.
    smooth_res: dict[str, Any] = {}
    cfgs: list[tuple[str, int, bool, int]] = [
        ("pcgls_k5_fixed_600", 5, False, 600),
        ("pcgls_k5_lm_600", 5, True, 600),
        ("pcgls_k8_lm_600", 8, True, 600),
        ("pcgls_k8_lm_1000", 8, True, 1000),
    ]
    for label, k_max, adapt, n_steps in cfgs:
        runs = []
        for seed in (0, 1, 2):
            m = GrowableMLP(4, (16, 16, 16), 1, activation="selu", seed=seed).to(device)
            runs.append(
                train_fixed_krylov_pullback(
                    m,
                    smooth_splits,
                    "mse",
                    num_epochs=n_steps,
                    batch_size=int(smooth_splits.train_x.shape[0]),
                    k_max=k_max,
                    c_min=0.95,
                    damping=1e-2,
                    adaptive_damping=adapt,
                    precond_mode="jacobi_diag",
                    step_scale=1.0,
                    seed=seed,
                )
            )
        agg = _aggregate_seed_runs(runs)
        smooth_res[label] = agg
        print(
            f"[1A.1 smooth_sin] {label:20s} | test_acc={agg['test_acc_mean']:.4f}±{agg['test_acc_std']:.4f} "
            f"| test_mse={agg['test_loss_mean']:.5f} | tr_mse={agg['train_loss_mean']:.5f} "
            f"| acc_rate={agg['accept_rate_mean']*100:.1f}% | bound_ok={agg['bound_satisfied_rate_mean']*100:.1f}% "
            f"| {agg['wall_seconds_mean']:.2f}s",
            flush=True,
        )

    for label, lr, n_steps in (
        ("adamw_lr1e-2_1000", 1e-2, 1000),
        ("adamw_lr3e-3_1000", 3e-3, 1000),
    ):
        runs = []
        for seed in (0, 1, 2):
            m = GrowableMLP(4, (16, 16, 16), 1, activation="selu", seed=seed).to(device)
            runs.append(
                train_fixed_adamw(
                    m,
                    smooth_splits,
                    "mse",
                    num_epochs=n_steps,
                    batch_size=int(smooth_splits.train_x.shape[0]),
                    lr=lr,
                    seed=seed,
                )
            )
        agg = _aggregate_seed_runs(runs)
        smooth_res[label] = agg
        print(
            f"[1A.1 smooth_sin] {label:20s} | test_acc={agg['test_acc_mean']:.4f}±{agg['test_acc_std']:.4f} "
            f"| test_mse={agg['test_loss_mean']:.5f} | tr_mse={agg['train_loss_mean']:.5f} "
            f"| {agg['wall_seconds_mean']:.2f}s",
            flush=True,
        )
    results["smooth_sin_fixed_mlp"] = smooth_res

    # 1A.2 MNIST MLP (52,650 params) CE & MSE
    if mnist_flat is not None:
        mlp_res: dict[str, Any] = {}
        for label, loss_kind, step_scale in (
            ("pcgls_k5_lm_ce", "cross_entropy", 1.0),
            ("pcgls_k5_lm_mse", "mse", 0.5),
        ):
            m = GrowableMLP(784, (64, 32), 10, activation="silu", seed=0).to(device)
            r = train_fixed_krylov_pullback(
                m,
                mnist_flat,
                loss_kind,  # type: ignore[arg-type]
                num_epochs=15,
                batch_size=512,
                k_max=5,
                c_min=0.90,
                damping=1e-2,
                adaptive_damping=True,
                precond_mode="jacobi_diag",
                step_scale=step_scale,
                seed=0,
            )
            mlp_res[label] = r
            print(
                f"[1A.2 MNIST MLP 52.6k] {label:18s} | test_acc={r['test_acc']:.4f} "
                f"| test_loss={r['test_loss']:.4f} | acc_rate={r['accept_rate']*100:.1f}% "
                f"| bound_ok={r['bound_satisfied_rate']*100:.1f}% | {r['wall_seconds']:.2f}s | VRAM={r['peak_vram_mb']:.1f}MB",
                flush=True,
            )

        for label, loss_kind, lr in (
            ("adamw_ce_lr3e-3", "cross_entropy", 3e-3),
            ("adamw_mse_lr3e-3", "mse", 3e-3),
        ):
            m = GrowableMLP(784, (64, 32), 10, activation="silu", seed=0).to(device)
            r = train_fixed_adamw(
                m,
                mnist_flat,
                loss_kind,  # type: ignore[arg-type]
                num_epochs=15,
                batch_size=512,
                lr=lr,
                seed=0,
            )
            mlp_res[label] = r
            print(
                f"[1A.2 MNIST MLP 52.6k] {label:18s} | test_acc={r['test_acc']:.4f} "
                f"| test_loss={r['test_loss']:.4f} | {r['wall_seconds']:.2f}s | VRAM={r['peak_vram_mb']:.1f}MB",
                flush=True,
            )
        results["mnist_fixed_mlp"] = mlp_res

    # 1A.3 MNIST ConvNet CE
    if mnist_conv is not None:
        conv_res: dict[str, Any] = {}
        for arch_name, channels in (("C8-16-16", (8, 16, 16)), ("C16-32-32", (16, 32, 32))):
            m = GrowableConvNet(1, channels, 10, activation="silu", seed=0).to(device)
            r = train_fixed_krylov_pullback(
                m,
                mnist_conv,
                "cross_entropy",
                num_epochs=12,
                batch_size=512,
                k_max=5,
                c_min=0.90,
                damping=1e-2,
                adaptive_damping=True,
                precond_mode="jacobi_diag",
                step_scale=1.0,
                seed=0,
            )
            conv_res[f"{arch_name}_pcgls_k5_lm"] = r
            print(
                f"[1A.3 MNIST Conv] {arch_name + '_pcgls_k5_lm':24s} ({r['params']:5d}p) | test_acc={r['test_acc']:.4f} "
                f"| test_loss={r['test_loss']:.4f} | acc_rate={r['accept_rate']*100:.1f}% "
                f"| bound_ok={r['bound_satisfied_rate']*100:.1f}% | {r['wall_seconds']:.2f}s | VRAM={r['peak_vram_mb']:.1f}MB",
                flush=True,
            )

            m_a = GrowableConvNet(1, channels, 10, activation="silu", seed=0).to(device)
            r_a = train_fixed_adamw(
                m_a,
                mnist_conv,
                "cross_entropy",
                num_epochs=12,
                batch_size=512,
                lr=3e-3,
                seed=0,
            )
            conv_res[f"{arch_name}_adamw_lr3e-3"] = r_a
            print(
                f"[1A.3 MNIST Conv] {arch_name + '_adamw_lr3e-3':24s} ({r_a['params']:5d}p) | test_acc={r_a['test_acc']:.4f} "
                f"| test_loss={r_a['test_loss']:.4f} | {r_a['wall_seconds']:.2f}s | VRAM={r_a['peak_vram_mb']:.1f}MB",
                flush=True,
            )
        results["mnist_fixed_conv"] = conv_res

    return results


def run_poc_1b(
    device: torch.device,
    smooth_splits: DatasetSplits,
    facil_splits: DatasetSplits,
    dificil_splits: DatasetSplits,
    mnist_conv: DatasetSplits | None,
) -> dict[str, Any]:
    """PoC 1B: Gate 1a (scale invariance) + Gate 2 (Parametric Omnibus & Functional RFF U-Stat)."""
    print("\n" + "=" * 72, flush=True)
    print("PoC 1B: Gate 1a (10x Invariance) + Gate 2 (Omnibus + Functional RFF U-Stat)", flush=True)
    print("=" * 72, flush=True)

    results: dict[str, Any] = {}

    # Gate 1a: Exact 10x ReLU layer rescaling
    m_relu = GrowableMLP(4, (8, 8, 8), 1, activation="relu", seed=0).to(device)
    train_fixed_krylov_pullback(
        m_relu, smooth_splits, "mse", num_epochs=20, batch_size=int(smooth_splits.train_x.shape[0]),
        k_max=5, precond_mode="jacobi_diag", adaptive_damping=True, seed=0,
    )
    kres_b = krylov_functional_projection(
        m_relu, smooth_splits.train_x, smooth_splits.train_y, "mse", k_max=3, c_min=1.0
    )
    proposals = [
        propose_incoming_direction(m_relu, l_idx, smooth_splits.train_x, kres_b.unexplained, num_new=1, seed=l_idx)
        for l_idx in range(m_relu.growable_layer_count)
    ]
    before_scores = [
        score_orthogonal_expansion(
            m_relu, l_idx, a, b, smooth_splits.train_x, kres_b.residual, kres_b.unexplained, kres_b.basis
        )
        for l_idx, (a, b) in enumerate(proposals)
    ]
    with torch.no_grad():
        out_b = m_relu(smooth_splits.train_x).clone()
        m_scaled = copy.deepcopy(m_relu)
        m_scaled.layers[1].weight.mul_(10.0)
        m_scaled.layers[1].bias.mul_(10.0)
        m_scaled.layers[2].weight.div_(10.0)
        rescale_err = float((m_scaled(smooth_splits.train_x) - out_b).abs().max().item())

    after_scores = []
    for l_idx, (a, b) in enumerate(proposals):
        a_u = a / 10.0 if l_idx == 2 else a
        after_scores.append(
            score_orthogonal_expansion(
                m_scaled, l_idx, a_u, b, smooth_splits.train_x, kres_b.residual, kres_b.unexplained, kres_b.basis
            )
        )
    max_drift = max(
        abs(a.delta_alignment - b.delta_alignment) / max(b.delta_alignment, 1e-12)
        for b, a in zip(before_scores, after_scores)
    )
    raw_ratios = [
        a.raw_gradmax_norm / max(b.raw_gradmax_norm, 1e-12)
        for b, a in zip(before_scores, after_scores)
    ]
    results["gate1a_scale_invariance"] = {
        "rescale_func_err": rescale_err,
        "max_delta_rel_drift": max_drift,
        "raw_gradmax_ratios": raw_ratios,
    }
    print(
        f"[Gate 1a 10x Rescale] func_err={rescale_err:.2e} | max_rel_drift(Delta A)={max_drift:.2e} "
        f"| raw GradMax ratios={[round(v, 2) for v in raw_ratios]}",
        flush=True,
    )

    # Gate 2: Parametric Omnibus + Functional RFF U-Stat side-by-side
    def _eval_dual_gate(
        model: GrowableModel,
        prop_x: torch.Tensor,
        prop_y: torch.Tensor,
        val_x: torch.Tensor,
        val_y: torch.Tensor,
        loss_kind: LossKind,
        *,
        ref_r_sq: float,
        num_probe: int = 8,
        seed: int = 0,
    ) -> dict[str, Any]:
        kres = krylov_functional_projection(model, prop_x, prop_y, loss_kind, k_max=5, c_min=0.95)
        pairs = make_disjoint_pairs(val_x, val_y, num_pairs=8, seed=seed)
        best_param_t = max(
            evaluate_omnibus_layer_u_stat(
                model, l_idx, prop_x, kres.unexplained, pairs, loss_kind, num_probe=num_probe, seed=seed + 31 * l_idx
            ).t_stat
            for l_idx in range(model.growable_layer_count)
        )
        rff = evaluate_functional_residual_u_stat(
            model, pairs, loss_kind, ref_residual_sq_norm=ref_r_sq, seed=seed
        )
        return {
            "param_t": best_param_t,
            "rff_t": rff.t_stat,
            "rff_effect_size": rff.effect_size,
            "rff_snr": rff.snr,
            "val_r_sq": rff.residual_sq_norm,
        }

    # Regression benchmarks: facil under/solved, smooth under, dificil under
    ref_facil = float(hilbert_sq_norm(facil_splits.val_y - facil_splits.val_y.mean(0, keepdim=True)).item())
    ref_smooth = float(hilbert_sq_norm(smooth_splits.val_y - smooth_splits.val_y.mean(0, keepdim=True)).item())
    ref_dificil = float(hilbert_sq_norm(dificil_splits.val_y - dificil_splits.val_y.mean(0, keepdim=True)).item())

    m_fu = GrowableMLP(4, (2, 2, 2), 1, activation="selu", seed=0).to(device)
    train_fixed_krylov_pullback(m_fu, facil_splits, "mse", num_epochs=5, batch_size=1024, k_max=5)
    g_fu = _eval_dual_gate(m_fu, facil_splits.train_x, facil_splits.train_y, facil_splits.val_x, facil_splits.val_y, "mse", ref_r_sq=ref_facil)

    m_fs = GrowableMLP(4, (2, 2, 2), 1, activation="selu", seed=0).to(device)
    train_fixed_krylov_pullback(m_fs, facil_splits, "mse", num_epochs=150, batch_size=1024, k_max=5)
    g_fs = _eval_dual_gate(m_fs, facil_splits.train_x, facil_splits.train_y, facil_splits.val_x, facil_splits.val_y, "mse", ref_r_sq=ref_facil)

    m_su = GrowableMLP(4, (2, 2, 2), 1, activation="selu", seed=0).to(device)
    train_fixed_krylov_pullback(m_su, smooth_splits, "mse", num_epochs=60, batch_size=1024, k_max=5)
    g_su = _eval_dual_gate(m_su, smooth_splits.train_x, smooth_splits.train_y, smooth_splits.val_x, smooth_splits.val_y, "mse", ref_r_sq=ref_smooth)

    m_du = GrowableMLP(4, (2, 2, 2), 1, activation="selu", seed=0).to(device)
    train_fixed_krylov_pullback(m_du, dificil_splits, "mse", num_epochs=80, batch_size=1024, k_max=5)
    g_du = _eval_dual_gate(m_du, dificil_splits.train_x, dificil_splits.train_y, dificil_splits.val_x, dificil_splits.val_y, "mse", ref_r_sq=ref_dificil)

    # Pure Bayes-noise H0 (10 trials)
    h0_param_ts: list[float] = []
    h0_rff_ts: list[float] = []
    for trial in range(10):
        gen_n = torch.Generator(device="cpu").manual_seed(500 + trial)
        m_null = GrowableMLP(4, (4, 4, 4), 1, activation="selu", seed=trial).to(device)
        with torch.no_grad():
            y_tr_n = m_null(smooth_splits.train_x) + torch.randn(smooth_splits.train_y.shape, generator=gen_n).to(device)
            y_va_n = m_null(smooth_splits.val_x) + torch.randn(smooth_splits.val_y.shape, generator=gen_n).to(device)
        gn = _eval_dual_gate(m_null, smooth_splits.train_x, y_tr_n, smooth_splits.val_x, y_va_n, "mse", ref_r_sq=1.0, seed=trial)
        h0_param_ts.append(gn["param_t"])
        h0_rff_ts.append(gn["rff_t"])

    gate2: dict[str, Any] = {
        "datB_facil_under": g_fu,
        "datB_facil_solved": g_fs,
        "smooth_sin_under": g_su,
        "datB_dificil_under": g_du,
        "regression_h0_null": {
            "num_trials": 10,
            "param_mean_t": statistics.fmean(h0_param_ts),
            "param_max_t": max(h0_param_ts),
            "param_fp_at_1.6": sum(t >= 1.6 for t in h0_param_ts) / 10.0,
            "rff_mean_t": statistics.fmean(h0_rff_ts),
            "rff_max_t": max(h0_rff_ts),
            "rff_fp_at_1.6": sum(t >= 1.6 for t in h0_rff_ts) / 10.0,
        },
    }

    print(
        f"[Gate 2 Dual U-Stat] facil_under: T_p={g_fu['param_t']:.2f}, T_rff={g_fu['rff_t']:.2f} (eff={g_fu['rff_effect_size']:.2e}) | "
        f"facil_solved: T_p={g_fs['param_t']:.2f}, T_rff={g_fs['rff_t']:.2f} (eff={g_fs['rff_effect_size']:.2e})",
        flush=True,
    )
    print(
        f"[Gate 2 Dual U-Stat] smooth_under: T_p={g_su['param_t']:.2f}, T_rff={g_su['rff_t']:.2f} (eff={g_su['rff_effect_size']:.2e}) | "
        f"dificil_under: T_p={g_du['param_t']:.2f}, T_rff={g_du['rff_t']:.2f} (eff={g_du['rff_effect_size']:.2e})",
        flush=True,
    )
    print(
        f"[Gate 2 H0 Null (10)] T_param mean={gate2['regression_h0_null']['param_mean_t']:.2f} (max={gate2['regression_h0_null']['param_max_t']:.2f}, FP={gate2['regression_h0_null']['param_fp_at_1.6']*100:.0f}%) | "
        f"T_rff mean={gate2['regression_h0_null']['rff_mean_t']:.2f} (max={gate2['regression_h0_null']['rff_max_t']:.2f}, FP={gate2['regression_h0_null']['rff_fp_at_1.6']*100:.0f}%)",
        flush=True,
    )

    if mnist_conv is not None:
        prop_x, prop_y = mnist_conv.train_x[:1024], mnist_conv.train_y[:1024]
        m_cu = GrowableConvNet(1, (2, 2, 2), 10, activation="silu", seed=0).to(device)
        train_fixed_krylov_pullback(m_cu, mnist_conv, "cross_entropy", num_epochs=2, batch_size=512, k_max=5)
        g_cu = _eval_dual_gate(m_cu, prop_x, prop_y, mnist_conv.val_x, mnist_conv.val_y, "cross_entropy", ref_r_sq=0.9, num_probe=4)

        m_cl = GrowableConvNet(1, (16, 32, 32), 10, activation="silu", seed=0).to(device)
        train_fixed_krylov_pullback(m_cl, mnist_conv, "cross_entropy", num_epochs=10, batch_size=512, k_max=5)
        g_cl = _eval_dual_gate(m_cl, prop_x, prop_y, mnist_conv.val_x, mnist_conv.val_y, "cross_entropy", ref_r_sq=0.9, num_probe=4)
        gate2["mnist_conv_under"] = g_cu
        gate2["mnist_conv_large"] = g_cl
        print(
            f"[Gate 2 MNIST] conv_under T_p={g_cu['param_t']:.2f} | conv_large T_p={g_cl['param_t']:.2f}",
            flush=True,
        )

    results["gate2_u_stat"] = gate2
    return results


def run_unified_train_and_grow(
    model: GrowableModel,
    splits: DatasetSplits,
    loss_kind: LossKind,
    *,
    param_budget: int | None = 600,
    max_growth_events: int = 30,
    num_new_per_growth: int = 2,
    epochs_per_round: int = 30,
    max_bursts_per_round: int = 2,
    stall_rel_tol: float = 0.03,
    final_polish_epochs: int = 600,
    batch_size: int | None = None,
    proposal_batch_size: int = 1024,
    k_max: int = 8,
    c_min: float = 0.95,
    damping: float = 1e-2,
    precond_mode: PrecondMode = "jacobi_diag",
    step_scale: float = 1.0,
    u_stat_threshold: float | None = None,
    use_rff_gate: bool = True,
    rff_effect_tol: float = 2e-4,
    u_stat_pairs: int = 8,
    u_stat_num_probe: int = 8,
    stop_patience: int = 2,
    min_delta_alignment: float = 1e-6,
    seed: int = 0,
) -> dict[str, Any]:
    """End-to-end Unified PCGLS + LM Adaptive Damping + Orthogonal Growth + Dual U-stat stopping."""
    device = next(model.parameters()).device
    bs = int(splits.train_x.shape[0]) if batch_size is None else int(batch_size)
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 303)
    val_pairs = make_disjoint_pairs(splits.val_x, splits.val_y, num_pairs=u_stat_pairs, seed=seed + 17)
    precond = (
        JacobiPreconditioner(mode=precond_mode, seed=seed)
        if precond_mode != "none"
        else None
    )
    lm_state = AdaptiveDampingState(damping=damping)

    # Reference initial validation task variance for dimensionless RFF effect size.
    init_val_r_sq = _dataset_residual_sq_norm(model, splits.val_x, splits.val_y, loss_kind)
    if loss_kind == "mse":
        y_var = float(hilbert_sq_norm(splits.val_y - splits.val_y.mean(0, keepdim=True)).item())
        ref_r_sq = max(y_var, 1e-6)
    else:
        ref_r_sq = max(init_val_r_sq, 1e-6)

    _reset_peak_mem(device)
    _sync_if_cuda(device)
    t0 = time.perf_counter()

    start_arch = model.architecture_summary()
    start_params = count_parameters(model)
    total_steps = 0
    total_accepted = 0
    total_bound_ok = 0
    growth_events: list[dict[str, Any]] = []
    stop_reason = "max_growth_events"
    stop_strikes = 0

    def _run_training_epochs(n_epochs: int) -> tuple[float, float]:
        nonlocal total_steps, total_accepted, total_bound_ok
        loss_start, _ = evaluate_model(
            model, splits.train_x[:proposal_batch_size], splits.train_y[:proposal_batch_size], loss_kind
        )
        for _ in range(n_epochs):
            for xb, yb in _iterate_minibatches(splits.train_x, splits.train_y, bs, gen):
                _, pres = step_certified_pcgls(
                    model,
                    xb,
                    yb,
                    loss_kind=loss_kind,
                    k_max=k_max,
                    k_min=1,
                    c_min=c_min,
                    damping=damping,
                    damping_state=lm_state,
                    preconditioner=precond,
                    step_scale=step_scale,
                )
                total_steps += 1
                if pres.bound_satisfied:
                    total_bound_ok += 1
                if pres.accepted:
                    total_accepted += 1
        loss_end, _ = evaluate_model(
            model, splits.train_x[:proposal_batch_size], splits.train_y[:proposal_batch_size], loss_kind
        )
        return loss_start, loss_end

    def _train_until_stagnation() -> None:
        for _ in range(max_bursts_per_round):
            l0, l1 = _run_training_epochs(epochs_per_round)
            rel_drop = (l0 - l1) / max(abs(l0), 1e-12)
            if rel_drop < stall_rel_tol:
                break

    _train_until_stagnation()

    for round_idx in range(max_growth_events):
        curr_params = count_parameters(model)
        eligible_layers = [
            l_idx
            for l_idx in range(model.growable_layer_count)
            if param_budget is None
            or curr_params + model.layer_parameter_cost(l_idx, num_new=num_new_per_growth) <= param_budget
        ]
        if not eligible_layers:
            stop_reason = "param_budget_reached"
            break

        if splits.train_x.shape[0] <= proposal_batch_size:
            prop_x, prop_y = splits.train_x, splits.train_y
        else:
            p_idx = torch.randperm(splits.train_x.shape[0], generator=gen)[:proposal_batch_size].to(device)
            prop_x, prop_y = splits.train_x[p_idx], splits.train_y[p_idx]

        kres = krylov_functional_projection(
            model,
            prop_x,
            prop_y,
            loss_kind=loss_kind,
            k_max=k_max,
            k_min=1,
            c_min=1.0,
            damping=lm_state.damping,
            preconditioner=precond,
        )

        # Dual U-statistic budget-free gate:
        #   - Layer-wise parametric omnibus T_param (vision / wide bottlenecks)
        #   - Architecture-agnostic RFF functional T_rff + effect size (narrow bottlenecks)
        rff_t: float | None = None
        rff_eff: float | None = None
        rff_active = False
        if u_stat_threshold is not None and use_rff_gate:
            rff_res = evaluate_functional_residual_u_stat(
                model,
                val_pairs,
                loss_kind=loss_kind,
                ref_residual_sq_norm=ref_r_sq,
                seed=seed * 1000 + round_idx,
            )
            rff_t = rff_res.t_stat
            rff_eff = rff_res.effect_size
            rff_active = (rff_t >= u_stat_threshold) and (rff_eff >= rff_effect_tol)

        candidates: list[tuple[int, torch.Tensor, torch.Tensor, ExpansionCandidateScore, float | None]] = []
        max_param_t = -1e9
        for l_idx in eligible_layers:
            alpha, bias = propose_incoming_direction(
                model,
                l_idx,
                prop_x,
                kres.unexplained,
                num_new=num_new_per_growth,
                seed=seed * 1000 + round_idx * 17 + l_idx,
            )
            sc = score_orthogonal_expansion(
                model,
                l_idx,
                alpha,
                bias,
                prop_x,
                kres.residual,
                kres.unexplained,
                kres.basis,
            )
            t_param: float | None = None
            if u_stat_threshold is not None:
                ures = evaluate_omnibus_layer_u_stat(
                    model,
                    l_idx,
                    prop_x,
                    kres.unexplained,
                    val_pairs,
                    loss_kind=loss_kind,
                    num_probe=u_stat_num_probe,
                    seed=seed * 1000 + round_idx * 31 + l_idx,
                )
                t_param = ures.t_stat
                max_param_t = max(max_param_t, t_param)
            candidates.append((l_idx, alpha, bias, sc, t_param))

        if u_stat_threshold is not None:
            sig_param_cands = [c for c in candidates if c[4] is not None and c[4] >= u_stat_threshold]
            if not sig_param_cands and not rff_active:
                stop_strikes += 1
                if stop_strikes >= stop_patience:
                    rff_str = f", T_rff={rff_t:.2f}, eff={rff_eff:.1e}" if rff_t is not None and rff_eff is not None else ""
                    stop_reason = f"u_stat_stopped(T_p={max_param_t:.2f}{rff_str})"
                    break
                _run_training_epochs(epochs_per_round)
                continue
            stop_strikes = 0
            pool = sig_param_cands if sig_param_cands else candidates
        else:
            pool = candidates

        best_l, best_alpha, best_bias, best_sc, best_t = max(
            pool, key=lambda item: item[3].delta_alignment
        )

        if best_sc.delta_alignment < min_delta_alignment:
            stop_reason = "negligible_delta_alignment"
            break

        model.expand_layer(best_l, best_alpha, bias=best_bias)
        lm_state.on_growth()
        growth_events.append(
            {
                "round": round_idx,
                "layer_idx": best_l,
                "num_new": num_new_per_growth,
                "params_after": count_parameters(model),
                "arch_after": model.architecture_summary(),
                "pre_cos2": kres.cos2,
                "delta_alignment": best_sc.delta_alignment,
                "u_stat_param_t": best_t,
                "u_stat_rff_t": rff_t,
                "u_stat_rff_eff": rff_eff,
                "func_pres_err": best_sc.max_func_preservation_err,
            }
        )

        _train_until_stagnation()

    if final_polish_epochs > 0:
        _run_training_epochs(final_polish_epochs)

    _sync_if_cuda(device)
    elapsed = time.perf_counter() - t0
    peak_mb = _peak_mem_mb(device)

    tr_loss, tr_acc = evaluate_model(model, splits.train_x, splits.train_y, loss_kind)
    va_loss, va_acc = evaluate_model(model, splits.val_x, splits.val_y, loss_kind)
    te_loss, te_acc = evaluate_model(model, splits.test_x, splits.test_y, loss_kind)

    return {
        "start_arch": start_arch,
        "start_params": start_params,
        "final_arch": model.architecture_summary(),
        "params": count_parameters(model),
        "num_growth_events": len(growth_events),
        "stop_reason": stop_reason,
        "steps": total_steps,
        "accept_rate": total_accepted / max(total_steps, 1),
        "bound_satisfied_rate": total_bound_ok / max(total_steps, 1),
        "final_damping": lm_state.damping,
        "train_loss": tr_loss,
        "train_acc": tr_acc,
        "val_loss": va_loss,
        "val_acc": va_acc,
        "test_loss": te_loss,
        "test_acc": te_acc,
        "wall_seconds": elapsed,
        "peak_vram_mb": peak_mb,
        "growth_events": growth_events,
    }


def run_poc_1c(
    device: torch.device,
    smooth_splits: DatasetSplits,
    facil_splits: DatasetSplits,
    dificil_splits: DatasetSplits,
    mnist_conv: DatasetSplits | None,
) -> dict[str, Any]:
    """PoC 1C: Direct head-to-head vs v1.0-aistats + budget-free separation + MNIST ConvNet."""
    print("\n" + "=" * 72, flush=True)
    print("PoC 1C: End-to-End Unified PCGLS+LM + Orthogonal Growth + Dual U-Stat", flush=True)
    print("=" * 72, flush=True)

    results: dict[str, Any] = {}

    # 1C.1 smooth_sin N=1024 (4 seeds 0..3): budgeted 600p vs v1 CAGE-NAS 0.9575±0.0038
    budgeted_runs = []
    for seed in (0, 1, 2, 3):
        m = GrowableMLP(4, (2, 2, 2), 1, activation="selu", seed=seed).to(device)
        r = run_unified_train_and_grow(
            m,
            smooth_splits,
            "mse",
            param_budget=600,
            max_growth_events=25,
            num_new_per_growth=2,
            epochs_per_round=30,
            max_bursts_per_round=2,
            stall_rel_tol=0.03,
            final_polish_epochs=700,
            k_max=8,
            c_min=0.95,
            damping=1e-2,
            precond_mode="jacobi_diag",
            u_stat_threshold=None,
            seed=seed,
        )
        budgeted_runs.append(r)
        print(
            f"[1C.1 smooth_sin budgeted s={seed}] {r['start_arch']}->{r['final_arch']} "
            f"({r['params']}p, {r['num_growth_events']}g, {r['steps']} steps) | test_acc={r['test_acc']:.4f} "
            f"| test_mse={r['test_loss']:.5f} | acc_rate={r['accept_rate']*100:.1f}% "
            f"| bound_ok={r['bound_satisfied_rate']*100:.1f}% | {r['wall_seconds']:.2f}s",
            flush=True,
        )
    results["smooth_sin_budgeted_600"] = _aggregate_seed_runs(budgeted_runs)
    print(
        f"--> [1C.1 smooth_sin budgeted 4-seed mean] test_acc="
        f"{results['smooth_sin_budgeted_600']['test_acc_mean']:.4f}±"
        f"{results['smooth_sin_budgeted_600']['test_acc_std']:.4f} "
        f"@ {results['smooth_sin_budgeted_600']['params_mean']:.1f}p "
        f"(v1 CAGE-NAS ref: 0.9575±0.0038 @ ~575p; Fixed AdamW ref: 0.9285 @ 614p)",
        flush=True,
    )

    # 1C.1b smooth_sin budget-free (dual U-stat: Omnibus + RFF)
    bf_runs = []
    for seed in (0, 1, 2, 3):
        m = GrowableMLP(4, (2, 2, 2), 1, activation="selu", seed=seed).to(device)
        r = run_unified_train_and_grow(
            m,
            smooth_splits,
            "mse",
            param_budget=900,
            max_growth_events=30,
            num_new_per_growth=2,
            epochs_per_round=30,
            max_bursts_per_round=2,
            stall_rel_tol=0.03,
            final_polish_epochs=500,
            k_max=8,
            c_min=0.95,
            damping=1e-2,
            precond_mode="jacobi_diag",
            u_stat_threshold=1.6,
            use_rff_gate=True,
            rff_effect_tol=2e-4,
            stop_patience=2,
            seed=seed,
        )
        bf_runs.append(r)
        print(
            f"[1C.1 smooth_sin budget-free s={seed}] {r['start_arch']}->{r['final_arch']} "
            f"({r['params']}p, stop={r['stop_reason']}) | test_acc={r['test_acc']:.4f} "
            f"| test_mse={r['test_loss']:.5f} | {r['wall_seconds']:.2f}s",
            flush=True,
        )
    results["smooth_sin_budget_free"] = _aggregate_seed_runs(bf_runs)

    # 1C.2 datB_facil vs datB_dificil (budget-free dual U-stat, 2 seeds each)
    for preset_name, sp in (("datB_facil", facil_splits), ("datB_dificil", dificil_splits)):
        runs = []
        for seed in (0, 1):
            m = GrowableMLP(4, (2, 2, 2), 1, activation="selu", seed=seed).to(device)
            r = run_unified_train_and_grow(
                m,
                sp,
                "mse",
                param_budget=900,
                max_growth_events=30,
                num_new_per_growth=2,
                epochs_per_round=30,
                max_bursts_per_round=2,
                stall_rel_tol=0.03,
                final_polish_epochs=500,
                k_max=8,
                c_min=0.95,
                damping=1e-2,
                precond_mode="jacobi_diag",
                u_stat_threshold=1.6,
                use_rff_gate=True,
                rff_effect_tol=2e-4,
                stop_patience=2,
                seed=seed,
            )
            runs.append(r)
            print(
                f"[1C.2 {preset_name:12s} s={seed}] {r['start_arch']}->{r['final_arch']} "
                f"({r['params']:4d}p, stop={r['stop_reason']}) | test_acc={r['test_acc']:.4f} "
                f"| test_mse={r['test_loss']:.5f} | {r['wall_seconds']:.2f}s",
                flush=True,
            )
        results[f"{preset_name}_budget_free"] = _aggregate_seed_runs(runs)

    # 1C.3 MNIST ConvNet end-to-end unified growth (CE, PCGLS+LM, parametric omnibus U-stat)
    if mnist_conv is not None:
        m_grow = GrowableConvNet(1, (2, 4, 4), 10, activation="silu", seed=0).to(device)
        r_grow = run_unified_train_and_grow(
            m_grow,
            mnist_conv,
            "cross_entropy",
            param_budget=None,
            max_growth_events=8,
            num_new_per_growth=2,
            epochs_per_round=2,
            max_bursts_per_round=1,
            final_polish_epochs=8,
            batch_size=512,
            proposal_batch_size=1024,
            k_max=5,
            c_min=0.90,
            damping=1e-2,
            precond_mode="jacobi_diag",
            step_scale=1.0,
            u_stat_threshold=1.6,
            use_rff_gate=False,  # High-D images use exact parametric omnibus U-stat (T=16.3 vs 0.25)
            u_stat_pairs=8,
            u_stat_num_probe=4,
            stop_patience=2,
            seed=0,
        )
        total_epochs_equiv = 2 * (1 + r_grow["num_growth_events"]) + 8

        m_tiny = GrowableConvNet(1, (2, 4, 4), 10, activation="silu", seed=0).to(device)
        r_tiny = train_fixed_krylov_pullback(
            m_tiny,
            mnist_conv,
            "cross_entropy",
            num_epochs=total_epochs_equiv,
            batch_size=512,
            k_max=5,
            c_min=0.90,
            damping=1e-2,
            adaptive_damping=True,
            precond_mode="jacobi_diag",
            step_scale=1.0,
            seed=0,
        )

        final_channels = m_grow.conv_channels
        m_matched = GrowableConvNet(1, final_channels, 10, activation="silu", seed=0).to(device)
        r_matched = train_fixed_adamw(
            m_matched,
            mnist_conv,
            "cross_entropy",
            num_epochs=total_epochs_equiv,
            batch_size=512,
            lr=3e-3,
            seed=0,
        )

        results["mnist_conv_unified_growth"] = {
            "grown_pcgls_lm": r_grow,
            "fixed_tiny_pcgls_lm": r_tiny,
            "fixed_matched_adamw": r_matched,
        }
        print(
            f"[1C.3 MNIST Conv Growth] {r_grow['start_arch']}->{r_grow['final_arch']} "
            f"({r_grow['start_params']}p->{r_grow['params']}p, stop={r_grow['stop_reason']}) | "
            f"test_acc={r_grow['test_acc']:.4f} (vs fixed tiny {r_tiny['test_acc']:.4f}, "
            f"vs matched AdamW {r_matched['test_acc']:.4f}) | {r_grow['wall_seconds']:.2f}s "
            f"| VRAM={r_grow['peak_vram_mb']:.1f}MB",
            flush=True,
        )

    return results


def _git_metadata() -> dict[str, str]:
    meta: dict[str, str] = {}
    for key, cmd in (
        ("git_commit", ["git", "rev-parse", "HEAD"]),
        ("git_branch", ["git", "rev-parse", "--abbrev-ref", "HEAD"]),
    ):
        try:
            meta[key] = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            meta[key] = "unknown"
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Scalable O(P) PCGLS+LM FGD PoC 1.6")
    parser.add_argument("--output-dir", type=Path, default=Path("results/v2/poc1"))
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--skip-mnist", action="store_true")
    parser.add_argument("--no-download", action="store_true")
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    torch.manual_seed(0)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(0)

    print(
        f"=== Scalable FGD v2 PoC 1.6 (LM Damping + Dual RFF/Omnibus U-Stat) "
        f"| device={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}) "
        f"| torch={torch.__version__} ===",
        flush=True,
    )

    smooth_splits = make_smooth_sin_splits("smooth_sin").to(device)
    facil_splits = make_smooth_sin_splits("datB_facil").to(device)
    dificil_splits = make_smooth_sin_splits("datB_dificil").to(device)

    mnist_flat: DatasetSplits | None = None
    mnist_conv: DatasetSplits | None = None
    mnist_status = "skipped"
    if not args.skip_mnist:
        try:
            mnist_flat = load_mnist_splits(
                data_dir=args.data_dir,
                download=not args.no_download,
                train_samples=10_000,
                val_samples=2_000,
                test_samples=2_000,
                flatten=True,
                one_hot=True,
                seed=0,
            ).to(device)
            mnist_conv = load_mnist_splits(
                data_dir=args.data_dir,
                download=not args.no_download,
                train_samples=10_000,
                val_samples=2_000,
                test_samples=2_000,
                flatten=False,
                one_hot=True,
                seed=0,
            ).to(device)
            mnist_status = "loaded"
        except Exception as exc:
            mnist_status = f"unavailable: {exc}"
            print(f"[WARN] MNIST unavailable ({exc}); continuing with synthetic benchmarks.", flush=True)

    t_start = time.perf_counter()
    poc1a = run_poc_1a(device, smooth_splits, mnist_flat, mnist_conv)
    poc1b = run_poc_1b(device, smooth_splits, facil_splits, dificil_splits, mnist_conv)
    poc1c = run_poc_1c(device, smooth_splits, facil_splits, dificil_splits, mnist_conv)
    total_wall = time.perf_counter() - t_start

    summary = {
        "meta": {
            "suite": "poc1_6_pcgls_lm_rff",
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "hostname": platform.node(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            "mnist_status": mnist_status,
            "total_wall_seconds": total_wall,
            **_git_metadata(),
        },
        "poc1a": poc1a,
        "poc1b": poc1b,
        "poc1c": poc1c,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output_dir / "poc1_summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== PoC 1.6 finished in {total_wall:.1f}s -> saved {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
