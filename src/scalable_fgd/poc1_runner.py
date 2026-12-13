"""PoC 1.5 validation suite for Scalable O(P) Preconditioned Krylov-Pullback FGD (v2).

Tests all three scientific pillars and directly compares unpreconditioned CGLS
vs O(P) Jacobi-Preconditioned CGLS (PCGLS) vs AdamW:
  - PoC 1A: Pure (P)CGLS-Pullback FGD (zero AdamW, zero LR tuning) vs AdamW on
            smooth_sin MLP (250 & 600 steps), MNIST MLP (52.6k params, CE & MSE),
            and MNIST ConvNet (C8-16-16 & C16-32-32, CE).
  - PoC 1B: Gate 1a (exact 10x layer-rescaling invariance), Gate 1b (1-step
            Lemma 2.2 drop + within-layer counterfactual correlation), and
            Gate 2 (omnibus block num_probe=8 jackknife U-stat T_l calibration).
  - PoC 1C: End-to-end Unified PCGLS-Pullback FGD + Stagnation-Gated Krylov-
            Orthogonal Growth + Omnibus U-stat stopping on smooth_sin (4 seeds,
            budgeted 600p & budget-free), datB_facil vs datB_dificil (budget-free),
            and MNIST ConvNet (C2-4-4 start, CE).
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
    evaluate_omnibus_layer_u_stat,
    propose_incoming_direction,
    score_orthogonal_expansion,
)
from scalable_fgd.krylov import (
    JacobiPreconditioner,
    KrylovResult,
    PrecondMode,
    krylov_functional_projection,
)
from scalable_fgd.losses import (
    LossKind,
    batch_accuracy,
    functional_loss,
    hilbert_inner,
    hilbert_sq_norm,
)
from scalable_fgd.models import GrowableConvNet, GrowableMLP, count_parameters
from scalable_fgd.pullback import apply_certified_pullback_step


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
    damping: float = 0.0,
    precond_mode: PrecondMode = "none",
    step_scale: float = 1.0,
    tau_pull: float = 0.5,
    seed: int = 0,
) -> dict[str, Any]:
    """Train a fixed model with pure (P)CGLS-Pullback FGD (zero AdamW)."""
    device = next(model.parameters()).device
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 101)
    precond = (
        JacobiPreconditioner(mode=precond_mode, seed=seed)
        if precond_mode != "none"
        else None
    )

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
    jvp_total = 0
    vjp_total = 0

    for _ in range(num_epochs):
        for xb, yb in _iterate_minibatches(splits.train_x, splits.train_y, batch_size, gen):
            kres = krylov_functional_projection(
                model,
                xb,
                yb,
                loss_kind=loss_kind,
                k_max=k_max,
                k_min=k_min,
                c_min=c_min,
                damping=damping,
                preconditioner=precond,
            )
            pres = apply_certified_pullback_step(
                model,
                xb,
                yb,
                kres,
                loss_kind=loss_kind,
                tau_pull=tau_pull,
                step_scale=step_scale,
            )
            steps += 1
            jvp_total += kres.jvp_calls
            vjp_total += kres.vjp_calls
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
        "damping": damping,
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
        "jvp_total": jvp_total,
        "vjp_total": vjp_total,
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
    """PoC 1A: CGLS vs Jacobi-Preconditioned PCGLS (zero AdamW) vs AdamW."""
    print("\n" + "=" * 72, flush=True)
    print("PoC 1A: CGLS vs Jacobi-PCGLS (Zero AdamW) vs AdamW", flush=True)
    print("=" * 72, flush=True)

    results: dict[str, Any] = {}

    # 1A.1 smooth_sin N=1024 fixed 4-16-16-16-1 (641 params), SELU, MSE, 3 seeds.
    smooth_res: dict[str, Any] = {}
    smooth_krylov_cfgs: list[tuple[str, int, PrecondMode, float, int]] = [
        ("cgls_k5_none_250", 5, "none", 0.0, 250),
        ("pcgls_k5_block_250", 5, "jacobi_block", 1e-2, 250),
        ("pcgls_k5_diag_250", 5, "jacobi_diag", 1e-2, 250),
        ("pcgls_k5_diag_600", 5, "jacobi_diag", 1e-2, 600),
    ]
    for label, k_max, pmode, damp, n_steps in smooth_krylov_cfgs:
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
                    k_min=1,
                    c_min=0.95,
                    damping=damp,
                    precond_mode=pmode,
                    step_scale=1.0,
                    seed=seed,
                )
            )
        agg = _aggregate_seed_runs(runs)
        smooth_res[label] = agg
        print(
            f"[1A.1 smooth_sin] {label:20s} | test_acc={agg['test_acc_mean']:.4f}±{agg['test_acc_std']:.4f} "
            f"| test_mse={agg['test_loss_mean']:.5f} | cos2={agg['mean_cos2_mean']:.3f} "
            f"| acc_rate={agg['accept_rate_mean']*100:.1f}% | bound_ok={agg['bound_satisfied_rate_mean']*100:.1f}% "
            f"| {agg['wall_seconds_mean']:.2f}s",
            flush=True,
        )

    for label, lr, n_steps in (
        ("adamw_lr1e-2_250", 1e-2, 250),
        ("adamw_lr1e-2_600", 1e-2, 600),
        ("adamw_lr3e-3_600", 3e-3, 600),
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
            f"| test_mse={agg['test_loss_mean']:.5f} | {agg['wall_seconds_mean']:.2f}s",
            flush=True,
        )
    results["smooth_sin_fixed_mlp"] = smooth_res

    # 1A.2 MNIST MLP (52,650 params) under CE & MSE.
    if mnist_flat is not None:
        mlp_res: dict[str, Any] = {}
        configs: list[tuple[str, LossKind, int, PrecondMode, float, float]] = [
            ("cgls_k5_ce_none", "cross_entropy", 5, "none", 1e-4, 1.0),
            ("pcgls_k5_ce_block", "cross_entropy", 5, "jacobi_block", 1e-2, 1.0),
            ("pcgls_k5_ce_diag", "cross_entropy", 5, "jacobi_diag", 1e-2, 1.0),
            ("pcgls_k5_mse_diag", "mse", 5, "jacobi_diag", 1e-2, 0.5),
        ]
        for label, loss_kind, k_max, pmode, damp, step_scale in configs:
            m = GrowableMLP(784, (64, 32), 10, activation="silu", seed=0).to(device)
            r = train_fixed_krylov_pullback(
                m,
                mnist_flat,
                loss_kind,
                num_epochs=15,
                batch_size=512,
                k_max=k_max,
                k_min=1,
                c_min=0.90,
                damping=damp,
                precond_mode=pmode,
                step_scale=step_scale,
                seed=0,
            )
            mlp_res[label] = r
            print(
                f"[1A.2 MNIST MLP 52.6k] {label:20s} | test_acc={r['test_acc']:.4f} "
                f"| test_loss={r['test_loss']:.4f} | cos2={r['mean_cos2']:.3f} "
                f"| acc_rate={r['accept_rate']*100:.1f}% | bound_ok={r['bound_satisfied_rate']*100:.1f}% "
                f"| {r['wall_seconds']:.2f}s | VRAM={r['peak_vram_mb']:.1f}MB",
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
                f"[1A.2 MNIST MLP 52.6k] {label:20s} | test_acc={r['test_acc']:.4f} "
                f"| test_loss={r['test_loss']:.4f} | {r['wall_seconds']:.2f}s | VRAM={r['peak_vram_mb']:.1f}MB",
                flush=True,
            )
        results["mnist_fixed_mlp"] = mlp_res

    # 1A.3 MNIST ConvNet (C8-16-16 & C16-32-32) under Cross-Entropy: CGLS vs Jacobi-PCGLS vs AdamW.
    if mnist_conv is not None:
        conv_res: dict[str, Any] = {}
        for arch_name, channels in (("C8-16-16", (8, 16, 16)), ("C16-32-32", (16, 32, 32))):
            conv_cfgs: list[tuple[str, PrecondMode, float, float]] = [
                (f"{arch_name}_cgls_k5_none", "none", 1e-4, 1.0),
                (f"{arch_name}_pcgls_k5_block", "jacobi_block", 1e-2, 1.0),
                (f"{arch_name}_pcgls_k5_diag_s1.0", "jacobi_diag", 1e-2, 1.0),
                (f"{arch_name}_pcgls_k5_diag_s0.5", "jacobi_diag", 1e-2, 0.5),
            ]
            for label, pmode, damp, step_scale in conv_cfgs:
                m = GrowableConvNet(1, channels, 10, activation="silu", seed=0).to(device)
                r = train_fixed_krylov_pullback(
                    m,
                    mnist_conv,
                    "cross_entropy",
                    num_epochs=12,
                    batch_size=512,
                    k_max=5,
                    k_min=1,
                    c_min=0.90,
                    damping=damp,
                    precond_mode=pmode,
                    step_scale=step_scale,
                    seed=0,
                )
                conv_res[label] = r
                print(
                    f"[1A.3 MNIST Conv] {label:28s} ({r['params']:5d}p) | test_acc={r['test_acc']:.4f} "
                    f"| test_loss={r['test_loss']:.4f} | cos2={r['mean_cos2']:.3f} "
                    f"| acc_rate={r['accept_rate']*100:.1f}% | bound_ok={r['bound_satisfied_rate']*100:.1f}% "
                    f"| {r['wall_seconds']:.2f}s | VRAM={r['peak_vram_mb']:.1f}MB",
                    flush=True,
                )

            m_adam = GrowableConvNet(1, channels, 10, activation="silu", seed=0).to(device)
            r_adam = train_fixed_adamw(
                m_adam,
                mnist_conv,
                "cross_entropy",
                num_epochs=12,
                batch_size=512,
                lr=3e-3,
                seed=0,
            )
            conv_res[f"{arch_name}_adamw_lr3e-3"] = r_adam
            print(
                f"[1A.3 MNIST Conv] {arch_name + '_adamw_lr3e-3':28s} ({r_adam['params']:5d}p) | test_acc={r_adam['test_acc']:.4f} "
                f"| test_loss={r_adam['test_loss']:.4f} | {r_adam['wall_seconds']:.2f}s | VRAM={r_adam['peak_vram_mb']:.1f}MB",
                flush=True,
            )
        results["mnist_fixed_conv"] = conv_res

    return results


def _pearson(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    mx = statistics.fmean(xs)
    my = statistics.fmean(ys)
    num = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    dx = math.sqrt(sum((a - mx) ** 2 for a in xs))
    dy = math.sqrt(sum((b - my) ** 2 for b in ys))
    return num / (dx * dy) if dx > 1e-12 and dy > 1e-12 else 0.0


def _ranks(vals: list[float]) -> list[float]:
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    out = [0.0] * len(vals)
    for rank, idx in enumerate(order):
        out[idx] = float(rank)
    return out


def _spearman(xs: list[float], ys: list[float]) -> float:
    return _pearson(_ranks(xs), _ranks(ys))


def run_poc_1b(
    device: torch.device,
    smooth_splits: DatasetSplits,
    facil_splits: DatasetSplits,
    dificil_splits: DatasetSplits,
    mnist_conv: DatasetSplits | None,
) -> dict[str, Any]:
    """PoC 1B: Gate 1 (scale invariance + deconfounded counterfactual) & Gate 2 (omnibus U-stat)."""
    print("\n" + "=" * 72, flush=True)
    print("PoC 1B: Gate 1 (Scale Invariance & Counterfactual) + Gate 2 (Omnibus U-Stat)", flush=True)
    print("=" * 72, flush=True)

    results: dict[str, Any] = {}

    # --- Gate 1a: Exact 10x positive homogeneous layer rescaling on ReLU MLP ---
    m_relu = GrowableMLP(4, (8, 8, 8), 1, activation="relu", seed=0).to(device)
    train_fixed_krylov_pullback(
        m_relu,
        smooth_splits,
        "mse",
        num_epochs=20,
        batch_size=int(smooth_splits.train_x.shape[0]),
        k_max=5,
        precond_mode="jacobi_diag",
        damping=1e-2,
        seed=0,
    )
    kres_before = krylov_functional_projection(
        m_relu, smooth_splits.train_x, smooth_splits.train_y, "mse", k_max=3, c_min=1.0
    )
    proposals: list[tuple[torch.Tensor, torch.Tensor]] = []
    before_scores: list[ExpansionCandidateScore] = []
    for l_idx in range(m_relu.growable_layer_count):
        alpha, bias = propose_incoming_direction(
            m_relu, l_idx, smooth_splits.train_x, kres_before.unexplained, num_new=1, seed=l_idx
        )
        proposals.append((alpha, bias))
        before_scores.append(
            score_orthogonal_expansion(
                m_relu,
                l_idx,
                alpha,
                bias,
                smooth_splits.train_x,
                kres_before.residual,
                kres_before.unexplained,
                kres_before.basis,
            )
        )

    with torch.no_grad():
        out_before = m_relu(smooth_splits.train_x).clone()
        m_scaled = copy.deepcopy(m_relu)
        scale_factor = 10.0
        m_scaled.layers[1].weight.mul_(scale_factor)
        m_scaled.layers[1].bias.mul_(scale_factor)
        m_scaled.layers[2].weight.div_(scale_factor)
        out_after = m_scaled(smooth_splits.train_x)
        rescale_func_err = float((out_after - out_before).abs().max().item())

    after_scores: list[ExpansionCandidateScore] = []
    for l_idx, (alpha, bias) in enumerate(proposals):
        a_use, b_use = alpha.clone(), bias.clone()
        if l_idx == 2:
            a_use = a_use / scale_factor
        after_scores.append(
            score_orthogonal_expansion(
                m_scaled,
                l_idx,
                a_use,
                b_use,
                smooth_splits.train_x,
                kres_before.residual,
                kres_before.unexplained,
                kres_before.basis,
            )
        )

    delta_rel_drifts = [
        abs(a.delta_alignment - b.delta_alignment) / max(b.delta_alignment, 1e-12)
        for b, a in zip(before_scores, after_scores)
    ]
    raw_ratios = [
        a.raw_gradmax_norm / max(b.raw_gradmax_norm, 1e-12)
        for b, a in zip(before_scores, after_scores)
    ]
    top_delta_before = max(range(len(before_scores)), key=lambda i: before_scores[i].delta_alignment)
    top_delta_after = max(range(len(after_scores)), key=lambda i: after_scores[i].delta_alignment)

    gate1a = {
        "scale_factor": scale_factor,
        "rescale_func_preservation_err": rescale_func_err,
        "before_delta_alignment": [s.delta_alignment for s in before_scores],
        "after_delta_alignment": [s.delta_alignment for s in after_scores],
        "max_delta_rel_drift": max(delta_rel_drifts),
        "before_raw_gradmax_norm": [s.raw_gradmax_norm for s in before_scores],
        "after_raw_gradmax_norm": [s.raw_gradmax_norm for s in after_scores],
        "raw_gradmax_scale_ratios": raw_ratios,
        "delta_top_layer_consistent": top_delta_before == top_delta_after,
    }
    results["gate1a_scale_invariance"] = gate1a
    print(
        f"[Gate 1a 10x Rescale] func_err={rescale_func_err:.2e} | "
        f"max_rel_drift(Delta A)={gate1a['max_delta_rel_drift']:.2e} "
        f"(stable={gate1a['delta_top_layer_consistent']}) | raw GradMax ratios={[round(v, 2) for v in raw_ratios]}",
        flush=True,
    )

    # --- Gate 1b: Deconfounded counterfactual (1-step omega_new drop + within-layer 5-step PCGLS drop) ---
    m_small = GrowableMLP(4, (4, 4, 4), 1, activation="selu", seed=0).to(device)
    train_fixed_krylov_pullback(
        m_small,
        smooth_splits,
        "mse",
        num_epochs=30,
        batch_size=int(smooth_splits.train_x.shape[0]),
        k_max=5,
        precond_mode="jacobi_diag",
        damping=1e-2,
        seed=0,
    )
    kres_small = krylov_functional_projection(
        m_small, smooth_splits.train_x, smooth_splits.train_y, "mse", k_max=3, c_min=1.0
    )
    base_loss, _ = evaluate_model(m_small, smooth_splits.train_x, smooth_splits.train_y, "mse")

    within_layer_1step: list[float] = []
    within_layer_5step: list[float] = []
    all_deltas: list[float] = []
    all_1step_drops: list[float] = []
    all_5step_drops: list[float] = []
    gen_cand = torch.Generator(device="cpu").manual_seed(77)

    for l_idx in range(m_small.growable_layer_count):
        fan_in = m_small.incoming_layer(l_idx).in_features
        a_prop, b_prop = propose_incoming_direction(
            m_small, l_idx, smooth_splits.train_x, kres_small.unexplained, num_new=1, seed=l_idx
        )
        cand_list = [(a_prop, b_prop)]
        for mult in (0.5, 1.0, 2.0, 3.0, 4.0):
            aw = torch.randn((1, fan_in), generator=gen_cand).to(device)
            aw = (aw / aw.norm().clamp_min(1e-8)) * mult
            ab = 0.5 * torch.randn((1,), generator=gen_cand).to(device)
            cand_list.append((aw, ab))

        l_deltas: list[float] = []
        l_drops_1: list[float] = []
        l_drops_5: list[float] = []
        for alpha, bias in cand_list:
            sc = score_orthogonal_expansion(
                m_small,
                l_idx,
                alpha,
                bias,
                smooth_splits.train_x,
                kres_small.residual,
                kres_small.unexplained,
                kres_small.basis,
            )
            # 1-step certified pullback drop on expanded clone (k_max=4)
            clone1, _, _ = m_small.clone_with_expansion(l_idx, alpha, bias=bias)
            kr1 = krylov_functional_projection(
                clone1, smooth_splits.train_x, smooth_splits.train_y, "mse", k_max=4, c_min=1.0
            )
            pr1 = apply_certified_pullback_step(
                clone1, smooth_splits.train_x, smooth_splits.train_y, kr1, "mse"
            )
            drop_1 = pr1.realized_descent

            # 5-step PCGLS drop on expanded clone
            clone5, _, _ = m_small.clone_with_expansion(l_idx, alpha, bias=bias)
            train_fixed_krylov_pullback(
                clone5,
                smooth_splits,
                "mse",
                num_epochs=5,
                batch_size=int(smooth_splits.train_x.shape[0]),
                k_max=5,
                precond_mode="jacobi_diag",
                damping=1e-2,
                seed=0,
            )
            loss5, _ = evaluate_model(clone5, smooth_splits.train_x, smooth_splits.train_y, "mse")
            drop_5 = base_loss - loss5

            l_deltas.append(sc.delta_alignment)
            l_drops_1.append(drop_1)
            l_drops_5.append(drop_5)
            all_deltas.append(sc.delta_alignment)
            all_1step_drops.append(drop_1)
            all_5step_drops.append(drop_5)

        within_layer_1step.append(_spearman(l_deltas, l_drops_1))
        within_layer_5step.append(_spearman(l_deltas, l_drops_5))

    gate1b = {
        "num_candidates": len(all_deltas),
        "within_layer_spearman_1step": within_layer_1step,
        "within_layer_spearman_5step": within_layer_5step,
        "mean_within_layer_spearman_1step": statistics.fmean(within_layer_1step),
        "mean_within_layer_spearman_5step": statistics.fmean(within_layer_5step),
        "pooled_spearman_1step": _spearman(all_deltas, all_1step_drops),
        "pooled_spearman_5step": _spearman(all_deltas, all_5step_drops),
    }
    results["gate1b_counterfactual"] = gate1b
    print(
        f"[Gate 1b Counterfactual] n={gate1b['num_candidates']} | "
        f"within-layer Spearman 1-step={[round(v, 3) for v in within_layer_1step]} "
        f"(mean={gate1b['mean_within_layer_spearman_1step']:.3f}) | "
        f"5-step={[round(v, 3) for v in within_layer_5step]} "
        f"(mean={gate1b['mean_within_layer_spearman_5step']:.3f})",
        flush=True,
    )

    # --- Gate 2: Omnibus Block (num_probe=8) Jackknife U-Statistic Calibration ---
    def _max_layer_omnibus_t_stat(
        model: GrowableModel,
        prop_x: torch.Tensor,
        prop_y: torch.Tensor,
        val_x: torch.Tensor,
        val_y: torch.Tensor,
        loss_kind: LossKind,
        *,
        num_probe: int = 8,
        seed: int = 0,
    ) -> dict[str, Any]:
        kres = krylov_functional_projection(model, prop_x, prop_y, loss_kind, k_max=5, c_min=0.95)
        pairs = make_disjoint_pairs(val_x, val_y, num_pairs=8, seed=seed)
        best_u = None
        for l_idx in range(model.growable_layer_count):
            ures = evaluate_omnibus_layer_u_stat(
                model,
                l_idx,
                prop_x,
                kres.unexplained,
                pairs,
                loss_kind=loss_kind,
                num_probe=num_probe,
                seed=seed + 31 * l_idx,
            )
            if best_u is None or ures.t_stat > best_u.t_stat:
                best_u = ures
        assert best_u is not None
        return {
            "best_layer": best_u.layer_idx,
            "num_probe": num_probe,
            "t_stat": best_u.t_stat,
            "pair_t_stat": best_u.pair_t_stat,
            "u_stat_full": best_u.u_stat_full,
            "jackknife_se": best_u.jackknife_se,
            "snr": best_u.snr,
        }

    # 2.1 datB_facil under vs solved
    m_f_small = GrowableMLP(4, (2, 2, 2), 1, activation="selu", seed=0).to(device)
    train_fixed_krylov_pullback(
        m_f_small, facil_splits, "mse", num_epochs=10, batch_size=int(facil_splits.train_x.shape[0]),
        k_max=5, precond_mode="jacobi_diag", damping=1e-2,
    )
    u_facil_under = _max_layer_omnibus_t_stat(
        m_f_small, facil_splits.train_x, facil_splits.train_y, facil_splits.val_x, facil_splits.val_y, "mse"
    )

    m_f_big = GrowableMLP(4, (12, 12, 12), 1, activation="selu", seed=0).to(device)
    train_fixed_krylov_pullback(
        m_f_big, facil_splits, "mse", num_epochs=200, batch_size=int(facil_splits.train_x.shape[0]),
        k_max=5, precond_mode="jacobi_diag", damping=1e-2,
    )
    u_facil_solved = _max_layer_omnibus_t_stat(
        m_f_big, facil_splits.train_x, facil_splits.train_y, facil_splits.val_x, facil_splits.val_y, "mse"
    )

    # 2.2 datB_dificil under-capacity (trained 80 steps — the exact hard case from PoC 1!)
    m_d_small = GrowableMLP(4, (2, 2, 2), 1, activation="selu", seed=0).to(device)
    train_fixed_krylov_pullback(
        m_d_small, dificil_splits, "mse", num_epochs=80, batch_size=int(dificil_splits.train_x.shape[0]),
        k_max=5, precond_mode="jacobi_diag", damping=1e-2,
    )
    u_dificil_under = _max_layer_omnibus_t_stat(
        m_d_small, dificil_splits.train_x, dificil_splits.train_y, dificil_splits.val_x, dificil_splits.val_y, "mse"
    )

    # 2.3 smooth_sin under-capacity (2-2-2 after 40 steps)
    m_s_small = GrowableMLP(4, (2, 2, 2), 1, activation="selu", seed=0).to(device)
    train_fixed_krylov_pullback(
        m_s_small, smooth_splits, "mse", num_epochs=40, batch_size=int(smooth_splits.train_x.shape[0]),
        k_max=5, precond_mode="jacobi_diag", damping=1e-2,
    )
    u_smooth_under = _max_layer_omnibus_t_stat(
        m_s_small, smooth_splits.train_x, smooth_splits.train_y, smooth_splits.val_x, smooth_splits.val_y, "mse"
    )

    # 2.4 Pure Bayes-noise H0 (10 trials): y = f_theta(x) + eps
    h0_t_stats: list[float] = []
    for trial in range(10):
        gen_n = torch.Generator(device="cpu").manual_seed(500 + trial)
        m_null = GrowableMLP(4, (4, 4, 4), 1, activation="selu", seed=trial).to(device)
        with torch.no_grad():
            y_tr_noise = m_null(smooth_splits.train_x) + torch.randn(
                smooth_splits.train_y.shape, generator=gen_n
            ).to(device)
            y_va_noise = m_null(smooth_splits.val_x) + torch.randn(
                smooth_splits.val_y.shape, generator=gen_n
            ).to(device)
        u_null = _max_layer_omnibus_t_stat(
            m_null, smooth_splits.train_x, y_tr_noise, smooth_splits.val_x, y_va_noise, "mse", seed=trial
        )
        h0_t_stats.append(u_null["t_stat"])

    gate2: dict[str, Any] = {
        "datB_facil_under": u_facil_under,
        "datB_facil_solved": u_facil_solved,
        "smooth_sin_under": u_smooth_under,
        "datB_dificil_under": u_dificil_under,
        "regression_h0_null": {
            "num_trials": len(h0_t_stats),
            "t_stats": h0_t_stats,
            "mean_t": statistics.fmean(h0_t_stats),
            "max_t": max(h0_t_stats),
            "false_positive_rate_at_1.6": sum(t >= 1.6 for t in h0_t_stats) / len(h0_t_stats),
            "false_positive_rate_at_2.0": sum(t >= 2.0 for t in h0_t_stats) / len(h0_t_stats),
        },
    }

    if mnist_conv is not None:
        prop_x = mnist_conv.train_x[:1024]
        prop_y = mnist_conv.train_y[:1024]

        m_c_under = GrowableConvNet(1, (2, 2, 2), 10, activation="silu", seed=0).to(device)
        train_fixed_krylov_pullback(
            m_c_under, mnist_conv, "cross_entropy", num_epochs=2, batch_size=512,
            k_max=5, precond_mode="jacobi_diag", damping=1e-2, step_scale=1.0,
        )
        gate2["mnist_conv_under"] = _max_layer_omnibus_t_stat(
            m_c_under, prop_x, prop_y, mnist_conv.val_x, mnist_conv.val_y, "cross_entropy", num_probe=4
        )

        m_c_big = GrowableConvNet(1, (16, 32, 32), 10, activation="silu", seed=0).to(device)
        train_fixed_krylov_pullback(
            m_c_big, mnist_conv, "cross_entropy", num_epochs=10, batch_size=512,
            k_max=5, precond_mode="jacobi_diag", damping=1e-2, step_scale=1.0,
        )
        gate2["mnist_conv_large"] = _max_layer_omnibus_t_stat(
            m_c_big, prop_x, prop_y, mnist_conv.val_x, mnist_conv.val_y, "cross_entropy", num_probe=4
        )

        mnist_h0_t: list[float] = []
        for trial in range(5):
            gen_m = torch.Generator(device="cpu").manual_seed(900 + trial)
            r_tr = torch.randint(0, 10, (prop_x.shape[0],), generator=gen_m)
            r_va = torch.randint(0, 10, (mnist_conv.val_x.shape[0],), generator=gen_m)
            y_tr_r = torch.nn.functional.one_hot(r_tr, num_classes=10).float().to(device)
            y_va_r = torch.nn.functional.one_hot(r_va, num_classes=10).float().to(device)
            m_c_null = GrowableConvNet(1, (4, 4, 4), 10, activation="silu", seed=trial).to(device)
            with torch.no_grad():
                m_c_null.head.weight.zero_()
                m_c_null.head.bias.zero_()
            kr_cn = krylov_functional_projection(
                m_c_null, prop_x, y_tr_r, "cross_entropy", k_max=3, c_min=0.95
            )
            pairs_cn = make_disjoint_pairs(mnist_conv.val_x, y_va_r, num_pairs=8, seed=trial)
            u_cn = evaluate_omnibus_layer_u_stat(
                m_c_null, 2, prop_x, kr_cn.unexplained, pairs_cn, "cross_entropy", num_probe=4, seed=trial
            )
            mnist_h0_t.append(u_cn.t_stat)

        gate2["mnist_h0_random_labels"] = {
            "num_trials": len(mnist_h0_t),
            "t_stats": mnist_h0_t,
            "mean_t": statistics.fmean(mnist_h0_t),
            "max_t": max(mnist_h0_t),
            "false_positive_rate_at_1.6": sum(t >= 1.6 for t in mnist_h0_t) / len(mnist_h0_t),
        }

    results["gate2_u_stat"] = gate2
    print(
        f"[Gate 2 Omnibus U-Stat] facil_under T={u_facil_under['t_stat']:.2f} | "
        f"facil_solved T={u_facil_solved['t_stat']:.2f} | "
        f"smooth_under T={u_smooth_under['t_stat']:.2f} | "
        f"dificil_under T={u_dificil_under['t_stat']:.2f} | "
        f"H0_reg mean_T={gate2['regression_h0_null']['mean_t']:.2f} "
        f"(max={gate2['regression_h0_null']['max_t']:.2f}, FP@1.6={gate2['regression_h0_null']['false_positive_rate_at_1.6']*100:.0f}%)",
        flush=True,
    )
    if "mnist_conv_under" in gate2:
        print(
            f"[Gate 2 MNIST Omnibus] conv_under T={gate2['mnist_conv_under']['t_stat']:.2f} | "
            f"conv_large T={gate2['mnist_conv_large']['t_stat']:.2f} | "
            f"H0_mnist mean_T={gate2['mnist_h0_random_labels']['mean_t']:.2f} "
            f"(max={gate2['mnist_h0_random_labels']['max_t']:.2f}, FP@1.6={gate2['mnist_h0_random_labels']['false_positive_rate_at_1.6']*100:.0f}%)",
            flush=True,
        )

    return results


def run_unified_train_and_grow(
    model: GrowableModel,
    splits: DatasetSplits,
    loss_kind: LossKind,
    *,
    param_budget: int | None = 600,
    max_growth_events: int = 30,
    num_new_per_growth: int = 2,
    epochs_per_round: int = 20,
    max_bursts_per_round: int = 2,
    stall_rel_tol: float = 0.05,
    final_polish_epochs: int = 250,
    batch_size: int | None = None,
    proposal_batch_size: int = 1024,
    k_max: int = 5,
    c_min: float = 0.95,
    damping: float = 1e-2,
    precond_mode: PrecondMode = "jacobi_diag",
    step_scale: float = 1.0,
    u_stat_threshold: float | None = None,
    u_stat_pairs: int = 8,
    u_stat_num_probe: int = 8,
    stop_patience: int = 2,
    min_delta_alignment: float = 1e-5,
    seed: int = 0,
) -> dict[str, Any]:
    """End-to-end Unified PCGLS-Pullback FGD + Stagnation-Gated Growth + Omnibus U-stat."""
    device = next(model.parameters()).device
    bs = int(splits.train_x.shape[0]) if batch_size is None else int(batch_size)
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 303)
    val_pairs = make_disjoint_pairs(splits.val_x, splits.val_y, num_pairs=u_stat_pairs, seed=seed + 17)
    precond = (
        JacobiPreconditioner(mode=precond_mode, seed=seed)
        if precond_mode != "none"
        else None
    )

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
        loss_start, _ = evaluate_model(model, splits.train_x[:proposal_batch_size], splits.train_y[:proposal_batch_size], loss_kind)
        for _ in range(n_epochs):
            for xb, yb in _iterate_minibatches(splits.train_x, splits.train_y, bs, gen):
                kres = krylov_functional_projection(
                    model,
                    xb,
                    yb,
                    loss_kind=loss_kind,
                    k_max=k_max,
                    k_min=1,
                    c_min=c_min,
                    damping=damping,
                    preconditioner=precond,
                )
                pres = apply_certified_pullback_step(
                    model,
                    xb,
                    yb,
                    kres,
                    loss_kind=loss_kind,
                    step_scale=step_scale,
                )
                total_steps += 1
                if pres.bound_satisfied:
                    total_bound_ok += 1
                if pres.accepted:
                    total_accepted += 1
        loss_end, _ = evaluate_model(model, splits.train_x[:proposal_batch_size], splits.train_y[:proposal_batch_size], loss_kind)
        return loss_start, loss_end

    def _train_until_stagnation() -> None:
        for _ in range(max_bursts_per_round):
            l0, l1 = _run_training_epochs(epochs_per_round)
            rel_drop = (l0 - l1) / max(abs(l0), 1e-12)
            if rel_drop < stall_rel_tol:
                break

    # Initial training before first structural check.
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
            damping=damping,
            preconditioner=precond,
        )

        # Evaluate orthogonal alignment gain Delta A_l AND (if budget-free) omnibus U-stat T_l
        # across all eligible layers.
        candidates: list[tuple[int, torch.Tensor, torch.Tensor, ExpansionCandidateScore, float | None, float | None]] = []
        max_t_observed = -1e9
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
            t_val: float | None = None
            snr_val: float | None = None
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
                t_val = ures.t_stat
                snr_val = ures.snr
                max_t_observed = max(max_t_observed, t_val)
            candidates.append((l_idx, alpha, bias, sc, t_val, snr_val))

        if u_stat_threshold is not None:
            sig_candidates = [c for c in candidates if c[4] is not None and c[4] >= u_stat_threshold]
            if not sig_candidates:
                stop_strikes += 1
                if stop_strikes >= stop_patience:
                    stop_reason = f"u_stat_stopped(max_T={max_t_observed:.2f}<{u_stat_threshold:.2f})"
                    break
                _run_training_epochs(epochs_per_round)
                continue
            stop_strikes = 0
            pool = sig_candidates
        else:
            pool = candidates

        best_l, best_alpha, best_bias, best_sc, best_t, best_snr = max(
            pool, key=lambda item: item[3].delta_alignment
        )

        if best_sc.delta_alignment < min_delta_alignment:
            stop_reason = "negligible_delta_alignment"
            break

        model.expand_layer(best_l, best_alpha, bias=best_bias)
        growth_events.append(
            {
                "round": round_idx,
                "layer_idx": best_l,
                "num_new": num_new_per_growth,
                "params_after": count_parameters(model),
                "arch_after": model.architecture_summary(),
                "pre_cos2": kres.cos2,
                "delta_alignment": best_sc.delta_alignment,
                "orthogonality_ratio": best_sc.orthogonality_ratio,
                "u_stat_t": best_t,
                "u_stat_snr": best_snr,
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
    """PoC 1C: End-to-end Unified PCGLS + Stagnation-Gated Growth + Omnibus U-stat."""
    print("\n" + "=" * 72, flush=True)
    print("PoC 1C: End-to-End Unified PCGLS-Pullback FGD + Orthogonal Growth", flush=True)
    print("=" * 72, flush=True)

    results: dict[str, Any] = {}

    # 1C.1 smooth_sin N=1024 (4 seeds 0..3): budgeted 600p + budget-free (omnibus U-stat).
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
            epochs_per_round=20,
            max_bursts_per_round=2,
            stall_rel_tol=0.05,
            final_polish_epochs=250,
            k_max=5,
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

    bf_runs = []
    for seed in (0, 1, 2, 3):
        m = GrowableMLP(4, (2, 2, 2), 1, activation="selu", seed=seed).to(device)
        r = run_unified_train_and_grow(
            m,
            smooth_splits,
            "mse",
            param_budget=1200,
            max_growth_events=30,
            num_new_per_growth=2,
            epochs_per_round=20,
            max_bursts_per_round=2,
            stall_rel_tol=0.05,
            final_polish_epochs=250,
            k_max=5,
            c_min=0.95,
            damping=1e-2,
            precond_mode="jacobi_diag",
            u_stat_threshold=1.6,
            u_stat_num_probe=8,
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

    # 1C.2 datB_facil vs datB_dificil (budget-free omnibus U-stat stopping, 2 seeds each)
    for preset_name, sp in (("datB_facil", facil_splits), ("datB_dificil", dificil_splits)):
        runs = []
        for seed in (0, 1):
            m = GrowableMLP(4, (2, 2, 2), 1, activation="selu", seed=seed).to(device)
            r = run_unified_train_and_grow(
                m,
                sp,
                "mse",
                param_budget=1500,
                max_growth_events=30,
                num_new_per_growth=2,
                epochs_per_round=20,
                max_bursts_per_round=2,
                stall_rel_tol=0.05,
                final_polish_epochs=250,
                k_max=5,
                c_min=0.95,
                damping=1e-2,
                precond_mode="jacobi_diag",
                u_stat_threshold=1.6,
                u_stat_num_probe=8,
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

    # 1C.3 MNIST ConvNet end-to-end unified growth (start tiny C2-4-4 = 294p, CE, PCGLS)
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
            "grown_pcgls_fgd": r_grow,
            "fixed_tiny_pcgls_fgd": r_tiny,
            "fixed_matched_adamw": r_matched,
        }
        print(
            f"[1C.3 MNIST Conv Growth] {r_grow['start_arch']}->{r_grow['final_arch']} "
            f"({r_grow['start_params']}p->{r_grow['params']}p, stop={r_grow['stop_reason']}) | "
            f"test_acc={r_grow['test_acc']:.4f} (vs fixed tiny PCGLS {r_tiny['test_acc']:.4f}, "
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
    parser = argparse.ArgumentParser(description="Run Scalable O(P) PCGLS-Pullback FGD PoC 1.5")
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
        f"=== Scalable FGD v2 PoC 1.5 | device={device} "
        f"({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}) "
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
            "suite": "poc1_5_pcgls_omnibus",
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
    print(f"\n=== PoC 1.5 finished in {total_wall:.1f}s -> saved {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
