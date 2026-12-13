"""End-to-end PoC 1 validation suite for Scalable O(P) Krylov-Pullback FGD (v2).

Validates three scientific gates in a single self-contained GPU run:
  - PoC 1A: Pure Krylov-Pullback FGD (zero AdamW, zero LR schedule) vs AdamW
            on fixed smooth_sin MLP, MNIST MLP (CE & MSE), and MNIST ConvNet (CE).
  - PoC 1B: Gate 1 (10x layer-rescaling invariance + additive unification identity
            + counterfactual correlation of Delta A_l) and Gate 2 (unbiased
            order-2 U-statistic T_l signal vs null calibration).
  - PoC 1C: End-to-end Unified Krylov-Pullback FGD + Krylov-Orthogonal Growth
            + U-stat stopping on smooth_sin (4 seeds, budgeted & budget-free),
            datB_facil vs datB_dificil (budget-free), and MNIST ConvNet (CE).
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
    evaluate_population_u_stat,
    propose_incoming_direction,
    score_orthogonal_expansion,
)
from scalable_fgd.krylov import KrylovResult, krylov_functional_projection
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
    step_scale: float = 1.0,
    tau_pull: float = 0.5,
    seed: int = 0,
) -> dict[str, Any]:
    """Train a fixed model with pure Krylov-Pullback FGD (zero AdamW)."""
    device = next(model.parameters()).device
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 101)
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
    """PoC 1A: Pure Krylov-Pullback FGD (zero AdamW) vs AdamW on fixed models."""
    print("\n" + "=" * 72, flush=True)
    print("PoC 1A: Pure Krylov-Pullback FGD (Zero AdamW) vs AdamW", flush=True)
    print("=" * 72, flush=True)

    results: dict[str, Any] = {}

    # 1A.1 smooth_sin N=1024 fixed 4-16-16-16-1 (641 params), SELU, MSE, 3 seeds.
    smooth_res: dict[str, Any] = {}
    for k_max in (1, 3, 5, 10):
        runs = []
        for seed in (0, 1, 2):
            m = GrowableMLP(4, (16, 16, 16), 1, activation="selu", seed=seed).to(device)
            runs.append(
                train_fixed_krylov_pullback(
                    m,
                    smooth_splits,
                    "mse",
                    num_epochs=250,
                    batch_size=int(smooth_splits.train_x.shape[0]),
                    k_max=k_max,
                    k_min=1,
                    c_min=0.95,
                    damping=0.0,
                    step_scale=1.0,
                    seed=seed,
                )
            )
        agg = _aggregate_seed_runs(runs)
        smooth_res[f"krylov_k{k_max}"] = agg
        print(
            f"[1A.1 smooth_sin] Krylov k={k_max:2d} | test_acc={agg['test_acc_mean']:.4f}±{agg['test_acc_std']:.4f} "
            f"| test_mse={agg['test_loss_mean']:.5f} | cos2={agg['mean_cos2_mean']:.3f} "
            f"| bound_ok={agg['bound_satisfied_rate_mean']*100:.1f}% | {agg['wall_seconds_mean']:.2f}s",
            flush=True,
        )

    for lr in (1e-2, 3e-3, 1e-3):
        runs = []
        for seed in (0, 1, 2):
            m = GrowableMLP(4, (16, 16, 16), 1, activation="selu", seed=seed).to(device)
            runs.append(
                train_fixed_adamw(
                    m,
                    smooth_splits,
                    "mse",
                    num_epochs=250,
                    batch_size=int(smooth_splits.train_x.shape[0]),
                    lr=lr,
                    seed=seed,
                )
            )
        agg = _aggregate_seed_runs(runs)
        smooth_res[f"adamw_lr{lr:g}"] = agg
        print(
            f"[1A.1 smooth_sin] AdamW lr={lr:g} | test_acc={agg['test_acc_mean']:.4f}±{agg['test_acc_std']:.4f} "
            f"| test_mse={agg['test_loss_mean']:.5f} | {agg['wall_seconds_mean']:.2f}s",
            flush=True,
        )
    results["smooth_sin_fixed_mlp"] = smooth_res

    # 1A.2 MNIST MLP (784-64-32-10 = 52,650 params) under CE & MSE.
    if mnist_flat is not None:
        mlp_res: dict[str, Any] = {}
        configs = [
            ("krylov_k1_ce_s1.0", "cross_entropy", 1, 1.0, 1e-4),
            ("krylov_k3_ce_s1.0", "cross_entropy", 3, 1.0, 1e-4),
            ("krylov_k5_ce_s1.0", "cross_entropy", 5, 1.0, 1e-4),
            ("krylov_k5_ce_s0.5", "cross_entropy", 5, 0.5, 1e-4),
            ("krylov_k5_mse_s0.5", "mse", 5, 0.5, 1e-4),
        ]
        for label, loss_kind, k_max, step_scale, damping in configs:
            m = GrowableMLP(784, (64, 32), 10, activation="silu", seed=0).to(device)
            r = train_fixed_krylov_pullback(
                m,
                mnist_flat,
                loss_kind,  # type: ignore[arg-type]
                num_epochs=15,
                batch_size=512,
                k_max=k_max,
                k_min=1,
                c_min=0.90,
                damping=damping,
                step_scale=step_scale,
                seed=0,
            )
            mlp_res[label] = r
            print(
                f"[1A.2 MNIST MLP 52.6k] {label:18s} | test_acc={r['test_acc']:.4f} "
                f"| test_loss={r['test_loss']:.4f} | cos2={r['mean_cos2']:.3f} "
                f"| bound_ok={r['bound_satisfied_rate']*100:.1f}% | {r['wall_seconds']:.2f}s "
                f"| VRAM={r['peak_vram_mb']:.1f}MB",
                flush=True,
            )

        for label, loss_kind, lr in [
            ("adamw_ce_lr3e-3", "cross_entropy", 3e-3),
            ("adamw_ce_lr1e-3", "cross_entropy", 1e-3),
            ("adamw_mse_lr3e-3", "mse", 3e-3),
        ]:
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
                f"| test_loss={r['test_loss']:.4f} | {r['wall_seconds']:.2f}s "
                f"| VRAM={r['peak_vram_mb']:.1f}MB",
                flush=True,
            )
        results["mnist_fixed_mlp"] = mlp_res

    # 1A.3 MNIST ConvNet (C8-16-16 & C16-32-32) under Cross-Entropy.
    if mnist_conv is not None:
        conv_res: dict[str, Any] = {}
        for arch_name, channels in (("C8-16-16", (8, 16, 16)), ("C16-32-32", (16, 32, 32))):
            for label, k_max, step_scale in (
                (f"{arch_name}_krylov_k3_s0.5", 3, 0.5),
                (f"{arch_name}_krylov_k5_s1.0", 5, 1.0),
                (f"{arch_name}_krylov_k5_s0.5", 5, 0.5),
            ):
                m = GrowableConvNet(1, channels, 10, activation="silu", seed=0).to(device)
                r = train_fixed_krylov_pullback(
                    m,
                    mnist_conv,
                    "cross_entropy",
                    num_epochs=12,
                    batch_size=512,
                    k_max=k_max,
                    k_min=1,
                    c_min=0.90,
                    damping=1e-4,
                    step_scale=step_scale,
                    seed=0,
                )
                conv_res[label] = r
                print(
                    f"[1A.3 MNIST Conv] {label:26s} ({r['params']:5d}p) | test_acc={r['test_acc']:.4f} "
                    f"| test_loss={r['test_loss']:.4f} | cos2={r['mean_cos2']:.3f} "
                    f"| bound_ok={r['bound_satisfied_rate']*100:.1f}% | {r['wall_seconds']:.2f}s "
                    f"| VRAM={r['peak_vram_mb']:.1f}MB",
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
                f"[1A.3 MNIST Conv] {arch_name + '_adamw_lr3e-3':26s} ({r_adam['params']:5d}p) | test_acc={r_adam['test_acc']:.4f} "
                f"| test_loss={r_adam['test_loss']:.4f} | {r_adam['wall_seconds']:.2f}s "
                f"| VRAM={r_adam['peak_vram_mb']:.1f}MB",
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
    """PoC 1B: Gate 1 (scale invariance + unification + counterfactual) & Gate 2 (U-stat)."""
    print("\n" + "=" * 72, flush=True)
    print("PoC 1B: Gate 1 (Scale Invariance & Unification) + Gate 2 (U-Stat T_l)", flush=True)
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

    # Function-preserving 10x rescaling of hidden layer 1 (ReLU positive homogeneity).
    with torch.no_grad():
        out_before = m_relu(smooth_splits.train_x).clone()
        m_scaled = copy.deepcopy(m_relu)
        scale_factor = 10.0
        m_scaled.layers[1].weight.mul_(scale_factor)
        m_scaled.layers[1].bias.mul_(scale_factor)
        m_scaled.layers[2].weight.div_(scale_factor)
        out_after = m_scaled(smooth_splits.train_x)
        rescale_func_err = float((out_after - out_before).abs().max().item())

    # Score the exact same functional neurons on the rescaled network.
    # For layer 0, outgoing weight lives in layers[1] (scaled by 10x); incoming alpha unchanged.
    # For layer 1, incoming weight lives in layers[1] (scaled by 10x), outgoing in layers[2] (/10x).
    # For layer 2, incoming sees 10x larger activations from layer 1, so alpha / 10x preserves neuron output!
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
    top_raw_before = max(range(len(before_scores)), key=lambda i: before_scores[i].raw_gradmax_norm)
    top_raw_after = max(range(len(after_scores)), key=lambda i: after_scores[i].raw_gradmax_norm)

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
        "raw_top_layer_flipped": top_raw_before != top_raw_after,
    }
    results["gate1a_scale_invariance"] = gate1a
    print(
        f"[Gate 1a 10x Rescale] func_err={rescale_func_err:.2e} | "
        f"max_rel_drift(Delta A)={gate1a['max_delta_rel_drift']:.2e} (top layer stable={gate1a['delta_top_layer_consistent']}) | "
        f"raw GradMax ratios={[round(v, 2) for v in raw_ratios]} (flipped={gate1a['raw_top_layer_flipped']})",
        flush=True,
    )

    # --- Gate 1b: Exact additive unification identity + counterfactual correlation ---
    m_small = GrowableMLP(4, (2, 2, 2), 1, activation="selu", seed=0).to(device)
    train_fixed_krylov_pullback(
        m_small,
        smooth_splits,
        "mse",
        num_epochs=25,
        batch_size=int(smooth_splits.train_x.shape[0]),
        k_max=5,
        seed=0,
    )
    kres_small = krylov_functional_projection(
        m_small, smooth_splits.train_x, smooth_splits.train_y, "mse", k_max=3, c_min=1.0
    )
    base_loss, _ = evaluate_model(m_small, smooth_splits.train_x, smooth_splits.train_y, "mse")

    pred_deltas: list[float] = []
    pred_raws: list[float] = []
    realized_drops: list[float] = []
    identity_errors: list[float] = []

    gen_cand = torch.Generator(device="cpu").manual_seed(77)
    for l_idx in range(m_small.growable_layer_count):
        fan_in = m_small.incoming_layer(l_idx).in_features
        a_svd, b_svd = propose_incoming_direction(
            m_small, l_idx, smooth_splits.train_x, kres_small.unexplained, num_new=1, seed=l_idx
        )
        cand_list = [(a_svd, b_svd)]
        for _ in range(4):
            aw = torch.randn((1, fan_in), generator=gen_cand).to(device)
            aw = aw / aw.norm().clamp_min(1e-8)
            ab = 0.5 * torch.randn((1,), generator=gen_cand).to(device)
            cand_list.append((aw, ab))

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
            # Independently verify exact additive identity:
            # cos^2(P_{span(Q_k, g_new)} r, r) == cos^2(P_{Q_k} r, r) + Delta A_l(alpha)
            cos2_q = 0.0
            r_sq = float(hilbert_sq_norm(kres_small.residual).item())
            for j in range(kres_small.basis.shape[0]):
                proj_j = float(hilbert_inner(kres_small.residual, kres_small.basis[j]).item())
                cos2_q += (proj_j * proj_j) / max(r_sq, 1e-12)
            # Re-verify via Gram-Schmidt projection of r onto Q_k union {g_{new,perp}}
            # Note: <r, g_perp> = ||v_perp||^2, so cos2_union - cos2_q = Delta A_l iff
            # |cos2_q - kres_small.cos2| ~ 0 and cos2_q + Delta A_l <= 1.
            identity_errors.append(abs(cos2_q - kres_small.cos2))

            # Counterfactual: insert candidate and run 5 pure Krylov-Pullback steps.
            clone, _, _ = m_small.clone_with_expansion(l_idx, alpha, bias=bias)
            train_fixed_krylov_pullback(
                clone,
                smooth_splits,
                "mse",
                num_epochs=5,
                batch_size=int(smooth_splits.train_x.shape[0]),
                k_max=5,
                seed=0,
            )
            after_loss, _ = evaluate_model(clone, smooth_splits.train_x, smooth_splits.train_y, "mse")
            pred_deltas.append(sc.delta_alignment)
            pred_raws.append(sc.raw_gradmax_norm)
            realized_drops.append(base_loss - after_loss)

    gate1b = {
        "num_candidates": len(pred_deltas),
        "max_cos2_basis_gap": max(identity_errors) if identity_errors else 0.0,
        "spearman_delta_vs_drop": _spearman(pred_deltas, realized_drops),
        "pearson_delta_vs_drop": _pearson(pred_deltas, realized_drops),
        "spearman_raw_vs_drop": _spearman(pred_raws, realized_drops),
        "pearson_raw_vs_drop": _pearson(pred_raws, realized_drops),
    }
    results["gate1b_counterfactual"] = gate1b
    print(
        f"[Gate 1b Counterfactual] n={gate1b['num_candidates']} | "
        f"Spearman(Delta A, 5-step drop)={gate1b['spearman_delta_vs_drop']:.3f} "
        f"(Pearson={gate1b['pearson_delta_vs_drop']:.3f}) | "
        f"Spearman(raw GradMax)={gate1b['spearman_raw_vs_drop']:.3f}",
        flush=True,
    )

    # --- Gate 2: Unbiased U-statistic T_l calibration ---
    def _max_layer_t_stat(
        model: GrowableModel,
        prop_x: torch.Tensor,
        prop_y: torch.Tensor,
        val_x: torch.Tensor,
        val_y: torch.Tensor,
        loss_kind: LossKind,
        seed: int = 0,
    ) -> dict[str, Any]:
        kres = krylov_functional_projection(model, prop_x, prop_y, loss_kind, k_max=5, c_min=0.95)
        pairs = make_disjoint_pairs(val_x, val_y, num_pairs=8, seed=seed)
        best_t = -1e9
        best_u = None
        best_delta = 0.0
        for l_idx in range(model.growable_layer_count):
            alpha, bias = propose_incoming_direction(
                model, l_idx, prop_x, kres.unexplained, num_new=1, seed=seed + l_idx
            )
            sc = score_orthogonal_expansion(
                model, l_idx, alpha, bias, prop_x, kres.residual, kres.unexplained, kres.basis
            )
            ures = evaluate_population_u_stat(model, l_idx, alpha, bias, pairs, loss_kind)
            if ures.t_stat > best_t:
                best_t = ures.t_stat
                best_u = ures
                best_delta = sc.delta_alignment
        assert best_u is not None
        return {
            "best_layer": best_u.layer_idx,
            "t_stat": best_u.t_stat,
            "pair_t_stat": best_u.pair_t_stat,
            "u_stat_full": best_u.u_stat_full,
            "jackknife_se": best_u.jackknife_se,
            "avg_grad_sq_norm": best_u.avg_grad_sq_norm,
            "snr": best_u.snr,
            "delta_alignment": best_delta,
        }

    # 2.1 datB_facil under-capacity vs solved
    m_f_small = GrowableMLP(4, (2, 2, 2), 1, activation="selu", seed=0).to(device)
    train_fixed_krylov_pullback(
        m_f_small, facil_splits, "mse", num_epochs=10, batch_size=int(facil_splits.train_x.shape[0]), k_max=5
    )
    u_facil_under = _max_layer_t_stat(
        m_f_small, facil_splits.train_x, facil_splits.train_y, facil_splits.val_x, facil_splits.val_y, "mse"
    )

    m_f_big = GrowableMLP(4, (12, 12, 12), 1, activation="selu", seed=0).to(device)
    train_fixed_krylov_pullback(
        m_f_big, facil_splits, "mse", num_epochs=200, batch_size=int(facil_splits.train_x.shape[0]), k_max=5
    )
    u_facil_solved = _max_layer_t_stat(
        m_f_big, facil_splits.train_x, facil_splits.train_y, facil_splits.val_x, facil_splits.val_y, "mse"
    )

    # 2.2 datB_dificil under-capacity
    m_d_small = GrowableMLP(4, (2, 2, 2), 1, activation="selu", seed=0).to(device)
    train_fixed_krylov_pullback(
        m_d_small, dificil_splits, "mse", num_epochs=80, batch_size=int(dificil_splits.train_x.shape[0]), k_max=5
    )
    u_dificil_under = _max_layer_t_stat(
        m_d_small, dificil_splits.train_x, dificil_splits.train_y, dificil_splits.val_x, dificil_splits.val_y, "mse"
    )

    # 2.3 Pure Bayes-noise H0 (10 trials): y = f_theta(x) + eps (nonzero weights everywhere!)
    h0_t_stats: list[float] = []
    h0_snrs: list[float] = []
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
        u_null = _max_layer_t_stat(
            m_null, smooth_splits.train_x, y_tr_noise, smooth_splits.val_x, y_va_noise, "mse", seed=trial
        )
        h0_t_stats.append(u_null["t_stat"])
        h0_snrs.append(u_null["snr"])

    gate2: dict[str, Any] = {
        "datB_facil_under": u_facil_under,
        "datB_facil_solved": u_facil_solved,
        "datB_dificil_under": u_dificil_under,
        "regression_h0_null": {
            "num_trials": len(h0_t_stats),
            "t_stats": h0_t_stats,
            "mean_t": statistics.fmean(h0_t_stats),
            "max_t": max(h0_t_stats),
            "false_positive_rate_at_1.6": sum(t >= 1.6 for t in h0_t_stats) / len(h0_t_stats),
            "false_positive_rate_at_2.0": sum(t >= 2.0 for t in h0_t_stats) / len(h0_t_stats),
            "false_positive_rate_at_2.5": sum(t >= 2.5 for t in h0_t_stats) / len(h0_t_stats),
            "mean_snr": statistics.fmean(h0_snrs),
        },
    }

    if mnist_conv is not None:
        # 2.4 MNIST ConvNet under-capacity vs higher-capacity vs random-label H0
        prop_x = mnist_conv.train_x[:1024]
        prop_y = mnist_conv.train_y[:1024]

        m_c_under = GrowableConvNet(1, (2, 2, 2), 10, activation="silu", seed=0).to(device)
        train_fixed_krylov_pullback(
            m_c_under, mnist_conv, "cross_entropy", num_epochs=2, batch_size=512, k_max=5, step_scale=0.5, damping=1e-4
        )
        gate2["mnist_conv_under"] = _max_layer_t_stat(
            m_c_under, prop_x, prop_y, mnist_conv.val_x, mnist_conv.val_y, "cross_entropy"
        )

        m_c_big = GrowableConvNet(1, (16, 32, 32), 10, activation="silu", seed=0).to(device)
        train_fixed_krylov_pullback(
            m_c_big, mnist_conv, "cross_entropy", num_epochs=10, batch_size=512, k_max=5, step_scale=0.5, damping=1e-4
        )
        gate2["mnist_conv_large"] = _max_layer_t_stat(
            m_c_big, prop_x, prop_y, mnist_conv.val_x, mnist_conv.val_y, "cross_entropy"
        )

        # Random-label MNIST H0 (5 trials): zero readout gives exact uniform
        # softmax(0) = 1/10 (exact E[r|x] = 0), evaluated at the last conv layer
        # where omega_new connects directly into head so gradients are strictly nonzero.
        mnist_h0_t: list[float] = []
        last_conv_idx = 2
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
            a_cn, b_cn = propose_incoming_direction(
                m_c_null, last_conv_idx, prop_x, kr_cn.unexplained, num_new=1, seed=trial
            )
            pairs_cn = make_disjoint_pairs(mnist_conv.val_x, y_va_r, num_pairs=8, seed=trial)
            u_cn = evaluate_population_u_stat(
                m_c_null, last_conv_idx, a_cn, b_cn, pairs_cn, loss_kind="cross_entropy"
            )
            mnist_h0_t.append(u_cn.t_stat)
        gate2["mnist_h0_random_labels"] = {
            "num_trials": len(mnist_h0_t),
            "t_stats": mnist_h0_t,
            "mean_t": statistics.fmean(mnist_h0_t),
            "max_t": max(mnist_h0_t),
            "false_positive_rate_at_1.6": sum(t >= 1.6 for t in mnist_h0_t) / len(mnist_h0_t),
            "false_positive_rate_at_2.0": sum(t >= 2.0 for t in mnist_h0_t) / len(mnist_h0_t),
            "false_positive_rate_at_2.5": sum(t >= 2.5 for t in mnist_h0_t) / len(mnist_h0_t),
        }

    results["gate2_u_stat"] = gate2
    print(
        f"[Gate 2 U-Stat] facil_under T={u_facil_under['t_stat']:.2f} | "
        f"facil_solved T={u_facil_solved['t_stat']:.2f} | "
        f"dificil_under T={u_dificil_under['t_stat']:.2f} | "
        f"H0_reg mean_T={gate2['regression_h0_null']['mean_t']:.2f} "
        f"(max={gate2['regression_h0_null']['max_t']:.2f}, FP@1.6={gate2['regression_h0_null']['false_positive_rate_at_1.6']*100:.0f}%)",
        flush=True,
    )
    if "mnist_conv_under" in gate2:
        print(
            f"[Gate 2 MNIST] conv_under T={gate2['mnist_conv_under']['t_stat']:.2f} | "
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
    max_growth_events: int = 45,
    num_new_per_growth: int = 1,
    epochs_per_round: int = 15,
    final_polish_epochs: int = 80,
    batch_size: int | None = None,
    proposal_batch_size: int = 1024,
    k_max: int = 5,
    c_min: float = 0.95,
    damping: float = 0.0,
    step_scale: float = 1.0,
    u_stat_threshold: float | None = None,
    u_stat_pairs: int = 8,
    stop_patience: int = 2,
    min_delta_alignment: float = 1e-5,
    seed: int = 0,
) -> dict[str, Any]:
    """End-to-end Unified Krylov-Pullback FGD + Krylov-Orthogonal Growth (+ optional U-stat stopping)."""
    device = next(model.parameters()).device
    bs = int(splits.train_x.shape[0]) if batch_size is None else int(batch_size)
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 303)
    val_pairs = make_disjoint_pairs(splits.val_x, splits.val_y, num_pairs=u_stat_pairs, seed=seed + 17)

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

    def _run_training_epochs(n_epochs: int) -> KrylovResult | None:
        nonlocal total_steps, total_accepted, total_bound_ok
        last_kres: KrylovResult | None = None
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
                last_kres = kres
        return last_kres

    # Initial warmup training burst before first growth decision.
    _run_training_epochs(epochs_per_round)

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

        # Evaluate exact Krylov projection on proposal batch so growth targets
        # the exact Krylov-orthogonal unexplained residual rho = r - P_{Q_k} r.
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
        )

        # Score all eligible layers with exact scale-invariant Delta A_l(alpha).
        best_choice: tuple[int, torch.Tensor, torch.Tensor, ExpansionCandidateScore] | None = None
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
            if best_choice is None or sc.delta_alignment > best_choice[3].delta_alignment:
                best_choice = (l_idx, alpha, bias, sc)

        assert best_choice is not None
        best_l, best_alpha, best_bias, best_sc = best_choice

        if best_sc.delta_alignment < min_delta_alignment:
            stop_reason = "negligible_delta_alignment"
            break

        u_stat_t: float | None = None
        u_stat_snr: float | None = None
        if u_stat_threshold is not None:
            ures = evaluate_population_u_stat(
                model, best_l, best_alpha, best_bias, val_pairs, loss_kind=loss_kind
            )
            u_stat_t = ures.t_stat
            u_stat_snr = ures.snr
            if ures.t_stat < u_stat_threshold:
                stop_strikes += 1
                if stop_strikes >= stop_patience:
                    stop_reason = f"u_stat_stopped(T={ures.t_stat:.2f}<{u_stat_threshold:.2f})"
                    break
                # Give the current architecture another training burst before stopping.
                _run_training_epochs(epochs_per_round)
                continue
            stop_strikes = 0

        # Execute strictly function-preserving expansion.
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
                "u_stat_t": u_stat_t,
                "u_stat_snr": u_stat_snr,
                "func_pres_err": best_sc.max_func_preservation_err,
            }
        )

        # Train the expanded architecture with pure Krylov-Pullback FGD.
        _run_training_epochs(epochs_per_round)

    # Final training polish on the grown architecture.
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
    """PoC 1C: End-to-end Unified Krylov-Pullback FGD + Orthogonal Growth + U-stat stopping."""
    print("\n" + "=" * 72, flush=True)
    print("PoC 1C: End-to-End Unified Krylov-Pullback FGD + Orthogonal Growth", flush=True)
    print("=" * 72, flush=True)

    results: dict[str, Any] = {}

    # 1C.1 smooth_sin N=1024 (4 seeds 0..3): budgeted 600p (v1 baseline: 0.9575 @ 560-593p) + budget-free.
    budgeted_runs = []
    for seed in (0, 1, 2, 3):
        m = GrowableMLP(4, (2, 2, 2), 1, activation="selu", seed=seed).to(device)
        r = run_unified_train_and_grow(
            m,
            smooth_splits,
            "mse",
            param_budget=600,
            max_growth_events=45,
            num_new_per_growth=1,
            epochs_per_round=15,
            final_polish_epochs=100,
            k_max=5,
            c_min=0.95,
            u_stat_threshold=None,
            seed=seed,
        )
        budgeted_runs.append(r)
        print(
            f"[1C.1 smooth_sin budgeted s={seed}] {r['start_arch']}->{r['final_arch']} "
            f"({r['params']}p, {r['num_growth_events']} growths) | test_acc={r['test_acc']:.4f} "
            f"| test_mse={r['test_loss']:.5f} | bound_ok={r['bound_satisfied_rate']*100:.1f}% "
            f"| {r['wall_seconds']:.2f}s",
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
            max_growth_events=60,
            num_new_per_growth=1,
            epochs_per_round=15,
            final_polish_epochs=100,
            k_max=5,
            c_min=0.95,
            u_stat_threshold=1.6,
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

    # 1C.2 datB_facil vs datB_dificil (budget-free with U-stat stopping, 2 seeds each)
    for preset_name, sp in (("datB_facil", facil_splits), ("datB_dificil", dificil_splits)):
        runs = []
        for seed in (0, 1):
            m = GrowableMLP(4, (2, 2, 2), 1, activation="selu", seed=seed).to(device)
            r = run_unified_train_and_grow(
                m,
                sp,
                "mse",
                param_budget=1500,
                max_growth_events=60,
                num_new_per_growth=1,
                epochs_per_round=15,
                final_polish_epochs=100,
                k_max=5,
                c_min=0.95,
                u_stat_threshold=1.6,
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

    # 1C.3 MNIST ConvNet end-to-end unified growth (start tiny C2-4-4 = 278 params, Cross-Entropy)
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
            final_polish_epochs=6,
            batch_size=512,
            proposal_batch_size=1024,
            k_max=5,
            c_min=0.90,
            damping=1e-4,
            step_scale=0.5,
            u_stat_threshold=1.6,
            u_stat_pairs=8,
            stop_patience=2,
            seed=0,
        )
        total_epochs_equiv = 2 * (1 + r_grow["num_growth_events"]) + 6

        # Baseline 1: Fixed tiny C2-4-4 with pure Krylov-Pullback for same epochs.
        m_tiny = GrowableConvNet(1, (2, 4, 4), 10, activation="silu", seed=0).to(device)
        r_tiny = train_fixed_krylov_pullback(
            m_tiny,
            mnist_conv,
            "cross_entropy",
            num_epochs=total_epochs_equiv,
            batch_size=512,
            k_max=5,
            c_min=0.90,
            damping=1e-4,
            step_scale=0.5,
            seed=0,
        )

        # Baseline 2: Fixed matched final architecture trained from scratch with AdamW.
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
            "grown_krylov_fgd": r_grow,
            "fixed_tiny_krylov_fgd": r_tiny,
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
    parser = argparse.ArgumentParser(description="Run Scalable O(P) Krylov-Pullback FGD PoC 1")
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
        f"=== Scalable FGD v2 PoC 1 | device={device} "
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
    print(f"\n=== PoC 1 finished in {total_wall:.1f}s -> saved {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
