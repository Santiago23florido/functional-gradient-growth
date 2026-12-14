"""PoC 1.8 validation suite: Unified O(P) LM-PCGLS + Exact Kernel U-Stat.

Zero dataset-specific switches in the algorithm:
  - Training: Jacobi-PCGLS + Exact LM-Hilbert Pullback (eta_LM = <r,g>/(L_s||g||^2 + lam<u,Mu>))
  - Growth location: Krylov-orthogonal additive score Delta A_l(alpha) on rho = r - P_{Q_k} r
  - Budget-free stopping: single universal exact multi-scale RBF kernel U-statistic (forward-only)
"""

from __future__ import annotations

import argparse
import copy
import json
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
    make_smooth_sin_splits,
)
from scalable_fgd.growth import (
    ExpansionCandidateScore,
    GrowableModel,
    evaluate_kernel_residual_u_stat,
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
from scalable_fgd.pullback import AdaptiveDampingState, step_certified_pcgls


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
def _reference_task_energy(
    model: nn.Module, val_x: torch.Tensor, val_y: torch.Tensor, loss_kind: LossKind
) -> float:
    """Dimensionless denominator for kernel U-stat effect size (target variance or init residual)."""
    if loss_kind == "mse":
        y_var = float(hilbert_sq_norm(val_y - val_y.mean(0, keepdim=True)).item())
        return max(y_var, 1e-6)
    was_training = model.training
    model.eval()
    try:
        r = functional_gradient(model(val_x), val_y, loss_kind)
        return max(float(hilbert_sq_norm(r).item()), 1e-6)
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
    tau_pull: float = 0.9,
    max_damping_retries: int = 2,
    seed: int = 0,
) -> dict[str, Any]:
    """Train a fixed model with pure Jacobi-PCGLS + Exact Hilbert Pullback (zero AdamW)."""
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
                max_damping_retries=max_damping_retries,
            )
            steps += 1
            cos2_sum += kres.cos2
            k_sum += kres.k_used
            if pres.bound_satisfied:
                bound_ok += 1
            if pres.accepted:
                accepted += 1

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
    """Fixed-architecture AdamW baseline."""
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
    """PoC 1A: Fast k=5 Jacobi-PCGLS + Exact Hilbert Pullback (zero AdamW) vs AdamW."""
    print("\n" + "=" * 72, flush=True)
    print("PoC 1A: Fast k=5 Jacobi-PCGLS + Exact Hilbert Pullback vs AdamW", flush=True)
    print("=" * 72, flush=True)

    results: dict[str, Any] = {}

    # 1A.1 smooth_sin N=1024 fixed 4-16-16-16-1 (641p), 3 seeds.
    # Compares C^infty activations (SiLU, GELU; exact Theorem 2.3 smoothness hypothesis)
    # and v1's non-C^1 SELU activation (bs=512 avoids single-point z=0 kink pinning).
    smooth_res: dict[str, Any] = {}
    for label, act, n_ep, bs in (
        ("pcgls_k5_lm_silu_1200", "silu", 1200, 1024),
        ("pcgls_k5_lm_gelu_1200", "gelu", 1200, 1024),
        ("pcgls_k5_lm_selu_1200", "selu", 600, 512),
    ):
        runs = []
        for seed in (0, 1, 2):
            m = GrowableMLP(4, (16, 16, 16), 1, activation=act, seed=seed).to(device)
            runs.append(
                train_fixed_krylov_pullback(
                    m,
                    smooth_splits,
                    "mse",
                    num_epochs=n_ep,
                    batch_size=bs,
                    k_max=5,
                    c_min=0.95,
                    damping=1e-2,
                    adaptive_damping=True,
                    precond_mode="jacobi_diag",
                    step_scale=1.0,
                    seed=seed,
                )
            )
        agg = _aggregate_seed_runs(runs)
        smooth_res[label] = agg
        print(
            f"[1A.1 smooth_sin] {label:22s} | test_acc={agg['test_acc_mean']:.4f}±{agg['test_acc_std']:.4f} "
            f"| test_mse={agg['test_loss_mean']:.5f} | tr_mse={agg['train_loss_mean']:.5f} "
            f"| acc_rate={agg['accept_rate_mean']*100:.1f}% | bound_ok={agg['bound_satisfied_rate_mean']*100:.1f}% "
            f"| {agg['wall_seconds_mean']:.2f}s",
            flush=True,
        )

    for label, act, lr, n_steps, bs in (
        ("adamw_silu_2400_fb", "silu", 1e-2, 2400, 1024),
        ("adamw_gelu_2400_fb", "gelu", 1e-2, 2400, 1024),
        ("adamw_selu_2400_fb", "selu", 1e-2, 2400, 1024),
    ):
        runs = []
        for seed in (0, 1, 2):
            m = GrowableMLP(4, (16, 16, 16), 1, activation=act, seed=seed).to(device)
            runs.append(
                train_fixed_adamw(
                    m,
                    smooth_splits,
                    "mse",
                    num_epochs=n_steps,
                    batch_size=bs,
                    lr=lr,
                    seed=seed,
                )
            )
        agg = _aggregate_seed_runs(runs)
        smooth_res[label] = agg
        print(
            f"[1A.1 smooth_sin] {label:22s} | test_acc={agg['test_acc_mean']:.4f}±{agg['test_acc_std']:.4f} "
            f"| test_mse={agg['test_loss_mean']:.5f} | tr_mse={agg['train_loss_mean']:.5f} | {agg['wall_seconds_mean']:.2f}s",
            flush=True,
        )
    results["smooth_sin_fixed_mlp"] = smooth_res

    # 1A.2 MNIST MLP (52.6k params) CE & MSE
    if mnist_flat is not None:
        mlp_res: dict[str, Any] = {}
        for label, loss_kind, step_scale in (
            ("pcgls_k5_lm_ce", "cross_entropy", 1.0),
            ("pcgls_k5_lm_mse", "mse", 0.5),
        ):
            m = GrowableMLP(784, (64, 32), 10, activation="silu", seed=0).to(device)
            r = train_fixed_krylov_pullback(
                m, mnist_flat, loss_kind, num_epochs=15, batch_size=512, k_max=5, step_scale=step_scale, seed=0  # type: ignore[arg-type]
            )
            mlp_res[label] = r
            print(
                f"[1A.2 MNIST MLP 52.6k] {label:18s} | test_acc={r['test_acc']:.4f} "
                f"| test_loss={r['test_loss']:.4f} | acc_rate={r['accept_rate']*100:.1f}% "
                f"| {r['wall_seconds']:.2f}s | VRAM={r['peak_vram_mb']:.1f}MB",
                flush=True,
            )
        for label, loss_kind, lr in (
            ("adamw_ce_lr3e-3", "cross_entropy", 3e-3),
            ("adamw_mse_lr3e-3", "mse", 3e-3),
        ):
            m = GrowableMLP(784, (64, 32), 10, activation="silu", seed=0).to(device)
            r = train_fixed_adamw(m, mnist_flat, loss_kind, num_epochs=15, batch_size=512, lr=lr, seed=0)  # type: ignore[arg-type]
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
                m, mnist_conv, "cross_entropy", num_epochs=12, batch_size=512, k_max=5, seed=0
            )
            conv_res[f"{arch_name}_pcgls_k5_lm"] = r
            print(
                f"[1A.3 MNIST Conv] {arch_name + '_pcgls_k5_lm':24s} ({r['params']:5d}p) | test_acc={r['test_acc']:.4f} "
                f"| test_loss={r['test_loss']:.4f} | acc_rate={r['accept_rate']*100:.1f}% "
                f"| {r['wall_seconds']:.2f}s | VRAM={r['peak_vram_mb']:.1f}MB",
                flush=True,
            )
            m_a = GrowableConvNet(1, channels, 10, activation="silu", seed=0).to(device)
            r_a = train_fixed_adamw(
                m_a, mnist_conv, "cross_entropy", num_epochs=12, batch_size=512, lr=3e-3, seed=0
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
    """PoC 1B: Gate 1a (10x rescaling) + Gate 2 (Single Universal Exact Kernel U-Stat)."""
    print("\n" + "=" * 72, flush=True)
    print("PoC 1B: Gate 1a (10x Invariance) + Gate 2 (Single Exact Kernel U-Stat)", flush=True)
    print("=" * 72, flush=True)

    results: dict[str, Any] = {}

    # Gate 1a: Exact 10x ReLU rescaling
    m_relu = GrowableMLP(4, (8, 8, 8), 1, activation="relu", seed=0).to(device)
    train_fixed_krylov_pullback(m_relu, smooth_splits, "mse", num_epochs=20, batch_size=1024, k_max=5)
    kres_b = krylov_functional_projection(m_relu, smooth_splits.train_x, smooth_splits.train_y, "mse", k_max=3, c_min=1.0)
    proposals = [
        propose_incoming_direction(m_relu, l_idx, smooth_splits.train_x, kres_b.unexplained, num_new=1, seed=l_idx)
        for l_idx in range(m_relu.growable_layer_count)
    ]
    before = [
        score_orthogonal_expansion(m_relu, l_idx, a, b, smooth_splits.train_x, kres_b.residual, kres_b.unexplained, kres_b.basis)
        for l_idx, (a, b) in enumerate(proposals)
    ]
    with torch.no_grad():
        out_b = m_relu(smooth_splits.train_x).clone()
        m_sc = copy.deepcopy(m_relu)
        m_sc.layers[1].weight.mul_(10.0)
        m_sc.layers[1].bias.mul_(10.0)
        m_sc.layers[2].weight.div_(10.0)
        rescale_err = float((m_sc(smooth_splits.train_x) - out_b).abs().max().item())

    after = [
        score_orthogonal_expansion(
            m_sc, l_idx, (a / 10.0 if l_idx == 2 else a), b, smooth_splits.train_x, kres_b.residual, kres_b.unexplained, kres_b.basis
        )
        for l_idx, (a, b) in enumerate(proposals)
    ]
    max_drift = max(abs(a.delta_alignment - b.delta_alignment) / max(b.delta_alignment, 1e-12) for b, a in zip(before, after))
    raw_ratios = [a.raw_gradmax_norm / max(b.raw_gradmax_norm, 1e-12) for b, a in zip(before, after)]
    results["gate1a_scale_invariance"] = {"rescale_func_err": rescale_err, "max_delta_rel_drift": max_drift, "raw_gradmax_ratios": raw_ratios}
    print(
        f"[Gate 1a 10x Rescale] func_err={rescale_err:.2e} | max_rel_drift(Delta A)={max_drift:.2e} | raw GradMax ratios={[round(v, 2) for v in raw_ratios]}",
        flush=True,
    )

    # Gate 2: Single Exact Kernel U-Statistic across ALL regimes
    ref_facil = float(hilbert_sq_norm(facil_splits.val_y - facil_splits.val_y.mean(0, keepdim=True)).item())
    ref_smooth = float(hilbert_sq_norm(smooth_splits.val_y - smooth_splits.val_y.mean(0, keepdim=True)).item())
    ref_dificil = float(hilbert_sq_norm(dificil_splits.val_y - dificil_splits.val_y.mean(0, keepdim=True)).item())

    m_fu = GrowableMLP(4, (2, 2, 2), 1, activation="selu", seed=0).to(device)
    train_fixed_krylov_pullback(m_fu, facil_splits, "mse", num_epochs=5, batch_size=1024, k_max=5)
    k_fu = evaluate_kernel_residual_u_stat(m_fu, facil_splits.val_x, facil_splits.val_y, "mse", ref_residual_sq_norm=ref_facil)

    m_fs = GrowableMLP(4, (2, 2, 2), 1, activation="selu", seed=0).to(device)
    train_fixed_krylov_pullback(m_fs, facil_splits, "mse", num_epochs=150, batch_size=1024, k_max=5)
    k_fs = evaluate_kernel_residual_u_stat(m_fs, facil_splits.val_x, facil_splits.val_y, "mse", ref_residual_sq_norm=ref_facil)

    m_su = GrowableMLP(4, (2, 2, 2), 1, activation="selu", seed=0).to(device)
    train_fixed_krylov_pullback(m_su, smooth_splits, "mse", num_epochs=60, batch_size=1024, k_max=5)
    k_su = evaluate_kernel_residual_u_stat(m_su, smooth_splits.val_x, smooth_splits.val_y, "mse", ref_residual_sq_norm=ref_smooth)

    m_du = GrowableMLP(4, (2, 2, 2), 1, activation="selu", seed=0).to(device)
    train_fixed_krylov_pullback(m_du, dificil_splits, "mse", num_epochs=80, batch_size=1024, k_max=5)
    k_du = evaluate_kernel_residual_u_stat(m_du, dificil_splits.val_x, dificil_splits.val_y, "mse", ref_residual_sq_norm=ref_dificil)

    h0_reg_ts: list[float] = []
    for trial in range(10):
        gen_n = torch.Generator(device="cpu").manual_seed(500 + trial)
        m_null = GrowableMLP(4, (4, 4, 4), 1, activation="selu", seed=trial).to(device)
        with torch.no_grad():
            y_va_n = m_null(smooth_splits.val_x) + torch.randn(smooth_splits.val_y.shape, generator=gen_n).to(device)
        kn = evaluate_kernel_residual_u_stat(m_null, smooth_splits.val_x, y_va_n, "mse", ref_residual_sq_norm=1.0, seed=trial)
        h0_reg_ts.append(kn.t_stat)

    gate2: dict[str, Any] = {
        "datB_facil_under": {"t_stat": k_fu.t_stat, "effect_size": k_fu.effect_size, "snr": k_fu.snr},
        "datB_facil_solved": {"t_stat": k_fs.t_stat, "effect_size": k_fs.effect_size, "snr": k_fs.snr},
        "smooth_sin_under": {"t_stat": k_su.t_stat, "effect_size": k_su.effect_size, "snr": k_su.snr},
        "datB_dificil_under": {"t_stat": k_du.t_stat, "effect_size": k_du.effect_size, "snr": k_du.snr},
        "regression_h0_null": {
            "num_trials": 10,
            "mean_t": statistics.fmean(h0_reg_ts),
            "max_t": max(h0_reg_ts),
            "fp_at_1.6": sum(t >= 1.6 for t in h0_reg_ts) / 10.0,
        },
    }
    print(
        f"[Gate 2 Exact Kernel U-Stat] facil_under T={k_fu.t_stat:.2f} (eff={k_fu.effect_size:.2e}) | "
        f"facil_solved T={k_fs.t_stat:.2f} (eff={k_fs.effect_size:.2e}) | "
        f"smooth_under T={k_su.t_stat:.2f} (eff={k_su.effect_size:.2e}) | "
        f"dificil_under T={k_du.t_stat:.2f} (eff={k_du.effect_size:.2e}) | "
        f"H0_reg mean={gate2['regression_h0_null']['mean_t']:.2f} (max={gate2['regression_h0_null']['max_t']:.2f}, FP={gate2['regression_h0_null']['fp_at_1.6']*100:.0f}%)",
        flush=True,
    )

    if mnist_conv is not None:
        m_cu = GrowableConvNet(1, (2, 2, 2), 10, activation="silu", seed=0).to(device)
        ref_m = _reference_task_energy(m_cu, mnist_conv.val_x, mnist_conv.val_y, "cross_entropy")
        train_fixed_krylov_pullback(m_cu, mnist_conv, "cross_entropy", num_epochs=2, batch_size=512, k_max=5)
        k_cu = evaluate_kernel_residual_u_stat(m_cu, mnist_conv.val_x, mnist_conv.val_y, "cross_entropy", ref_residual_sq_norm=ref_m)

        m_cl = GrowableConvNet(1, (16, 32, 32), 10, activation="silu", seed=0).to(device)
        train_fixed_krylov_pullback(m_cl, mnist_conv, "cross_entropy", num_epochs=10, batch_size=512, k_max=5)
        k_cl = evaluate_kernel_residual_u_stat(m_cl, mnist_conv.val_x, mnist_conv.val_y, "cross_entropy", ref_residual_sq_norm=ref_m)

        h0_m_ts: list[float] = []
        for trial in range(5):
            gen_m = torch.Generator(device="cpu").manual_seed(900 + trial)
            r_va = torch.randint(0, 10, (mnist_conv.val_x.shape[0],), generator=gen_m)
            y_va_r = torch.nn.functional.one_hot(r_va, num_classes=10).float().to(device)
            m_cn = GrowableConvNet(1, (4, 4, 4), 10, activation="silu", seed=trial).to(device)
            with torch.no_grad():
                m_cn.head.weight.zero_()
                m_cn.head.bias.zero_()
            k_mn = evaluate_kernel_residual_u_stat(m_cn, mnist_conv.val_x, y_va_r, "cross_entropy", ref_residual_sq_norm=0.9, seed=trial)
            h0_m_ts.append(k_mn.t_stat)

        gate2["mnist_conv_under"] = {"t_stat": k_cu.t_stat, "effect_size": k_cu.effect_size, "snr": k_cu.snr}
        gate2["mnist_conv_large"] = {"t_stat": k_cl.t_stat, "effect_size": k_cl.effect_size, "snr": k_cl.snr}
        gate2["mnist_h0_null"] = {
            "num_trials": 5,
            "mean_t": statistics.fmean(h0_m_ts),
            "max_t": max(h0_m_ts),
            "fp_at_1.6": sum(t >= 1.6 for t in h0_m_ts) / 5.0,
        }
        print(
            f"[Gate 2 MNIST Exact Kernel] conv_under T={k_cu.t_stat:.2f} (eff={k_cu.effect_size:.2e}) | "
            f"conv_large T={k_cl.t_stat:.2f} (eff={k_cl.effect_size:.2e}) | "
            f"H0_mnist mean={gate2['mnist_h0_null']['mean_t']:.2f} (max={gate2['mnist_h0_null']['max_t']:.2f}, FP={gate2['mnist_h0_null']['fp_at_1.6']*100:.0f}%)",
            flush=True,
        )

    results["gate2_kernel_u_stat"] = gate2
    return results


def run_unified_train_and_grow(
    model: GrowableModel,
    splits: DatasetSplits,
    loss_kind: LossKind,
    *,
    param_budget: int | None = 600,
    max_growth_events: int = 25,
    num_new_per_growth: int = 2,
    epochs_per_round: int = 35,
    max_bursts_per_round: int = 2,
    stall_rel_tol: float = 0.03,
    final_polish_epochs: int = 1500,
    batch_size: int | None = None,
    proposal_batch_size: int = 1024,
    k_max: int = 5,
    c_min: float = 0.95,
    damping: float = 1e-2,
    precond_mode: PrecondMode = "jacobi_diag",
    step_scale: float = 1.0,
    u_stat_threshold: float | None = None,
    kernel_effect_tol: float = 2e-5,
    stop_patience: int = 2,
    min_delta_alignment: float = 1e-6,
    seed: int = 0,
) -> dict[str, Any]:
    """Single Unified Train-and-Grow Algorithm (zero dataset-specific switches)."""
    device = next(model.parameters()).device
    bs = int(splits.train_x.shape[0]) if batch_size is None else int(batch_size)
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 303)
    precond = JacobiPreconditioner(mode=precond_mode, seed=seed) if precond_mode != "none" else None
    lm_state = AdaptiveDampingState(damping=damping)
    ref_energy = _reference_task_energy(model, splits.val_x, splits.val_y, loss_kind)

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
                    max_damping_retries=2,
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
            if (l0 - l1) / max(abs(l0), 1e-12) < stall_rel_tol:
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

        # Single universal budget-free stopping gate: exact multi-scale RBF kernel U-statistic.
        kern_t: float | None = None
        kern_eff: float | None = None
        if u_stat_threshold is not None:
            kres_u = evaluate_kernel_residual_u_stat(
                model,
                splits.val_x,
                splits.val_y,
                loss_kind=loss_kind,
                ref_residual_sq_norm=ref_energy,
                seed=seed * 1000 + round_idx,
            )
            kern_t, kern_eff = kres_u.t_stat, kres_u.effect_size
            if kern_t < u_stat_threshold or kern_eff < kernel_effect_tol:
                stop_strikes += 1
                if stop_strikes >= stop_patience:
                    stop_reason = f"kernel_u_stat_stopped(T={kern_t:.2f}, eff={kern_eff:.1e})"
                    break
                _run_training_epochs(epochs_per_round)
                continue
            stop_strikes = 0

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

        # Rank all eligible layers by exact Krylov-orthogonal alignment gain Delta A_l(alpha).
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
                model, l_idx, alpha, bias, prop_x, kres.residual, kres.unexplained, kres.basis
            )
            if best_choice is None or sc.delta_alignment > best_choice[3].delta_alignment:
                best_choice = (l_idx, alpha, bias, sc)

        assert best_choice is not None
        best_l, best_alpha, best_bias, best_sc = best_choice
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
                "kernel_u_stat_t": kern_t,
                "kernel_u_stat_eff": kern_eff,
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
    """PoC 1C: Unified k=5 PCGLS + Delta A_l + Single Exact Kernel U-Stat across ALL tasks."""
    print("\n" + "=" * 72, flush=True)
    print("PoC 1C: Unified k=5 PCGLS + Orthogonal Growth + Exact Kernel U-Stat", flush=True)
    print("=" * 72, flush=True)

    results: dict[str, Any] = {}

    # 1C.1a smooth_sin budgeted 600p (4 seeds 0..3, k=5, 1 neuron/event) vs v1 CAGE-NAS 0.9575±0.0038
    for act_label, act_name, bs_run, ep_round, polish_ep in (
        ("smooth_sin_budgeted_600_silu", "silu", 1024, 20, 1200),
        ("smooth_sin_budgeted_600_gelu", "gelu", 1024, 20, 1200),
        ("smooth_sin_budgeted_600_selu", "selu", 512, 10, 600),
    ):
        budgeted_runs = []
        for seed in (0, 1, 2, 3):
            m = GrowableMLP(4, (2, 2, 2), 1, activation=act_name, seed=seed).to(device)
            r = run_unified_train_and_grow(
                m,
                smooth_splits,
                "mse",
                param_budget=600,
                max_growth_events=45,
                num_new_per_growth=1,
                epochs_per_round=ep_round,
                max_bursts_per_round=2,
                stall_rel_tol=0.03,
                final_polish_epochs=polish_ep,
                batch_size=bs_run,
                k_max=5,
                u_stat_threshold=None,
                seed=seed,
            )
            budgeted_runs.append(r)
            print(
                f"[1C.1 smooth_sin {act_name:4s} 600p s={seed}] {r['start_arch']}->{r['final_arch']} "
                f"({r['params']}p, {r['num_growth_events']}g, {r['steps']} steps) | test_acc={r['test_acc']:.4f} "
                f"| test_mse={r['test_loss']:.5f} | tr_mse={r['train_loss']:.5f} "
                f"| acc_rate={r['accept_rate']*100:.1f}% | {r['wall_seconds']:.2f}s",
                flush=True,
            )
        results[act_label] = _aggregate_seed_runs(budgeted_runs)
        print(
            f"--> [1C.1 {act_name:4s} budgeted 4-seed mean] test_acc="
            f"{results[act_label]['test_acc_mean']:.4f}±"
            f"{results[act_label]['test_acc_std']:.4f} "
            f"@ {results[act_label]['params_mean']:.1f}p "
            f"| {results[act_label]['wall_seconds_mean']:.1f}s/seed "
            f"(v1 CAGE-NAS ref: 0.9575±0.0038 @ ~575p; Fixed AdamW ref: 0.9285 @ 614p)",
            flush=True,
        )

    # 1C.1b smooth_sin budget-free (exact kernel U-stat, k=5, SiLU, 1 neuron/event)
    bf_runs = []
    for seed in (0, 1, 2, 3):
        m = GrowableMLP(4, (2, 2, 2), 1, activation="silu", seed=seed).to(device)
        r = run_unified_train_and_grow(
            m,
            smooth_splits,
            "mse",
            param_budget=900,
            max_growth_events=50,
            num_new_per_growth=1,
            epochs_per_round=20,
            max_bursts_per_round=2,
            stall_rel_tol=0.03,
            final_polish_epochs=1000,
            k_max=5,
            u_stat_threshold=1.6,
            kernel_effect_tol=2e-5,
            stop_patience=2,
            seed=seed,
        )
        bf_runs.append(r)
        print(
            f"[1C.1 smooth_sin budget-free s={seed}] {r['start_arch']}->{r['final_arch']} "
            f"({r['params']}p, stop={r['stop_reason']}) | test_acc={r['test_acc']:.4f} "
            f"| test_mse={r['test_loss']:.5f} | tr_mse={r['train_loss']:.5f} "
            f"| acc_rate={r['accept_rate']*100:.1f}% | {r['wall_seconds']:.2f}s",
            flush=True,
        )
    results["smooth_sin_budget_free"] = _aggregate_seed_runs(bf_runs)

    # 1C.2 datB_facil vs datB_dificil (budget-free exact kernel U-stat, k=5, SiLU, 2 seeds each)
    for preset_name, sp in (("datB_facil", facil_splits), ("datB_dificil", dificil_splits)):
        runs = []
        for seed in (0, 1):
            m = GrowableMLP(4, (2, 2, 2), 1, activation="silu", seed=seed).to(device)
            r = run_unified_train_and_grow(
                m,
                sp,
                "mse",
                param_budget=900,
                max_growth_events=50,
                num_new_per_growth=1,
                epochs_per_round=20,
                max_bursts_per_round=2,
                stall_rel_tol=0.03,
                final_polish_epochs=800,
                k_max=5,
                u_stat_threshold=1.6,
                kernel_effect_tol=2e-5,
                stop_patience=2,
                seed=seed,
            )
            runs.append(r)
            print(
                f"[1C.2 {preset_name:12s} s={seed}] {r['start_arch']}->{r['final_arch']} "
                f"({r['params']:4d}p, stop={r['stop_reason']}) | test_acc={r['test_acc']:.4f} "
                f"| test_mse={r['test_loss']:.5f} | tr_mse={r['train_loss']:.5f} "
                f"| acc_rate={r['accept_rate']*100:.1f}% | {r['wall_seconds']:.2f}s",
                flush=True,
            )
        results[f"{preset_name}_budget_free"] = _aggregate_seed_runs(runs)

    # 1C.3 MNIST ConvNet end-to-end unified growth (EXACT SAME exact kernel U-stat, zero switch!)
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
            u_stat_threshold=1.6,
            kernel_effect_tol=2e-5,
            stop_patience=2,
            seed=0,
        )
        total_epochs_equiv = 2 * (1 + r_grow["num_growth_events"]) + 8

        m_tiny = GrowableConvNet(1, (2, 4, 4), 10, activation="silu", seed=0).to(device)
        r_tiny = train_fixed_krylov_pullback(
            m_tiny, mnist_conv, "cross_entropy", num_epochs=total_epochs_equiv, batch_size=512, k_max=5, seed=0
        )

        m_matched = GrowableConvNet(1, m_grow.conv_channels, 10, activation="silu", seed=0).to(device)
        r_matched = train_fixed_adamw(
            m_matched, mnist_conv, "cross_entropy", num_epochs=total_epochs_equiv, batch_size=512, lr=3e-3, seed=0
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
    parser = argparse.ArgumentParser(description="Run Scalable O(P) Unified LM-PCGLS PoC 1.8")
    parser.add_argument("--output-dir", type=Path, default=Path("results/v2/poc1"))
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--skip-mnist", action="store_true")
    parser.add_argument("--no-download", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    torch.manual_seed(0)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(0)

    print(
        f"=== Scalable FGD v2 PoC 1.8 (Exact LM-Hilbert PCGLS + Exact Kernel U-Stat) "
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
                data_dir=args.data_dir, download=not args.no_download,
                train_samples=10_000, val_samples=2_000, test_samples=2_000, flatten=True, one_hot=True, seed=0,
            ).to(device)
            mnist_conv = load_mnist_splits(
                data_dir=args.data_dir, download=not args.no_download,
                train_samples=10_000, val_samples=2_000, test_samples=2_000, flatten=False, one_hot=True, seed=0,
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
            "suite": "poc1_8_exact_lm_hilbert_exact_kernel",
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
    print(f"\n=== PoC 1.8 finished in {total_wall:.1f}s -> saved {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
