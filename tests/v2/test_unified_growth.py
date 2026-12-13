"""Unit tests for unified Krylov-orthogonal growth (Lemma 2.2) & exact kernel U-stat (Theorem 3.1)."""

from __future__ import annotations

import copy
import statistics

import torch
from torch.func import functional_call, jvp

from scalable_fgd.datasets import make_disjoint_pairs, make_smooth_sin_splits
from scalable_fgd.growth import (
    evaluate_kernel_residual_u_stat,
    evaluate_population_u_stat,
    propose_incoming_direction,
    score_orthogonal_expansion,
)
from scalable_fgd.krylov import krylov_functional_projection
from scalable_fgd.losses import hilbert_inner, hilbert_sq_norm
from scalable_fgd.models import GrowableConvNet, GrowableMLP
from scalable_fgd.pullback import apply_certified_pullback_step


def test_function_preservation_mlp_and_conv() -> None:
    """Every growable layer expansion must preserve f(x) to machine precision."""
    gen = torch.Generator().manual_seed(19)

    mlp = GrowableMLP(4, (4, 5, 3), 2, activation="selu", seed=0)
    x_mlp = torch.randn(32, 4, generator=gen)
    with torch.no_grad():
        y0 = mlp(x_mlp)
    for l_idx in range(mlp.growable_layer_count):
        fan_in = mlp.incoming_layer(l_idx).in_features
        alpha = torch.randn(2, fan_in, generator=gen)
        bias = torch.randn(2, generator=gen)
        clone, old_w, new_w = mlp.clone_with_expansion(l_idx, alpha, bias=bias)
        assert new_w == old_w + 2
        with torch.no_grad():
            err = float((clone(x_mlp) - y0).abs().max().item())
        assert err < 1e-6

    conv = GrowableConvNet(1, (3, 4, 5), 10, activation="silu", seed=0)
    x_conv = torch.randn(16, 1, 28, 28, generator=gen)
    with torch.no_grad():
        c0 = conv(x_conv)
    for l_idx in range(conv.growable_layer_count):
        in_c = conv.incoming_layer(l_idx).in_channels
        alpha = torch.randn(2, in_c, 3, 3, generator=gen)
        bias = torch.randn(2, generator=gen)
        clone, old_c, new_c = conv.clone_with_expansion(l_idx, alpha, bias=bias)
        assert new_c == old_c + 2
        with torch.no_grad():
            err = float((clone(x_conv) - c0).abs().max().item())
        assert err < 1e-6


def test_exact_additive_unification_identity_mlp_and_conv() -> None:
    """Verify cos^2(P_{span(Q_k, g_new)} r, r) == cos^2(P_{Q_k} r, r) + Delta A_l(alpha)."""
    gen = torch.Generator().manual_seed(23)
    cases = [
        (
            GrowableMLP(4, (5, 5), 1, activation="selu", seed=0),
            torch.randn(64, 4, generator=gen),
            torch.randn(64, 1, generator=gen),
            "mse",
        ),
        (
            GrowableConvNet(1, (3, 4, 4), 10, activation="silu", seed=1),
            torch.randn(24, 1, 28, 28, generator=gen),
            torch.randint(0, 10, (24,), generator=gen),
            "cross_entropy",
        ),
    ]

    for model, x, y, loss_kind in cases:
        kres = krylov_functional_projection(model, x, y, loss_kind=loss_kind, k_max=3, k_min=3, c_min=1.0)
        r = kres.residual
        r_sq = float(hilbert_sq_norm(r).item())

        cos2_qk = 0.0
        for j in range(kres.basis.shape[0]):
            c_j = float(hilbert_inner(r, kres.basis[j]).item())
            cos2_qk += (c_j * c_j) / r_sq

        for l_idx in range(model.growable_layer_count):
            alpha, bias = propose_incoming_direction(model, l_idx, x, kres.unexplained, num_new=1, seed=l_idx)
            sc = score_orthogonal_expansion(
                model, l_idx, alpha, bias, x, r, kres.unexplained, kres.basis
            )
            assert sc.max_func_preservation_err < 1e-5

            expanded, old_w, new_w = model.clone_with_expansion(l_idx, alpha, bias=bias)
            expanded.eval()
            out_w = expanded.outgoing_layer(l_idx).weight
            out_exp = expanded(x)
            grad_full = torch.autograd.grad(
                out_exp, (out_w,), grad_outputs=kres.unexplained / float(x.shape[0])
            )[0]
            v_perp = grad_full[:, old_w:new_w].detach()

            named = tuple((n, p) for n, p in expanded.named_parameters() if p.requires_grad)
            primal = {n: p.detach() for n, p in named}
            tangents = {}
            for n, p in named:
                t = torch.zeros_like(p)
                if p is out_w:
                    t[:, old_w:new_w].copy_(v_perp)
                tangents[n] = t

            _, g_new = jvp(lambda st: functional_call(expanded, st, (x,)), (primal,), (tangents,))
            g_perp = g_new.detach().clone()
            for _ in range(2):
                for j in range(kres.basis.shape[0]):
                    g_perp = g_perp - hilbert_inner(g_perp, kres.basis[j]) * kres.basis[j]
            g_perp_norm = float(hilbert_sq_norm(g_perp).sqrt().item())
            if g_perp_norm > 1e-8:
                e_new = g_perp / g_perp_norm
                c_new = float(hilbert_inner(r, e_new).item())
                cos2_union = cos2_qk + (c_new * c_new) / r_sq
                assert abs(cos2_union - (cos2_qk + sc.delta_alignment)) < 1e-5
                assert cos2_union <= 1.0 + 1e-5


def test_redundant_residual_gives_zero_delta_alignment() -> None:
    """When rho == 0 (residual already fully explained by Q_k), Delta A_l must be identically 0."""
    gen = torch.Generator().manual_seed(31)
    model = GrowableMLP(4, (4, 4), 1, activation="selu", seed=0)
    x = torch.randn(32, 4, generator=gen)
    y = torch.randn(32, 1, generator=gen)
    kres = krylov_functional_projection(model, x, y, loss_kind="mse", k_max=3, c_min=1.0)
    zero_rho = torch.zeros_like(kres.residual)
    sc = score_orthogonal_expansion(
        model, 0, torch.randn(1, 4, generator=gen), torch.zeros(1), x, kres.residual, zero_rho, kres.basis
    )
    assert sc.delta_alignment == 0.0


def test_exact_10x_layer_rescaling_invariance() -> None:
    """Delta A_l must stay invariant under exact 10x ReLU rescaling while raw GradMax shifts ~10x."""
    splits = make_smooth_sin_splits("smooth_sin", train_batches=4, val_batches=2, test_batches=2)
    m = GrowableMLP(4, (8, 8, 8), 1, activation="relu", seed=0)
    for _ in range(10):
        kr = krylov_functional_projection(m, splits.train_x, splits.train_y, "mse", k_max=3, c_min=1.0)
        apply_certified_pullback_step(m, splits.train_x, splits.train_y, kr, "mse")

    kres = krylov_functional_projection(m, splits.train_x, splits.train_y, "mse", k_max=3, c_min=1.0)
    alpha0, bias0 = propose_incoming_direction(m, 0, splits.train_x, kres.unexplained, num_new=1, seed=0)
    sc_before = score_orthogonal_expansion(
        m, 0, alpha0, bias0, splits.train_x, kres.residual, kres.unexplained, kres.basis
    )
    assert sc_before.delta_alignment > 1e-6

    m_scaled = copy.deepcopy(m)
    with torch.no_grad():
        f_before = m(splits.train_x)
        m_scaled.layers[1].weight.mul_(10.0)
        m_scaled.layers[1].bias.mul_(10.0)
        m_scaled.layers[2].weight.div_(10.0)
        f_after = m_scaled(splits.train_x)
    assert float((f_after - f_before).abs().max().item()) < 1e-5

    sc_after = score_orthogonal_expansion(
        m_scaled, 0, alpha0, bias0, splits.train_x, kres.residual, kres.unexplained, kres.basis
    )
    rel_drift = abs(sc_after.delta_alignment - sc_before.delta_alignment) / sc_before.delta_alignment
    raw_ratio = sc_after.raw_gradmax_norm / max(sc_before.raw_gradmax_norm, 1e-12)

    assert rel_drift < 1e-4
    assert 0.095 < raw_ratio < 0.105


def test_layer_u_stat_signal_vs_null_calibration() -> None:
    """Layer jackknife U-stat detects signal on datB_dificil and stays null under Bayes noise H_0."""
    dificil = make_smooth_sin_splits("datB_dificil", train_batches=16, val_batches=16, test_batches=4)
    m_sig = GrowableMLP(4, (2, 2, 2), 1, activation="selu", seed=0)
    for _ in range(15):
        kr = krylov_functional_projection(m_sig, dificil.train_x, dificil.train_y, "mse", k_max=3)
        apply_certified_pullback_step(m_sig, dificil.train_x, dificil.train_y, kr, "mse")

    kr_sig = krylov_functional_projection(m_sig, dificil.train_x, dificil.train_y, "mse", k_max=3, c_min=1.0)
    pairs_sig = make_disjoint_pairs(dificil.val_x, dificil.val_y, num_pairs=8, seed=0)
    max_t_sig = max(
        evaluate_population_u_stat(
            m_sig,
            l_idx,
            *propose_incoming_direction(m_sig, l_idx, dificil.train_x, kr_sig.unexplained, num_new=1, seed=l_idx),
            pairs_sig,
            loss_kind="mse",
        ).t_stat
        for l_idx in range(m_sig.growable_layer_count)
    )
    assert max_t_sig > 1.5

    null_ts: list[float] = []
    for trial in range(6):
        gen = torch.Generator().manual_seed(100 + trial)
        m_null = GrowableMLP(4, (4, 4, 4), 1, activation="selu", seed=trial)
        with torch.no_grad():
            y_tr = m_null(dificil.train_x) + torch.randn(dificil.train_y.shape, generator=gen)
            y_va = m_null(dificil.val_x) + torch.randn(dificil.val_y.shape, generator=gen)
        kr_n = krylov_functional_projection(m_null, dificil.train_x, y_tr, "mse", k_max=2)
        a, b = propose_incoming_direction(m_null, 0, dificil.train_x, kr_n.unexplained, num_new=1, seed=trial)
        pairs_n = make_disjoint_pairs(dificil.val_x, y_va, num_pairs=8, seed=trial)
        ures_n = evaluate_population_u_stat(m_null, 0, a, b, pairs_n, loss_kind="mse")
        assert ures_n.jackknife_se > 0.0
        null_ts.append(ures_n.t_stat)

    assert abs(statistics.fmean(null_ts)) < 1.0
    assert max(null_ts) < 2.0


def test_exact_kernel_u_stat_detects_high_freq_and_respects_h0_mlp_and_conv() -> None:
    """Universal exact RBF kernel U-stat must detect datB_dificil and stay null on MLP & Conv H_0."""
    dificil = make_smooth_sin_splits("datB_dificil", train_batches=16, val_batches=16, test_batches=4)
    m_sig = GrowableMLP(4, (2, 2, 2), 1, activation="selu", seed=0)
    for _ in range(40):
        kr = krylov_functional_projection(m_sig, dificil.train_x, dificil.train_y, "mse", k_max=3)
        apply_certified_pullback_step(m_sig, dificil.train_x, dificil.train_y, kr, "mse")

    ref_sq = float(hilbert_sq_norm(dificil.val_y - dificil.val_y.mean(0, keepdim=True)).item())
    k_sig = evaluate_kernel_residual_u_stat(
        m_sig, dificil.val_x, dificil.val_y, "mse", ref_residual_sq_norm=ref_sq, seed=0
    )
    assert k_sig.t_stat > 3.0
    assert k_sig.effect_size > 1e-3

    # Pure Bayes-noise H_0 on MLP (6 trials).
    null_ts: list[float] = []
    for trial in range(6):
        gen = torch.Generator().manual_seed(300 + trial)
        m_null = GrowableMLP(4, (4, 4, 4), 1, activation="selu", seed=trial)
        with torch.no_grad():
            y_va = m_null(dificil.val_x) + torch.randn(dificil.val_y.shape, generator=gen)
        kn = evaluate_kernel_residual_u_stat(m_null, dificil.val_x, y_va, "mse", ref_residual_sq_norm=1.0, seed=trial)
        assert kn.jackknife_se > 0.0
        null_ts.append(kn.t_stat)
    assert abs(statistics.fmean(null_ts)) < 1.0
    assert max(null_ts) < 2.0

    # Random-label H_0 on ConvNet (Cross-Entropy).
    gen_c = torch.Generator().manual_seed(404)
    x_img = torch.randn(128, 1, 14, 14, generator=gen_c)
    y_rand = torch.randint(0, 10, (128,), generator=gen_c)
    m_conv = GrowableConvNet(1, (2, 2, 2), 10, activation="silu", seed=0)
    with torch.no_grad():
        m_conv.head.weight.zero_()
        m_conv.head.bias.zero_()
    k_cn = evaluate_kernel_residual_u_stat(m_conv, x_img, y_rand, "cross_entropy", num_chunks=8, seed=0)
    assert k_cn.jackknife_se > 0.0
    assert k_cn.t_stat < 2.0
