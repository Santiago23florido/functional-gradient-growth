"""Unit tests for O(P) Krylov functional projection and Lemma 2.1 certified pullback."""

from __future__ import annotations

import ast
from pathlib import Path

import torch
from torch.func import functional_call, jvp

from scalable_fgd.krylov import JacobiPreconditioner, krylov_functional_projection
from scalable_fgd.losses import (
    functional_gradient,
    functional_loss,
    hilbert_inner,
    hilbert_sq_norm,
)
from scalable_fgd.models import GrowableConvNet, GrowableMLP
from scalable_fgd.pullback import (
    AdaptiveDampingState,
    apply_certified_pullback_step,
    step_certified_pcgls,
)


def test_zero_v1_or_gromo_imports() -> None:
    """Ensure `src/scalable_fgd/` is strictly isolated from v1 and GroMo."""
    pkg_dir = Path(__file__).resolve().parents[2] / "src" / "scalable_fgd"
    forbidden = {"fgdlib", "stable_tiny", "gromo"}
    py_files = sorted(pkg_dir.glob("*.py"))
    assert len(py_files) >= 6

    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root not in forbidden, f"Forbidden import {alias.name} in {py_file.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                assert root not in forbidden, f"Forbidden import {node.module} in {py_file.name}"


def test_jvp_vjp_adjoint_identity_mlp_and_conv() -> None:
    """Verify <J u, r>_B == <u, J^T r> to float32 precision on MLP and ConvNet."""
    gen = torch.Generator().manual_seed(42)
    cases = [
        (
            GrowableMLP(4, (6, 6), 1, activation="selu", seed=0),
            torch.randn(32, 4, generator=gen),
            torch.randn(32, 1, generator=gen),
            "mse",
        ),
        (
            GrowableConvNet(1, (4, 4, 4), 10, activation="silu", seed=1),
            torch.randn(16, 1, 28, 28, generator=gen),
            torch.randint(0, 10, (16,), generator=gen),
            "cross_entropy",
        ),
    ]

    for model, x, y, loss_kind in cases:
        model.eval()
        named = tuple((n, p) for n, p in model.named_parameters() if p.requires_grad)
        names = tuple(n for n, _ in named)
        params = tuple(p for _, p in named)

        out = model(x)
        r = functional_gradient(out.detach(), y, loss_kind).detach()
        m = float(x.shape[0])
        jt_r = torch.autograd.grad(out, params, grad_outputs=r / m)

        u = tuple(torch.randn(p.shape, generator=gen) for p in params)
        primal = {n: p.detach() for n, p in named}
        tangents = {n: v for n, v in zip(names, u)}

        def _f(state: dict[str, torch.Tensor]) -> torch.Tensor:
            return functional_call(model, state, (x,))

        _, j_u = jvp(_f, (primal,), (tangents,))

        lhs = float(hilbert_inner(j_u.detach(), r).item())
        rhs = float(sum((a * b).sum().item() for a, b in zip(u, jt_r)))
        scale = max(1.0, abs(lhs), abs(rhs))
        assert abs(lhs - rhs) / scale < 1e-5


def test_krylov_monotonicity_orthonormality_and_orthogonality() -> None:
    """CGLS must monotonically increase cos^2, produce orthonormal Q_k, and make rho perp Q_k."""
    gen = torch.Generator().manual_seed(7)
    x = torch.randn(64, 4, generator=gen)
    y = torch.sin(x[:, :1]) + 0.3 * torch.cos(x[:, 1:2])
    model = GrowableMLP(4, (8, 8), 1, activation="selu", seed=0)

    kres = krylov_functional_projection(
        model, x, y, loss_kind="mse", k_max=5, k_min=5, c_min=1.0, damping=0.0
    )
    assert kres.k_used >= 2
    assert kres.cos2 > 0.0

    # Strict non-decreasing cos^2 along CGLS iterations.
    for prev, curr in zip(kres.cos2_history[:-1], kres.cos2_history[1:]):
        assert curr >= prev - 1e-6

    # Orthonormality of Krylov basis Q_k in H_B.
    k_b = kres.basis.shape[0]
    assert k_b >= 1
    for i in range(k_b):
        for j in range(k_b):
            inner = float(hilbert_inner(kres.basis[i], kres.basis[j]).item())
            target = 1.0 if i == j else 0.0
            assert abs(inner - target) < 1e-5

    # Unexplained residual rho must be strictly orthogonal to every basis vector and to velocity g.
    r_norm = max(1e-8, float(hilbert_sq_norm(kres.residual).sqrt().item()))
    for i in range(k_b):
        dot_iq = abs(float(hilbert_inner(kres.unexplained, kres.basis[i]).item()))
        assert dot_iq / r_norm < 1e-5
    g_norm = max(1e-8, float(hilbert_sq_norm(kres.velocity).sqrt().item()))
    dot_rg_perp = abs(float(hilbert_inner(kres.unexplained, kres.velocity).item()))
    assert dot_rg_perp / (r_norm * g_norm) < 1e-4


def test_lemma21_certified_descent_and_exact_rollback() -> None:
    """Pullback step must satisfy Lemma 2.1(1) inequality and restore exact params on rejection."""
    gen = torch.Generator().manual_seed(11)
    for loss_kind, model, x, y in (
        (
            "mse",
            GrowableMLP(4, (8, 8), 1, activation="selu", seed=0),
            torch.randn(64, 4, generator=gen),
            torch.randn(64, 1, generator=gen),
        ),
        (
            "cross_entropy",
            GrowableConvNet(1, (4, 4, 4), 10, activation="silu", seed=0),
            torch.randn(32, 1, 28, 28, generator=gen),
            torch.randint(0, 10, (32,), generator=gen),
        ),
    ):
        kres = krylov_functional_projection(model, x, y, loss_kind=loss_kind, k_max=4, c_min=0.95)
        pres = apply_certified_pullback_step(
            model, x, y, kres, loss_kind=loss_kind, tau_pull=0.5, step_scale=1.0
        )
        assert pres.accepted
        assert pres.bound_satisfied
        assert pres.realized_descent > 0.0
        assert pres.certified_descent > 0.0
        assert pres.loss_after <= pres.loss_before - pres.certified_descent + 1e-5 * max(1.0, abs(pres.loss_before))
        assert pres.pullback_defect <= 0.5 + 1e-5
        assert pres.certified_descent >= 0.1 * pres.eta_applied * kres.dot_rg - 1e-6

        # Verify actual model loss matches reported loss_after.
        with torch.no_grad():
            actual_loss = float(functional_loss(model(x), y, loss_kind).item())
        assert abs(actual_loss - pres.loss_after) < 1e-6

    # Verify exact parameter restoration on forced rejection.
    m_rej = GrowableMLP(4, (6, 6), 1, activation="selu", seed=3)
    x = torch.randn(32, 4, generator=gen)
    y = torch.randn(32, 1, generator=gen)
    orig = [p.detach().clone() for p in m_rej.parameters()]
    kres = krylov_functional_projection(m_rej, x, y, loss_kind="mse", k_max=3, c_min=1.0)
    pres_rej = apply_certified_pullback_step(
        m_rej, x, y, kres, loss_kind="mse", step_scale=1e5, max_backtracks=0
    )
    assert not pres_rej.accepted
    assert pres_rej.eta_applied == 0.0
    for p, p0 in zip(m_rej.parameters(), orig):
        assert torch.equal(p.detach(), p0)


def test_rademacher_jacobi_probe_unbiased_and_pcgls_growth_safe() -> None:
    """Verify Rademacher VJP probe matches diag(J^T J) and PCGLS preserves orthogonality across growth."""
    gen = torch.Generator().manual_seed(55)
    x = torch.randn(32, 4, generator=gen)
    y = torch.randn(32, 1, generator=gen)
    model = GrowableMLP(4, (4, 4), 1, activation="selu", seed=0)
    model.eval()
    params = tuple(p for p in model.parameters() if p.requires_grad)
    m = float(x.shape[0])

    # Exact diag(J^T J) via explicit per-sample gradients on this tiny test network.
    out = model(x)
    exact_diag = [torch.zeros_like(p) for p in params]
    for i in range(x.shape[0]):
        g_i = torch.autograd.grad(out[i, 0], params, retain_graph=True)
        for acc, g in zip(exact_diag, g_i):
            acc.add_(g.detach() ** 2 / m)

    # Monte Carlo average of (J^T xi)^2 over 256 Rademacher probes.
    precond = JacobiPreconditioner(mode="jacobi_diag", seed=0)
    mc_diag = [torch.zeros_like(p) for p in params]
    n_mc = 256
    for idx in range(n_mc):
        xi = precond.sample_rademacher(out)
        h = torch.autograd.grad(
            out, params, grad_outputs=xi / m, retain_graph=(idx < n_mc - 1)
        )
        for acc, g in zip(mc_diag, h):
            acc.add_(g.detach() ** 2 / float(n_mc))

    exact_total = sum(float(t.sum().item()) for t in exact_diag)
    mc_total = sum(float(t.sum().item()) for t in mc_diag)
    assert abs(mc_total - exact_total) / max(exact_total, 1e-8) < 0.15

    # Verify PCGLS monotonicity, orthonormal basis, and seamless handling of expand_layer().
    kr1 = krylov_functional_projection(
        model, x, y, loss_kind="mse", k_max=4, k_min=4, c_min=1.0, damping=0.0, preconditioner=precond
    )
    assert kr1.cos2 > 0.0
    for prev, curr in zip(kr1.cos2_history[:-1], kr1.cos2_history[1:]):
        assert curr >= prev - 1e-5
    r_norm = max(1e-8, float(hilbert_sq_norm(kr1.residual).sqrt().item()))
    for j in range(kr1.basis.shape[0]):
        assert abs(float(hilbert_inner(kr1.unexplained, kr1.basis[j]).item())) / r_norm < 1e-5

    # Expand model width and run PCGLS again with the SAME preconditioner instance.
    model.expand_layer(0, torch.randn(2, 4, generator=gen))
    kr2 = krylov_functional_projection(
        model, x, y, loss_kind="mse", k_max=4, c_min=0.95, damping=1e-2, preconditioner=precond
    )
    pres2 = apply_certified_pullback_step(model, x, y, kr2, loss_kind="mse")
    assert pres2.accepted
    assert pres2.bound_satisfied


def test_adaptive_lm_damping_maintains_high_acceptance_and_descent() -> None:
    """LM adaptive damping must prevent pullback rejection loops and strictly reduce loss."""
    gen = torch.Generator().manual_seed(61)
    x = torch.randn(128, 4, generator=gen)
    y = torch.sin(1.5 * x[:, :1]) + 0.3 * torch.sin(x[:, 0:1] * x[:, 2:3])
    model = GrowableMLP(4, (12, 12), 1, activation="selu", seed=0)
    precond = JacobiPreconditioner(mode="jacobi_diag", seed=0)
    lm = AdaptiveDampingState(damping=1e-3)

    with torch.no_grad():
        loss_init = float(functional_loss(model(x), y, "mse").item())

    accepted = 0
    for _ in range(30):
        _, pres = step_certified_pcgls(
            model, x, y, "mse", k_max=6, damping_state=lm, preconditioner=precond
        )
        assert pres.bound_satisfied
        if pres.accepted:
            accepted += 1

    with torch.no_grad():
        loss_final = float(functional_loss(model(x), y, "mse").item())

    assert accepted / 30.0 >= 0.90
    assert loss_final < 0.25 * loss_init

    # Regression check: increasing LM damping must genuinely contract ||eta_func * u||
    # rather than exploding eta_func = <r, g> / (L_s ||g||^2).
    k_lo = krylov_functional_projection(
        model, x, y, "mse", k_max=5, damping=1e-3, preconditioner=precond, update_preconditioner=False
    )
    k_hi = krylov_functional_projection(
        model, x, y, "mse", k_max=5, damping=100.0, preconditioner=precond, update_preconditioner=False
    )
    eta_lo = k_lo.dot_rg / (k_lo.g_sq_norm + k_lo.damping_quad)
    eta_hi = k_hi.dot_rg / (k_hi.g_sq_norm + k_hi.damping_quad)
    assert abs(eta_lo - 1.0) < 1e-3
    assert abs(eta_hi - 1.0) < 1e-3
    step_lo = eta_lo * (k_lo.u_sq_norm ** 0.5)
    step_hi = eta_hi * (k_hi.u_sq_norm ** 0.5)
    assert step_hi < 0.1 * step_lo
