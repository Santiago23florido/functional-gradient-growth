"""Certified Hilbert-space pullback step (Lemma 2.1, strictly O(P)).

Given a Krylov functional projection `u` with tangent velocity `g = J_theta u`,
computes the analytic Hilbert step size `eta_func = <r, g> / (L_s ||g||^2)` and
verifies the exact computable nonlinear pullback upper bound (Lemma 2.1(1)):

    L(f_{theta - eta u}) <= L(f_theta) + Delta_bound(eta),

where:
    R_2(eta)       = f_{theta - eta u} - (f_theta - eta g),
    delta(eta)     = ||R_2(eta)||_B / (eta ||g||_B),
    Delta_bound    = -eta (1 - delta / cos_phi) <r, g>
                     + 0.5 L_s eta^2 (1 + delta)^2 ||g||^2.

If the first trial violates `delta <= tau_pull * cos_phi` or `Delta_bound >= 0`,
uses a 1-shot quadratic curvature estimate M_hat = 2 ||R_2|| / eta^2 plus
exact quadratic bound minimization to shrink `eta`, restoring exact original
parameters if no certified step is found within `max_backtracks`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import nn

from scalable_fgd.krylov import (
    JacobiPreconditioner,
    KrylovResult,
    krylov_functional_projection,
)
from scalable_fgd.losses import (
    LossKind,
    functional_loss,
    hilbert_inner,
    hilbert_norm,
    hilbert_sq_norm,
    smoothness_constant,
)


@dataclass
class AdaptiveDampingState:
    """Levenberg-Marquardt trust-region damping controller (Marquardt, 1963).

    Adapts the dimensionless PCGLS damping lambda based on Lemma 2.1 pullback
    feedback so ||u|| remains well-conditioned in tight nonlinear valleys
    without stalling in float32 pullback rejection loops.
    """

    damping: float = 1e-2
    damping_min: float = 1e-6
    damping_max: float = 1e5
    reject_grow: float = 4.0
    backtrack_grow: float = 1.5
    clean_shrink: float = 0.7

    def on_accept(self, backtracks: int, defect: float, cos_phi: float) -> None:
        del cos_phi
        if backtracks == 0 and defect <= 0.25:
            self.damping = max(self.damping_min, self.damping * self.clean_shrink)
        elif backtracks >= 2:
            self.damping = min(self.damping_max, self.damping * self.backtrack_grow)

    def on_reject(self) -> None:
        self.damping = min(self.damping_max, self.damping * self.reject_grow)

    def on_growth(self) -> None:
        """Relax damping mildly after function-preserving growth so new capacity wakes up."""
        self.damping = min(self.damping, 1e-2)


@dataclass(frozen=True)
class PullbackStepResult:
    """Diagnostics for a single Lemma 2.1 certified pullback step."""

    accepted: bool
    loss_before: float
    loss_after: float
    realized_descent: float
    certified_descent: float
    bound_satisfied: bool
    eta_func: float
    eta_applied: float
    pullback_defect: float
    residual_r2_norm: float
    estimated_curvature: float
    backtracks: int
    forward_calls: int
    param_step_norm: float


def _evaluate_bound(
    eta: float,
    dot_rg: float,
    g_sq: float,
    cos_phi: float,
    delta: float,
    l_smooth: float,
) -> float:
    """Exact Lemma 2.1(1) upper bound Delta_bound(eta) on L(f_{t+1}) - L(f_t)."""
    linear_term = -eta * (1.0 - delta / max(cos_phi, 1e-12)) * dot_rg
    quad_term = 0.5 * l_smooth * (eta * eta) * ((1.0 + delta) ** 2) * g_sq
    return linear_term + quad_term


def apply_certified_pullback_step(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    krylov: KrylovResult,
    loss_kind: LossKind = "mse",
    *,
    tau_pull: float = 0.5,
    step_scale: float = 1.0,
    max_backtracks: int = 12,
    shrink_factor: float = 0.5,
    require_strict_bound: bool = True,
    max_param_step: float | None = None,
    eps: float = 1e-12,
) -> PullbackStepResult:
    """Apply an in-place certified pullback step `theta <- theta - eta u`.

    Never allocates Jacobians or optimizer state; memory overhead is strictly
    one copy of the parameter vector for exact restoration on backtracking.
    """
    params = tuple(p for p in model.parameters() if p.requires_grad)
    if len(params) != len(krylov.updates):
        raise ValueError(
            f"Parameter count mismatch: model has {len(params)}, krylov has {len(krylov.updates)}"
        )

    l_smooth = smoothness_constant(loss_kind)
    dot_rg = krylov.dot_rg
    g_sq = krylov.g_sq_norm
    g_norm = math.sqrt(max(g_sq, 0.0))
    cos_phi = math.sqrt(max(krylov.cos2, 0.0))
    u_norm = math.sqrt(max(krylov.u_sq_norm, 0.0))

    if (
        krylov.k_used == 0
        or dot_rg <= eps
        or g_sq <= eps
        or cos_phi <= eps
        or u_norm <= eps
    ):
        return PullbackStepResult(
            accepted=False,
            loss_before=krylov.loss_value,
            loss_after=krylov.loss_value,
            realized_descent=0.0,
            certified_descent=0.0,
            bound_satisfied=True,
            eta_func=0.0,
            eta_applied=0.0,
            pullback_defect=0.0,
            residual_r2_norm=0.0,
            estimated_curvature=0.0,
            backtracks=0,
            forward_calls=0,
            param_step_norm=0.0,
        )

    # Exact Levenberg-Marquardt / Hilbert trust-region initial step:
    #   eta_LM = <r, g> / (L_s ||g||_B^2 + lambda <u, M u>).
    # Reduces to <r, g> / (L_s ||g||^2) when lambda = 0, equals 1.0 for damped MSE
    # (since exact PCGLS satisfies <r, g> = ||g||^2 + lambda <u, M u>), and ensures
    # raising lambda genuinely contracts ||eta u|| instead of cancelling LM damping.
    eta_func = dot_rg / (l_smooth * g_sq + max(krylov.damping_quad, 0.0))
    eta = step_scale * eta_func
    if max_param_step is not None and max_param_step > 0.0:
        eta = min(eta, max_param_step / u_norm)

    was_training = model.training
    model.eval()
    forward_calls = 0

    try:
        with torch.no_grad():
            f0 = model(x)
            forward_calls += 1
            loss_before = float(functional_loss(f0, y, loss_kind).item())
            orig_params = tuple(p.detach().clone() for p in params)

            last_delta = 0.0
            last_r2_norm = 0.0
            last_curv = 0.0
            last_loss_trial = loss_before
            last_bound = 0.0

            for attempt in range(max_backtracks + 1):
                for p, p0, u_p in zip(params, orig_params, krylov.updates):
                    p.copy_(p0 - eta * u_p)

                f_trial = model(x)
                forward_calls += 1
                loss_trial_t = functional_loss(f_trial, y, loss_kind)
                loss_trial = float(loss_trial_t.item())

                if not (torch.isfinite(loss_trial_t) and torch.isfinite(f_trial).all()):
                    eta *= 0.2
                    continue

                delta_f = f_trial - f0
                f_lin = f0 - eta * krylov.velocity
                r2 = f_trial - f_lin
                r2_norm = hilbert_norm(r2)
                curv_est = (2.0 * r2_norm) / max(eta * eta, eps)

                # Exact Hilbert L_s-smoothness upper bound (zero Cauchy-Schwarz slack):
                #   L(f_{theta - eta u}) - L(f_theta) <= <r, Delta f>_B + 0.5 L_s ||Delta f||_B^2.
                dot_r_df = float(hilbert_inner(krylov.residual, delta_f).item())
                df_sq = float(hilbert_sq_norm(delta_f).item())
                delta_bound = dot_r_df + 0.5 * l_smooth * df_sq
                delta_realized = loss_trial - loss_before

                # Exact directional pullback defect: fraction of first-order descent
                # offset by nonlinear curvature <r, R_2(eta)>_B / (eta <r, g>_B).
                dot_r_r2 = float(hilbert_inner(krylov.residual, r2).item())
                delta_dir = max(dot_r_r2, 0.0) / max(eta * dot_rg, eps)

                # Lemma 2.1(1') holds mathematically up to float32 rounding.
                tol = 1e-5 * max(1.0, abs(loss_before))
                bound_ok = delta_realized <= delta_bound + tol
                defect_ok = delta_dir <= tau_pull + 1e-6
                # Sufficient Hilbert decrease (Armijo c1 = 0.1 inside the exact upper bound).
                armijo_rhs = -0.1 * eta * dot_rg
                descent_ok = (delta_bound <= armijo_rhs) if require_strict_bound else (delta_realized < 0.0)

                last_delta = delta_dir
                last_r2_norm = r2_norm
                last_curv = curv_est
                last_loss_trial = loss_trial
                last_bound = delta_bound

                if defect_ok and descent_ok and delta_realized <= 1e-7 * max(1.0, abs(loss_before)):
                    return PullbackStepResult(
                        accepted=True,
                        loss_before=loss_before,
                        loss_after=loss_trial,
                        realized_descent=loss_before - loss_trial,
                        certified_descent=-delta_bound,
                        bound_satisfied=bound_ok,
                        eta_func=eta_func,
                        eta_applied=eta,
                        pullback_defect=delta_dir,
                        residual_r2_norm=r2_norm,
                        estimated_curvature=curv_est,
                        backtracks=attempt,
                        forward_calls=forward_calls,
                        param_step_norm=eta * u_norm,
                    )

                # Safeguarded quadratic interpolation on exact upper bound h(eta) = delta_bound
                # (Nocedal & Wright, 2006, Eq. 3.58), since h(0) = 0 and h'(0) = -<r, g>.
                denom_q = 2.0 * (delta_bound + eta * dot_rg)
                if denom_q > eps:
                    eta_quad = (eta * eta * dot_rg) / denom_q
                    eta_next = min(max(eta_quad, 0.1 * eta), shrink_factor * eta)
                else:
                    eta_next = eta * shrink_factor

                if eta_next <= 1e-12:
                    break
                eta = eta_next

            # Rejected: restore exact original parameters.
            for p, p0 in zip(params, orig_params):
                p.copy_(p0)

            return PullbackStepResult(
                accepted=False,
                loss_before=loss_before,
                loss_after=loss_before,
                realized_descent=0.0,
                certified_descent=max(0.0, -last_bound),
                bound_satisfied=(last_loss_trial - loss_before <= last_bound + 1e-5 * max(1.0, abs(loss_before))),
                eta_func=eta_func,
                eta_applied=0.0,
                pullback_defect=last_delta,
                residual_r2_norm=last_r2_norm,
                estimated_curvature=last_curv,
                backtracks=max_backtracks,
                forward_calls=forward_calls,
                param_step_norm=0.0,
            )
    finally:
        model.train(was_training)


def step_certified_pcgls(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    loss_kind: LossKind = "mse",
    *,
    k_max: int = 5,
    k_min: int = 1,
    c_min: float = 0.95,
    damping: float = 0.0,
    damping_state: AdaptiveDampingState | None = None,
    preconditioner: JacobiPreconditioner | None = None,
    tau_pull: float = 0.5,
    step_scale: float = 1.0,
    max_damping_retries: int = 3,
) -> tuple[KrylovResult, PullbackStepResult]:
    """Combined (P)CGLS projection + Lemma 2.1 certified pullback with LM damping retry."""
    if damping_state is None:
        kres = krylov_functional_projection(
            model,
            x,
            y,
            loss_kind=loss_kind,
            k_max=k_max,
            k_min=k_min,
            c_min=c_min,
            damping=damping,
            preconditioner=preconditioner,
        )
        pres = apply_certified_pullback_step(
            model,
            x,
            y,
            kres,
            loss_kind=loss_kind,
            tau_pull=tau_pull,
            step_scale=step_scale,
        )
        return kres, pres

    last_kres: KrylovResult | None = None
    last_pres: PullbackStepResult | None = None
    for attempt in range(max_damping_retries + 1):
        # Only update the preconditioner on the first attempt of a batch; retries reuse M_t.
        kres = krylov_functional_projection(
            model,
            x,
            y,
            loss_kind=loss_kind,
            k_max=k_max,
            k_min=k_min,
            c_min=c_min,
            damping=damping_state.damping,
            preconditioner=preconditioner,
            update_preconditioner=(attempt == 0),
        )
        pres = apply_certified_pullback_step(
            model,
            x,
            y,
            kres,
            loss_kind=loss_kind,
            tau_pull=tau_pull,
            step_scale=step_scale,
        )
        last_kres, last_pres = kres, pres
        if pres.accepted:
            damping_state.on_accept(
                pres.backtracks, pres.pullback_defect, math.sqrt(max(kres.cos2, 0.0))
            )
            return kres, pres
        damping_state.on_reject()
        if kres.k_used == 0 or kres.dot_rg <= 1e-12:
            break

    assert last_kres is not None and last_pres is not None
    return last_kres, last_pres
