"""Scalable O(P) Krylov-Pullback Functional Gradient Descent & Growth (v2).

Standalone package isolated from v1 (`fgdlib` / `stable_tiny`) with zero
external GroMo dependencies and zero Jacobian/Gram materialization.
"""

from scalable_fgd.growth import (
    ExpansionCandidateScore,
    FunctionalUStatResult,
    UStatResult,
    evaluate_functional_residual_u_stat,
    evaluate_omnibus_layer_u_stat,
    evaluate_population_u_stat,
    propose_incoming_direction,
    score_orthogonal_expansion,
)
from scalable_fgd.krylov import (
    JacobiPreconditioner,
    KrylovResult,
    krylov_functional_projection,
)
from scalable_fgd.losses import (
    functional_gradient,
    functional_loss,
    hilbert_inner,
    hilbert_norm,
    hilbert_sq_norm,
    smoothness_constant,
)
from scalable_fgd.models import GrowableConvNet, GrowableMLP, count_parameters
from scalable_fgd.pullback import (
    AdaptiveDampingState,
    PullbackStepResult,
    apply_certified_pullback_step,
    step_certified_pcgls,
)

__all__ = [
    "AdaptiveDampingState",
    "ExpansionCandidateScore",
    "FunctionalUStatResult",
    "GrowableConvNet",
    "GrowableMLP",
    "JacobiPreconditioner",
    "KrylovResult",
    "PullbackStepResult",
    "UStatResult",
    "apply_certified_pullback_step",
    "count_parameters",
    "evaluate_functional_residual_u_stat",
    "evaluate_omnibus_layer_u_stat",
    "evaluate_population_u_stat",
    "functional_gradient",
    "functional_loss",
    "hilbert_inner",
    "hilbert_norm",
    "hilbert_sq_norm",
    "krylov_functional_projection",
    "propose_incoming_direction",
    "score_orthogonal_expansion",
    "smoothness_constant",
    "step_certified_pcgls",
]
