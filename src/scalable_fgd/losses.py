"""Empirical Hilbert-space losses, functional gradients, and inner products.

Convention (consistent with the adjoint J^T r = grad_theta L):
- Empirical Hilbert inner product on a batch of m samples:
    <a, b>_B = (1 / m) * sum_{i=1}^m <a_i, b_i>_{R^c}
- Mean-MSE:
    L(f) = (1 / (2m)) * ||f - y||_F^2,   r = f - y,   L_s = 1.0,   mu = 1.0
- Mean Softmax Cross-Entropy (targets y are one-hot or class indices):
    L(f) = (1 / m) * sum_i CE(f_i, y_i), r = softmax(f) - y_onehot, L_s = 0.5
"""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn.functional as F

LossKind = Literal["mse", "cross_entropy"]


def smoothness_constant(loss_kind: LossKind) -> float:
    """Exact L_s smoothness constant in the empirical Hilbert space H_B."""
    if loss_kind == "mse":
        return 1.0
    if loss_kind == "cross_entropy":
        return 0.5
    raise ValueError(f"Unsupported loss_kind: {loss_kind!r}")


def hilbert_inner(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Empirical Hilbert inner product <a, b>_B = (1/m) * sum(a * b)."""
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch in hilbert_inner: {a.shape} vs {b.shape}")
    m = max(1, int(a.shape[0]))
    return (a * b).sum() / float(m)


def hilbert_sq_norm(a: torch.Tensor) -> torch.Tensor:
    """Squared empirical Hilbert norm ||a||_B^2 = <a, a>_B."""
    return hilbert_inner(a, a)


def hilbert_norm(a: torch.Tensor) -> float:
    """Empirical Hilbert norm ||a||_B."""
    val = float(hilbert_sq_norm(a).item())
    return math.sqrt(max(val, 0.0))


def _targets_to_onehot(outputs: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    if y.ndim == 1 or (y.ndim == 2 and y.shape[1] == 1 and outputs.shape[1] > 1):
        indices = y.reshape(-1).long()
        return F.one_hot(indices, num_classes=outputs.shape[1]).to(dtype=outputs.dtype)
    return y.to(dtype=outputs.dtype)


def functional_loss(
    outputs: torch.Tensor,
    y: torch.Tensor,
    loss_kind: LossKind = "mse",
) -> torch.Tensor:
    """Scalar mean functional loss L_B(f) matching functional_gradient."""
    m = max(1, int(outputs.shape[0]))
    if loss_kind == "mse":
        diff = outputs - y.to(dtype=outputs.dtype)
        return 0.5 * (diff * diff).sum() / float(m)
    if loss_kind == "cross_entropy":
        log_probs = F.log_softmax(outputs, dim=-1)
        onehot = _targets_to_onehot(outputs, y)
        return -(onehot * log_probs).sum() / float(m)
    raise ValueError(f"Unsupported loss_kind: {loss_kind!r}")


def functional_gradient(
    outputs: torch.Tensor,
    y: torch.Tensor,
    loss_kind: LossKind = "mse",
) -> torch.Tensor:
    """Riesz functional gradient r = grad_f L_B(f) in H_B.

    Satisfies D L_B(f; h) = <r, h>_B = (1/m) sum_i <r_i, h_i>.
    """
    if loss_kind == "mse":
        return outputs - y.to(dtype=outputs.dtype)
    if loss_kind == "cross_entropy":
        probs = F.softmax(outputs, dim=-1)
        onehot = _targets_to_onehot(outputs, y)
        return probs - onehot
    raise ValueError(f"Unsupported loss_kind: {loss_kind!r}")


def batch_accuracy(
    outputs: torch.Tensor,
    y: torch.Tensor,
    *,
    loss_kind: LossKind = "mse",
    regression_tolerance: float = 0.1,
) -> float:
    """Classification argmax accuracy or smooth_sin regression tolerance accuracy."""
    if loss_kind == "cross_entropy" or outputs.shape[-1] > 1:
        preds = outputs.argmax(dim=-1)
        if y.ndim == 1:
            labels = y.long()
        else:
            labels = y.argmax(dim=-1)
        return float((preds == labels).float().mean().item())
    err = (outputs - y.to(dtype=outputs.dtype)).abs()
    return float((err <= regression_tolerance).float().mean().item())
