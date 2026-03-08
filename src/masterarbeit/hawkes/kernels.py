from __future__ import annotations

import math
from .types import ExpHawkesParams


def phi_exp(t: float, alpha: float, beta: float) -> float:
    """Exponential kernel phi(t) = alpha * exp(-beta * t) for t >= 0."""
    if t < 0:
        return 0.0
    return alpha * math.exp(-beta * t)


def l1_norm_exp(alpha: float, beta: float) -> float:
    """Integral from 0 to infinity of alpha*exp(-beta t) dt = alpha/beta."""
    return alpha / beta


def check_stability(params: ExpHawkesParams) -> None:
    """
    Raise if the standard stability condition is violated:
        ||phi||_1 = alpha/beta < 1
    """
    norm1 = l1_norm_exp(params.alpha, params.beta)
    if norm1 >= 1.0:
        raise ValueError(
            f"Unstable Hawkes parameters: alpha/beta = {norm1:.6g} >= 1. "
            "Choose alpha/beta < 1 for a stable (non-explosive) process."
        )
