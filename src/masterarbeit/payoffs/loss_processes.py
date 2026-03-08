from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
import numpy as np


FType = Callable[[np.ndarray], np.ndarray]
GType = Callable[[np.ndarray, np.ndarray], np.ndarray]


@dataclass(frozen=True)
class LossProcessParams:
    """Parameters for L_t and K_t (discounted sums)."""
    kappa: float

    def __post_init__(self) -> None:
        if self.kappa < 0:
            raise ValueError("kappa must be >= 0")


def compute_LK_at_T(
    *,
    T: float,
    jump_times: np.ndarray,
    eta: np.ndarray,
    vartheta: np.ndarray,
    params: LossProcessParams,
    f: FType,
    g: GType,
) -> tuple[float, float]:
    """
    Compute (L_T, K_T) for:
      L_T = sum_{i=1}^{H_T} exp(-kappa*(T - tau_i)) * f(eta_i)
      K_T = sum_{i=1}^{H_T} exp(-kappa*(T - tau_i)) * g(eta_i, vartheta_i)

    Assumes jump_times are in (0, T] and strictly increasing (as produced by simulator).
    """
    if T <= 0:
        raise ValueError("T must be > 0")

    n = int(jump_times.size)
    if eta.size != n or vartheta.size != n:
        raise ValueError("eta and vartheta must have same length as jump_times")

    if n == 0:
        return 0.0, 0.0

    if np.any(jump_times <= 0.0) or np.any(jump_times > T):
        raise ValueError("jump_times must be in (0, T]")

    kappa = float(params.kappa)
    weights = np.exp(-kappa * (T - jump_times))

    L_vals = f(eta)
    K_vals = g(eta, vartheta)

    # Basic sanity: functions should return arrays of same shape
    if L_vals.shape != eta.shape:
        raise ValueError("f(eta) must return array of same shape as eta")
    if K_vals.shape != eta.shape:
        raise ValueError("g(eta, vartheta) must return array of same shape as eta")

    L_T = float(np.sum(weights * L_vals))
    K_T = float(np.sum(weights * K_vals))
    return L_T, K_T
