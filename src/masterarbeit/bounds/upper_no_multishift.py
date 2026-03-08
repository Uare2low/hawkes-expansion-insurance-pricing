from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from masterarbeit.hawkes.types import ExpHawkesParams
from masterarbeit.models.marks import MarkModel
from .config import NoMultiShiftBoundsConfig

FType = Callable[[np.ndarray], np.ndarray]
GType = Callable[[np.ndarray, np.ndarray], np.ndarray]
HType = Callable[[float], float]


@dataclass(frozen=True)
class UpperNoMultiShiftResult:
    estimate: float
    per_p: list[float]  # contributions for p=1..P_max
    c_tilde: float


def _phi_norms_for_exp_kernel(alpha: float, beta: float) -> tuple[float, float]:
    """
    For phi(t) = alpha * exp(-beta t):
      ||phi||_inf = alpha
      ||phi||_1   = alpha / beta
    """
    if alpha < 0 or beta <= 0:
        raise ValueError("Require alpha >= 0 and beta > 0")
    return float(alpha / beta), float(alpha)


def _compute_C1_C2(T: float, l1: float) -> tuple[float, float]:
    if not (0 <= l1 < 1):
        raise ValueError("Need ||phi||_1 < 1")
    factor = 1.0 + (l1 / (1.0 - l1))  # = 1/(1-l1)
    C1 = float(T * (factor**3))
    C2 = float((T**2) * (factor**2))
    return C1, C2


def estimate_upper_bound_no_multishift(
    *,
    T: float,
    mu: float,
    hawkes_params: ExpHawkesParams,
    mark_model: MarkModel,
    f: FType,
    g: GType,
    h: HType,
    cfg: NoMultiShiftBoundsConfig,
    rng: np.random.Generator,
) -> UpperNoMultiShiftResult:
    r"""
    Upper bound "without multi-shifted Hawkes process":

      Define
        C1 := T( 1 + ||phi||_1/(1-||phi||_1) )^3
        C2 := T^2( 1 + ||phi||_1/(1-||phi||_1) )^2
        c_tilde := mu*C1 + mu^2*C2

      Then (as in your latex):
        E[K_T h(L_T)] <= sum_{p=1}^\infty ( (c_tilde/p^2) ∧ 1 ) *
          E[ sum_{i=1}^p g(eta_i,vartheta_i) * h( sum_{i=1}^p f(eta_i) ) ].

    Numerics:
      - truncate at p=1..P_max
      - MC for each p with M_samples samples

    Note:
      In your latex there is no discount and no U-times in the upper bound.
      We follow that exactly: sums are plain sums over i=1..p.
    """
    if T <= 0:
        raise ValueError("T must be > 0")
    if mu < 0:
        raise ValueError("mu must be >= 0")

    l1, _linf = _phi_norms_for_exp_kernel(hawkes_params.alpha, hawkes_params.beta)
    if not (l1 < 1.0):
        raise ValueError("Need ||phi||_1 < 1 (alpha/beta < 1)")

    C1, C2 = _compute_C1_C2(T, l1)
    c_tilde = float(mu * C1 + (mu**2) * C2)

    per_p: list[float] = []

    for p in range(1, cfg.P_max + 1):
        # FIX: w = min(1, c_tilde / p^2)
        w_raw = c_tilde / float(p * p)
        w = 1.0 if w_raw > 1.0 else w_raw

        acc = 0.0
        for _ in range(cfg.M_samples):
            eta, vartheta = mark_model.sample(p, rng=rng)
            g_sum = float(np.sum(g(eta, vartheta)))
            f_sum = float(np.sum(f(eta)))
            acc += g_sum * float(h(f_sum))

        term = w * (acc / cfg.M_samples)
        per_p.append(float(term))

    estimate = float(np.sum(per_p))
    return UpperNoMultiShiftResult(estimate=estimate, per_p=per_p, c_tilde=c_tilde)
