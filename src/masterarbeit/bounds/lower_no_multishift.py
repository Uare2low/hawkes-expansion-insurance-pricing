from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import math

from masterarbeit.models.marks import MarkModel
from .simplex import sample_ordered_times_desc
from .config import NoMultiShiftBoundsConfig

FType = Callable[[np.ndarray], np.ndarray]
GType = Callable[[np.ndarray, np.ndarray], np.ndarray]
HType = Callable[[float], float]


@dataclass(frozen=True)
class LowerNoMultiShiftResult:
    estimate: float
    per_p: list[float]  # contributions for p=1..P_max


def estimate_lower_bound_no_multishift(
    *,
    T: float,
    kappa: float,
    mu: float,
    mark_model: MarkModel,
    f: FType,
    g: GType,
    h: HType,
    cfg: NoMultiShiftBoundsConfig,
    rng: np.random.Generator,
) -> LowerNoMultiShiftResult:
    r"""
    Lower bound without multi-shifted Hawkes process:

      E[K_T h(L_T)] >= sum_{p=1}^\infty e^{-mu T} (muT)^p/p! *
        E[ sum_{i=1}^p e^{-kappa(T-U_i^p)} g(eta_i, vartheta_i)
           * h( sum_{i=1}^p e^{-kappa(T-U_i^p)} f(eta_i) )
         ].

    For each p>=1, (U_1^p,...,U_p^p) has flat Dirichlet distribution on
    Delta^p = {0 < u_p < ... < u_1 < T}, which is equivalent to sorting p i.i.d.
    Uniform(0,T) draws.

    Numerics:
      - Truncate p-sum at P_max.
      - Monte-Carlo with M_samples samples per p-term.

    Important implementation detail:
      We compute Poisson weights w_p = e^{-lambda} lambda^p / p! via stable recursion
      to avoid factorial overflow:
        w_0 = exp(-lambda)
        w_p = w_{p-1} * lambda / p
      with lambda = mu*T.
    """
    if T <= 0:
        raise ValueError("T must be > 0")
    if kappa < 0:
        raise ValueError("kappa must be >= 0")
    if mu < 0:
        raise ValueError("mu must be >= 0")

    lam = float(mu * T)

    per_p: list[float] = []

    # Poisson recursion
    w_prev = math.exp(-lam)  # w_0

    for p in range(1, cfg.P_max + 1):
        # w_p = w_{p-1} * lam / p
        w_p = w_prev * (lam / float(p)) if lam > 0 else 0.0
        w_prev = w_p

        # MC estimate for this p-term
        acc = 0.0
        for _ in range(cfg.M_samples):
            # Dirichlet-flat simplex times (order stats): U_1 >= ... >= U_p
            u_desc = sample_ordered_times_desc(n=p, T=T, rng=rng)

            # marks (eta_i, vartheta_i)
            eta, vartheta = mark_model.sample(p, rng=rng)

            disc = np.exp(-kappa * (T - u_desc))  # shape (p,)
            L_part = float(np.sum(disc * f(eta)))

            g_vals = g(eta, vartheta)
            K_part = float(np.sum(disc * g_vals))

            acc += K_part * float(h(L_part))

        per_p.append(float(w_p * (acc / cfg.M_samples)))

    estimate = float(np.sum(per_p))
    return LowerNoMultiShiftResult(estimate=estimate, per_p=per_p)
