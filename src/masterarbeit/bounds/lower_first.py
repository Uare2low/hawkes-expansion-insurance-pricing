from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from masterarbeit.hawkes.types import ExpHawkesParams
from masterarbeit.hawkes.kernels import phi_exp
from masterarbeit.models.marks import MarkModel
from .simplex import sample_ordered_times_desc, simplex_volume
from .config import LowerBoundFirstConfig


FType = Callable[[np.ndarray], np.ndarray]
GType = Callable[[np.ndarray, np.ndarray], np.ndarray]
HType = Callable[[float], float]


@dataclass(frozen=True)
class LowerBoundFirstResult:
    estimate: float
    per_n: list[float]  # contribution of each n=1..N_max


def _single_integrand_sample(
    *,
    v_desc: np.ndarray,          # shape (n,), v1>=...>=vn
    T: float,
    kappa: float,
    hawkes_params: ExpHawkesParams,
    mark_model: MarkModel,
    f: FType,
    g: GType,
    h: HType,
    rng: np.random.Generator,
) -> float:
    """
    One Monte-Carlo sample of the integrand for a fixed (v1,...,vn),
    with a single set of marks (eta_k, vartheta_k).

    Returns:
      e^{-kappa(T-v1)} * prod_{i=2..n} phi(v_{i-1}-v_i) * g(eta1,vartheta1) * h(sum_k e^{-kappa(T-vk)} f(etak))
    """
    n = int(v_desc.size)
    v1 = float(v_desc[0])

    disc_f = np.exp(-kappa * (T - v_desc))
    pref = float(np.exp(-kappa * (T - v1)))

    if n >= 2:
        deltas = v_desc[:-1] - v_desc[1:]
        prod_phi = 1.0
        for d in deltas:
            prod_phi *= phi_exp(float(d), hawkes_params.alpha, hawkes_params.beta)
        pref *= prod_phi

    eta, vartheta = mark_model.sample(n, rng=rng)
    g1 = float(g(eta[:1], vartheta[:1])[0])
    sum_f = float(np.sum(disc_f * f(eta)))

    return pref * g1 * float(h(sum_f))


def estimate_lower_bound_first(
    *,
    T: float,
    kappa: float,
    mu: float,
    hawkes_params: ExpHawkesParams,
    mark_model: MarkModel,
    f: FType,
    g: GType,
    h: HType,
    cfg: LowerBoundFirstConfig,
    rng: np.random.Generator,
) -> LowerBoundFirstResult:
    """
    Monte-Carlo approximation of the first lower bound (non-decreasing h).

    Implementation:
      For each n=1..N_max:
        - sample M_v time vectors uniformly on simplex
        - for each time vector, average over M_marks mark samples
        - multiply by simplex volume
      Then multiply the sum by mu.
    """
    if T <= 0:
        raise ValueError("T must be > 0")
    if kappa < 0:
        raise ValueError("kappa must be >= 0")
    if mu < 0:
        raise ValueError("mu must be >= 0")

    per_n: list[float] = []

    for n in range(1, cfg.N_max + 1):
        vol = simplex_volume(T, n)
        time_samples = np.empty(cfg.M_v, dtype=float)

        for m in range(cfg.M_v):
            v_desc = sample_ordered_times_desc(n=n, T=T, rng=rng)

            acc = 0.0
            for _ in range(cfg.M_marks):
                acc += _single_integrand_sample(
                    v_desc=v_desc,
                    T=T,
                    kappa=kappa,
                    hawkes_params=hawkes_params,
                    mark_model=mark_model,
                    f=f,
                    g=g,
                    h=h,
                    rng=rng,
                )
            time_samples[m] = acc / cfg.M_marks

        integral_est = vol * float(np.mean(time_samples))
        per_n.append(mu * integral_est)

    estimate = float(np.sum(per_n))
    return LowerBoundFirstResult(estimate=estimate, per_n=per_n)
