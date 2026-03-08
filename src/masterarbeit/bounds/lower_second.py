from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from masterarbeit.hawkes.types import ExpHawkesParams
from masterarbeit.hawkes.kernels import phi_exp
from masterarbeit.models.marks import MarkModel
from .simplex import sample_ordered_times_desc, simplex_volume
from .config import LowerBoundSecondConfig


FType = Callable[[np.ndarray], np.ndarray]
GType = Callable[[np.ndarray, np.ndarray], np.ndarray]
HType = Callable[[float], float]


@dataclass(frozen=True)
class LowerBoundSecondResult:
    estimate: float
    per_n: list[float]  # contribution of each n=1..N_max


def _single_integrand_sample_with_poisson(
    *,
    v_desc: np.ndarray,          # shape (n,), v1>=...>=vn
    T: float,
    kappa: float,
    mu: float,
    hawkes_params: ExpHawkesParams,
    mark_model: MarkModel,
    f: FType,
    g: GType,
    h: HType,
    rng: np.random.Generator,
) -> float:
    """
    One Monte-Carlo sample of the integrand for fixed (v1,...,vn),
    INCLUDING the Poisson baseline part inside alpha_n.

    Returns:
      e^{-kappa(T-v1)} * prod_{i=2..n} phi(v_{i-1}-v_i)
      * g(bar_eta1, bar_vartheta1)
      * h( sum_{k=1}^n e^{-kappa(T-vk)} f(bar_eta_k)
           + sum_{i=1}^p e^{-kappa(T-U_i^p)} f(eta_i) )

    where:
      p ~ Poisson(mu*T)
      U^p are sorted Uniform(0,T) times (flat Dirichlet / order stats)
      eta_i are i.i.d. baseline marks (we use same mark_model and ignore vartheta).
    """
    n = int(v_desc.size)
    v1 = float(v_desc[0])

    # Outer prefactor for this simplex point
    pref = float(np.exp(-kappa * (T - v1)))

    if n >= 2:
        deltas = v_desc[:-1] - v_desc[1:]
        prod_phi = 1.0
        for d in deltas:
            prod_phi *= phi_exp(float(d), hawkes_params.alpha, hawkes_params.beta)
        pref *= prod_phi

    # Enforced marks (bar_eta_k, bar_vartheta_k) for k=1..n
    bar_eta, bar_vartheta = mark_model.sample(n, rng=rng)

    g1 = float(g(bar_eta[:1], bar_vartheta[:1])[0])
    disc_v = np.exp(-kappa * (T - v_desc))
    enforced_sum = float(np.sum(disc_v * f(bar_eta)))

    # Poisson baseline part
    lam = float(mu * T)
    p = int(rng.poisson(lam=lam)) if lam > 0 else 0

    baseline_sum = 0.0
    if p > 0:
        # baseline times U_1^p >= ... >= U_p^p in (0,T)
        u_desc = sample_ordered_times_desc(n=p, T=T, rng=rng)

        # baseline marks eta_i (we ignore vartheta)
        eta_p, _ = mark_model.sample(p, rng=rng)

        disc_u = np.exp(-kappa * (T - u_desc))
        baseline_sum = float(np.sum(disc_u * f(eta_p)))

    total = enforced_sum + baseline_sum
    return pref * g1 * float(h(total))


def estimate_lower_bound_second(
    *,
    T: float,
    kappa: float,
    mu: float,
    hawkes_params: ExpHawkesParams,
    mark_model: MarkModel,
    f: FType,
    g: GType,
    h: HType,
    cfg: LowerBoundSecondConfig,
    rng: np.random.Generator,
) -> LowerBoundSecondResult:
    """
    Monte-Carlo approximation of the second lower bound (non-decreasing h).

    Key point:
      The definition of alpha_n includes a Poisson mixture over p.
      Instead of summing over p=0..∞, we sample p ~ Poisson(mu*T) directly.
      This is exactly equivalent.

    Then we proceed like in lower bound 1:
      For each n=1..N_max:
        integral over v-simplex ≈ volume * average over uniform simplex samples
        with inner expectation approximated by M_marks samples.
      Multiply by mu outside.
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
                acc += _single_integrand_sample_with_poisson(
                    v_desc=v_desc,
                    T=T,
                    kappa=kappa,
                    mu=mu,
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
    return LowerBoundSecondResult(estimate=estimate, per_n=per_n)
