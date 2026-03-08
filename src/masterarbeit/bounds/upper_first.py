#It is the Code for the third upper Bound of my thesis, but it is called upperfirst, since i reused the code of the first and second lower 
#bound for the first and second upper bound
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from masterarbeit.hawkes.types import ExpHawkesParams
from masterarbeit.hawkes.kernels import phi_exp
from masterarbeit.models.marks import MarkModel
from .simplex import sample_ordered_times_desc, simplex_volume
from .config import UpperBoundFirstConfig


FType = Callable[[np.ndarray], np.ndarray]
GType = Callable[[np.ndarray, np.ndarray], np.ndarray]
HType = Callable[[float], float]


@dataclass(frozen=True)
class UpperBoundFirstResult:
    estimate: float
    per_n: list[float]  # contribution for each n=1..N_max


def _phi_norms_for_exp_kernel(alpha: float, beta: float) -> tuple[float, float]:
    """
    For phi(t) = alpha * exp(-beta t):
      ||phi||_inf = alpha
      ||phi||_1   = alpha / beta
    """
    if alpha < 0 or beta <= 0:
        raise ValueError("Require alpha >= 0 and beta > 0")
    linf = float(alpha)
    l1 = float(alpha / beta)
    return l1, linf


def _compute_cn(
    *,
    n: int,
    T: float,
    mu: float,
    l1: float,
    linf: float,
) -> float:
    """
    C1 := T ( 1 + ||phi||_1/(1-||phi||_1) )^3
    C2 := T^2 ( 1 + ||phi||_1/(1-||phi||_1) )^2
    c_n := (mu + n||phi||_inf) C1 + (mu + n||phi||_inf)^2 C2
    """
    if not (0 <= l1 < 1):
        raise ValueError("Need ||phi||_1 < 1 for stability")
    factor = 1.0 + (l1 / (1.0 - l1))  # equals 1/(1-l1)
    C1 = float(T * (factor**3))
    C2 = float((T**2) * (factor**2))

    a = float(mu + n * linf)
    return float(a * C1 + (a**2) * C2)


def _single_outer_integrand_sample_upper(
    *,
    v_desc: np.ndarray,          # shape (n,), v1>=...>=vn
    n: int,
    T: float,
    kappa: float,
    mu: float,
    hawkes_params: ExpHawkesParams,
    mark_model: MarkModel,
    f: FType,
    g: GType,
    h: HType,
    cn: float,
    linf: float,
    P_max: int,
    rng: np.random.Generator,
) -> float:
    """
    One MC sample of:
      exp(-kappa(T-v1)) * prod_{i=2..n} phi(v_{i-1}-v_i) * beta_n(v)

    where beta_n(v) is approximated by truncating p-sum at P_max.
    """
    v1 = float(v_desc[0])

    # Outer factor exp(-kappa(T-v1))
    outer_pref = float(np.exp(-kappa * (T - v1)))

    # Kernel product
    if n >= 2:
        deltas = v_desc[:-1] - v_desc[1:]
        prod_phi = 1.0
        for d in deltas:
            prod_phi *= phi_exp(float(d), hawkes_params.alpha, hawkes_params.beta)
        outer_pref *= prod_phi

    # Enforced marks (bar_eta_k, bar_vartheta_k), k=1..n
    bar_eta, bar_vartheta = mark_model.sample(n, rng=rng)

    g1 = float(g(bar_eta[:1], bar_vartheta[:1])[0])

    # Enforced discounted sum in h: sum_{k=1}^n exp(-kappa(T-vk)) f(bar_eta_k)
    disc_v = np.exp(-kappa * (T - v_desc))
    enforced_sum = float(np.sum(disc_v * f(bar_eta)))

    # beta_n: term0 + sum_{p>=1} (cn/p^2 ∧ 1) * E[h(enforced + sum_{i=1}^p f(eta_i))]
    # We approximate the expectation by sampling inside this function call.
    exp_term0 = float(np.exp(-T * (mu + n * linf)))
    beta_val = exp_term0 * g1 * float(h(enforced_sum))

    for p in range(1, P_max + 1):
        w = cn / float(p * p)
        if w > 1.0:
            w = 1.0

        # baseline marks eta_1..eta_p (vartheta ignored)
        eta_p, _ = mark_model.sample(p, rng=rng)
        baseline_sum = float(np.sum(f(eta_p)))  # NOTE: no discount in proposition

        beta_val += w * g1 * float(h(enforced_sum + baseline_sum))

    return outer_pref * beta_val


def estimate_upper_bound_first(
    *,
    T: float,
    kappa: float,
    mu: float,
    hawkes_params: ExpHawkesParams,
    mark_model: MarkModel,
    f: FType,
    g: GType,
    h: HType,
    cfg: UpperBoundFirstConfig,
    rng: np.random.Generator,
) -> UpperBoundFirstResult:
    """
    Monte-Carlo approximation of the first upper bound from your proposition.

    We truncate:
      - n-sum at N_max
      - p-sum inside beta_n at P_max
      - simplex integral via M_v samples
      - mark expectations via M_marks samples
    """
    if T <= 0:
        raise ValueError("T must be > 0")
    if kappa < 0:
        raise ValueError("kappa must be >= 0")
    if mu < 0:
        raise ValueError("mu must be >= 0")

    # norms for exponential kernel
    l1, linf = _phi_norms_for_exp_kernel(hawkes_params.alpha, hawkes_params.beta)
    if not (l1 < 1.0):
        raise ValueError("Need ||phi||_1 < 1 (i.e. alpha/beta < 1) for stability")

    per_n: list[float] = []

    for n in range(1, cfg.N_max + 1):
        vol = simplex_volume(T, n)
        cn = _compute_cn(n=n, T=T, mu=mu, l1=l1, linf=linf)

        time_samples = np.empty(cfg.M_v, dtype=float)

        for m in range(cfg.M_v):
            v_desc = sample_ordered_times_desc(n=n, T=T, rng=rng)

            acc = 0.0
            for _ in range(cfg.M_marks):
                acc += _single_outer_integrand_sample_upper(
                    v_desc=v_desc,
                    n=n,
                    T=T,
                    kappa=kappa,
                    mu=mu,
                    hawkes_params=hawkes_params,
                    mark_model=mark_model,
                    f=f,
                    g=g,
                    h=h,
                    cn=cn,
                    linf=linf,
                    P_max=cfg.P_max,
                    rng=rng,
                )
            time_samples[m] = acc / cfg.M_marks

        integral_est = vol * float(np.mean(time_samples))
        per_n.append(mu * integral_est)

    estimate = float(np.sum(per_n))
    return UpperBoundFirstResult(estimate=estimate, per_n=per_n)
