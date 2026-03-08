from __future__ import annotations

import math
import numpy as np

from .types import ExpHawkesParams, HawkesPath
from .kernels import check_stability


def simulate_exp_hawkes(
    params: ExpHawkesParams,
    T: float,
    rng: np.random.Generator,
    *,
    max_jumps: int = 2_000_000,
    check_params: bool = True,
) -> HawkesPath:
    """
    Simulate a univariate Hawkes process on (0, T] with exponential kernel:

        lambda(t) = mu + sum_{ti < t} alpha * exp(-beta (t - ti)).

    Algorithm: Ogata's thinning with exponential decay bookkeeping.

    Parameters
    ----------
    params : ExpHawkesParams
    T : float
        Time horizon.
    rng : np.random.Generator
        Random number generator for reproducibility.
    max_jumps : int
        Safety cap to avoid infinite loops if parameters are unstable.
    check_params : bool
        If True, checks standard stability condition alpha/beta < 1.

    Returns
    -------
    HawkesPath with jump times in (0, T].
    """
    if T <= 0:
        raise ValueError("T must be > 0")

    if check_params:
        check_stability(params)

    mu = float(params.mu)
    alpha = float(params.alpha)
    beta = float(params.beta)

    # t: current time
    t = 0.0

    # S(t): current excitation "state" = sum_{ti < t} alpha*exp(-beta*(t-ti))
    # so lambda(t) = mu + S(t)
    S = 0.0

    jumps: list[float] = []

    # If mu == 0 and alpha == 0 => no events
    if mu == 0.0 and alpha == 0.0:
        return HawkesPath(T=T, jump_times=np.array([], dtype=float))

    while True:
        if len(jumps) >= max_jumps:
            raise RuntimeError(
                f"Exceeded max_jumps={max_jumps}. "
                "Parameters may be unstable or T too large."
            )

        # Upper bound for intensity on (t, t+dt): since S decays between jumps,
        # lambda(s) = mu + S(s) <= mu + S(t) for s >= t until next jump.
        lam_bar = mu + S
        if lam_bar <= 0.0:
            # no intensity => no more jumps
            break

        # Propose next event time from Exp(lam_bar)
        u = rng.random()
        # Protect against log(0)
        if u <= 0.0:
            u = np.nextafter(0.0, 1.0)
        w = -math.log(u) / lam_bar
        t_candidate = t + w

        if t_candidate > T:
            break

        # Decay S from t to t_candidate (no jumps in between)
        decay = math.exp(-beta * (t_candidate - t))
        S_candidate = S * decay

        # Actual intensity at candidate time
        lam_candidate = mu + S_candidate

        # Thinning accept/reject
        d = rng.random()
        if d * lam_bar <= lam_candidate:
            # Accept jump
            t = t_candidate
            # Update S: first set to decayed value then add alpha from new event
            S = S_candidate + alpha
            jumps.append(t)
        else:
            # Reject: move time forward, update S to decayed value
            t = t_candidate
            S = S_candidate

    return HawkesPath(T=T, jump_times=np.array(jumps, dtype=float))
