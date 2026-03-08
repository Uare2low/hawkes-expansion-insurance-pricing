#===================
# 3) P(L_T >= D)
#===================
from __future__ import annotations

import time
import math
from dataclasses import asdict, is_dataclass
from typing import Tuple

import numpy as np

from masterarbeit.utils.rng import make_rng
from masterarbeit.hawkes.types import ExpHawkesParams
from masterarbeit.hawkes.exp_hawkes import simulate_exp_hawkes

from masterarbeit.models.marks import MarkModel, ExponentialMarks
from masterarbeit.models.functions import f_identity, g_product
from masterarbeit.payoffs.loss_processes import LossProcessParams, compute_LK_at_T


def _fmt_seconds(sec: float) -> str:
    if sec < 120.0:
        return f"{sec:.2f} s"
    return f"{sec:.2f} s ({sec/60.0:.2f} min)"


def mean_ci(values: np.ndarray, alpha: float = 0.05) -> Tuple[float, float, float, float]:
    """
    Mean + normal approx CI:
      returns (mean, std_error, ci_low, ci_high)
    """
    if values.ndim != 1:
        raise ValueError("values must be 1D")
    n = int(values.size)
    if n < 2:
        raise ValueError("need at least 2 samples")

    m = float(np.mean(values))
    s = float(np.std(values, ddof=1))
    se = s / math.sqrt(n)
    z = 1.959963984540054
    return m, se, m - z * se, m + z * se


def main() -> None:
    t_start = time.perf_counter()

    # =========================
    # PARAMETERS TO EDIT
    # =========================
    seed = 19072001
    M = 500000

    T = 10.0
    hawkes_params = ExpHawkesParams(mu=0.5, alpha=0.8, beta=0.9) 

    loss_params = LossProcessParams(kappa=0.1)
    D = 5.0

    mark_model: MarkModel = ExponentialMarks(rate_eta=1.0, rate_vartheta=1.0)
    f = f_identity
    g = g_product  # (only needed because compute_LK_at_T returns both L and K)
    # =========================

    rng = make_rng(seed)

    ind_vals = np.empty(M, dtype=float)

    t0 = time.perf_counter()
    for m in range(M):
        path = simulate_exp_hawkes(params=hawkes_params, T=T, rng=rng)

        eta, vartheta = mark_model.sample(path.n_jumps, rng=rng)
        L_T, _K_T = compute_LK_at_T(
            T=T,
            jump_times=path.jump_times,
            eta=eta,
            vartheta=vartheta,
            params=loss_params,
            f=f,
            g=g,
        )
        ind_vals[m] = 1.0 if L_T >= D else 0.0
    t1 = time.perf_counter()

    p_hat, p_se, p_lo, p_hi = mean_ci(ind_vals)

    print("=== Experiment: P(L_T >= D) ===")
    print(f"seed={seed}, M={M}")
    print(f"T={T}, kappa={loss_params.kappa}, D={D}")
    print(f"Hawkes: mu={hawkes_params.mu}, alpha={hawkes_params.alpha}, beta={hawkes_params.beta}")
    if is_dataclass(mark_model):
        print(f"Marks: {type(mark_model).__name__} {asdict(mark_model)}")
    else:
        print(f"Marks: {type(mark_model).__name__}")
    print("L_T uses: f(x)=x, discounted with kappa")
    print()

    print("P(L_T >= D) (MC):")
    print(f"  estimate  = {p_hat:.6f}")
    print(f"  std_error = {p_se:.6f}")
    print(f"  95% CI    = [{p_lo:.6f}, {p_hi:.6f}]")
    print()

    t_end = time.perf_counter()
    print("Timing:")
    print(f"  MC simulation time = {_fmt_seconds(t1 - t0)}")
    print(f"  Total runtime      = {_fmt_seconds(t_end - t_start)}")


if __name__ == "__main__":
    main()
