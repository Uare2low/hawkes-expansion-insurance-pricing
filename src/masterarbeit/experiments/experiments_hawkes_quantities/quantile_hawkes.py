#===================
# 2) q_0.95(H_T)
#===================
from __future__ import annotations

import time
from dataclasses import asdict, is_dataclass

import numpy as np

from masterarbeit.utils.rng import make_rng
from masterarbeit.hawkes.types import ExpHawkesParams
from masterarbeit.hawkes.exp_hawkes import simulate_exp_hawkes

from masterarbeit.models.marks import MarkModel, ExponentialMarks


def _fmt_seconds(sec: float) -> str:
    if sec < 120.0:
        return f"{sec:.2f} s"
    return f"{sec:.2f} s ({sec/60.0:.2f} min)"


def main() -> None:
    t_start = time.perf_counter()

    # =========================
    # PARAMETERS TO EDIT
    # =========================
    seed = 19072001
    M = 500000

    T = 10.0
    hawkes_params = ExpHawkesParams(mu=0.5, alpha=0.8, beta=0.9)

    # mark model kept for consistent reporting (not needed for H_T)
    mark_model: MarkModel = ExponentialMarks(rate_eta=1.0, rate_vartheta=1.0)
    # =========================

    rng = make_rng(seed)

    H_vals = np.empty(M, dtype=int)

    t0 = time.perf_counter()
    for m in range(M):
        path = simulate_exp_hawkes(params=hawkes_params, T=T, rng=rng)
        H_vals[m] = path.n_jumps
    t1 = time.perf_counter()

    q095 = float(np.quantile(H_vals, 0.95, method="linear"))

    print("=== Experiment: q_0.95(H_T) ===")
    print(f"seed={seed}, M={M}")
    print(f"T={T}")
    print(f"Hawkes: mu={hawkes_params.mu}, alpha={hawkes_params.alpha}, beta={hawkes_params.beta}")
    if is_dataclass(mark_model):
        print(f"Marks (unused here): {type(mark_model).__name__} {asdict(mark_model)}")
    else:
        print(f"Marks (unused here): {type(mark_model).__name__}")
    print()

    print("Quantile q_0.95(H_T) (empirical):")
    print(f"  q_0.95 = {q095:.6f}")
    print(f"  (computed from {M} samples of H_T)")
    print()

    t_end = time.perf_counter()
    print("Timing:")
    print(f"  MC simulation time = {_fmt_seconds(t1 - t0)}")
    print(f"  Total runtime      = {_fmt_seconds(t_end - t_start)}")


if __name__ == "__main__":
    main()
