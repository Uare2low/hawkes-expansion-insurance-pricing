# ============================================================
# 3) LB2 (multi-shifted with Poisson baseline) with h(x)=(x-D)^+
# ============================================================
from __future__ import annotations

import time
import numpy as np
from dataclasses import asdict, is_dataclass
from typing import Callable

from masterarbeit.utils.rng import make_rng
from masterarbeit.hawkes.types import ExpHawkesParams
from masterarbeit.models.marks import MarkModel, ExponentialMarks
from masterarbeit.models.functions import f_identity, g_product
from masterarbeit.payoffs.stoploss import loss_call
from masterarbeit.bounds import LowerBoundSecondConfig, estimate_lower_bound_second


FType = Callable[[np.ndarray], np.ndarray]
GType = Callable[[np.ndarray, np.ndarray], np.ndarray]
HType = Callable[[float], float]


def h_call(D: float) -> HType:
    def _h(x: float) -> float:
        return float(loss_call(x, D))
    return _h


def _fmt_seconds(sec: float) -> str:
    return f"{sec:.2f} s" if sec < 120 else f"{sec:.2f} s ({sec/60:.2f} min)"


def main() -> None:
    t_start = time.perf_counter()

    # =========================
    # PARAMETERS TO EDIT
    # =========================
    seed = 19072001
    T = 10.0
    kappa = 0.1
    D = 5.0

    hawkes_params = ExpHawkesParams(mu=0.5, alpha=0.8, beta=3.0)
    mu = hawkes_params.mu

    mark_model: MarkModel = ExponentialMarks(rate_eta=1.0, rate_vartheta=1.0)
    f: FType = f_identity
    g: GType = g_product

    cfg = LowerBoundSecondConfig(N_max=12, M_v=1000, M_marks=50)
    # =========================

    rng = make_rng(seed)

    t0 = time.perf_counter()
    res = estimate_lower_bound_second(
        T=T,
        kappa=kappa,
        mu=mu,
        hawkes_params=hawkes_params,
        mark_model=mark_model,
        f=f,
        g=g,
        h=h_call(D),
        cfg=cfg,
        rng=rng,
    )
    t1 = time.perf_counter()

    print("=== Lower bound 2 (multi-shifted + Poisson baseline), h(x)=(x-D)^+ ===")
    print(f"seed={seed}")
    print(f"T={T}, kappa={kappa}, D={D}")
    print(f"Hawkes: mu={hawkes_params.mu}, alpha={hawkes_params.alpha}, beta={hawkes_params.beta}")
    if is_dataclass(mark_model):
        print(f"Marks: {type(mark_model).__name__} {asdict(mark_model)}")
    else:
        print(f"Marks: {type(mark_model).__name__}")
    print()

    print("Lower bound 2 [truncated/MC]:")
    print(f"  N_max={cfg.N_max}, M_v={cfg.M_v}, M_marks={cfg.M_marks}")
    print(f"  estimate = {res.estimate:.6f}")
    print("  per n contributions:")
    for i, c in enumerate(res.per_n, start=1):
        print(f"    n={i}: {c:.6f}")
    print(f"  runtime  = {_fmt_seconds(t1 - t0)}")

    t_end = time.perf_counter()
    print(f"\nTotal runtime: {_fmt_seconds(t_end - t_start)}")


if __name__ == "__main__":
    main()
