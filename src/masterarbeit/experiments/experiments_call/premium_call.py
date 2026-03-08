# ============================================================
# 1) PREMIUM MC  (payoff: K_T * (L_T - D)^+ )
# ============================================================
from __future__ import annotations

import time
import numpy as np
from dataclasses import asdict, is_dataclass

from masterarbeit.utils.rng import make_rng
from masterarbeit.hawkes.types import ExpHawkesParams
from masterarbeit.hawkes.exp_hawkes import simulate_exp_hawkes
from masterarbeit.models.marks import MarkModel, ExponentialMarks
from masterarbeit.models.functions import f_identity, g_product
from masterarbeit.payoffs.loss_processes import LossProcessParams, compute_LK_at_T
from masterarbeit.payoffs.stoploss import loss_call
from masterarbeit.pricing.mc_estimator import mean_ci


def _fmt_seconds(sec: float) -> str:
    return f"{sec:.2f} s" if sec < 120 else f"{sec:.2f} s ({sec/60:.2f} min)"


def main() -> None:
    t_start = time.perf_counter()

    # =========================
    # PARAMETERS TO EDIT
    # =========================
    seed = 19072001
    M_premium = 500000

    T = 10.0
    hawkes_params = ExpHawkesParams(mu=0.5, alpha=0.8, beta=3.0)
    loss_params = LossProcessParams(kappa=0.1)
    D = 5.0

    mark_model: MarkModel = ExponentialMarks(rate_eta=1.0, rate_vartheta=1.0)
    f = f_identity
    g = g_product
    # =========================

    rng = make_rng(seed)

    payoffs = np.empty(M_premium, dtype=float)

    t0 = time.perf_counter()
    for m in range(M_premium):
        path = simulate_exp_hawkes(params=hawkes_params, T=T, rng=rng)
        eta, vartheta = mark_model.sample(path.n_jumps, rng=rng)
        L_T, K_T = compute_LK_at_T(
            T=T,
            jump_times=path.jump_times,
            eta=eta,
            vartheta=vartheta,
            params=loss_params,
            f=f,
            g=g,
        )
        payoffs[m] = K_T * loss_call(L_T, D)  # (L_T - D)^+
    t1 = time.perf_counter()

    res = mean_ci(payoffs)

    print("=== Premium MC (Call-on-Loss) ===")
    print(f"seed={seed}")
    print(f"T={T}, kappa={loss_params.kappa}, D={D}")
    print(f"Hawkes: mu={hawkes_params.mu}, alpha={hawkes_params.alpha}, beta={hawkes_params.beta}")
    if is_dataclass(mark_model):
        print(f"Marks: {type(mark_model).__name__} {asdict(mark_model)}")
    else:
        print(f"Marks: {type(mark_model).__name__}")
    print("Payoff uses h(x)=(x-D)^+")
    print()

    print("Premium MC:")
    print(f"  M={res.n_paths}")
    print(f"  estimate  = {res.estimate:.6f}")
    print(f"  std_error = {res.std_error:.6f}")
    print(f"  95% CI    = [{res.ci_low:.6f}, {res.ci_high:.6f}]")
    print(f"  runtime   = {_fmt_seconds(t1 - t0)}")

    t_end = time.perf_counter()
    print(f"\nTotal runtime: {_fmt_seconds(t_end - t_start)}")


if __name__ == "__main__":
    main()
