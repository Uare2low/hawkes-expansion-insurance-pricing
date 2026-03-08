# ============================================================
# 5) LB_noMS (no multi-shift lower bound) with h(x)=(x-D)^+
# ============================================================
from __future__ import annotations

import math
import time
import numpy as np
from dataclasses import asdict, dataclass, is_dataclass
from typing import Callable, List

from masterarbeit.utils.rng import make_rng
from masterarbeit.hawkes.types import ExpHawkesParams
from masterarbeit.models.marks import MarkModel, ExponentialMarks
from masterarbeit.models.functions import f_identity, g_product
from masterarbeit.payoffs.stoploss import loss_call
from masterarbeit.bounds.simplex import sample_ordered_times_desc


FType = Callable[[np.ndarray], np.ndarray]
GType = Callable[[np.ndarray, np.ndarray], np.ndarray]
HType = Callable[[float], float]


def h_call(D: float) -> HType:
    def _h(x: float) -> float:
        return float(loss_call(x, D))
    return _h


def _fmt_seconds(sec: float) -> str:
    return f"{sec:.2f} s" if sec < 120 else f"{sec:.2f} s ({sec/60:.2f} min)"


@dataclass(frozen=True)
class LowerBoundNoMSConfig:
    P_max: int
    M_inner: int


@dataclass(frozen=True)
class LowerBoundNoMSResult:
    estimate: float
    per_p: List[float]


def estimate_lower_bound_no_ms(
    *,
    T: float,
    kappa: float,
    mu: float,
    mark_model: MarkModel,
    f: FType,
    g: GType,
    h: HType,
    cfg: LowerBoundNoMSConfig,
    rng: np.random.Generator,
) -> LowerBoundNoMSResult:
    lam = float(mu * T)
    per_p: List[float] = []

    w_prev = math.exp(-lam)  # w_0
    for p in range(1, cfg.P_max + 1):
        w_p = w_prev * (lam / float(p)) if lam > 0 else 0.0
        w_prev = w_p

        if w_p == 0.0:
            per_p.append(0.0)
            continue

        acc = 0.0
        for _ in range(cfg.M_inner):
            u_desc = sample_ordered_times_desc(n=p, T=T, rng=rng)
            eta, vartheta = mark_model.sample(p, rng=rng)

            disc = np.exp(-kappa * (T - u_desc))
            sum_f = float(np.sum(disc * f(eta)))
            sum_g = float(np.sum(disc * g(eta, vartheta)))
            acc += sum_g * float(h(sum_f))

        per_p.append(float(w_p * (acc / cfg.M_inner)))

    return LowerBoundNoMSResult(estimate=float(np.sum(per_p)), per_p=per_p)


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

    cfg = LowerBoundNoMSConfig(P_max=25, M_inner=10000)
    # =========================

    rng = make_rng(seed)

    t0 = time.perf_counter()
    res = estimate_lower_bound_no_ms(
        T=T,
        kappa=kappa,
        mu=mu,
        mark_model=mark_model,
        f=f,
        g=g,
        h=h_call(D),
        cfg=cfg,
        rng=rng,
    )
    t1 = time.perf_counter()

    print("=== Lower bound (no multi-shift), h(x)=(x-D)^+ ===")
    print(f"seed={seed}")
    print(f"T={T}, kappa={kappa}, D={D}")
    print(f"Hawkes: mu={hawkes_params.mu}, alpha={hawkes_params.alpha}, beta={hawkes_params.beta}")
    if is_dataclass(mark_model):
        print(f"Marks: {type(mark_model).__name__} {asdict(mark_model)}")
    else:
        print(f"Marks: {type(mark_model).__name__}")
    print()

    print("Lower bound (no multi-shift) [truncated/MC over p]:")
    print(f"  P_max={cfg.P_max}, M_inner={cfg.M_inner}")
    print(f"  estimate = {res.estimate:.6f}")
    print("  per p contributions:")
    for p, c in enumerate(res.per_p, start=1):
        print(f"    p={p}: {c:.6f}")
    print(f"  runtime  = {_fmt_seconds(t1 - t0)}")

    t_end = time.perf_counter()
    print(f"\nTotal runtime: {_fmt_seconds(t_end - t_start)}")


if __name__ == "__main__":
    main()
