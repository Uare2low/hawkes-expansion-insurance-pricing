# ============================================================
# 6) UB_noMS (no multi-shift upper bound) with h(x)=(x-D)^+
#     includes your min(1, c_tilde/p^2) fix
# ============================================================
from __future__ import annotations

import time
import numpy as np
from dataclasses import asdict, dataclass, is_dataclass
from typing import Callable, List, Tuple

from masterarbeit.utils.rng import make_rng
from masterarbeit.hawkes.types import ExpHawkesParams
from masterarbeit.models.marks import MarkModel, ExponentialMarks
from masterarbeit.models.functions import f_identity, g_product
from masterarbeit.payoffs.stoploss import loss_call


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
class UpperBoundNoMSConfig:
    P_max: int
    M_inner: int


@dataclass(frozen=True)
class UpperBoundNoMSResult:
    estimate: float
    per_p: List[float]
    c_tilde: float


def _phi_norms_for_exp_kernel(alpha: float, beta: float) -> Tuple[float, float]:
    if alpha < 0 or beta <= 0:
        raise ValueError("Require alpha >= 0 and beta > 0")
    return float(alpha / beta), float(alpha)


def estimate_upper_bound_no_ms(
    *,
    T: float,
    mu: float,
    hawkes_params: ExpHawkesParams,
    mark_model: MarkModel,
    f: FType,
    g: GType,
    h: HType,
    cfg: UpperBoundNoMSConfig,
    rng: np.random.Generator,
) -> UpperBoundNoMSResult:
    l1, _linf = _phi_norms_for_exp_kernel(hawkes_params.alpha, hawkes_params.beta)
    if not (0.0 <= l1 < 1.0):
        raise ValueError("Need ||phi||_1 < 1 (alpha/beta < 1).")

    factor = 1.0 + (l1 / (1.0 - l1))  # = 1/(1-l1)
    C1 = float(T * (factor ** 3))
    C2 = float((T ** 2) * (factor ** 2))
    c_tilde = float(mu * C1 + (mu ** 2) * C2)

    per_p: List[float] = []
    for p in range(1, cfg.P_max + 1):
        w_raw = c_tilde / float(p * p)
        w = 1.0 if w_raw > 1.0 else w_raw  # min(1, c_tilde/p^2)

        acc = 0.0
        for _ in range(cfg.M_inner):
            eta, vartheta = mark_model.sample(p, rng=rng)
            sum_f = float(np.sum(f(eta)))
            sum_g = float(np.sum(g(eta, vartheta)))
            acc += sum_g * float(h(sum_f))

        per_p.append(float(w * (acc / cfg.M_inner)))

    return UpperBoundNoMSResult(estimate=float(np.sum(per_p)), per_p=per_p, c_tilde=c_tilde)


def main() -> None:
    t_start = time.perf_counter()

    # =========================
    # PARAMETERS TO EDIT
    # =========================
    seed = 19072001
    T = 10.0
    D = 5.0

    hawkes_params = ExpHawkesParams(mu=0.5, alpha=0.8, beta=3.0)
    mu = hawkes_params.mu

    mark_model: MarkModel = ExponentialMarks(rate_eta=1.0, rate_vartheta=1.0)
    f: FType = f_identity
    g: GType = g_product

    cfg = UpperBoundNoMSConfig(P_max=5000, M_inner=1000)
    # =========================

    rng = make_rng(seed)

    t0 = time.perf_counter()
    res = estimate_upper_bound_no_ms(
        T=T,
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

    print("=== Upper bound (no multi-shift), h(x)=(x-D)^+ ===")
    print(f"seed={seed}")
    print(f"T={T}, D={D}")
    print(f"Hawkes: mu={hawkes_params.mu}, alpha={hawkes_params.alpha}, beta={hawkes_params.beta}")
    if is_dataclass(mark_model):
        print(f"Marks: {type(mark_model).__name__} {asdict(mark_model)}")
    else:
        print(f"Marks: {type(mark_model).__name__}")
    print()

    print("Upper bound (no multi-shift) [truncated/MC over p]:")
    print(f"  P_max={cfg.P_max}, M_inner={cfg.M_inner}")
    print(f"  c_tilde = {res.c_tilde:.6f}")
    print(f"  estimate = {res.estimate:.6f}")
    print("  per p contributions (every 50th p):")
    for p in range(200, cfg.P_max + 1, 200):
        print(f"    p={p}: {res.per_p[p - 1]:.6f}")
    print(f"  runtime  = {_fmt_seconds(t1 - t0)}")

    t_end = time.perf_counter()
    print(f"\nTotal runtime: {_fmt_seconds(t_end - t_start)}")


if __name__ == "__main__":
    main()
