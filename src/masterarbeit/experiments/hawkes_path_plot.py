from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from masterarbeit.utils.rng import make_rng
from masterarbeit.hawkes.types import ExpHawkesParams
from masterarbeit.hawkes.exp_hawkes import simulate_exp_hawkes


def hawkes_intensity_on_grid(
    *,
    t_grid: np.ndarray,
    jump_times: np.ndarray,
    mu: float,
    alpha: float,
    beta: float,
) -> np.ndarray:
    """
    Compute lambda(t) = mu + sum_{tau_i < t} alpha * exp(-beta (t - tau_i))
    on a given time grid.
    """
    lam = np.empty_like(t_grid, dtype=float)

    for k, t in enumerate(t_grid):
        past_jumps = jump_times[jump_times < t]
        if past_jumps.size == 0:
            lam[k] = mu
        else:
            lam[k] = mu + np.sum(alpha * np.exp(-beta * (t - past_jumps)))

    return lam


def main() -> None:
    # =========================
    # PARAMETERS
    # =========================
    seed = 42
    T = 10.0
    mu = 0.5
    alpha = 0.8
    beta = 1.5

    n_grid = 4000  # fine grid for smooth intensity curve
    # =========================

    rng = make_rng(seed)
    params = ExpHawkesParams(mu=mu, alpha=alpha, beta=beta)

    # Simulate one Hawkes path
    path = simulate_exp_hawkes(params=params, T=T, rng=rng)
    jump_times = path.jump_times

    print("Simulated Hawkes path")
    print(f"seed={seed}")
    print(f"T={T}")
    print(f"mu={mu}, alpha={alpha}, beta={beta}")
    print(f"number of jumps H_T={path.n_jumps}")
    print(f"jump times = {jump_times}")

    # -------------------------
    # 1) Intensity plot
    # -------------------------
    t_grid = np.linspace(0.0, T, n_grid)
    lam_grid = hawkes_intensity_on_grid(
        t_grid=t_grid,
        jump_times=jump_times,
        mu=mu,
        alpha=alpha,
        beta=beta,
    )

    plt.figure(figsize=(6.4, 4.8))
    plt.plot(t_grid, lam_grid, linewidth=1.6)

    # faint vertical lines at jump times
    for tau in jump_times:
        plt.axvline(tau, alpha=0.2, linewidth=1.2)
    plt.xlim(0.0, T) 
    plt.ylim(bottom=0) 
    plt.xlabel("t")
    plt.ylabel(r"$\lambda(t)$")
    plt.grid(True, alpha=0.4)
    plt.tight_layout()
    plt.show()

    # -------------------------
    # 2) Counting process H(t)
    # -------------------------
    # Build step plot data
    x_step = np.concatenate(([0.0], jump_times, [T]))
    y_step = np.concatenate(([0], np.arange(1, path.n_jumps + 1), [path.n_jumps]))

    plt.figure(figsize=(6.4, 4.8))
    plt.step(x_step, y_step, where="post", linewidth=1.5)
    plt.xlim(0.0, T) 
    plt.ylim(bottom=0) 
    plt.xlabel("t")
    plt.ylabel("H(t)")
    plt.grid(True, alpha=0.4)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()