from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class ExpHawkesParams:
    """
    Parameters for a univariate Hawkes process with exponential kernel:

        lambda(t) = mu + sum_{ti < t} alpha * exp(-beta * (t - ti))

    Stability (non-explosive) typically requires alpha / beta < 1.
    """
    mu: float
    alpha: float
    beta: float

    def __post_init__(self) -> None:
        if self.mu < 0:
            raise ValueError("mu must be >= 0")
        if self.alpha < 0:
            raise ValueError("alpha must be >= 0")
        if self.beta <= 0:
            raise ValueError("beta must be > 0")


@dataclass(frozen=True)
class HawkesPath:
    """
    Simulation result for a Hawkes path.
    jump_times are strictly increasing in (0, T].
    """
    T: float
    jump_times: np.ndarray  # shape (n,)

    @property
    def n_jumps(self) -> int:
        return int(self.jump_times.size)
