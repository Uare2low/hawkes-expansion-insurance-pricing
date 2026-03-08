from __future__ import annotations

import math
import numpy as np


def simplex_volume(T: float, n: int) -> float:
    """
    Volume of the ordered simplex:
      Delta_n(T) = { (v1,...,vn): 0 < vn < ... < v1 < T }
    equals T^n / n!
    """
    if T <= 0:
        raise ValueError("T must be > 0")
    if n < 1:
        raise ValueError("n must be >= 1")
    return (T**n) / math.factorial(n)


def sample_ordered_times_desc(n: int, T: float, rng: np.random.Generator) -> np.ndarray:
    """
    Sample (v1,...,vn) uniformly from the simplex 0 < vn < ... < v1 < T.

    Implementation:
      draw n iid Uniform(0,T), sort descending -> v1 >= v2 >= ... >= vn.

    This is also exactly what you need for the 'flat Dirichlet' (order statistics)
    representation used in Proposition 2 (the U^p times).
    """
    if T <= 0:
        raise ValueError("T must be > 0")
    if n < 1:
        raise ValueError("n must be >= 1")

    u = rng.uniform(0.0, T, size=n)
    v = np.sort(u)[::-1]  # descending: v1 largest ... vn smallest
    return v.astype(float)
