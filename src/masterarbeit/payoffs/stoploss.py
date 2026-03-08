from __future__ import annotations

import numpy as np


def stoploss_indicator(x: float, D: float) -> float:
    """h(x) = 1_{x >= D}."""
    return 1.0 if x >= D else 0.0

def loss_put(x: float, D: float) -> float:
    """h(x) = (D - x)_+."""
    return max(D - x, 0.0)

def loss_call(x: float, D: float) -> float:
    """h(x) = (x - D)_+."""
    return max(x - D, 0.0)

def stoploss_indicator_vec(x: np.ndarray, D: float) -> np.ndarray:
    """Vectorized version for arrays."""
    return (x >= D).astype(float)
