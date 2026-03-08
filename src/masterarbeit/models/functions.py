from __future__ import annotations

import numpy as np


def f_identity(eta: np.ndarray) -> np.ndarray:
    """Default f(eta) = eta."""
    return eta


def g_product(eta: np.ndarray, vartheta: np.ndarray) -> np.ndarray:
    """Default g(eta, vartheta) = eta * vartheta."""
    return eta * vartheta

def g_identity(eta: np.ndarray, vartheta: np.ndarray) -> np.ndarray:
    """Default g(eta, vartheta) = eta"""
    return eta