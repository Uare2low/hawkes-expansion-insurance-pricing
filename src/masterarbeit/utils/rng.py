from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class RNGConfig:
    """Configuration for reproducible random number generation."""
    seed: int = 12345


def make_rng(seed: int | None = None) -> np.random.Generator:
    """
    Create a NumPy Generator. If seed is None, a random seed is used.
    Prefer passing a fixed seed for reproducible experiments.
    """
    return np.random.default_rng(seed)
