from __future__ import annotations

from dataclasses import dataclass
import numpy as np


class MarkModel:
    """
    Base interface for mark models.

    A Hawkes jump at time tau_i gets an i.i.d. mark (eta_i, vartheta_i).
    Implementations should return NumPy arrays of shape (n,).
    """

    def sample(self, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError


@dataclass(frozen=True)
class ExponentialMarks(MarkModel):
    """
    Simple default mark model:
      eta ~ Exp(rate_eta)
      vartheta ~ Exp(rate_vartheta)

    This is a placeholder model you can later replace with your thesis' choice.
    """
    rate_eta: float = 1.0
    rate_vartheta: float = 1.0

    def __post_init__(self) -> None:
        if self.rate_eta <= 0:
            raise ValueError("rate_eta must be > 0")
        if self.rate_vartheta <= 0:
            raise ValueError("rate_vartheta must be > 0")

    def sample(self, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        if n < 0:
            raise ValueError("n must be >= 0")
        if n == 0:
            return np.array([], dtype=float), np.array([], dtype=float)

        # NumPy uses scale = 1/rate for exponential
        eta = rng.exponential(scale=1.0 / self.rate_eta, size=n)
        vartheta = rng.exponential(scale=1.0 / self.rate_vartheta, size=n)
        return eta.astype(float), vartheta.astype(float)


@dataclass(frozen=True)
class LognormalEta_UniformVartheta(MarkModel):
    """
    Another common placeholder:
      eta ~ LogNormal(mean=mu_ln, sigma=sigma_ln)   (eta > 0)
      vartheta ~ Uniform(a, b)

    Handy if you want heavier-tailed claim sizes.
    """
    mu_ln: float = 0.0
    sigma_ln: float = 0.5
    a: float = 0.5
    b: float = 1.5

    def __post_init__(self) -> None:
        if self.sigma_ln <= 0:
            raise ValueError("sigma_ln must be > 0")
        if not (self.a < self.b):
            raise ValueError("Require a < b")

    def sample(self, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        if n < 0:
            raise ValueError("n must be >= 0")
        if n == 0:
            return np.array([], dtype=float), np.array([], dtype=float)

        eta = rng.lognormal(mean=self.mu_ln, sigma=self.sigma_ln, size=n)
        vartheta = rng.uniform(low=self.a, high=self.b, size=n)
        return eta.astype(float), vartheta.astype(float)
