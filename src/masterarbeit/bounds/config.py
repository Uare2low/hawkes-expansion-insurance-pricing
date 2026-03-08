from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LowerBoundFirstConfig:
    r"""
    Numerical configuration for the first lower bound.
    """
    N_max: int = 8
    M_v: int = 2_000
    M_marks: int = 200

    def __post_init__(self) -> None:
        if self.N_max < 1:
            raise ValueError("N_max must be >= 1")
        if self.M_v < 1:
            raise ValueError("M_v must be >= 1")
        if self.M_marks < 1:
            raise ValueError("M_marks must be >= 1")


@dataclass(frozen=True)
class LowerBoundSecondConfig:
    r"""
    Numerical configuration for the second lower bound (with Poisson baseline).
    """
    N_max: int = 8
    M_v: int = 2_000
    M_marks: int = 200

    def __post_init__(self) -> None:
        if self.N_max < 1:
            raise ValueError("N_max must be >= 1")
        if self.M_v < 1:
            raise ValueError("M_v must be >= 1")
        if self.M_marks < 1:
            raise ValueError("M_marks must be >= 1")


@dataclass(frozen=True)
class UpperBoundFirstConfig:
    r"""
    Numerical configuration for the first upper bound (multi-shifted construction).
    """
    N_max: int = 10
    M_v: int = 2_000
    M_marks: int = 200
    P_max: int = 200

    def __post_init__(self) -> None:
        if self.N_max < 1:
            raise ValueError("N_max must be >= 1")
        if self.M_v < 1:
            raise ValueError("M_v must be >= 1")
        if self.M_marks < 1:
            raise ValueError("M_marks must be >= 1")
        if self.P_max < 1:
            raise ValueError("P_max must be >= 1")


@dataclass(frozen=True)
class NoMultiShiftBoundsConfig:
    r"""
    Config for the "without multi-shifted Hawkes process" bounds.

    Both bounds are sums over p>=1. We truncate at P_max and approximate
    each p-term via Monte Carlo with M_samples samples.

    - P_max: truncation level for the p-sum
    - M_samples: MC samples per p
    """
    P_max: int = 200
    M_samples: int = 5_000

    def __post_init__(self) -> None:
        if self.P_max < 1:
            raise ValueError("P_max must be >= 1")
        if self.M_samples < 1:
            raise ValueError("M_samples must be >= 1")
