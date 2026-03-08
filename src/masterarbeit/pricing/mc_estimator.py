from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class MCResult:
    estimate: float
    std_error: float
    ci_low: float
    ci_high: float
    n_paths: int


def mean_ci(values: np.ndarray, alpha: float = 0.05) -> MCResult:
    """
    Compute mean, standard error, and a normal-approx CI.
    For large M this is fine; for small M you could replace with t-CI.
    """
    if values.ndim != 1:
        raise ValueError("values must be a 1D array")

    M = int(values.size)
    if M < 2:
        raise ValueError("Need at least 2 samples for CI")

    mean = float(np.mean(values))
    s = float(np.std(values, ddof=1))
    se = s / math.sqrt(M)

    # normal approx quantile for 95% CI
    # z_{1-alpha/2} for alpha=0.05 is ~1.96
    z = 1.959963984540054
    ci_low = mean - z * se
    ci_high = mean + z * se

    return MCResult(estimate=mean, std_error=se, ci_low=ci_low, ci_high=ci_high, n_paths=M)
