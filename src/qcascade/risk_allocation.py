"""Independent calibration for fixed-threshold multifidelity inference."""

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class Allocation:
    high: int
    cheap: int
    coefficient: float
    variance: float
    estimated_seconds: float


def allocate(high, low, high_cost, low_cost, budget, minimum_high=6):
    """Enumerate independent low-only counts under a calibrated cost envelope."""
    y, z = np.asarray(high, float), np.asarray(low, float)
    if (len(y) != len(z) or len(y) < 2 or not min(high_cost, low_cost, budget) > 0
            or not np.isfinite(y).all() or not np.isfinite(z).all()):
        raise ValueError("invalid calibration inputs")
    exact = math.floor(budget/high_cost)
    if exact < minimum_high:
        raise ValueError("budget cannot accommodate the required exact samples")
    vy, vz = np.var(y, ddof=1), np.var(z, ddof=1)
    covariance = np.cov(y, z, ddof=1)[0, 1]
    best = Allocation(exact, 0, 0., float(vy/exact), exact*high_cost)
    if vz < 1e-12:
        return best
    for n in range(minimum_high, exact+1):
        m = math.floor((budget-n*(high_cost+low_cost))/low_cost)
        if m < 2:
            continue
        beta = covariance/vz * m/(n+m)
        variance = max(0., (vy+beta**2*vz-2*beta*covariance)/n + beta**2*vz/m)
        if variance < best.variance:
            best = Allocation(n, m, float(beta), float(variance), n*high_cost+(n+m)*low_cost)
    return best


def estimate(high, low_paired, low_independent, beta):
    y = np.asarray(high, float)
    if len(y) < 2:
        raise ValueError("variance estimation requires at least two paired draws")
    if beta == 0:
        return float(y.mean()), float(y.std(ddof=1) / np.sqrt(len(y)))
    z, independent = np.asarray(low_paired, float), np.asarray(low_independent, float)
    if z.shape != y.shape or len(independent) < 2:
        raise ValueError("paired and low-only draws must be present")
    residual = y-beta*z
    variance = np.var(residual, ddof=1)/len(y) + beta**2*np.var(independent, ddof=1)/len(independent)
    return float(residual.mean()+beta*independent.mean()), float(np.sqrt(variance))
