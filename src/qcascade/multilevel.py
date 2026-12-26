"""Independent-block control variates for fixed-threshold tail scores."""

from dataclasses import dataclass
from itertools import product

import numpy as np


@dataclass(frozen=True)
class Design:
    counts: tuple[int, int, int]
    coefficients: tuple[float, float]
    variance: float
    seconds: float


def _block_variance(covariance, counts, coefficients):
    b1, b2 = coefficients
    weights = np.array([[b1, 0, 0], [-b1, b2, 0], [0, -b2, 1]])
    return float(sum(np.maximum(0, np.einsum("ij,jk,ik->i", weights, covariance, weights))/counts))


def coefficients(covariance, counts):
    """Solve the two-control normal equations for a specified sample split."""
    n1, n2, n3 = counts
    c = covariance
    system = np.array([[c[0, 0]*(1/n1+1/n2), -c[0, 1]/n2],
                       [-c[0, 1]/n2, c[1, 1]*(1/n2+1/n3)]])
    return tuple(np.linalg.pinv(system, hermitian=True) @ [0, c[1, 2]/n3])


def allocate(calibration, costs, budget, *, max_counts=256, minimum=6, unit=False):
    """Search joint block costs measured with shared fields and paired calls."""
    values, costs = np.asarray(calibration, float), np.asarray(costs, float)
    if (values.ndim != 2 or values.shape[1] != 3 or len(values) < 2
            or not np.isfinite(values).all() or costs.shape != (3,)
            or not np.isfinite(costs).all() or (costs <= 0).any()
            or not np.isfinite(budget) or minimum < 2 or max_counts < minimum):
        raise ValueError("invalid allocation inputs")
    covariance = np.cov(values, rowvar=False)
    # For specified high and middle counts the variance is minimized by
    # spending leftover budget on the first block (or leaving it unchanged).
    cap = np.minimum(np.floor(budget/costs), max_counts).astype(int)
    best = None
    for n2, n3 in product(range(minimum, cap[1]+1), range(minimum, cap[2]+1)):
        n1 = min(cap[0], int(np.floor((budget-n2*costs[1]-n3*costs[2])/costs[0])))
        if n1 < minimum:
            continue
        counts = (n1, n2, n3)
        beta = (1., 1.) if unit else coefficients(covariance, counts)
        variance = _block_variance(covariance, counts, beta)
        if best is None or variance < best.variance:
            best = Design(counts, tuple(map(float, beta)), variance, float(costs @ counts))
    return best


def estimate(low, low_middle, middle_high, coefficients=(1., 1.)):
    """Estimate the mean and standard error from independent matched blocks.

    Columns are (L1, L2) and (L2, L3). The middle fidelity must use the
    same trajectory law and inner draw count in both blocks.
    """
    low, low_middle, middle_high = (np.asarray(x, float) for x in (low, low_middle, middle_high))
    if (low.ndim != 1 or low_middle.ndim != 2 or middle_high.ndim != 2
            or low_middle.shape[1] != 2 or middle_high.shape[1] != 2
            or any(len(x) < 2 or not np.isfinite(x).all() for x in (low, low_middle, middle_high))
            or len(coefficients) != 2 or not np.isfinite(coefficients).all()):
        raise ValueError("expected three finite independent blocks with at least two samples each")
    b1, b2 = coefficients
    terms = (b1*low, b2*low_middle[:, 1]-b1*low_middle[:, 0], middle_high[:, 1]-b2*middle_high[:, 0])
    return float(sum(x.mean() for x in terms)), float(np.sqrt(sum(x.var(ddof=1)/len(x) for x in terms)))
