import numpy as np
import pytest

from qcascade.multilevel import allocate, estimate


def test_identical_levels_telescope_and_shifted_levels_cancel():
    low = np.arange(100)/100
    middle = np.arange(40)/40
    high = np.arange(20)/20
    value, se = estimate(low+.5, np.c_[middle+.5, middle+.2], np.c_[high+.2, high])
    assert value == pytest.approx(low.mean())
    assert se == pytest.approx(low.std(ddof=1)/10)


def test_allocation_uses_calibration_and_respects_cost():
    rng = np.random.default_rng(141)
    sample = rng.normal(size=1200)
    rows = np.c_[sample, sample + rng.normal(0, .2, len(sample)), sample]
    unit = allocate(rows, [.04, .08, .5], 16, unit=True)
    optimized = allocate(rows, [.04, .08, .5], 16)
    assert optimized.variance <= unit.variance
    assert optimized.seconds <= 16 and min(optimized.counts) >= 6
    assert allocate(rows, [.04, .08, .5], 1) is None
    with pytest.raises(ValueError):
        estimate([1, 2], [[1, 2]], [[1, 2], [1, 2]])
