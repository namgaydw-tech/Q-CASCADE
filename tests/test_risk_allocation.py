import numpy as np
import pytest

from qcascade.risk_allocation import allocate, estimate


def test_cost_adaptive_allocation_and_exact_fallback():
    y = np.arange(32) / 32
    a = allocate(y, y, .010, .001, .20)
    assert a.estimated_seconds <= .20
    assert a.cheap > 0 and a.coefficient > 0
    assert a.variance < np.var(y, ddof=1) / 20
    b = allocate(y, np.ones(32), .010, .001, .20)
    assert b.cheap == 0 and b.high == 20
    point, se = estimate(y, None, None, 0)
    assert point == pytest.approx(y.mean())
    assert se == pytest.approx(y.std(ddof=1)/np.sqrt(len(y)))
