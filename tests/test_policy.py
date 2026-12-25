import numpy as np
import pytest

from qcascade.policy import lower_cvar, tail_utility


def test_fractional_lower_tail():
    assert lower_cvar([0.2, 0.6, 1], 0.5) == pytest.approx(1 / 3)


def test_fixed_action_baseline_preserves_expected_tail_gradient():
    logit, eta, alpha = 0.7, 0.8, 0.3
    probabilities = 1 / (1 + np.exp(-logit))
    low, high = [tail_utility(x, eta, alpha) for x in (0.5, 0.95)]
    baseline = tail_utility(0.61, eta, alpha)
    gradient = probabilities * (1 - probabilities) * ((high - baseline) - (low - baseline))

    def objective(x):
        p = 1 / (1 + np.exp(-x))
        return eta + p * high + (1 - p) * low

    assert gradient == pytest.approx((objective(logit + 1e-5) - objective(logit - 1e-5)) / 2e-5)
