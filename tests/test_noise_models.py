import numpy as np
import pytest

from qcascade.noise import amplitude_damping_kraus, depolarizing_kraus, validate_covariance


@pytest.mark.parametrize("operators", [amplitude_damping_kraus(0.2), depolarizing_kraus(0.1)])
def test_channels_are_trace_preserving(operators):
    completeness = sum(operator.conj().T @ operator for operator in operators)
    assert np.allclose(completeness, np.eye(2), atol=1e-12)


def test_rejects_non_psd_covariance():
    with pytest.raises(ValueError, match="positive semidefinite"):
        validate_covariance(np.array([[1.0, 2.0], [2.0, 1.0]]))

