import numpy as np

from qcascade.noise import SpatiotemporalNoiseGenerator


def test_ar1_empirical_lag_correlation_and_spatial_covariance():
    covariance = np.array([[1.0, 0.45], [0.45, 0.8]])
    values = SpatiotemporalNoiseGenerator(covariance, seed=481).autoregressive(30000, 0.8).values
    empirical_covariance = np.cov(values[1000:].T)
    lag = np.corrcoef(values[1000:-1, 0], values[1001:, 0])[0, 1]
    assert np.allclose(empirical_covariance, covariance, atol=0.06)
    assert abs(lag - 0.8) < 0.03


def test_ou_uses_physical_time_spacing():
    covariance = np.array([[1.0]])
    times = np.array([0.0, 0.1, 2.0, 2.1])
    trajectory = SpatiotemporalNoiseGenerator(covariance, seed=12).ornstein_uhlenbeck(times, 0.5)
    assert np.array_equal(trajectory.times, times)
    assert trajectory.values.shape == (4, 1)

