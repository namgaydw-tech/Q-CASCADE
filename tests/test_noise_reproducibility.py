import numpy as np

from qcascade.noise import SpatiotemporalNoiseGenerator


def test_common_random_numbers_are_reproducible():
    covariance = np.array([[1.0, 0.2], [0.2, 1.0]])
    first = SpatiotemporalNoiseGenerator(covariance, seed=77).ornstein_uhlenbeck(
        np.linspace(0, 3, 40), 0.9
    )
    second = SpatiotemporalNoiseGenerator(covariance, seed=77).ornstein_uhlenbeck(
        np.linspace(0, 3, 40), 0.9
    )
    assert np.array_equal(first.values, second.values)

