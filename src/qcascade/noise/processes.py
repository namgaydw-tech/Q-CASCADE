"""Reproducible synthetic spatial and temporal noise processes."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def validate_covariance(covariance: FloatArray, tolerance: float = 1e-10) -> None:
    covariance = np.asarray(covariance, dtype=float)
    if covariance.ndim != 2 or covariance.shape[0] != covariance.shape[1]:
        raise ValueError("covariance must be square")
    if not np.allclose(covariance, covariance.T, atol=tolerance, rtol=0):
        raise ValueError("covariance must be symmetric")
    if np.linalg.eigvalsh(covariance).min() < -tolerance:
        raise ValueError("covariance must be positive semidefinite")


@dataclass(frozen=True, slots=True)
class NoiseTrajectory:
    times: FloatArray
    values: FloatArray
    seed: int
    process: str


class SpatiotemporalNoiseGenerator:
    """Generate multivariate stationary OU or AR(1) trajectories.

    `spatial_covariance` is the stationary covariance at equal time. The same
    seed and parameters produce identical exogenous histories, enabling common
    random numbers for paired circuit comparisons.
    """

    def __init__(self, spatial_covariance: FloatArray, seed: int):
        covariance = np.asarray(spatial_covariance, dtype=float)
        validate_covariance(covariance)
        self.covariance = covariance
        self.seed = int(seed)

    def ornstein_uhlenbeck(
        self, times: FloatArray, correlation_time: float
    ) -> NoiseTrajectory:
        times = np.asarray(times, dtype=float)
        self._validate_times(times)
        if correlation_time <= 0:
            raise ValueError("correlation_time must be positive")
        rng = np.random.default_rng(self.seed)
        values = np.empty((len(times), len(self.covariance)), dtype=float)
        values[0] = rng.multivariate_normal(np.zeros(len(self.covariance)), self.covariance)
        for index, delta in enumerate(np.diff(times), start=1):
            decay = np.exp(-delta / correlation_time)
            innovation_covariance = (1.0 - decay**2) * self.covariance
            values[index] = decay * values[index - 1] + rng.multivariate_normal(
                np.zeros(len(self.covariance)), innovation_covariance
            )
        return NoiseTrajectory(times.copy(), values, self.seed, "ornstein_uhlenbeck")

    def autoregressive(self, steps: int, coefficient: float) -> NoiseTrajectory:
        if steps < 1:
            raise ValueError("steps must be positive")
        if not -1.0 < coefficient < 1.0:
            raise ValueError("coefficient must lie strictly between -1 and 1")
        rng = np.random.default_rng(self.seed)
        values = np.empty((steps, len(self.covariance)), dtype=float)
        values[0] = rng.multivariate_normal(np.zeros(len(self.covariance)), self.covariance)
        innovation_covariance = (1.0 - coefficient**2) * self.covariance
        for index in range(1, steps):
            values[index] = coefficient * values[index - 1] + rng.multivariate_normal(
                np.zeros(len(self.covariance)), innovation_covariance
            )
        return NoiseTrajectory(np.arange(steps, dtype=float), values, self.seed, "ar1")

    @staticmethod
    def _validate_times(times: FloatArray) -> None:
        if times.ndim != 1 or len(times) < 1 or not np.all(np.isfinite(times)):
            raise ValueError("times must be a nonempty finite vector")
        if len(times) > 1 and np.any(np.diff(times) <= 0):
            raise ValueError("times must be strictly increasing")

