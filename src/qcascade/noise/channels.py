"""Small, explicitly CPTP single-qubit channel definitions."""

import numpy as np
from numpy.typing import NDArray

ComplexMatrix = NDArray[np.complex128]


def amplitude_damping_kraus(gamma: float) -> tuple[ComplexMatrix, ComplexMatrix]:
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must lie in [0, 1]")
    return (
        np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex),
        np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex),
    )


def depolarizing_kraus(p: float) -> tuple[ComplexMatrix, ...]:
    """Kraus operators for rho -> (1-p)rho + p I/2."""
    if not 0.0 <= p <= 1.0:
        raise ValueError("p must lie in [0, 1]")
    identity = np.eye(2, dtype=complex)
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    z = np.diag([1, -1]).astype(complex)
    return (np.sqrt(1 - 3 * p / 4) * identity,) + tuple(
        np.sqrt(p / 4) * pauli for pauli in (x, y, z)
    )

