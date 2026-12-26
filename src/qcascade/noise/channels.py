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


def phase_damping_kraus(gamma: float) -> tuple[ComplexMatrix, ...]:
    """Phase damping with off-diagonal multiplier sqrt(1-gamma)."""
    if not 0 <= gamma <= 1:
        raise ValueError("gamma must lie in [0, 1]")
    return (np.diag([1, np.sqrt(1-gamma)]).astype(complex),
            np.diag([0, np.sqrt(gamma)]).astype(complex))


def thermal_kraus(t1, t2, elapsed, excited=0.):
    """Relaxation toward excited population `excited` with time constants T1/T2."""
    if (not 0 < t1 or not 0 < t2 <= 2*t1 or not np.isfinite(elapsed)
            or elapsed < 0 or not 0 <= excited <= 1):
        raise ValueError("invalid thermal parameters: require T1,T2 > 0 and T2 <= 2*T1")
    decay = -np.expm1(-elapsed/t1)
    relax = amplitude_damping_kraus(decay)
    upward = tuple(k[::-1, ::-1] for k in relax)
    components = [np.sqrt(weight)*k for weight, operators in ((1-excited, relax), (excited, upward))
                  if weight > 0 for k in operators]
    dephasing = max(0., 1/t2 - .5/t1)
    phase = phase_damping_kraus(-np.expm1(-2*elapsed*dephasing))
    operators = [p @ a for p in phase for a in components]
    return tuple(a for a in operators if np.any(a))

