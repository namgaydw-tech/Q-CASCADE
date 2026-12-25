"""Semantic checks for small unitary circuits."""

import numpy as np
from numpy.typing import NDArray


def equivalent_up_to_global_phase(
    first: NDArray[np.complex128], second: NDArray[np.complex128], tolerance: float = 1e-9
) -> bool:
    if first.shape != second.shape or first.ndim != 2:
        return False
    overlap = np.vdot(second.ravel(), first.ravel())
    if abs(overlap) <= tolerance:
        return np.allclose(first, second, atol=tolerance, rtol=0)
    phase = overlap / abs(overlap)
    return bool(np.allclose(first, phase * second, atol=tolerance, rtol=0))

