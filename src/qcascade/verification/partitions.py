"""Numerical fingerprints for small circuits under external wire relabeling."""

from hashlib import sha256
from itertools import permutations

import numpy as np
from qiskit.quantum_info import Operator

from qcascade.verification.equivalence import equivalent_up_to_global_phase


def exact_permutation_match(first, second, tolerance=1e-8):
    """Return a simultaneous input/output relabeling or None for up to five wires."""
    left, right = Operator(first), Operator(second)
    width = left.num_qubits
    if width != right.num_qubits:
        return None
    if not 1 <= width <= 5:
        raise ValueError("exact permutation enumeration supports at most five wires")
    if not np.allclose(np.sort(abs(left.data).ravel()),np.sort(abs(right.data).ravel()),atol=tolerance,rtol=0):
        return None
    basis = np.arange(2**width)
    bits = (basis[:, None] >> np.arange(width)) & 1
    for order in permutations(range(width)):
        labels = bits @ (1 << np.asarray(order))
        if equivalent_up_to_global_phase(left.data,right.data[np.ix_(labels,labels)],tolerance):
            return order
    return None


def permutation_fingerprint(circuit):
    """Group unitaries up to global phase and the same input/output permutation.

    Floating point quantization makes this a screening key. It cannot certify
    inequivalence or rule out matches across a rounding boundary.
    """
    width = circuit.num_qubits
    if not 1 <= width <= 5 or circuit.num_clbits:
        raise ValueError("canonical screening supports up to five unitary wires")
    u = Operator(circuit).data
    indices = np.arange(2**width)
    bits = (indices[:, None] >> np.arange(width)) & 1
    hashes = []
    for order in permutations(range(width)):
        index = bits @ (1 << np.array(order))
        permuted = u[np.ix_(index,index)].ravel()
        pivot = permuted[np.flatnonzero(abs(permuted)>1e-9)[0]]
        permuted = permuted/(pivot/abs(pivot))
        integer = np.rint(1e8*np.stack([permuted.real,permuted.imag])).astype('<i8')
        hashes.append(sha256(integer.tobytes()).hexdigest())
    return min(hashes)
