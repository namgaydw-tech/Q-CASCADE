"""Numerical fingerprints for small circuits under external wire relabeling."""

from hashlib import sha256
from itertools import permutations

import numpy as np
from qiskit.quantum_info import Operator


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
