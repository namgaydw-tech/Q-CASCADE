import numpy as np

from qcascade.circuits import Circuit, Operation
from qcascade.rewriting import cancel_inverse_pair, fuse_adjacent_rotations


def test_inverse_pair_cancellation_is_verified():
    circuit = Circuit(2, (Operation("H", (0,)), Operation("CX", (0, 1)), Operation("CX", (0, 1))))
    result = cancel_inverse_pair(circuit, 1)
    assert result is not None and result.equivalent
    assert result.rewritten.operations == (Operation("H", (0,)),)


def test_rotation_fusion_preserves_unitary():
    circuit = Circuit(1, (Operation("RZ", (0,), 0.2), Operation("RZ", (0,), -0.7)))
    result = fuse_adjacent_rotations(circuit, 0)
    assert result is not None and result.equivalent
    assert np.isclose(result.rewritten.operations[0].parameter, -0.5)


def test_nonadjacent_or_different_qubit_operations_are_not_cancelled():
    circuit = Circuit(2, (Operation("X", (0,)), Operation("X", (1,))))
    assert cancel_inverse_pair(circuit, 0) is None

