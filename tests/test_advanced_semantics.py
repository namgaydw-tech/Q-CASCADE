import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit.classical import expr
from qiskit.quantum_info import Choi

from qcascade.rewriting.dynamic import simplify_dynamic
from qcascade.verification.instruments import compare_instruments, instrument


def test_measurement_and_conditioned_flip_reset_entangled_input():
    first = QuantumCircuit(2, 1)
    first.measure(0, 0)
    with first.if_test((first.clbits[0], True)):
        first.x(0)
    second = QuantumCircuit(2, 1)
    second.measure(0, 0)
    second.reset(0)
    assert compare_instruments(first, second)["equivalent"]
    outcomes = instrument(first)
    assert (outcomes[0]+outcomes[1]).is_cptp()
    assert all(Choi(x).is_cp() for x in outcomes.values())


def test_equal_outcome_probabilities_can_hide_different_channels():
    first = QuantumCircuit(1, 1)
    first.measure(0, 0)
    second = first.copy()
    second.x(0)
    assert compare_instruments(first, second) == {
        "equivalent": False, "max_choi_error": 1.0, "worst_outcome": 0}


def test_overwritten_bits_sum_branches_and_register_order():
    circuit = QuantumCircuit(2, 2)
    circuit.measure(0, 0)
    circuit.measure(1, 1)
    with circuit.if_test((circuit.cregs[0], 2)) as other:
        circuit.x(1)
    with other:
        circuit.z(0)
    circuit.reset(0)
    circuit.measure(0, 1)
    ops = instrument(circuit)
    assert np.allclose(ops[2].data, 0) and np.allclose(ops[3].data, 0)
    assert (ops[0]+ops[1]).is_cptp()


def test_decreasing_rewrites_and_unsupported_control_flow():
    circuit = QuantumCircuit(2, 1)
    circuit.h(0)
    circuit.cx(0, 1)
    circuit.rx(.4, 0)
    circuit.rz(.2, 1)
    circuit.reset(0)
    circuit.measure(1, 0)
    short, removed = simplify_dynamic(circuit)
    assert removed == (2, 3)
    assert short.size() == circuit.size()-2
    with circuit.while_loop((circuit.clbits[0], True)):
        circuit.x(0)
    with pytest.raises(ValueError, match="while_loop"):
        instrument(circuit)


def test_typed_equality_matches_legacy_feedforward():
    legacy=QuantumCircuit(1,1)
    typed=QuantumCircuit(1,1)
    for circuit in (legacy,typed):
        circuit.measure(0,0)
    with legacy.if_test((legacy.clbits[0],True)):
        legacy.x(0)
    with typed.if_test(expr.equal(True,typed.clbits[0])):
        typed.x(0)
    assert compare_instruments(legacy,typed)["equivalent"]
