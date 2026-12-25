"""Enumerate only verified, hardware-admissible rewrite actions."""

from functools import lru_cache

from qiskit import QuantumCircuit

from qcascade.circuits import Circuit, Operation
from qcascade.noise.evolution import DURATIONS
from qcascade.verification import equivalent_up_to_global_phase
from .rules import RewriteResult, cancel_inverse_pair, fuse_adjacent_rotations

DIAGONAL = {"Z", "RZ", "S", "SDG", "CP"}


def to_qiskit(circuit):
    result = QuantumCircuit(circuit.qubit_count)
    for op in circuit.operations:
        args = op.qubits if op.parameter is None else (op.parameter, *op.qubits)
        getattr(result, "id" if op.name == "I" else op.name.lower())(*args)
    return result


def from_qiskit(circuit):
    if circuit.num_clbits or circuit.num_parameters:
        raise ValueError("only bound unitary circuits are supported")
    operations = []
    for item in circuit.data:
        name = item.operation.name
        if name not in DURATIONS:
            raise ValueError(f"unsupported instruction {name}")
        params = item.operation.params
        operations.append(Operation("I" if name == "id" else name.upper(),
                                    tuple(circuit.find_bit(q).index for q in item.qubits),
                                    float(params[0]) if params else None))
    return Circuit(circuit.num_qubits, tuple(operations))


@lru_cache(maxsize=512)
def valid_actions(circuit, coupling, basis):
    """No-op plus verified local transformations, deduplicated by successor."""
    def admissible(candidate):
        return all(op.name in basis and (len(op.qubits) != 2 or op.qubits in coupling)
                   for op in candidate.operations)

    if not admissible(circuit):
        raise ValueError("input circuit violates the gate basis or directed coupling")
    ideal = circuit.unitary()
    ops = circuit.operations
    output = {circuit: RewriteResult("noop", (), circuit, circuit, True)}

    def add(rule, index, count, replacement):
        successor = circuit.with_operations(ops[:index] + tuple(replacement) + ops[index + count:])
        if successor in output or not admissible(successor):
            return
        if equivalent_up_to_global_phase(ideal, successor.unitary()):
            output[successor] = RewriteResult(rule, tuple(range(index, index + count)),
                                              circuit, successor, True)

    for index, a in enumerate(ops):
        if a.name == "X":
            add("decompose_x", index, 1, (Operation("SX", a.qubits),) * 2)
        if index + 1 >= len(ops):
            continue
        b = ops[index + 1]
        for rewrite in (cancel_inverse_pair(circuit, index), fuse_adjacent_rotations(circuit, index)):
            if rewrite is not None and rewrite.equivalent:
                stop = len(rewrite.rewritten.operations) - len(ops[index + 2:])
                add(rewrite.rule_id, index, 2, rewrite.rewritten.operations[index:stop])
        if set(a.qubits).isdisjoint(b.qubits) or (a.name in DIAGONAL and b.name in DIAGONAL):
            add("commute", index, 2, (b, a))
        if a.qubits == b.qubits and a.name == b.name and a.name in {"S", "SX"}:
            add("clifford", index, 2, (Operation("Z" if a.name == "S" else "X", a.qubits),))
        if index + 2 < len(ops):
            c = ops[index + 2]
            if a.name == c.name == "H" and a.qubits == b.qubits == c.qubits and b.name in {"X", "Z"}:
                add("clifford", index, 3, (Operation("Z" if b.name == "X" else "X", a.qubits),))
    return tuple(output.values())
