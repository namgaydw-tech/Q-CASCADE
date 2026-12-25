"""Conservative, locally checkable rewrite rules."""

from dataclasses import dataclass

from qcascade.circuits import Circuit, Operation
from qcascade.verification import equivalent_up_to_global_phase


@dataclass(frozen=True, slots=True)
class RewriteResult:
    rule_id: str
    affected_operations: tuple[int, ...]
    original: Circuit
    rewritten: Circuit
    equivalent: bool


_SELF_INVERSE = {"X", "Y", "Z", "H", "CX", "SWAP"}
_INVERSE_PAIRS = {("S", "SDG"), ("SDG", "S")}


def cancel_inverse_pair(circuit: Circuit, index: int) -> RewriteResult | None:
    if index < 0 or index + 1 >= len(circuit.operations):
        return None
    first, second = circuit.operations[index : index + 2]
    names = (first.name.upper(), second.name.upper())
    cancellable = first.qubits == second.qubits and (
        (names[0] == names[1] and names[0] in _SELF_INVERSE)
        or names in _INVERSE_PAIRS
        or (
            names[0] in {"RX", "RZ"}
            and names[0] == names[1]
            and first.parameter is not None
            and second.parameter is not None
            and abs(first.parameter + second.parameter) < 1e-12
        )
    )
    if not cancellable:
        return None
    rewritten = circuit.with_operations(
        list(circuit.operations[:index]) + list(circuit.operations[index + 2 :])
    )
    equivalent = equivalent_up_to_global_phase(circuit.unitary(), rewritten.unitary())
    return RewriteResult("inverse_pair_cancellation", (index, index + 1), circuit, rewritten, equivalent)


def fuse_adjacent_rotations(circuit: Circuit, index: int) -> RewriteResult | None:
    if index < 0 or index + 1 >= len(circuit.operations):
        return None
    first, second = circuit.operations[index : index + 2]
    if (
        first.name.upper() not in {"RX", "RZ"}
        or first.name.upper() != second.name.upper()
        or first.qubits != second.qubits
        or first.parameter is None
        or second.parameter is None
    ):
        return None
    fused = Operation(first.name.upper(), first.qubits, first.parameter + second.parameter)
    rewritten = circuit.with_operations(
        list(circuit.operations[:index]) + [fused] + list(circuit.operations[index + 2 :])
    )
    equivalent = equivalent_up_to_global_phase(circuit.unitary(), rewritten.unitary())
    return RewriteResult("adjacent_rotation_fusion", (index, index + 1), circuit, rewritten, equivalent)

