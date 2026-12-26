"""Size-decreasing inverse and rotation rewrites certified on their support."""

from dataclasses import replace

from qcascade.circuits import Circuit
from qcascade.verification import equivalent_up_to_global_phase


def local_successors(circuit):
    """Enumerate rewrites across a disjoint intervening segment of any width."""
    operations = circuit.operations
    for start, left in enumerate(operations):
        wires = set(left.qubits)
        for stop in range(start+1, len(operations)):
            right = operations[stop]
            if wires.intersection(right.qubits):
                break
        else:
            continue
        if left.qubits != right.qubits:
            continue
        if left.name == right.name and left.name in {"RX", "RZ", "CP"}:
            replacement = (replace(left, parameter=left.parameter+right.parameter),)
        elif (left == right and left.name in {"X", "Y", "Z", "H", "CX", "SWAP"}) or {left.name,right.name} == {"S","SDG"}:
            replacement = ()
        else:
            continue
        support = {q:i for i,q in enumerate(left.qubits)}

        def local(ops):
            return Circuit(len(support),tuple(replace(op, qubits=tuple(support[q] for q in op.qubits)) for op in ops))

        if not equivalent_up_to_global_phase(local((left,right)).unitary(),local(replacement).unitary()):
            raise RuntimeError("local rewrite failed semantic verification")
        candidate = circuit.with_operations(operations[:start]+replacement+operations[start+1:stop]+operations[stop+1:])
        yield candidate, (start,stop)
