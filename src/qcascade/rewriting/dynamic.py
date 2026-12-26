"""Small, decreasing rewrites guarded by a full instrument check."""

from qiskit.circuit import Gate

from qcascade.verification.instruments import compare_instruments, instrument


def simplify_dynamic(circuit):
    """Remove gates erased by reset and Z rotations erased by measurement.

    Targets are top-level only. Any intervening operation on a wire ends a
    rewrite opportunity, including an operation inside a control block.
    """
    instrument(circuit)  # Reject unsupported circuits before proposing changes.
    following = {}
    removed = []
    kept = []
    for index, item in reversed(list(enumerate(circuit.data))):
        name = item.operation.name
        qubits = item.qubits
        if len(qubits) == 1:
            next_name = following.get(qubits[0])
            if ((next_name == "reset" and (isinstance(item.operation, Gate) or name == "reset"))
                    or (next_name == "measure" and name in {"z", "s", "sdg", "t", "tdg", "rz", "p"})):
                removed.append(index)
                continue
        for qubit in qubits:
            following[qubit] = name
        kept.append(item)
    result = circuit.copy_empty_like()
    for item in reversed(kept):
        result.append(item.operation, item.qubits, item.clbits)
    check = compare_instruments(circuit, result)
    if not check["equivalent"]:
        raise RuntimeError(f"dynamic rewrite failed instrument verification: {check}")
    return result, tuple(sorted(removed))
