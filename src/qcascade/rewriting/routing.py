"""Deterministic routing with an explicit input and output wire contract."""

from collections import deque

from qiskit.circuit import Gate
from qiskit.quantum_info import Operator


def _path(neighbors, source, target):
    parents = {source: None}
    pending = deque([source])
    while pending and target not in parents:
        current = pending.popleft()
        for next_ in neighbors[current]:
            if next_ not in parents:
                parents[next_] = current
                pending.append(next_)
    if target not in parents:
        raise ValueError(f"no device path from {source} to {target}")
    vertices = [target]
    while vertices[-1] != source:
        vertices.append(parents[vertices[-1]])
    return tuple(reversed(vertices))


def route_restore(circuit, edges, *, layout=None):
    """Route 1-/2-qubit gates and restore the logical wire order.

    A nontrivial initial layout is implemented with a physical permutation and
    its inverse, so callers may supply arbitrary input states in logical order.
    For larger widths the same local SWAP conjugation gives the unitary proof.
    """
    width = circuit.num_qubits
    layout = tuple(range(width)) if layout is None else tuple(layout)
    if circuit.num_clbits or sorted(layout) != list(range(width)):
        raise ValueError("expected a unitary circuit and a full layout permutation")
    neighbors = [[] for _ in range(width)]
    for a,b in edges:
        if not 0 <= a < width or not 0 <= b < width or a == b:
            raise ValueError("invalid physical edge")
        neighbors[a].append(b)
        neighbors[b].append(a)
    neighbors = [sorted(set(n)) for n in neighbors]
    routed = circuit.copy_empty_like()
    permutation = []
    current = list(range(width))
    for logical, target in enumerate(layout):
        source = current.index(logical)
        if source != target:
            path = _path(neighbors, source, target)
            swaps = list(zip(path, path[1:]))
            permutation.extend(swaps + list(reversed(swaps[:-1])))
            current[source], current[target] = current[target], current[source]
    for a,b in permutation:
        routed.swap(a, b)
    for item in circuit.data:
        if not isinstance(item.operation, Gate) or len(item.qubits) not in (1,2) or item.operation.is_parameterized():
            raise ValueError(f"unsupported routed instruction: {item.operation.name}")
        physical = tuple(layout[circuit.find_bit(q).index] for q in item.qubits)
        if len(physical) == 1:
            routed.append(item.operation, physical)
            continue
        path = _path(neighbors, *physical)
        moves = list(zip(path[:-2], path[1:-1]))
        for a,b in moves:
            routed.swap(a, b)
        routed.append(item.operation, path[-2:])
        for a,b in reversed(moves):
            routed.swap(a, b)
    for a,b in reversed(permutation):
        routed.swap(a, b)
    if width <= 8 and not Operator(circuit).equiv(Operator(routed)):
        raise RuntimeError("routed circuit failed equivalence verification")
    return routed


def restore_virtual_output(circuit):
    """Materialize a compiler's virtual final permutation on logical wires."""
    layout = circuit.layout
    if layout is None:
        return circuit
    width = circuit.num_qubits
    logical = list(range(width))
    initial = layout.initial_index_layout(filter_ancillas=True)
    final = layout.final_index_layout(filter_ancillas=True)
    if initial != logical or sorted(final) != logical:
        raise ValueError("virtual output restoration needs a trivial input layout without ancillas")
    current = [final.index(site) for site in logical]
    restored = circuit.copy()
    for logical_qubit in logical:
        source = current.index(logical_qubit)
        if source != logical_qubit:
            restored.swap(source,logical_qubit)
            current[source],current[logical_qubit]=current[logical_qubit],current[source]
    return restored
