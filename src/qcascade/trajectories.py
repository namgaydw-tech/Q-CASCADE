"""Statevector unraveling of the same gate-local depolarizing channel."""

from functools import lru_cache

import numpy as np
from qiskit.quantum_info import Operator, Statevector

from qcascade.noise.evolution import edges
from qcascade.rewriting.actions import to_qiskit
from qcascade.v3 import schedule


@lru_cache(maxsize=3)
def _prepare_trajectory(circuit):
    width = circuit.qubit_count
    qc = to_qiskit(circuit)
    plan = schedule(circuit)
    ticks = int(max((op.end for op in plan), default=0))
    indices = np.arange(2**width)
    signs = np.asarray([1 - 2 * ((indices >> i) & 1) for i in range(width)])
    zz = np.asarray([signs[a] * signs[b] for a, b in edges(width)])
    ideal = Statevector.from_instruction(qc).data
    events = [[] for _ in range(ticks)]
    for item, op in zip(qc.data, plan, strict=True):
        mask = sum(1 << q for q in op.qubits)
        bases = indices[(indices & mask) == 0]
        bits = np.arange(2**len(op.qubits))
        subspace = sum(((bits >> k) & 1) << q for k, q in enumerate(op.qubits))
        groups = bases[:, None] | subspace
        events[int(op.end) - 1].append((Operator(item.operation).data, groups, op.qubits))
    return ticks, indices, signs, zz, ideal, events


def trajectory_fidelities(circuit, scenario, field, draws, seed):
    """Independent Pauli draws conditional on an identical coherent noise field."""
    if draws < 1 or not 1 <= circuit.qubit_count <= 16:
        raise ValueError("expected positive draws and at most 16 qubits")
    width = circuit.qubit_count
    ticks, indices, signs, zz, ideal, events = _prepare_trajectory(circuit)
    field = np.asarray(field, dtype=float)
    if (field.ndim != 2 or field.shape[0] < ticks or field.shape[1] != 2 * width - 1
            or not np.isfinite(field[:ticks]).all()):
        raise ValueError("noise history does not cover the circuit")
    vector = np.zeros((draws, len(indices)), complex)
    vector[:, 0] = 1
    rng = np.random.default_rng(seed)
    p = scenario.gate_error / 4
    for k, gates in enumerate(events):
        angle = scenario.z * (field[k, :width] @ signs)
        if len(zz):
            angle += scenario.zz * (field[k, width:] @ zz)
        vector *= np.exp(-0.5j * angle)
        for matrix, groups, qubits in gates:
            vector[:, groups] = vector[:, groups] @ matrix.T
            if p:
                for q in qubits:
                    paulis = rng.choice(4, size=draws, p=(1 - 3*p, p, p, p))
                    for kind in (1, 2, 3):  # X, Y, Z
                        rows = np.flatnonzero(paulis == kind)
                        if rows.size:
                            if kind == 3:
                                vector[rows] *= signs[q]
                            else:
                                flipped = vector[np.ix_(rows, indices ^ (1 << q))]
                                vector[rows] = flipped if kind == 1 else -1j * signs[q] * flipped
    return np.abs(vector @ ideal.conj())**2
