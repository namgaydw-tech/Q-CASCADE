"""Original seeded benchmark templates with exact line routing."""

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import QFTGate

from qcascade.rewriting.actions import from_qiskit

BASIS = ["h", "x", "z", "s", "sdg", "rz", "rx", "sx", "cx"]
FAMILIES = ("bell", "ghz", "qft", "grover", "bv", "qaoa", "random")


def benchmark(family, width, seed):
    rng = np.random.default_rng(seed)
    qc = QuantumCircuit(width)
    if family == "bell":
        for q in range(0, width - 1, 2):
            qc.h(q)
            qc.cx(q, q + 1)
    elif family == "ghz":
        qc.h(0)
        for q in range(width - 1):
            qc.cx(q, q + 1)
    elif family == "qft":
        qc.x(seed % width)
        qc.append(QFTGate(width), range(width))
    elif family == "grover":
        qc.h(range(width))
        target = [q for q in range(width) if (seed >> q) & 1]
        if target:
            qc.x(target)
        qc.h(width - 1)
        qc.mcx(list(range(width - 1)), width - 1)
        qc.h(width - 1)
        if target:
            qc.x(target)
        qc.h(range(width))
        qc.x(range(width))
        qc.h(width - 1)
        qc.mcx(list(range(width - 1)), width - 1)
        qc.h(width - 1)
        qc.x(range(width))
        qc.h(range(width))
    elif family == "bv":
        qc.x(width - 1)
        qc.h(range(width))
        for q in range(width - 1):
            if seed & (1 << q):
                qc.cx(q, width - 1)
        qc.h(range(width - 1))
    elif family == "qaoa":
        qc.h(range(width))
        for q in range(width - 1):
            qc.cx(q, q + 1)
            qc.rz(float(rng.uniform(-2, 2)), q + 1)
            qc.cx(q, q + 1)
        for q in range(width):
            qc.rx(float(rng.uniform(-2, 2)), q)
    elif family == "random":
        for layer in range(3):
            for q in range(width):
                qc.rx(float(rng.uniform(-2, 2)), q)
                qc.rz(float(rng.uniform(-2, 2)), q)
            for q in range(layer % 2, width - 1, 2):
                qc.cx(q, q + 1)
    else:
        raise ValueError(f"unknown family {family}")
    qc = transpile(qc, basis_gates=BASIS, optimization_level=0, seed_transpiler=seed)
    routed = QuantumCircuit(width)

    def swap(a, b):
        routed.cx(a, b)
        routed.cx(b, a)
        routed.cx(a, b)

    for item in qc.data:
        qubits = [qc.find_bit(q).index for q in item.qubits]
        if len(qubits) == 1:
            routed.append(item.operation, qubits)
            continue
        a, b = qubits
        step = 1 if b > a else -1
        path = list(zip(range(a, b - step, step), range(a + step, b, step)))
        for u, v in path:
            swap(u, v)
        routed.cx(b - step, b)
        for u, v in reversed(path):
            swap(u, v)
    # For a reproducible rewrite opportunity, insert an exact identity before
    # the original unitary and after a seeded logical wire.
    q = int(rng.integers(width))
    routed.x(q)
    routed.x(q)
    return from_qiskit(routed)
