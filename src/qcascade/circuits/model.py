"""Minimal unitary circuit representation for rewrite validation."""

from dataclasses import dataclass, replace
from functools import lru_cache, reduce

import numpy as np
from numpy.typing import NDArray

ComplexMatrix = NDArray[np.complex128]


@dataclass(frozen=True, slots=True)
class Operation:
    name: str
    qubits: tuple[int, ...]
    parameter: float | None = None


@dataclass(frozen=True, slots=True)
class Circuit:
    qubit_count: int
    operations: tuple[Operation, ...] = ()

    def with_operations(self, operations: list[Operation] | tuple[Operation, ...]) -> "Circuit":
        return replace(self, operations=tuple(operations))

    def unitary(self) -> ComplexMatrix:
        dimension = 2**self.qubit_count
        total = np.eye(dimension, dtype=complex)
        for operation in self.operations:
            total = _expanded_matrix(operation, self.qubit_count) @ total
        return total


def _single_qubit_matrix(operation: Operation) -> ComplexMatrix:
    name = operation.name.upper()
    if name == "I":
        return np.eye(2, dtype=complex)
    if name == "X":
        return np.array([[0, 1], [1, 0]], dtype=complex)
    if name == "Y":
        return np.array([[0, -1j], [1j, 0]], dtype=complex)
    if name == "Z":
        return np.diag([1, -1]).astype(complex)
    if name == "H":
        return np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    if name == "S":
        return np.diag([1, 1j]).astype(complex)
    if name == "SDG":
        return np.diag([1, -1j]).astype(complex)
    if name == "SX":
        return 0.5 * np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]])
    if name in {"RX", "RZ"} and operation.parameter is None:
        raise ValueError(f"{name} requires a parameter")
    theta = float(operation.parameter or 0.0)
    if name == "RX":
        return np.cos(theta / 2) * np.eye(2) - 1j * np.sin(theta / 2) * _single_qubit_matrix(Operation("X", (0,)))
    if name == "RZ":
        return np.diag([np.exp(-1j * theta / 2), np.exp(1j * theta / 2)])
    raise ValueError(f"unsupported single-qubit gate: {operation.name}")


@lru_cache(maxsize=256)
def _expanded_matrix(operation: Operation, qubit_count: int) -> ComplexMatrix:
    if any(q < 0 or q >= qubit_count for q in operation.qubits):
        raise ValueError("qubit index outside circuit")
    if operation.name.upper() in {"CX", "CP", "SWAP"}:
        if len(operation.qubits) != 2 or operation.qubits[0] == operation.qubits[1]:
            raise ValueError("two-qubit gates require distinct operands")
        a, b = operation.qubits
        name = operation.name.upper()
        if name == "CX":
            return _cx_matrix(qubit_count, a, b)
        indices = np.arange(2**qubit_count)
        if name == "CP":
            if operation.parameter is None:
                raise ValueError("CP requires a parameter")
            both = ((indices >> a) & (indices >> b)) & 1
            return np.diag(np.exp(1j * operation.parameter * both))
        different = ((indices >> a) ^ (indices >> b)) & 1
        return np.eye(len(indices), dtype=complex)[indices ^ (different * ((1 << a) | (1 << b)))]
    if len(operation.qubits) != 1:
        raise ValueError("single-qubit operation requires exactly one qubit")
    matrices = [np.eye(2, dtype=complex) for _ in range(qubit_count)]
    matrices[operation.qubits[0]] = _single_qubit_matrix(operation)
    return reduce(np.kron, reversed(matrices))


def _cx_matrix(qubit_count: int, control: int, target: int) -> ComplexMatrix:
    dimension = 2**qubit_count
    matrix = np.zeros((dimension, dimension), dtype=complex)
    for column in range(dimension):
        row = column ^ (1 << target) if (column >> control) & 1 else column
        matrix[row, column] = 1.0
    return matrix

