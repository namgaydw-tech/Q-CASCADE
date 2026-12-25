"""CPU density-matrix evolution on a common, integer physical-time grid."""

from dataclasses import dataclass

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Statevector

from qcascade.scheduling import schedule_asap

TICK_NS = 20
DURATIONS = dict.fromkeys(("id", "h", "x", "y", "z", "s", "sdg", "rx", "rz", "sx"), 1)
DURATIONS.update(cx=4, cp=4, swap=12)


@dataclass(frozen=True)
class Scenario:
    gate_error: float
    z: float
    zz: float
    correlation_ticks: float
    spatial: float

    def __post_init__(self):
        if not (0 <= self.gate_error <= 1 and 0 <= self.spatial <= 1
                and self.correlation_ticks > 0 and self.z >= 0 and self.zz >= 0
                and np.isfinite(list(vars(self).values())).all()):
            raise ValueError("invalid noise scenario")


def edges(width):
    return tuple((q, q + 1) for q in range(width - 1))


def history(width, horizon, scenario, seed):
    """Z then ZZ amplitudes in radians per tick, with unit marginal variance."""
    size = width + len(edges(width))
    rng = np.random.default_rng(seed)
    draws = rng.standard_normal((horizon, size + 1))
    values = np.sqrt(1 - scenario.spatial) * draws[:, :size]
    values += np.sqrt(scenario.spatial) * draws[:, size:]
    decay = np.exp(-1 / scenario.correlation_ticks)
    scale = np.sqrt(-np.expm1(-2 / scenario.correlation_ticks))
    for tick in range(1, horizon):
        values[tick] = decay * values[tick - 1] + scale * values[tick]
    return values


class PreparedCircuit:
    """Cache gate operators and their scheduled application times."""

    def __init__(self, circuit, coupling=None):
        self.width = circuit.num_qubits
        if circuit.num_clbits or not 1 <= self.width <= 8:
            raise ValueError("expected a unitary circuit with one to eight qubits")
        operations = [(i.operation.name, tuple(circuit.find_bit(q).index for q in i.qubits))
                      for i in circuit.data]
        if coupling is not None and any(len(q) == 2 and q not in coupling for _, q in operations):
            raise ValueError("gate violates directed hardware connectivity")
        schedule = schedule_asap(operations, DURATIONS)
        self.duration = max((int(op.end) for op in schedule), default=0)
        self.events = [[] for _ in range(self.duration)]
        indices = np.arange(2**self.width)
        self.signs = [1 - 2 * ((indices >> q) & 1) for q in range(self.width)]
        self.zz_signs = np.asarray([self.signs[a] * self.signs[b] for a, b in edges(self.width)])
        self.flips = [indices ^ (1 << q) for q in range(self.width)]
        for item, op in zip(circuit.data, schedule, strict=True):
            local = QuantumCircuit(self.width)
            local.append(item.operation, op.qubits)
            self.events[int(op.end) - 1].append((Operator(local).data, op.qubits))
        self.ideal = Statevector.from_instruction(circuit).data

    def evolve(self, scenario, trajectory):
        if (trajectory.ndim != 2 or len(trajectory) < self.duration
                or trajectory.shape[1] != self.width + len(self.zz_signs)
                or not np.isfinite(trajectory).all()):
            raise ValueError("trajectory does not cover circuit physical time and channels")
        rho = np.zeros((len(self.ideal), len(self.ideal)), complex)
        rho[0, 0] = 1
        p = scenario.gate_error
        # During each tick all qubits, including idle qubits, see the same field.
        # The ideal gate is an instantaneous kick at its scheduled end.
        phases = scenario.z * (trajectory[:self.duration, :self.width] @ self.signs)
        if len(self.zz_signs):
            phases += scenario.zz * (trajectory[:self.duration, self.width:] @ self.zz_signs)
        diagonal = np.exp(-0.5j * phases)
        for phase, events in zip(diagonal, self.events, strict=True):
            rho *= phase[:, None] * phase.conj()[None, :]
            for gate, qubits in events:
                rho = gate @ rho @ gate.conj().T
                if p:
                    for q in qubits:
                        flip = self.flips[q]
                        z = self.signs[q][:, None] * self.signs[q][None, :]
                        rho = (1 - 3 * p / 4) * rho + p / 4 * (
                            z * rho + (1 + z) * rho[np.ix_(flip, flip)])
        return rho

    def metrics(self, scenario, trajectory, reference=None):
        rho = self.evolve(scenario, trajectory)
        psi = self.ideal if reference is None else reference
        probabilities = rho.diagonal().real
        fidelity = float(np.vdot(psi, rho @ psi).real)
        tvd = float(0.5 * np.abs(probabilities - np.abs(psi)**2).sum())
        return fidelity, probabilities, tvd
