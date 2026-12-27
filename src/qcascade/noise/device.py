"""Scheduled density evolution with explicit synthetic device channels."""

from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np
from qiskit.quantum_info import DensityMatrix, Kraus, Operator, SuperOp
from qiskit.transpiler import CouplingMap

from qcascade.noise.channels import depolarizing_kraus, thermal_kraus
from qcascade.scheduling import ScheduledOperation, schedule_asap


def coupling_edges(topology, width, *, grid_columns=None):
    """Undirected physical edges, with row-major indexing for grids."""
    if width < 1:
        raise ValueError("width must be positive")
    line = [(q, q+1) for q in range(width-1)]
    if topology == "line":
        return tuple(line)
    if topology == "ring":
        return tuple(([(0, width-1)] if width > 2 else []) + line)
    if topology == "grid":
        cols = math.ceil(math.sqrt(width)) if grid_columns is None else grid_columns
        if not isinstance(cols, int) or cols < 1:
            raise ValueError("grid column count must be positive")
        horizontal = [(u, u+1) for u in range(width-1) if (u+1) % cols]
        vertical = [(u, u+cols) for u in range(width-cols)]
        return tuple(sorted(horizontal+vertical))
    if topology == "heavy_hex":
        distance = next((d for d in range(1, math.isqrt(width)+3, 2)
                         if (5*d*d-2*d-1)//2 == width), None)
        if distance is None:
            raise ValueError("width must match a complete heavy-hex lattice")
        graph = CouplingMap.from_heavy_hex(distance)
        if graph.size() != width:
            raise ValueError("width must match a complete heavy-hex lattice")
        return tuple(sorted({tuple(sorted(edge)) for edge in graph.get_edges()}))
    raise ValueError(f"unknown topology: {topology}")


def spatial_covariance(width, edges, strength):
    """Unit-variance Z/ZZ fields with shared endpoint factors and PSD covariance."""
    if not 0 <= strength <= 1:
        raise ValueError("correlation strength must lie in [0, 1]")
    factors = np.zeros((width+len(edges), width))
    factors[:width] = np.eye(width)
    for i, (a, b) in enumerate(edges, width):
        factors[i, [a, b]] = 1/np.sqrt(2.)
    return (1-strength)*np.eye(len(factors)) + strength*(factors @ factors.T)


def device_history(width, edges, ticks, strength, correlation_ticks, seed):
    if ticks < 0 or not np.isfinite(correlation_ticks) or correlation_ticks <= 0:
        raise ValueError("invalid field duration or correlation time")
    covariance = spatial_covariance(width, edges, strength)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    root = (eigenvectors*np.sqrt(np.maximum(0, eigenvalues))) @ eigenvectors.T
    samples = np.random.default_rng(seed).standard_normal((ticks, len(root))) @ root.T
    decay = np.exp(-1/correlation_ticks)
    innovation = np.sqrt(-np.expm1(-2/correlation_ticks))
    for i in range(1, ticks):
        samples[i] = decay*samples[i-1] + innovation*samples[i]
    return samples


@dataclass(frozen=True)
class Drift:
    start: int
    length: int
    final_rate: float

    def __post_init__(self):
        if self.start < 0 or self.length < 0 or not np.isfinite(self.final_rate) or self.final_rate <= 0:
            raise ValueError("invalid drift profile")

    def rate(self, tick):
        if tick < self.start:
            return 1.
        if self.length == 0:
            return self.final_rate
        return 1 + (self.final_rate-1)*min((tick-self.start)/self.length, 1.)


def readout(probabilities, flips):
    """Apply independent asymmetric classical P(1|0), P(0|1) confusion."""
    values = np.array(probabilities, dtype=float, copy=True)
    if (values.shape != (2**len(flips),) or not np.isfinite(values).all()
            or (values < -1e-12).any() or not np.isclose(values.sum(), 1.)):
        raise ValueError("invalid input measurement distribution")
    for q, (p01, p10) in enumerate(flips):
        if not (0 <= p01 <= 1 and 0 <= p10 <= 1):
            raise ValueError("invalid readout probabilities")
        paired = values.reshape(-1, 2, 1 << q)
        zero, one = paired[:, 0].copy(), paired[:, 1].copy()
        paired[:, 0] = (1-p01)*zero + p10*one
        paired[:, 1] = p01*zero + (1-p10)*one
    return values


class DeviceCircuit:
    """Density-matrix reference for scheduled gates and end-of-circuit readout."""

    def __init__(self, circuit, edges, durations, *, gate_index_clock=False):
        width = circuit.num_qubits
        if circuit.num_clbits or not 1 <= width <= 8:
            raise ValueError("expected one to eight unitary circuit qubits")
        self.width = width
        self.edges = tuple(tuple(sorted(edge)) for edge in edges)
        if any(not 0 <= a < b < width for a, b in self.edges) or len(set(self.edges)) != len(self.edges):
            raise ValueError("invalid device edges")
        names = [(i.operation.name, tuple(circuit.find_bit(q).index for q in i.qubits)) for i in circuit.data]
        if any(len(q) > 2 or len(q) == 2 and tuple(sorted(q)) not in self.edges for _, q in names):
            raise ValueError("gate violates device connectivity")
        lengths = [durations.get((name, qubits), durations.get(name, np.nan)) for name, qubits in names]
        if any(not np.isfinite(t) or t <= 0 or int(t) != t for t in lengths):
            raise ValueError("every gate needs a positive integer tick duration")
        plan = ([ScheduledOperation(name, qubits, i, 1) for i, (name, qubits) in enumerate(names)]
                if gate_index_clock else schedule_asap(names, durations))
        self.ticks = int(max((g.end for g in plan), default=0))
        self.events = [[] for _ in range(self.ticks)]
        for item, gate in zip(circuit.data, plan, strict=True):
            operator = Operator(item.operation)
            if not operator.is_unitary():
                raise ValueError("a scheduled gate is not unitary")
            self.events[int(gate.end)-1].append((gate.name, gate.qubits, operator))
        basis = np.arange(2**width)
        signs = 1 - 2*((basis[None, :] >> np.arange(width)[:, None]) & 1)
        self.signs = np.vstack([signs, *(signs[a]*signs[b] for a, b in self.edges)])

    def evolve(self, input_state, path, *, thermal, gate_error, z=0., zz=0., drift=None, tick_ns=20.,
               native_error=None):
        """Apply per-tick relaxation and Z/ZZ, then scheduled gates and local depolarization."""
        state = DensityMatrix(input_state)
        native_error = {} if native_error is None else native_error
        path = np.asarray(path, dtype=float)
        if (state.num_qubits != self.width or len(thermal) != self.width
                or path.shape != (self.ticks, len(self.signs)) or not np.isfinite(path).all()
                or not np.isfinite([z, zz, tick_ns]).all() or min(z, zz) < 0 or tick_ns <= 0
                or any(not 0 <= p <= 1 for p in (*gate_error.values(), *native_error.values()))):
            raise ValueError("invalid state, history or device profile")
        for parameters in thermal:
            thermal_kraus(*parameters[:2], 0., *parameters[2:])
        amplitudes = np.array([z]*self.width + [zz]*len(self.edges))

        @lru_cache(maxsize=128)
        def thermal_channel(parameters, rate):
            return Kraus(list(thermal_kraus(*parameters[:2], tick_ns*rate, *parameters[2:])))

        @lru_cache(maxsize=128)
        def gate_channel(p, rate):
            scaled = 1. if p == 1 else -np.expm1(rate*np.log1p(-p))
            return Kraus(list(depolarizing_kraus(scaled)))

        @lru_cache(maxsize=128)
        def joint_channel(p, rate, arity):
            scaled = 1. if p == 1 else -np.expm1(rate*np.log1p(-p))
            dimension = 2**arity
            identity = np.eye(dimension).ravel()
            return SuperOp((1-scaled)*np.eye(dimension**2) + scaled*np.outer(identity,identity)/dimension)

        for tick, gates in enumerate(self.events):
            rate = 1. if drift is None else drift.rate(tick)
            phase = np.exp(-.5j*rate*((path[tick]*amplitudes) @ self.signs))
            state = DensityMatrix(phase[:, None]*state.data*phase.conj()[None, :])
            for q, parameters in enumerate(thermal):
                state = state.evolve(thermal_channel(tuple(parameters), rate), qargs=[q])
            for name, qubits, operator in gates:
                state = state.evolve(operator, qargs=qubits)
                p = gate_error.get((name, qubits), gate_error.get(name, 0.))
                if p:
                    for q in qubits:
                        state = state.evolve(gate_channel(p, rate), qargs=[q])
                joint = native_error.get((name, qubits), native_error.get(name, 0.))
                if joint:
                    state = state.evolve(joint_channel(joint, rate, len(qubits)), qargs=qubits)
        return state
