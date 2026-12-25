"""Path-conditioned circuit graphs and fixed-threshold risk estimators."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
from torch import nn

from qcascade.noise.evolution import DURATIONS, edges
from qcascade.scheduling import schedule_asap

GATES = tuple(DURATIONS)
NODE_SIZE = len(GATES) + 15
GLOBAL_SIZE = 9


@dataclass(frozen=True)
class Graph:
    nodes: np.ndarray
    edges: np.ndarray
    summary: np.ndarray


@lru_cache(maxsize=512)
def schedule(circuit):
    ops = [("id" if o.name == "I" else o.name.lower(), o.qubits) for o in circuit.operations]
    return tuple(schedule_asap(ops, DURATIONS))


def graph(circuit, noise, field, original=None):
    """Gate dependency, gate/qubit incidence and spatial-covariance edges."""
    width = circuit.qubit_count
    timed = schedule(circuit)
    ticks = int(max((o.end for o in timed), default=0))
    base = circuit if original is None else original
    nodes = np.zeros((len(timed) + width, NODE_SIZE), np.float32)
    adjacency = np.eye(len(nodes), dtype=np.float32)
    offset = len(GATES)
    last = {}
    for index, (gate, original_gate) in enumerate(zip(timed, circuit.operations, strict=True)):
        nodes[index, GATES.index(gate.name)] = 1
        parameter = original_gate.parameter or 0.0
        pair = sorted(gate.qubits)
        start, stop = int(gate.start), int(gate.end)
        local = field[start:stop, pair] * noise.z
        coupling = np.zeros(stop - start)
        if len(pair) == 2 and pair[1] == pair[0] + 1:
            coupling = field[start:stop, width + pair[0]] * noise.zz
        nodes[index, offset:offset + 9] = [
            0, np.sin(parameter), np.cos(parameter), start / 40, gate.duration / 4,
            len(pair) / 2, local.sum(), np.square(local).mean(), coupling.sum(),
        ]
        for q in pair:
            target = len(timed) + q
            adjacency[index, target] = adjacency[target, index] = 1
            if q in last:
                adjacency[index, last[q]] = adjacency[last[q], index] = 1
            last[q] = index
    for q in range(width):
        i = len(timed) + q
        path = field[:ticks, q] * noise.z
        nodes[i, offset] = 1
        nodes[i, offset + 9:] = [
            q / max(width - 1, 1), path.sum(), np.square(path).sum(),
            float(path[0]) if ticks else 0, float(path[-1]) if ticks else 0,
            sum(q in g.qubits for g in timed) / 15,
        ]
        for r in range(width):
            if q != r:
                adjacency[i, len(timed) + r] = noise.spatial
    for a, b in edges(width):
        i, j = len(timed) + a, len(timed) + b
        adjacency[i, j] += 1
        adjacency[j, i] += 1
    summary = np.asarray([
        width / 8, len(timed) / 40, ticks / 80,
        sum(o.name == "cx" for o in timed) / 20, noise.gate_error * 20,
        noise.z * 5, noise.zz * 5, noise.correlation_ticks / 10,
        (len(circuit.operations) - len(base.operations)) / 10,
    ], np.float32)
    return Graph(nodes, adjacency / adjacency.sum(axis=1, keepdims=True), summary)


def collate(graphs):
    limit = max(len(g.nodes) for g in graphs)
    count = len(graphs)
    nodes = np.zeros((count, limit, NODE_SIZE), np.float32)
    adjacency = np.zeros((count, limit, limit), np.float32)
    mask = np.zeros((count, limit, 1), np.float32)
    for i, g in enumerate(graphs):
        n = len(g.nodes)
        nodes[i, :n] = g.nodes
        adjacency[i, :n, :n] = g.edges
        mask[i, :n] = 1
    return tuple(torch.from_numpy(a) for a in (nodes, adjacency, mask, np.stack([g.summary for g in graphs])))


class GraphNet(nn.Module):
    """Two mean-aggregation layers with fidelity and conditional quantile heads."""

    def __init__(self, kind):
        super().__init__()
        if kind not in {"mlp", "graph", "spatiotemporal"}:
            raise ValueError("unsupported surrogate")
        self.kind = kind
        hidden = 32
        if kind != "mlp":
            self.embed = nn.Linear(NODE_SIZE, hidden)
            self.mix = nn.ModuleList(nn.Linear(2 * hidden, hidden) for _ in range(2))
        self.head = nn.Sequential(nn.Linear((NODE_SIZE if kind == "mlp" else hidden) + GLOBAL_SIZE, hidden),
                                  nn.SiLU(), nn.Linear(hidden, 2), nn.Sigmoid())

    def forward(self, nodes, adjacency, mask, summary):
        if self.kind == "graph":
            nodes = nodes.clone()
            columns = [len(GATES) + i for i in (6, 7, 8, 10, 11, 12, 13)]
            nodes[..., columns] = 0
        if self.kind != "mlp":
            nodes = torch.nn.functional.silu(self.embed(nodes)) * mask
            for layer in self.mix:
                nodes = torch.nn.functional.silu(layer(torch.cat((nodes, adjacency @ nodes), -1))) * mask
        pooled = (nodes * mask).sum(dim=1) / mask.sum(dim=1)
        return self.head(torch.cat((pooled, summary), -1))


def analytical(circuit, noise):
    """Independent depolarization heuristic with complete-mixture floor."""
    width = circuit.qubit_count
    floor = 2.0**(-width)
    return floor + (1 - floor) * (1 - noise.gate_error)**sum(len(o.qubits) for o in circuit.operations)


def tail_score(fidelity, eta, alpha=0.10):
    return eta - np.maximum(eta - np.asarray(fidelity), 0) / alpha


def multifidelity(exact, low_paired, low_independent, eta, beta, alpha=0.10):
    """Two independent sets, with exact/low sharing inputs within the first."""
    high = tail_score(exact, eta, alpha)
    paired = tail_score(low_paired, eta, alpha)
    independent = tail_score(low_independent, eta, alpha)
    if high.shape != paired.shape or not high.size or not independent.size:
        raise ValueError("empty or mismatched fidelity samples")
    return float((high - beta * paired).mean() + beta * independent.mean())


def control_weight(high, low, n, m):
    variance = float(np.var(low, ddof=1))
    return 0.0 if variance < 1e-14 else float(np.cov(high, low, ddof=1)[0, 1] / variance * m / (m + n))
