"""Typed circuit graphs and masked physical-time surrogate architectures."""

from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

from qcascade.noise.evolution import edges
from qcascade.v3 import GLOBAL_SIZE, NODE_SIZE, Graph, collate, graph, schedule

TEMPORAL_SIZE = 10


@dataclass(frozen=True)
class Example:
    circuit_graph: Graph
    relations: np.ndarray
    time: np.ndarray


def spatial_covariance(width, spatial):
    """Equicorrelation across Z and nearest-neighbor ZZ field channels."""
    if width < 1 or not 0 <= spatial <= 1:
        raise ValueError("invalid covariance dimensions or correlation")
    n = 2 * width - 1
    return (1 - spatial) * np.eye(n) + spatial * np.ones((n, n))


def example(circuit, scenario, path, original):
    state = graph(circuit, scenario, path, original)
    events = schedule(circuit)
    width = circuit.qubit_count
    gate_count = len(events)
    ticks = int(max((gate.end for gate in events), default=0))
    relations = np.zeros((3, len(state.nodes), len(state.nodes)), np.float32)
    previous = {}
    temporal = np.zeros((max(ticks, 1), TEMPORAL_SIZE), np.float32)
    for i, op in enumerate(events):
        for q in op.qubits:
            relations[1, i, gate_count + q] = relations[1, gate_count + q, i] = 1
            if q in previous:
                relations[0, i, previous[q]] = 1
            previous[q] = i
        temporal[int(op.start):int(op.end), 8] += len(op.qubits) / width
        temporal[int(op.end)-1, 9] += 1.0 / width
    qubit_cov = spatial_covariance(width, scenario.spatial)[:width, :width].copy()
    np.fill_diagonal(qubit_cov, 0)
    for a, b in edges(width):
        qubit_cov[a, b] += 1
        qubit_cov[b, a] += 1
    relations[2, gate_count:, gate_count:] = qubit_cov
    relations /= np.maximum(relations.sum(axis=2, keepdims=True), 1)
    if ticks:
        z = scenario.z * path[:ticks, :width]
        temporal[:, 0] = np.arange(ticks) / max(ticks - 1, 1)
        temporal[:, 1] = z.mean(axis=1)
        temporal[:, 2] = np.sqrt(np.square(z).mean(axis=1))
        temporal[:, 3] = z[:, 0]
        temporal[:, 4] = z[:, -1]
        if width > 1:
            zz = scenario.zz * path[:ticks, width:]
            temporal[:, 5] = zz.mean(axis=1)
            temporal[:, 6] = np.sqrt(np.square(zz).mean(axis=1))
        temporal[1:, 7] = np.sqrt(np.square(np.diff(z, axis=0)).mean(axis=1))
    return Example(state, relations, temporal)


def batch(examples):
    nodes, _, mask, summary = collate([x.circuit_graph for x in examples])
    length = max(len(x.time) for x in examples)
    temporal = torch.zeros(len(examples), length, TEMPORAL_SIZE)
    rel = torch.zeros(len(examples), 3, nodes.shape[1], nodes.shape[1])
    lengths = torch.tensor([len(x.time) for x in examples], dtype=torch.long)
    for k, x in enumerate(examples):
        n = len(x.circuit_graph.nodes)
        rel[k, :, :n, :n] = torch.from_numpy(x.relations)
        temporal[k, :len(x.time)] = torch.from_numpy(x.time)
    return nodes, rel, mask, summary, temporal, lengths


class TemporalSurrogate(nn.Module):
    """Shared fixed-size head with alternative graph and sequence streams."""

    def __init__(self, kind):
        super().__init__()
        if kind not in {"mlp", "gnn", "gru", "transformer", "qsgt", "qsgt_no_field", "qsgt_no_edges"}:
            raise ValueError("unknown model kind")
        self.kind = kind
        self.graph_enabled = kind in {"gnn", "qsgt", "qsgt_no_field", "qsgt_no_edges"}
        self.temporal_enabled = kind in {"gru", "transformer", "qsgt", "qsgt_no_field", "qsgt_no_edges"}
        hidden = 24
        self.embed = nn.Linear(NODE_SIZE, hidden)
        if self.graph_enabled:
            self.messages = nn.ModuleList(nn.Linear(hidden * 4, hidden) for _ in range(2))
        if self.temporal_enabled:
            self.time_embed = nn.Linear(TEMPORAL_SIZE, hidden)
            if kind == "gru":
                self.sequence = nn.GRU(hidden, hidden, batch_first=True)
            else:
                block = nn.TransformerEncoderLayer(d_model=hidden, nhead=4, dim_feedforward=48,
                                                   dropout=0, activation="gelu", batch_first=True)
                self.sequence = nn.TransformerEncoder(block, 1, enable_nested_tensor=False)
            self.gate = nn.Linear(2 * hidden, hidden)
        self.head = nn.Sequential(nn.Linear(hidden + GLOBAL_SIZE, hidden), nn.SiLU(),
                                  nn.Linear(hidden, 2), nn.Sigmoid())

    def forward(self, nodes, relations, mask, summary, temporal, lengths):
        if self.kind == "qsgt_no_field":
            nodes = nodes.clone()
            offset = NODE_SIZE - 15
            nodes[..., [offset+i for i in (6, 7, 8, 10, 11, 12, 13)]] = 0
            temporal = temporal.clone()
            temporal[..., 1:8] = 0
        h = torch.nn.functional.silu(self.embed(nodes)) * mask
        if self.graph_enabled:
            if self.kind == "qsgt_no_edges":
                relations = torch.zeros_like(relations)
            for layer in self.messages:
                received = [relations[:, r] @ h for r in range(3)]
                h = torch.nn.functional.silu(layer(torch.cat([h, *received], dim=-1))) * mask
        pooled = h.sum(dim=1) / mask.sum(dim=1)
        if self.temporal_enabled:
            t = self.time_embed(temporal)
            if self.kind == "gru":
                packed = pack_padded_sequence(t, lengths.cpu(), batch_first=True, enforce_sorted=False)
                _, hidden = self.sequence(packed)
                sequence = hidden[0]
            else:
                padding = torch.arange(t.shape[1], device=t.device)[None, :] >= lengths.to(t.device)[:, None]
                tokens = self.sequence(t, src_key_padding_mask=padding)
                sequence = (tokens * (~padding).unsqueeze(-1)).sum(dim=1) / lengths.to(t.device)[:, None]
            gate = torch.sigmoid(self.gate(torch.cat([pooled, sequence], dim=-1)))
            pooled = pooled * gate + sequence * (1 - gate)
        return self.head(torch.cat([pooled, summary], dim=-1))


def projected_noise(center, coordinates):
    """Bound a synthetic perturbation in physically interpretable units."""
    from qcascade.noise.evolution import Scenario

    point = np.asarray(coordinates, float)
    if point.shape != (5,) or not np.isfinite(point).all():
        raise ValueError("expected five finite coordinates")
    point = np.clip(point, -1.0, 1.0)
    p, z, zz, tau = np.exp(point[:4] * math.log(1.5)) * [
        center.gate_error, center.z, center.zz, center.correlation_ticks]
    spatial = np.clip(center.spatial + .2 * point[4], 0.0, 1.0)
    return Scenario(min(float(p), 1.0), float(z), float(zz), float(tau), float(spatial))
