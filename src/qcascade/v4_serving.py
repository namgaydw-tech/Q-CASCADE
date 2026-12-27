"""Resident QSGT inference with bounded, versioned feature reuse."""

from collections import OrderedDict
from dataclasses import dataclass
from hashlib import sha256
import io
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn.functional import pad

from qcascade.device_qsgt import device_tensors
from qcascade.full_qsgt import FullQSGT
from qcascade.noise.device import device_history
from qcascade.scheduling import schedule_asap


FEATURE_VERSION = 'device-tensors-v1'


@dataclass(frozen=True)
class Request:
    root: object
    candidates: tuple
    scenario: object
    arcs: tuple
    durations: tuple
    history_seed: int
    conditioned: bool = True


def feature_key(request, circuit, checkpoint_digest, feature_version=FEATURE_VERSION):
    return (feature_version, checkpoint_digest, request.root, circuit,
            request.scenario, request.arcs, request.durations,
            request.history_seed, request.conditioned)


def prepare(request, circuit):
    durations = dict(request.durations)
    operations = [('id' if op.name == 'I' else op.name.lower(), op.qubits)
                  for op in circuit.operations]
    span = int(max((op.end for op in schedule_asap(operations, durations)), default=0))
    scenario = request.scenario
    edges = tuple(sorted({tuple(sorted(arc)) for arc in request.arcs}))
    fields = device_history(circuit.qubit_count, edges, span, scenario.spatial,
                            scenario.correlation_ticks, request.history_seed)
    return device_tensors(request.root, circuit, scenario, np.asarray([fields]),
                          request.arcs, durations, conditioned=request.conditioned)


def batch_graphs(graphs):
    """Right-pad node axes and causal time axes without changing valid rows."""
    nodes = max(graph[0].shape[1] for graph in graphs)
    times = max(graph[4].shape[1] for graph in graphs)
    blocks = []
    for features, relations, mask, summary, temporal, lengths, rewrite in graphs:
        n = nodes - features.shape[1]
        t = times - temporal.shape[1]
        blocks.append((pad(features, (0, 0, 0, n)), pad(relations, (0, n, 0, n)),
                       pad(mask, (0, 0, 0, n)), summary,
                       pad(temporal, (0, 0, 0, t)), lengths, rewrite))
    return tuple(torch.cat(column) for column in zip(*blocks, strict=True))


class Ranker:
    def __init__(self, checkpoint, digest, *, device='cpu', cache_entries=0):
        if cache_entries < 0:
            raise ValueError('cache capacity must be nonnegative')
        start = perf_counter()
        raw = Path(checkpoint).read_bytes()
        if sha256(raw).hexdigest() != digest:
            raise ValueError('checkpoint digest mismatch')
        self.model = FullQSGT(ablation='no_transformer')
        self.model.load_state_dict(torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True))
        self.device = torch.device(device)
        self.model.eval().to(self.device)
        self.synchronize()
        self.load_seconds = perf_counter() - start
        self.digest = digest
        self.capacity = cache_entries
        self.cache = OrderedDict()

    def synchronize(self):
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)

    def rank(self, request, *, batch=True, inference=True):
        start = perf_counter()
        graphs = []
        hits = 0
        for circuit in request.candidates:
            key = feature_key(request, circuit, self.digest)
            graph = self.cache.pop(key, None)
            if graph is None:
                graph = prepare(request, circuit)
            else:
                hits += 1
            if self.capacity:
                self.cache[key] = graph
                if len(self.cache) > self.capacity:
                    self.cache.popitem(last=False)
            graphs.append(graph)
        features_done = perf_counter()
        blocks = [batch_graphs(graphs)] if batch and graphs else graphs
        batch_done = perf_counter()
        transferred = [tuple(value.to(self.device) for value in graph) for graph in blocks]
        self.synchronize()
        transfer_done = perf_counter()
        context = torch.inference_mode if inference else torch.no_grad
        with context():
            output = [self.model(*graph)[2] for graph in transferred]
        self.synchronize()
        forward_done = perf_counter()
        values = torch.cat(output).cpu().tolist() if output else []
        order = sorted(range(len(values)), key=lambda index: (-values[index], index))
        finished = perf_counter()
        return dict(values=values, order=order, cache_hits=hits,
                    feature_seconds=features_done-start, batch_seconds=batch_done-features_done,
                    transfer_seconds=transfer_done-batch_done, forward_seconds=forward_done-transfer_done,
                    rank_seconds=finished-forward_done, worker_seconds=finished-start)
