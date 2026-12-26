"""Batch physical-path features while sharing each circuit's graph structure."""

from functools import lru_cache

import numpy as np
import torch

from qcascade.qsgt import TEMPORAL_SIZE, example
from qcascade.v3 import GATES, schedule


@lru_cache(maxsize=64)
def structure(circuit, scenario, original):
    events = schedule(circuit)
    ticks = int(max((item.end for item in events), default=0))
    sample = example(circuit, scenario, np.zeros((ticks, 2*circuit.qubit_count-1)), original)
    return events, ticks, sample


def pack(circuit, scenario, paths, original):
    """Numerically equivalent to per-path Example construction."""
    events, ticks, baseline = structure(circuit, scenario, original)
    width = circuit.qubit_count
    n = paths.shape[0]
    nodes = np.repeat(baseline.circuit_graph.nodes[None], n, axis=0)
    times = np.repeat(baseline.time[None], n, axis=0)
    offset = len(GATES)
    if ticks:
        z = paths[:, :ticks, :width] * scenario.z
        zz = paths[:, :ticks, width:] * scenario.zz
        z_square = np.square(z)
        starts = np.array([int(op.start) for op in events])
        stops = np.array([int(op.end) for op in events])
        first = np.array([min(op.qubits) for op in events])
        last = np.array([max(op.qubits) for op in events])
        pairs = first != last
        durations = stops-starts
        integral = np.pad(np.cumsum(z, axis=1), ((0,0),(1,0),(0,0)))
        energy = np.pad(np.cumsum(z_square, axis=1), ((0,0),(1,0),(0,0)))
        nodes[:, :len(events), offset+6] = (
            integral[:, stops, first]-integral[:, starts, first]
            + (integral[:, stops, last]-integral[:, starts, last])*pairs)
        nodes[:, :len(events), offset+7] = (
            energy[:, stops, first]-energy[:, starts, first]
            + (energy[:, stops, last]-energy[:, starts, last])*pairs)/(durations*(1+pairs))
        adjacent = np.flatnonzero(pairs & (last == first+1))
        if len(adjacent):
            phases = np.pad(np.cumsum(zz, axis=1), ((0,0),(1,0),(0,0)))
            a = first[adjacent]
            nodes[:, adjacent, offset+8] = phases[:,stops[adjacent],a]-phases[:,starts[adjacent],a]
        nodes[:, len(events):, offset+10] = z.sum(axis=1)
        nodes[:, len(events):, offset+11] = z_square.sum(axis=1)
        nodes[:, len(events):, offset+12] = z[:,0,:]
        nodes[:, len(events):, offset+13] = z[:,-1,:]
        times[:,:,1] = z.mean(axis=2)
        times[:,:,2] = np.sqrt(z_square.mean(axis=2))
        times[:,:,3] = z[:,:,0]
        times[:,:,4] = z[:,:,-1]
        if width > 1:
            times[:,:,5] = zz.mean(axis=2)
            times[:,:,6] = np.sqrt(np.square(zz).mean(axis=2))
        times[:,1:,7] = np.sqrt(np.square(np.diff(z,axis=1)).mean(axis=2))
    return nodes, baseline.relations, baseline.circuit_graph.summary, times


def paired_features(original, candidate, scenario, paths):
    sets = [pack(c, scenario, paths, original) for c in (original,candidate)]
    n = len(paths)
    slots = max(item[0].shape[1] for item in sets)
    ticks = max(item[3].shape[1] for item in sets)
    nd = sets[0][0].shape[2]
    gd = len(sets[0][2])
    nodes = np.zeros((2*n,slots,nd),np.float32)
    relations = np.zeros((2*n,3,slots,slots),np.float32)
    mask = np.zeros((2*n,slots,1),np.float32)
    summary = np.zeros((2*n,gd),np.float32)
    temporal = np.zeros((2*n,ticks,TEMPORAL_SIZE),np.float32)
    lengths = np.zeros(2*n,np.int64)
    for phase,(features,rel,meta,timestamps) in enumerate(sets):
        s,t = features.shape[1],timestamps.shape[1]
        nodes[phase::2,:s] = features
        relations[phase::2,:,:s,:s] = rel
        mask[phase::2,:s] = 1
        summary[phase::2] = meta
        temporal[phase::2,:t] = timestamps
        lengths[phase::2] = t
    return tuple(torch.from_numpy(x) for x in (nodes,relations,mask,summary,temporal,lengths))


def single_features(original, candidate, scenario, paths):
    nodes, relations, summary, temporal = pack(candidate, scenario, paths, original)
    n, slots = nodes.shape[:2]
    rel = np.repeat(relations[None], n, axis=0)
    mask = np.ones((n,slots,1),np.float32)
    summaries = np.repeat(summary[None], n, axis=0)
    lengths = np.full(n, temporal.shape[1], np.int64)
    return tuple(torch.from_numpy(v) for v in (nodes,rel,mask,summaries,temporal,lengths))
