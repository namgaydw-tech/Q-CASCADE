"""Compact circuit rankers with deterministic, outcome-free inputs."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from qcascade.full_qsgt import CircuitAttention, pool
from qcascade.scheduling import schedule_asap
from qcascade.v3 import GATES


def features(circuit, scenario, arcs, durations, *, topology=True):
    width = circuit.qubit_count
    events = schedule_asap([('id' if op.name == 'I' else op.name.lower(), op.qubits)
                            for op in circuit.operations], durations)
    degree = np.bincount([q for q,_ in arcs], minlength=width) / max(1,width-1)
    nodes = np.zeros((max(1,len(events)),len(GATES)+5),np.float32)
    adjacent = np.zeros((len(nodes),len(nodes)),np.float32)
    previous = {}
    ticks = max((int(event.end) for event in events),default=0)
    for i, (op,event) in enumerate(zip(circuit.operations,events,strict=True)):
        nodes[i,GATES.index(event.name)] = 1
        nodes[i,len(GATES):] = [len(op.qubits)/2, int(event.start)/80,
                                (int(event.end)-int(event.start))/8,
                                np.mean(degree[list(op.qubits)]) if topology else 0,
                                np.cos(op.parameter) if op.parameter is not None else 0]
        for q in op.qubits:
            if q in previous:
                adjacent[i,previous[q]] = 1
            previous[q] = i
    adjacent /= adjacent.sum(1,keepdims=True).clip(1)
    engineered = np.asarray([width/8, len(events)/80, ticks/80,
                             sum(len(x.qubits)==2 for x in events)/20,
                             scenario.gate_error*20, scenario.z*20, scenario.zz*20,
                             scenario.correlation_ticks/16, scenario.spatial,
                             degree.mean() if topology else 0,
                             degree.max() if topology else 0],np.float32)
    return nodes,adjacent,engineered


def collate_graphs(graphs):
    count = max(len(graph[0]) for graph in graphs)
    nodes = np.zeros((len(graphs),count,len(GATES)+5),np.float32)
    adj = np.zeros((len(graphs),count,count),np.float32)
    mask = np.zeros((len(graphs),count),bool)
    for i,(x,a,_) in enumerate(graphs):
        n = len(x)
        nodes[i,:n], adj[i,:n,:n], mask[i,:n] = x,a,True
    return tuple(torch.from_numpy(x) for x in (nodes,adj,mask,np.stack([g[2] for g in graphs])))


class CompactRanker(nn.Module):
    def __init__(self, family, width=12):
        super().__init__()
        if family not in {'mlp','gnn','sage','gat'}:
            raise ValueError(family)
        self.family = family
        self.embed = nn.Linear(len(GATES)+5,width) if family!='mlp' else None
        self.combine = nn.Linear(width*(2 if family=='sage' else 1),width) if family in {'gnn','sage'} else None
        self.attention = CircuitAttention(width) if family=='gat' else None
        self.score = nn.Sequential(nn.Linear(11+(0 if family=='mlp' else width),width),
                                   nn.SiLU(),nn.Linear(width,1))

    def forward(self,nodes,adjacent,mask,summary):
        if self.embed is not None:
            state = F.silu(self.embed(nodes))*mask.unsqueeze(-1)
            if self.family=='gnn':
                state = F.silu(self.combine(state+adjacent@state))
            elif self.family=='sage':
                state = F.silu(self.combine(torch.cat((state,adjacent@state),dim=-1)))
            else:
                state = self.attention(state,adjacent)
            summary = torch.cat([summary,pool(state,mask)],dim=-1)
        return self.score(summary).squeeze(-1)


def boost_fit(x, y, rounds=24, shrink=.25):
    """Squared loss gradient boosting with fixed quantile-split stumps."""
    base = float(y.mean())
    splits = [(j,float(t)) for j, col in enumerate(x.T)
              for t in np.unique(np.quantile(col,[.2,.4,.6,.8])) if col.min()<t<col.max()]
    if not splits:
        return base,[]
    masks = np.column_stack([x[:,j]<=t for j,t in splits])
    residual = y-base
    rules = []
    for _ in range(rounds):
        left = (residual @ masks) / masks.sum(0)
        right = (residual @ ~masks) / (~masks).sum(0)
        winner = int(np.argmax(left**2*masks.sum(0)+right**2*(~masks).sum(0)))
        a,b = float(shrink*left[winner]),float(shrink*right[winner])
        residual -= np.where(masks[:,winner],a,b)
        rules.append((*splits[winner],a,b))
    return base,rules


def boost_predict(x, fit):
    base,rules = fit
    result = np.full(len(x),base,dtype=float)
    for j, threshold, left, right in rules:
        result += np.where(x[:,j]<=threshold,left,right)
    return result
