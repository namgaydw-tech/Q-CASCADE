"""Topology-conditioned features for the existing QSGT architecture."""

import numpy as np
import torch

from qcascade.qsgt import example
from qcascade.scheduling import schedule_asap
from qcascade.v3 import GATES, schedule


def device_tensors(root,circuit,scenario,paths,arcs,durations,*,conditioned=True):
    """Use the executed native timeline and physical couplings, with no new heads."""
    n=len(paths)
    width=circuit.qubit_count
    gates=len(circuit.operations)
    legacy=max((int(o.end) for o in schedule(circuit)),default=0)
    skeleton=example(circuit,scenario,np.zeros((legacy,2*width-1)),root)
    relation=skeleton.relations.copy()
    undirected=tuple(sorted({tuple(sorted(a)) for a in arcs}))
    if conditioned:
        coupling=np.eye(width,dtype=np.float32)
        for a,b in arcs:
            coupling[a,b]+=1.
        relation[2,gates:,gates:]=coupling/coupling.sum(axis=1,keepdims=True)
    names=[('id' if o.name=='I' else o.name.lower(),o.qubits) for o in circuit.operations]
    timeline=schedule_asap(names,durations)
    ticks=int(max((x.end for x in timeline),default=0))
    paths=np.asarray(paths,dtype=float)
    if paths.ndim!=3 or paths.shape[1]<ticks or paths.shape[2]!=width+len(undirected):
        raise ValueError('histories must cover the physical timeline')
    z=paths[:,:ticks,:width]*scenario.z
    zz=paths[:,:ticks,width:]*scenario.zz
    nodes=np.repeat(skeleton.circuit_graph.nodes[None],n,axis=0)
    temporal=np.zeros((n,max(ticks,1),10),dtype=np.float32)
    summary=np.repeat(skeleton.circuit_graph.summary[None],n,axis=0)
    summary[:,2]=ticks/80
    offset=len(GATES)
    for i,event in enumerate(timeline):
        a,b=int(event.start),int(event.end)
        nodes[:,i,offset+3]=a/40
        nodes[:,i,offset+4]=(b-a)/4
        local=z[:,a:b,event.qubits]
        nodes[:,i,offset+6]=local.sum(axis=(1,2))
        nodes[:,i,offset+7]=np.square(local).mean(axis=(1,2))
        pair=tuple(sorted(event.qubits))
        if pair in undirected:
            nodes[:,i,offset+8]=zz[:,a:b,undirected.index(pair)].sum(axis=1)
        temporal[:,a:b,8]+=len(pair)/width
        temporal[:,b-1,9]+=1/width
    if ticks:
        temporal[:,:,0]=np.arange(ticks)/max(ticks-1,1)
        temporal[:,:,1]=z.mean(axis=2)
        temporal[:,:,2]=np.sqrt(np.square(z).mean(axis=2))
        temporal[:,:,3]=z[:,:,0]
        temporal[:,:,4]=z[:,:,-1]
        if undirected:
            temporal[:,:,5]=zz.mean(axis=2)
            temporal[:,:,6]=np.sqrt(np.square(zz).mean(axis=2))
        temporal[:,1:,7]=np.sqrt(np.square(np.diff(z,axis=1)).mean(axis=2))
        nodes[:,gates:,offset+10]=z.sum(axis=1)
        nodes[:,gates:,offset+11]=np.square(z).sum(axis=1)
        nodes[:,gates:,offset+12]=z[:,0]
        nodes[:,gates:,offset+13]=z[:,-1]
    mask=np.ones((n,nodes.shape[1],1),np.float32)
    rewrite=np.repeat(np.asarray([[float(root!=circuit),(gates-len(root.operations))/8,(ticks-legacy)/16]],np.float32),n,axis=0)
    relation=np.repeat(relation[None],n,axis=0)
    lengths=np.full(n,max(ticks,1),np.int64)
    return tuple(torch.from_numpy(x) for x in (nodes,relation,mask,summary,temporal,lengths,rewrite))
