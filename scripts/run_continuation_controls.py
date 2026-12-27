"""Paired factorial controls, dynamic schedule fixtures and warm-up diagnosis."""

from dataclasses import asdict
from itertools import combinations,product
import json
import subprocess
import time

import numpy as np
import torch
from qiskit import QuantumCircuit,transpile
from qiskit.quantum_info import DensityMatrix,Operator,Statevector
from mqt.bench import BenchmarkLevel,get_benchmark

from generate_full_qsgt import ROOT,sha
from qcascade.device_qsgt import device_tensors
from qcascade.noise.device import DeviceCircuit,device_history
from qcascade.noise.evolution import Scenario
from qcascade.policy import RewriteEnvironment,lower_cvar,make_policy,rollout
from qcascade.rewriting.actions import from_qiskit,to_qiskit
from qcascade.rewriting.routing import NATIVE_BASIS,route_directed
from qcascade.scheduling.dynamic import compile_dynamic
from qcascade.statistics import holm_adjust,paired_signflip
from run_continuation_compiler import circuit_fixture,net,paths,ticks
from run_final_compiler import DeviceScorer

OUT=ROOT/'artifacts/continuation_controls'
CFG=ROOT/'configs/continuation_controls.json'


def dynamic_checks():
    cases=[]
    tele=get_benchmark('teleportation',BenchmarkLevel.ALG,3)
    reset=QuantumCircuit(2,1)
    reset.h(0); reset.measure(0,0)
    with reset.if_test((reset.clbits[0],True)) as other:
        reset.x(1); reset.delay(4,1)
    with other: reset.reset(1)
    reset.cx(0,1)
    for name,circuit in (('teleportation',tele),('reset_delay',reset)):
        for basis in (('sx','rz','x','cx'),('rx','rz','cx')):
            durations={'rx':2,'sx':2,'rz':0,'x':3,'cx':5,'measure':6,'reset':5}
            native,events,proof=compile_dynamic(circuit,basis,durations,feedback_ticks=8)
            cases.append(dict(case=name,basis=basis,events=[asdict(e) for e in events],proof=proof,
                              makespan=max(e.end for e in events),instructions=native.size()))
    return cases


def rank_warmup(cfg):
    root_qc=route_directed(circuit_fixture('exchange',3,cfg['diagnostic_seed']),[(0,1),(1,2),(2,0)])
    root=from_qiskit(root_qc)
    scorer=DeviceScorer(root_qc,[(0,1),(1,2),(2,0)])
    model=net('conditioned')
    scene=Scenario(.03,.042,.021,8,.6)
    rows=[]
    for j in range(cfg['diagnostic_repetitions']):
        start=time.perf_counter()
        graph=device_tensors(root,root,scene,paths(scorer,scene,[cfg['diagnostic_seed']+j],ticks(root,scorer)),scorer.arcs,scorer.durations)
        prepared=time.perf_counter()
        with torch.no_grad(): model(*graph)
        rows.append(dict(features=prepared-start,model=time.perf_counter()-prepared))
    return rows


def policy(seed,name):
    source=ROOT/'artifacts/advanced_rl'
    rows=json.loads((source/'results.json').read_bytes())['training']
    entry=next(r for r in rows if r['seed']==seed and r['method']==name)
    file=source/entry['checkpoint']
    assert sha(file.read_bytes())==entry['sha256']
    model=make_policy(seed)
    model.load_state_dict(torch.load(file,map_location='cpu',weights_only=True))
    return model.eval()


def factorial(cfg):
    edges=[(0,1),(1,2)]
    arcs=[(a,b) for u,v in edges for a,b in ((u,v),(v,u))]
    env=RewriteEnvironment(frozenset(arcs),frozenset(x.upper() for x in NATIVE_BASIS),2)
    policies=[policy(cfg['training_seed'],m) for m in ('robust_pg','counterfactual_pg')]
    factors=list(product((-1,1),repeat=4))
    rows=[]
    for i,family in enumerate(cfg['families']):
        raw=circuit_fixture(family,3,cfg['root_seed']+i)
        native=route_directed(raw,arcs)
        root=from_qiskit(native)
        with torch.no_grad(): candidates=[rollout(env,m,root,2,None,deterministic=True)[0] for m in policies]
        assert all(Operator(raw).equiv(Operator(to_qiskit(c)),atol=1e-8,rtol=0) for c in candidates)
        initial=DensityMatrix.from_int(0,8)
        ideal=Statevector.from_instruction(raw).data
        for spatial,temporal,clock,credit in factors:
            chosen=candidates[credit==1]
            durations={'h':2,'sx':2,'x':2,'rz':1,'rx':2,'cx':5}
            device=DeviceCircuit(to_qiskit(chosen),edges,durations,gate_index_clock=clock==-1)
            values=[]
            for j in range(cfg['histories']):
                key=cfg['field_base']+1000*i+j
                field=device_history(3,edges,device.ticks,.55 if spatial==1 else 0.,8 if temporal==1 else .02,key)
                observed=device.evolve(initial,field,thermal=[(5200,6800)]*3,gate_error={},
                                       native_error={'cx':.025,'h':.004,'rx':.003,'sx':.004,'x':.004,'rz':.001},z=.046,zz=.023)
                values.append(float(np.vdot(ideal,observed.data@ideal).real))
            rows.append(dict(root=i,family=family,level=[spatial,temporal,clock,credit],ticks=device.ticks,
                             fidelity=values,cvar={str(a):lower_cvar(values,a) for a in cfg['alpha_levels']}))
    effects=[]
    for degree in (1,2):
        for axes in combinations(range(4),degree):
            contrasts=[]
            for i in range(len(cfg['families'])):
                cohort=[r for r in rows if r['root']==i]
                contrasts.append(float(np.mean([(2*np.prod([r['level'][a] for a in axes]))*np.mean(r['fidelity']) for r in cohort])))
            effects.append(dict(effect=' × '.join(cfg['factors'][a] for a in axes),difference=float(np.mean(contrasts)),
                                root_contrasts=contrasts,p=paired_signflip(contrasts)))
    for row,p in zip(effects,holm_adjust([r['p'] for r in effects]),strict=True): row['holm']=float(p)
    return rows,effects


def run():
    raw=CFG.read_bytes()
    source=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    if OUT.exists() or raw!=subprocess.check_output(['git','show',f'{source}:configs/{CFG.name}'],cwd=ROOT):
        raise RuntimeError('use committed controls in a fresh output location')
    cfg=json.loads(raw)
    torch.set_num_threads(1)
    start=time.perf_counter()
    dynamics=dynamic_checks()
    warmup=rank_warmup(cfg)
    rows,effects=factorial(cfg)
    result=dict(source_commit=source,config_sha256=sha(raw),dynamic=dynamics,warmup=warmup,rows=rows,effects=effects,
                exact_calls=len(rows)*cfg['histories'],wall_seconds=time.perf_counter()-start)
    OUT.mkdir()
    data=(json.dumps(result,indent=2)+'\n').encode()
    (OUT/'results.json').write_bytes(data)
    (OUT/'SHA256SUMS').write_bytes(f'{sha(data)}  results.json\n'.encode())
    print(len(dynamics),result['exact_calls'],warmup,flush=True)


if __name__=='__main__': run()
