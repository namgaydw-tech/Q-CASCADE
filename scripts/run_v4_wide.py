"""Bounded trajectory precision study with exact small-width references."""

from dataclasses import asdict
import json
from time import perf_counter

import numpy as np
import psutil
from qiskit import qasm2
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator

from generate_full_qsgt import ROOT
from qcascade.deadline import DeadlineWorker
from qcascade.noise.evolution import PreparedCircuit, Scenario, history
from qcascade.policy import duration_ticks, lower_cvar
from qcascade.rewriting.actions import to_qiskit
from qcascade.trajectories import trajectory_fidelities
from run_continuation_wide import setup
from run_v4_serving import record, registered


CONFIG = ROOT/'configs/v4/wide.json'
OUT = ROOT/'artifacts/v4/wide'


def sample(resource,index,due,emit):
    cfg,roots = resource
    width,draws = cfg['widths'][index],cfg['draws'][index]
    root,chosen,_ = roots[width]
    scenario = Scenario(**cfg['scenario'])
    ticks = int(max(duration_ticks(root),duration_ticks(chosen)))
    for i in range(cfg['max_histories']):
        if perf_counter()>=due:
            return
        key = cfg['field_seed']+1000*width+i
        field = history(width,ticks,scenario,key)
        emit(('started_history',key))
        a = trajectory_fidelities(root,scenario,field,draws,key+100000)
        b = trajectory_fidelities(chosen,scenario,field,draws,key+100000)
        independent = trajectory_fidelities(chosen,scenario,field,draws,key+200000)
        emit(('history',[key,a.tolist(),b.tolist(),independent.tolist()]))
    emit(('rss',psutil.Process().memory_info().rss))


def vector_cvar(a, alpha):
    ordered = np.sort(a,axis=-1)
    mass = len(ordered[0])*alpha
    k = int(mass)
    return (ordered[...,:k].sum(axis=-1)+(mass-k)*ordered[...,k])/mass


def precision(histories,cfg,width):
    n = len(histories)
    levels = cfg['levels']
    results = {}
    if n:
        raw = np.asarray([r[1:] for r in histories])
        values = raw.mean(axis=2)
        first,second = np.split(raw,2,axis=2)
    full = n==cfg['max_histories']
    for alpha in levels:
        tail_n = int(n*alpha+1e-12)
        outcome = dict(effective_tail=tail_n,effect=None,interval=None,half_width=None,split_gap=None)
        if full and tail_n>=cfg['min_effective_tail']:
            rng = np.random.default_rng(cfg['bootstrap_seed']+width)
            sample_indices = rng.integers(n,size=(cfg['bootstrap_draws'],n))
            effects = vector_cvar(values[:,1][sample_indices],alpha)-vector_cvar(values[:,0][sample_indices],alpha)
            p = .05/(2*len(levels)*len(cfg['widths']))
            lo,hi = np.quantile(effects,[p,1-p]).tolist()
            split = [lower_cvar(x[:,1].mean(axis=1),alpha)-lower_cvar(x[:,0].mean(axis=1),alpha)
                     for x in (first,second)]
            half,gap = (hi-lo)/2,abs(split[0]-split[1])
            outcome.update(half_width=half,split_gap=gap)
            if half<=cfg['maximum_half_width'] and gap<=cfg['maximum_split_gap']:
                outcome.update(effect=lower_cvar(values[:,1],alpha)-lower_cvar(values[:,0],alpha),interval=[lo,hi])
        results[str(alpha)] = outcome
    return results


def simulator_checks(roots,cfg):
    scenario = Scenario(**cfg['scenario'])
    rows = []
    for width in cfg['widths']:
        root,_,_ = roots[width]
        qc = to_qiskit(root)
        start = perf_counter()
        ideal = Statevector.from_instruction(qc).data
        statevector_s = perf_counter()-start
        qc.save_statevector()
        start = perf_counter()
        mps = AerSimulator(method='matrix_product_state',max_parallel_threads=1).run(qc).result()
        mps_s = perf_counter()-start
        simulated = np.asarray(mps.data(0)['statevector'])
        row = dict(width=width,statevector_seconds=statevector_s,mps_seconds=mps_s,
                   mps_ideal_infidelity=float(max(0,1-abs(np.vdot(ideal,simulated))**2)),
                   available_aer_devices=list(AerSimulator().available_devices()),reference=[])
        if width in cfg['reference_widths']:
            dense = PreparedCircuit(to_qiskit(root))
            for k in range(4):
                key = cfg['field_seed']+7000+100*width+k
                field = history(width,int(duration_ticks(root)),scenario,key)
                start = perf_counter()
                reference = dense.metrics(scenario,field)[0]
                dense_s = perf_counter()-start
                start = perf_counter()
                samples = trajectory_fidelities(root,scenario,field,1024,key+10000)
                row['reference'].append(dict(field_seed=key,reference=reference,dense_seconds=dense_s,
                    trajectory_seconds=perf_counter()-start,draws=len(samples),mean=float(samples.mean()),
                    standard_error=float(samples.std(ddof=1)/np.sqrt(len(samples)))))
        rows.append(row)
    return rows


def run():
    source, digest, cfg = registered(CONFIG)
    if (OUT/'results.json').exists():
        raise FileExistsError(OUT)
    OUT.mkdir(parents=True,exist_ok=True)
    _,roots = setup(cfg)
    worker = DeadlineWorker(setup,sample,cfg)
    rows = []
    try:
        for index,width in enumerate(cfg['widths']):
            path = OUT/f'width-{width}.json'
            if path.exists():
                row = json.loads(path.read_bytes())
                assert row['source_commit']==source and row['config_sha256']==digest
            else:
                receipt = worker.search(index,cfg['seconds'][index])
                root,chosen,proof = roots[width]
                hist = [x['value'] for x in receipt.events if x['event']=='history']
                conditional = {}
                if len(hist)>1:
                    means = np.asarray([entry[1:] for entry in hist]).mean(axis=2)
                    for name,j in (('paired',1),('independent',2)):
                        effects = means[:,j]-means[:,0]
                        conditional[name] = dict(variance=float(effects.var(ddof=1)),mean=float(effects.mean()))
                row = dict(source_commit=source,config_sha256=digest,width=width,cap=cfg['seconds'][index],
                           draws=cfg['draws'][index],original=qasm2.dumps(to_qiskit(root)),
                           candidate=qasm2.dumps(to_qiskit(chosen)),proof=proof,receipt=asdict(receipt),
                           histories=len(hist),conditional=conditional,tail=precision(hist,cfg,width))
                path.write_bytes((json.dumps(row,indent=2)+'\n').encode())
            rows.append(row)
            print(width,row['histories'],row['receipt']['elapsed'],flush=True)
    finally:
        worker.close()
    checks = simulator_checks(roots,cfg)
    record(OUT,dict(source_commit=source,config_sha256=digest,setup=worker.setup_seconds,
                    cleanup=worker.cleanup_seconds,rows=rows,simulator_checks=checks))


if __name__=='__main__':
    run()
