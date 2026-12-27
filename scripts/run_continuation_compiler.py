"""Independent paired refinement from one shared Qiskit initializer."""

from collections import defaultdict
from dataclasses import asdict
import json
import subprocess
import sys
import time

import numpy as np
import torch
from qiskit import QuantumCircuit, qasm2, transpile
from qiskit.quantum_info import Operator

from generate_full_qsgt import ROOT,sha
from qcascade.deadline import DeadlineWorker
from qcascade.device_qsgt import device_tensors
from qcascade.full_qsgt import FullQSGT
from qcascade.noise.device import device_history
from qcascade.noise.evolution import Scenario
from qcascade.policy import lower_cvar
from qcascade.rewriting.actions import from_qiskit,to_qiskit
from qcascade.rewriting.routing import NATIVE_BASIS,restore_virtual_output,route_directed
from qcascade.scheduling import schedule_asap
from qcascade.statistics import holm_adjust,paired_signflip
from qcascade.verification.partitions import exact_permutation_match
from run_final_compiler import DeviceScorer,arcs_for,historical_operators,option_pool,qasm


CONFIG=ROOT/'configs/continuation_compiler.json'
FREEZE=ROOT/'configs/continuation_frozen.json'
MODEL_ROOT=ROOT/'artifacts/continuation_qsgt'
OUT=ROOT/'artifacts/continuation_compiler'
METHODS=('initializer','structural','guided','structural_lifetime')


def head():
    return subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()


def freeze():
    training=(MODEL_ROOT/'results.json').read_bytes()
    metadata=json.loads(training)
    record=dict(training_sha256=sha(training),config_sha256=sha(CONFIG.read_bytes()),
                checkpoints={k:v['sha256'] for k,v in metadata['runs'].items()})
    FREEZE.write_bytes((json.dumps(record,indent=2)+'\n').encode())


def circuit_fixture(family,width,seed):
    rng=np.random.default_rng(seed)
    circuit=QuantumCircuit(width)
    for q in range(width): circuit.ry(float(rng.uniform(-1,1)),q)
    if family=='exchange':
        for q in range(width-1): circuit.rxx(float(rng.uniform(.2,1.2)),q,(q+2)%width)
    elif family=='phase_parity':
        for q in range(1,width): circuit.cx(q,0)
        circuit.rz(float(rng.uniform(.2,1.2)),0)
        for q in reversed(range(1,width)): circuit.cx(q,0)
    elif family=='multiplex':
        for q in range(width-1): circuit.cry(float(rng.uniform(.2,1.2)),q,width-1)
    else:
        raise ValueError(family)
    for q in range(width): circuit.rz(float(rng.uniform(-.8,.8)),q)
    return circuit


def precompute(cfg):
    previous=historical_operators()
    locked=json.loads((ROOT/'artifacts/final_compiler/results.json').read_bytes())
    previous.extend(Operator(qasm(r['input_qasm'])) for r in locked['rows'])
    cases=[]
    for i,(family,width) in enumerate((f,w) for f in cfg['families'] for w in cfg['widths']):
        raw=circuit_fixture(family,width,cfg['root_seed']+i)
        operator=Operator(raw)
        assert not any(exact_permutation_match(operator,old) is not None for old in previous if old.num_qubits==width)
        previous.append(operator)
        arcs=arcs_for('outward_star' if i%2==0 else 'alternating_chord',width)
        then,cpu=time.perf_counter(),time.process_time()
        base=restore_virtual_output(transpile(raw,basis_gates=list(NATIVE_BASIS),optimization_level=3,seed_transpiler=35))
        initialized=route_directed(base,arcs)
        initial_time=time.perf_counter()-then
        initial_cpu=time.process_time()-cpu
        then,cpu=time.perf_counter(),time.process_time()
        root=from_qiskit(initialized)
        pool=option_pool(root,2,cfg['candidate_limit'])
        alternate=from_qiskit(route_directed(base,arcs,persistent=False))
        if alternate not in pool:
            pool.append(alternate)
        pool=[root,*sorted(set(pool)-{root},key=lambda c:(len(c.operations),repr(c)))[:cfg['candidate_limit']]]
        for c in pool:
            assert operator.equiv(Operator(to_qiskit(c)),atol=1e-8,rtol=0)
            assert all(o.name!='CX' or o.qubits in arcs for o in c.operations)
        cases.append(dict(case=i,family=family,width=width,arcs=arcs,source_qasm=qasm2.dumps(transpile(raw,basis_gates=list(NATIVE_BASIS),optimization_level=0)),
                          qasm=[qasm2.dumps(to_qiskit(c)) for c in pool],init_seconds=initial_time,init_cpu=initial_cpu,
                          pool_seconds=time.perf_counter()-then,pool_cpu=time.process_time()-cpu))
    return cases


def net(name):
    model=FullQSGT(ablation='no_transformer').eval()
    model.load_state_dict(torch.load(MODEL_ROOT/f'{name}.pt',weights_only=True,map_location='cpu'))
    return model


def setup(cases,cfg,neural):
    torch.set_num_threads(1)
    return (cases,cfg,net('conditioned') if neural else None)


def ticks(circuit,backend):
    return int(max((g.end for g in schedule_asap([(o.name.lower(),o.qubits) for o in circuit.operations],backend.durations)),default=0))


def paths(backend,scenario,keys,t):
    return np.stack([device_history(backend.width,backend.edges,t,scenario.spatial,scenario.correlation_ticks,k) for k in keys])


def search(resource,index,due,emit):
    cases,cfg,model=resource
    case=cases[index]
    circuits=[from_qiskit(qasm(raw)) for raw in case['qasm']]
    if len(circuits)==1:
        emit(('no_proposals',None)); return
    root=circuits[0]
    scorer=DeviceScorer(qasm(case['qasm'][0]),case['arcs'])
    durations=[ticks(c,scorer) for c in circuits]
    order=list(range(1,len(circuits)))
    scenes=[Scenario(**row) for row in cfg['scenarios']]
    base=cfg['field_seed']+10000*index
    if model is None:
        order.sort(key=lambda i:(durations[i],len(circuits[i].operations),i))
    else:
        ranks={}
        for i,c in enumerate(circuits[1:],1):
            graph=device_tensors(root,c,scenes[-1],paths(scorer,scenes[-1],[base+800],durations[i]),case['arcs'],scorer.durations)
            with torch.no_grad():
                ranks[i]=float(model(*graph)[2][0])
        order.sort(key=lambda i:(-ranks[i],durations[i],i))
        emit(('ranks',ranks))
    emit(('ordered',order))
    histories=[list(range(base+100*j,base+100*j+cfg['selection_fields'])) for j in range(len(scenes))]
    rates=[]

    def score(i):
        values=[]
        for j,(s,keys) in enumerate(zip(scenes,histories,strict=True)):
            part=[]
            for key in keys:
                if time.perf_counter()>=due: return None
                emit(('started_atom',[i,j,key]))
                start=time.perf_counter()
                y=float(scorer.exact(circuits[i],s,[key])[0])
                elapsed=time.perf_counter()-start
                rates.append(elapsed/max(durations[i],1))
                part.append(y)
                emit(('atom',[i,j,key,elapsed,y]))
            values.append(lower_cvar(part,cfg['outer_alpha']))
        return min(values)

    baseline=score(0)
    if baseline is None: return
    best=baseline+cfg['candidate_margin']
    for i in order:
        estimate=max(rates)*max(durations[i],1)*len(scenes)*cfg['selection_fields']*1.15
        if time.perf_counter()+estimate>=due:
            emit(('rejected_runtime',[i,estimate])); continue
        value=score(i)
        if value is None: return
        emit(('candidate',[i,value,baseline,estimate]))
        if value>best:
            best=value
            emit(('selected',i))


def statistics(rows,cfg):
    groups=defaultdict(list)
    for row in rows: groups[row['family']].append(row)
    def differences(method):
        return [np.array([r['arms']['guided']['cvar']-r['arms'][method]['cvar'] for r in g]) for g in groups.values()]
    primary=differences('structural')
    rng=np.random.default_rng(cfg['bootstrap_seed'])
    n=cfg['bootstrap_draws']
    m=len(primary)
    index=rng.integers(m,size=(n,m))
    within=np.stack([v[rng.integers(len(v),size=(n,m,len(v)))].mean(axis=-1) for v in primary])
    values=within[index,np.arange(n)[:,None],np.arange(m)[None,:]].mean(axis=1)
    interval=np.quantile(values,[.025,.975]).tolist()
    other=('initializer','structural_lifetime')
    p=holm_adjust([paired_signflip([float(v.mean()) for v in differences(k)]) for k in other])
    return dict(effect=float(np.mean([v.mean() for v in primary])),interval=interval,criterion=interval[0]>cfg['meaningful_gain'],
                secondary=dict(zip(other,p.tolist())),mean_cvar={k:float(np.mean([r['arms'][k]['cvar'] for r in rows])) for k in METHODS})


def run():
    source=head()
    if OUT.exists(): raise RuntimeError('preserve completed study data')
    for file in (CONFIG,FREEZE):
        assert file.read_bytes()==subprocess.check_output(['git','show',f'{source}:configs/{file.name}'],cwd=ROOT)
    cfg=json.loads(CONFIG.read_bytes())
    freeze_record=json.loads(FREEZE.read_bytes())
    training_path=MODEL_ROOT/'results.json'
    training=json.loads(training_path.read_bytes())
    assert sha(training_path.read_bytes())==freeze_record['training_sha256']
    assert sha(CONFIG.read_bytes())==freeze_record['config_sha256']
    assert all(sha((MODEL_ROOT/f'{k}.pt').read_bytes())==v for k,v in freeze_record['checkpoints'].items())
    torch.set_num_threads(1)
    cases=precompute(cfg)
    start=time.perf_counter()
    workers={name:DeadlineWorker(setup,search,cases,cfg,name=='guided') for name in METHODS if name!='initializer'}
    fine=training['runs']['conditioned']
    offline=fine['train_wall_seconds']+fine['feature_wall_seconds']
    extra=offline/cfg['lifetime_uses']
    rows=[]
    architectures={name:net(name) for name in ('conditioned','masked')}
    OUT.mkdir()
    try:
        for case in cases:
            backend=DeviceScorer(qasm(case['qasm'][0]),case['arcs'])
            circuits=[from_qiskit(qasm(text)) for text in case['qasm']]
            choices={'initializer':dict(elapsed=0.,killed=False,events=[],selected=0,cpu_seconds=0.,setup_seconds=0.,cleanup_seconds=0.)}
            rng=np.random.default_rng(cfg['field_seed']+case['case'])
            for method in rng.permutation(tuple(workers)):
                worker=workers[method]
                allowance=min(cfg['maximum_lifetime_seconds'],cfg['deadline_seconds']+(extra if method=='structural_lifetime' else 0.))
                setup_start,cleanup_start=worker.setup_seconds,worker.cleanup_seconds
                result=worker.search(case['case'],allowance)
                choices[method]=dict(asdict(result),allowance=allowance,setup_seconds=worker.setup_seconds-setup_start,
                                     cleanup_seconds=worker.cleanup_seconds-cleanup_start)
            scored={}
            predictions={}
            for case_arm,receipt in choices.items():
                index=receipt['selected']
                if index not in scored:
                    results=[]
                    for j,record in enumerate(cfg['scenarios']):
                        scenario=Scenario(**record)
                        base=cfg['field_seed']+10000*case['case']+1000+100*j
                        keys=list(range(base,base+cfg['evaluation_fields']))
                        circuit=circuits[index]
                        exact=backend.exact(circuit,scenario,keys)
                        results.append(exact.tolist())
                        for name,model in architectures.items():
                            features=device_tensors(circuits[0],circuit,scenario,paths(backend,scenario,keys,ticks(circuit,backend)),case['arcs'],backend.durations,conditioned=name=='conditioned')
                            with torch.no_grad(): prediction=model(*features)[0].numpy()
                            predictions.setdefault(name,[]).append(dict(candidate=index,scenario=j,mae=float(abs(prediction-exact).mean()),estimated=prediction.tolist()))
                    scored[index]=results
                receipt.update(samples=scored[index],cvar=min(lower_cvar(v,cfg['outer_alpha']) for v in scored[index]))
            row=dict(case,arms=choices,device_transfer=predictions,eval_exact=backend.exact_calls)
            rows.append(row)
            (OUT/f"case-{case['case']:02}.json").write_bytes((json.dumps(row,indent=2)+'\n').encode())
            print(case['family'],case['width'],[(name,arm['selected'],round(arm['cvar'],5),arm['killed']) for name,arm in choices.items()],flush=True)
    finally:
        for worker in workers.values(): worker.close()
    lifetime=dict(registered_uses=cfg['lifetime_uses'],cpu_incremental_offline_wall_seconds=offline,
                  incremental_process_cpu_seconds=fine['train_cpu_seconds']+fine['feature_cpu_seconds'],
                  archived_device_dataset_and_fit_wall_seconds=json.loads((ROOT/'artifacts/advanced_conditioning/results.json').read_bytes())['elapsed_seconds'],
                  archived_gpu_training_loop_seconds=training['parent_offline_gpu_wall_seconds'],
                  archived_qsgt_dataset_wall_seconds=json.loads((ROOT/'artifacts/full_qsgt_data/results.json').read_bytes())['wall_seconds'],
                  additional_gpu_execution_seconds=0.)
    result=dict(source_commit=source,freeze_sha256=sha(FREEZE.read_bytes()),statistics=statistics(rows,cfg),rows=rows,
                wall_seconds=time.perf_counter()-start,lifetime=lifetime,workers={name:dict(setup_seconds=w.setup_seconds,cleanup_seconds=w.cleanup_seconds) for name,w in workers.items()})
    (OUT/'results.json').write_bytes((json.dumps(result,indent=2)+'\n').encode())
    (OUT/'SHA256SUMS').write_bytes(''.join(f"{sha(p.read_bytes())}  {p.name}\n" for p in sorted(OUT.iterdir()) if p.name!='SHA256SUMS').encode())
    print(result['statistics'],flush=True)


if __name__=='__main__': freeze() if sys.argv[1:]==['--freeze'] else run()
