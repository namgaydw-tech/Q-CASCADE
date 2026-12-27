"""Sealed comparison of persistent neural guidance and matched CPU controls."""

from collections import defaultdict
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter, process_time

import numpy as np
import psutil
import torch
from qiskit import QuantumCircuit, qasm2, transpile
from qiskit.quantum_info import Operator

from generate_full_qsgt import ROOT, sha
from qcascade.deadline import DeadlineWorker
from qcascade.noise.evolution import Scenario
from qcascade.policy import lower_cvar
from qcascade.rewriting.actions import from_qiskit, to_qiskit
from qcascade.rewriting.routing import NATIVE_BASIS, restore_virtual_output, route_directed
from qcascade.statistics import holm_adjust, paired_signflip
from qcascade.verification.partitions import exact_permutation_match
from qcascade.v4_ranking import CompactRanker, collate_graphs, features
from qcascade.v4_serving import Ranker, Request
from run_continuation_compiler import DeviceScorer, historical_operators, option_pool, qasm, ticks
from run_v4_serving import record, registered, requests


CONFIG = ROOT/'configs/v4/compiler.json'
SEAL = ROOT/'configs/v4/compiler_seal.json'
OUT = ROOT/'artifacts/v4/compiler'


def freeze():
    _, digest, cfg = registered(CONFIG)
    if SEAL.exists() or OUT.exists():
        raise FileExistsError('published seal or evidence already exists')
    checkpoints = {k:sha((ROOT/cfg[k]).read_bytes()) for k in ('checkpoint','light_checkpoint')}
    SEAL.write_bytes((json.dumps(dict(config_sha256=digest,checkpoints=checkpoints),indent=2)+'\n').encode())


def fixture(family, width, seed):
    rng = np.random.default_rng(seed)
    circuit = QuantumCircuit(width)
    for q in range(width):
        circuit.rx(float(rng.uniform(-1.,1.)),q)
    for q in range(width):
        j = (q+1)%width
        angle = float(rng.uniform(.2,1.3))
        if family=='ising_echo':
            circuit.rzz(angle,q,j)
            circuit.ry(angle/2,q)
        elif family=='controlled_phase_ladder':
            circuit.cp(angle,q,j)
            circuit.rx(angle/2,j)
        elif family=='givens_ring':
            circuit.ryy(angle,q,j)
            circuit.rxx(angle,q,j)
        elif family=='walsh_phase':
            circuit.h(q)
            circuit.crz(angle,q,j)
            circuit.h(j)
        else:
            raise ValueError(family)
    return circuit


def build_cases(cfg):
    previous = historical_operators()
    for category, field in (('final_compiler','input_qasm'),('continuation_compiler','source_qasm')):
        old = json.loads((ROOT/'artifacts'/category/'results.json').read_bytes())
        previous.extend(Operator(qasm(row[field])) for row in old['rows'])
    cases = []
    for index,(family,width) in enumerate((f,w) for f in cfg['families'] for w in cfg['widths']):
        raw = fixture(family,width,cfg['root_seed']+index)
        target = Operator(raw)
        if any(exact_permutation_match(target,op) is not None for op in previous if op.num_qubits==width):
            raise ValueError(f'Root overlaps earlier evidence: {family}/{width}')
        previous.append(target)
        # Directed ring and bidirectional line are kept distinct from the V3 selected topology bank.
        arcs = (tuple((q,(q+1)%width) for q in range(width)) if index%2==0 else
                tuple((a,b) for q in range(width-1) for a,b in ((q,q+1),(q+1,q))))
        baselines, timing = {}, {}
        for name,level in (('original',0),('qiskit_1',1),('qiskit_2',2),('qiskit_3',3)):
            now,cpu = perf_counter(),process_time()
            native = restore_virtual_output(transpile(raw,basis_gates=list(NATIVE_BASIS),
                                                      optimization_level=level,seed_transpiler=35))
            mapped = route_directed(native,arcs)
            timing[name] = [perf_counter()-now,process_time()-cpu]
            assert target.equiv(Operator(mapped),atol=1e-8,rtol=0)
            baselines[name] = qasm2.dumps(mapped)
        start,cpu = perf_counter(),process_time()
        root = from_qiskit(qasm(baselines['qiskit_3']))
        candidates = option_pool(root,2,cfg['candidate_limit'])
        alternate = from_qiskit(route_directed(native,arcs,persistent=False))
        pool = [root,*sorted(set(candidates+[alternate])-{root},key=lambda candidate:
                    (len(candidate.operations),repr(candidate)))[:cfg['candidate_limit']]]
        compiled = [to_qiskit(candidate) for candidate in pool]
        for candidate in compiled:
            assert target.equiv(Operator(candidate),atol=1e-8,rtol=0)
            assert all(tuple(candidate.find_bit(w).index for w in inst.qubits) in arcs
                       for inst in candidate.data if len(inst.qubits)==2)
        cases.append(dict(index=index,family=family,width=width,arcs=arcs,baseline=baselines,
                          candidates=[qasm2.dumps(candidate) for candidate in compiled],baselines_time=timing,
                          pool_wall=perf_counter()-start,pool_cpu=process_time()-cpu))
    return cases


def setup(cases,cfg,method,seal,warm_request):
    torch.set_num_threads(1)
    model = None
    if method in {'v3_cold','v4_warm','v4_fixed'}:
        model = Ranker(ROOT/cfg['checkpoint'],seal['checkpoints']['checkpoint'])
        if method!='v3_cold':
            model.rank(warm_request,batch=True)
    elif method=='compact':
        path = ROOT/cfg['light_checkpoint']
        assert sha(path.read_bytes())==seal['checkpoints']['light_checkpoint']
        model = CompactRanker('mlp')
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        model.eval()
        with torch.inference_mode():
            model(*collate_graphs([features(warm_request.root,warm_request.scenario,warm_request.arcs,
                                           dict(warm_request.durations))]))
    return cases,cfg,method,model


def search(resource,index,due,emit):
    cases,cfg,method,model = resource
    clock = perf_counter
    start = clock()
    case = cases[index]
    circuits = tuple(from_qiskit(qasm(raw)) for raw in case['candidates'])
    arcs = tuple(map(tuple,case['arcs']))
    scorer = DeviceScorer(qasm(case['candidates'][0]),arcs)
    shapes = [(ticks(c,scorer),sum(len(op.qubits)==2 for op in c.operations),len(c.operations)) for c in circuits]
    scenes = [Scenario(**row) for row in cfg['scenarios']]
    remaining = list(range(1,len(circuits)))
    if method=='random':
        np.random.default_rng(cfg['feature_seed']+index).shuffle(remaining)
    elif method=='noise_proxy':
        remaining.sort(key=lambda j:(shapes[j][1]+.05*shapes[j][0],shapes[j],j))
    elif method=='structural':
        remaining.sort(key=lambda j:(shapes[j],j))
    elif remaining:
        if method=='compact':
            batch = collate_graphs([features(c,scenes[-1],arcs,scorer.durations) for c in circuits[1:]])
            with torch.inference_mode():
                values = model(*batch).tolist()
        else:
            request = Request(circuits[0],circuits[1:],scenes[-1],arcs,tuple(scorer.durations.items()),
                              cfg['feature_seed']+index)
            values = model.rank(request,batch=method!='v3_cold',inference=method!='v3_cold')['values']
        remaining.sort(key=lambda j:(-values[j-1],shapes[j],j))
        emit(('ranks',values))
    emit(('order',remaining))
    emit(('worker_rss',psutil.Process().memory_info().rss))
    if not remaining:
        return

    started = 0
    rates = defaultdict(list)
    draws = cfg['selection_fields']
    first = cfg['selection_seed']+10_000*index

    def score(candidate):
        nonlocal started
        samples = []
        for s,scenario in enumerate(scenes):
            values = []
            for j in range(draws):
                if clock()>=due or started>=cfg['exact_atom_limit']:
                    return None
                key = first+100*s+j
                started += 1
                emit(('started_atom',[candidate,s,key]))
                now = clock()
                value = float(scorer.exact(circuits[candidate],scenario,[key])[0])
                elapsed = clock()-now
                rates[s].append(elapsed/max(1,shapes[candidate][0]))
                values.append(value)
                emit(('atom',[candidate,s,key,elapsed,value]))
            samples.append(values)
        return min(lower_cvar(row,cfg['alpha']) for row in samples)

    anchor = score(0)
    if anchor is None:
        return
    best = anchor
    for candidate in remaining:
        unit_cost = (cfg['fixed_cost_per_tick']*len(scenes) if method=='v4_fixed'
                     else sum(max(rates[s]) for s in range(len(scenes))))
        estimate = unit_cost*max(1,shapes[candidate][0])*draws*cfg['admission_safety_factor']
        if clock()+estimate>=due or started+draws*len(scenes)>cfg['exact_atom_limit']:
            emit(('rejected_runtime',[candidate,estimate]))
            continue
        value = score(candidate)
        if value is None:
            return
        emit(('complete_candidate',[candidate,value,anchor,estimate]))
        if value>best+cfg['candidate_margin']:
            best = value
            emit(('selected',candidate))
    emit(('finished_worker',clock()-start))


def statistics(rows,cfg):
    groups = defaultdict(list)
    for row in rows:
        groups[row['family']].append(row)
    a,b = cfg['primary']
    delta = [[row['outcomes'][a]['cvar']-row['outcomes'][b]['cvar'] for row in group]
             for group in groups.values()]
    generator = np.random.default_rng(cfg['bootstrap_seed'])
    clustered = np.asarray(delta)
    n,m = clustered.shape
    families = generator.integers(n,size=(cfg['bootstrap_draws'],n,1))
    roots = generator.integers(m,size=(cfg['bootstrap_draws'],n,m))
    interval = np.quantile(clustered[families,roots].mean(axis=(1,2)),[.025,.975]).tolist()
    secondary = [paired_signflip([float(np.mean([r['outcomes'][x]['cvar']-r['outcomes'][y]['cvar']
                 for r in group])) for group in groups.values()]) for x,y in cfg['secondary']]
    return dict(effect=float(clustered.mean()), interval=interval,
                passes=interval[0]>cfg['practical_margin'], root_differences=delta,
                secondary_holm=dict(zip((f'{x}/{y}' for x,y in cfg['secondary']),holm_adjust(secondary),strict=True)),
                mean_cvar={name:float(np.mean([r['outcomes'][name]['cvar'] for r in rows]))
                           for name in rows[0]['outcomes']})


def heldout(case, traces, cfg):
    qiskit = {name:text for name,text in case['baseline'].items()}
    choices = {name:case['candidates'][receipt['selected']] for name,receipt in traces.items()}
    scorer = DeviceScorer(qasm(qiskit['qiskit_3']),tuple(map(tuple,case['arcs'])))
    outcomes, scored = {}, {}
    for name, text in (qiskit | choices).items():
        native = qasm(text)
        circuit = from_qiskit(native)
        if text not in scored:
            samples = []
            for j,params in enumerate(cfg['scenarios']):
                first = cfg['evaluation_seed']+10000*case['index']+100*j
                samples.append(scorer.exact(circuit,Scenario(**params),
                                            list(range(first,first+cfg['evaluation_fields']))).tolist())
            scored[text] = samples
        values = scored[text]
        outcomes[name] = dict(samples=values,cvar=min(lower_cvar(s,cfg['alpha']) for s in values),
                              mean=float(np.mean(values)),median=float(np.median(values)),
                              worst_mean=min(map(np.mean,values)),gates=len(native.data),depth=native.depth(),
                              two_qubit=sum(len(x.qubits)==2 for x in native.data),ticks=ticks(circuit,scorer))
    return case | dict(traces=traces,outcomes=outcomes,eval_exact=scorer.exact_calls)


def run():
    source,digest,cfg = registered(CONFIG)
    _,_,seal = registered(SEAL)
    assert digest==seal['config_sha256']
    assert all(sha((ROOT/cfg[k]).read_bytes())==v for k,v in seal['checkpoints'].items())
    if (OUT/'results.json').exists():
        raise FileExistsError(OUT)
    OUT.mkdir(parents=True,exist_ok=True)
    fixture_path = OUT/'cohort.json'
    if fixture_path.exists():
        frozen = json.loads(fixture_path.read_bytes())
        assert frozen['source_commit']==source and frozen['seal_sha256']==sha(SEAL.read_bytes())
        cases = frozen['cases']
    else:
        cases = build_cases(cfg)
        frozen = dict(source_commit=source,seal_sha256=sha(SEAL.read_bytes()),cases=cases)
        fixture_path.write_bytes((json.dumps(frozen,indent=2)+'\n').encode())
    warm = tuple(requests(json.loads((ROOT/'configs/v4/serving.json').read_bytes())))[0]
    traces = [dict() for _ in cases]
    setup_times = {}
    for method in cfg['methods']:
        filename = OUT/f'trace-{method}.json'
        if filename.exists():
            group = json.loads(filename.read_bytes())
        else:
            worker = DeadlineWorker(setup,search,cases,cfg,method,seal,warm)
            receipts = []
            try:
                for case in cases:
                    if method=='v3_cold':
                        worker.close()
                    worker.start()
                    receipts.append(asdict(worker.search(case['index'],cfg['online_seconds'])))
            finally:
                worker.close()
            group = dict(receipts=receipts,setup=worker.setup_seconds,cleanup=worker.cleanup_seconds)
            filename.write_bytes((json.dumps(group,indent=2)+'\n').encode())
        setup_times[method] = {key:group[key] for key in ('setup','cleanup')}
        for row,receipt in zip(traces,group['receipts'],strict=True):
            row[method] = receipt
        print(method,[r['selected'] for r in group['receipts']],flush=True)
    rows = []
    for case, trace in zip(cases,traces,strict=True):
        path = OUT/f"case-{case['index']:02}.json"
        row = json.loads(path.read_bytes()) if path.exists() else heldout(case,trace,cfg)
        if not path.exists():
            path.write_bytes((json.dumps(row,indent=2)+'\n').encode())
        rows.append(row)
        print(case['family'],case['width'],row['eval_exact'],flush=True)
    result = statistics(rows,cfg)
    record(OUT,dict(source_commit=source,config_sha256=digest,seal_sha256=sha(SEAL.read_bytes()),
                    setup_times=setup_times,rows=rows,statistics=result))
    print(result,flush=True)


if __name__=='__main__':
    freeze() if sys.argv[1:]==['--freeze'] else run()
