"""Budget sensitivity on development roots separate from the V4 sealed test."""

from dataclasses import asdict
import json
from time import perf_counter

from qiskit.quantum_info import Operator

from generate_full_qsgt import ROOT, sha
from qcascade.deadline import DeadlineWorker
from qcascade.verification.partitions import exact_permutation_match
from run_v4_compiler import CONFIG as COMPILER, SEAL, build_cases, heldout, qasm, search, setup
from run_v4_serving import record, registered, requests


CONFIG = ROOT/'configs/v4/budget_development.json'
OUT = ROOT/'artifacts/v4/budget_development'


def run():
    source,digest,study = registered(CONFIG)
    _,_,base = registered(COMPILER)
    _,seal_hash,seal = registered(SEAL)
    cfg = base | {k:study[k] for k in ('families','widths','root_seed','selection_seed','feature_seed','evaluation_seed')}
    if OUT.exists():
        raise FileExistsError(OUT)
    archive = json.loads((ROOT/'artifacts/v4/compiler/results.json').read_bytes())
    cases = build_cases(cfg)
    for case in cases:
        unitary = Operator(qasm(case['baseline']['original']))
        for row in archive['rows']:
            earlier = Operator(qasm(row['baseline']['original']))
            assert exact_permutation_match(unitary,earlier) is None
    warm = next(requests(json.loads((ROOT/'configs/v4/serving.json').read_bytes())))
    contracts = [(f'wall-{budget:.2f}',budget,cfg['exact_atom_limit']) for budget in study['wall_grid']]
    contracts.append(('fixed-calls',study['fixed_call_safety_seconds'],study['fixed_call_cap']))
    traces = [dict() for _ in cases]
    resources = {}
    start = perf_counter()
    for name,allowance,call_cap in contracts:
        for arm in study['methods']:
            label = f'{name}/{arm}'
            local = cfg | {'exact_atom_limit':call_cap}
            worker = DeadlineWorker(setup,search,cases,local,arm,seal,warm)
            try:
                for row,case in zip(traces,cases,strict=True):
                    row[label] = asdict(worker.search(case['index'],allowance))
            finally:
                worker.close()
            resources[label] = dict(max_wall=allowance,call_cap=call_cap,
                                    setup=worker.setup_seconds,cleanup=worker.cleanup_seconds)
        print(name,[{k:r[k]['selected'] for k in r if k.startswith(name+'/')} for r in traces],flush=True)
    rows = [heldout(case,trace,cfg) for case,trace in zip(cases,traces,strict=True)]
    record(OUT,dict(source_commit=source,config_sha256=digest,seal_sha256=seal_hash,
                    resources=resources,wall=perf_counter()-start,rows=rows))


if __name__=='__main__':
    run()
