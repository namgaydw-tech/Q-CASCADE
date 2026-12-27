"""Calibrated device replays and bounded dynamic-circuit verification."""

from dataclasses import asdict
import json
from math import ceil, log2
from time import perf_counter

import numpy as np
from scipy.stats import norm
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter

from generate_full_qsgt import ROOT, sha
from qcascade.scheduling.dynamic import compile_dynamic
from qcascade.verification.instruments import compare_instruments
from run_final_calibration import REVISION, fetch, replay_snapshot
from run_v4_serving import record, registered


CONFIG = ROOT/'configs/v4/calibration.json'
OUT = ROOT/'artifacts/v4/calibration'


def loop_fixture():
    original = QuantumCircuit(2,1)
    body = QuantumCircuit(2,1)
    theta = Parameter('index')
    body.ry(theta,0)
    body.measure(0,0)
    with body.if_test((body.clbits[0],1)):
        body.x(1)
    body.delay(5,1)
    body.reset(0)
    original.for_loop(range(1,4),theta,body,[0,1],[0])
    flat = QuantumCircuit(2,1)
    for index in range(1,4):
        flat.compose(body.assign_parameters({theta:index}),inplace=True)
    return original,flat


def dynamic_checks(cfg):
    fixture,flat = loop_fixture()
    independent = compare_instruments(fixture,flat)
    assert independent['equivalent']
    durations = dict(sx=3,rz=0,x=3,cx=8,rx=4,measure=18,reset=15)
    cases = []
    for basis in cfg['dynamic_bases']:
        _,timed,comparison = compile_dynamic(fixture,basis,durations,feedback_ticks=9)
        cases.append(dict(basis=basis,max_tick=max(x.end for x in timed),
                          proof=comparison,events=[asdict(e) for e in timed]))
    return dict(flattened_proof=independent,cases=cases)


def planning(cfg):
    source = ROOT/'artifacts/continuation_controls/results.json'
    raw = source.read_bytes()
    effects = json.loads(raw)['effects']
    alpha_each = cfg['factorial_alpha']/cfg['factorial_contrasts']
    minimum_n = ceil(1-log2(alpha_each))
    standardized = norm.ppf(1-alpha_each/2)+norm.ppf(cfg['factorial_power'])
    scales = [float(np.std(row['root_contrasts'],ddof=1)) for row in effects]
    heuristic = [max(minimum_n,ceil((standardized*s/cfg['factorial_planning_effect'])**2)) for s in scales]
    return dict(source_sha256=sha(raw),minimum_signflip_roots=minimum_n,
                root_contrast_sd=scales,normal_approximation_roots=heuristic,
                target_effect=cfg['factorial_planning_effect'],target_power=cfg['factorial_power'])


def run():
    source,digest,cfg = registered(CONFIG)
    if (OUT/'results.json').exists():
        raise FileExistsError(OUT)
    assert cfg['revision']==REVISION
    OUT.mkdir(parents=True,exist_ok=True)
    devices = {}
    for device in cfg['devices']:
        path = OUT/f'{device}.json'
        if path.exists():
            row = json.loads(path.read_bytes())
            assert row['source_commit']==source
        else:
            start = perf_counter()
            row = replay_snapshot(device)
            config_raw = fetch(row['sources'][1])
            assert sha(config_raw)==row['source_sha256'][1]
            metadata = json.loads(config_raw)
            row.update(device=device,arcs=metadata['coupling_map'],native_basis=metadata['basis_gates'],
                       elapsed=perf_counter()-start)
            path.write_bytes((json.dumps(row,indent=2)+'\n').encode())
        print(device,len(row['gate_profiles']),max(x['max_density_error'] for x in row['rows']),flush=True)
        devices[device] = row
    record(OUT,dict(source_commit=source,config_sha256=digest,devices=devices,
                    dynamic=dynamic_checks(cfg),factorial_planning=planning(cfg)))


if __name__=='__main__':
    run()
