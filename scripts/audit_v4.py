"""Read-only checks for V4 manifests, checkpoints, semantics and statistics."""

import json
import subprocess

import numpy as np
import torch
from qiskit.quantum_info import Operator

from generate_full_qsgt import ROOT, sha
from qcascade.policy import lower_cvar
from qcascade.rewriting.actions import from_qiskit
from qcascade.rewriting.local_proofs import local_successors
from qcascade.v4_ranking import CompactRanker
from run_continuation_compiler import qasm
from run_v4_compiler import statistics
from run_v4_rankers import measure
from run_v4_topology import ConditioningModel
from run_v4_wide import precision


PARENT = '479cd67a43d0bffe6616f6ce1d1d859539fcda95'
STUDIES = ('serving','rankers','topology','compiler','calibration','wide','budget_development')


def manifested(name):
    path = ROOT/'artifacts/v4'/name
    hashes = {file:digest for digest,file in (line.split() for line in (path/'SHA256SUMS').read_text().splitlines())}
    assert set(hashes)=={p.name for p in path.iterdir() if p.is_file() and p.name!='SHA256SUMS'}
    assert all(sha((path/file).read_bytes())==digest for file,digest in hashes.items())
    return json.loads((path/'results.json').read_bytes())


def configuration(name,data):
    source = data['source_commit']
    raw = subprocess.check_output(['git','show',f'{source}:configs/v4/{name}.json'],cwd=ROOT)
    assert sha(raw)==data['config_sha256']
    return json.loads(raw)


def old_artifacts():
    protected = ('artifacts','configs','manuscript/final_validation','manuscript/continuation')
    changes = subprocess.check_output(['git','diff','--name-status',PARENT,'--',*protected],text=True,cwd=ROOT)
    assert all(status=='A' and path.startswith(('artifacts/v4/','configs/v4/'))
               for status,path in (line.split('\t',1) for line in changes.splitlines()))
    for path in (ROOT/'artifacts').rglob('SHA256SUMS'):
        if 'v4' in path.parts:
            continue
        for line in path.read_text().splitlines():
            digest,name = line.split(None,1)
            target = path.parent/name.lstrip('*')
            assert target.is_file(),str(target)
            assert sha(target.read_bytes())==digest,str(target)


def verify_rankers(name,data,cfg):
    train,dev = data['train'],data['heldout']
    assert not {r['family'] for r in train}&{r['family'] for r in dev}
    assert not {r['root'] for r in train}&{r['root'] for r in dev}
    assert not {r['first_field'] for r in train}&{r['first_field'] for r in dev}
    if name=='topology':
        assert data['dataset_sha256']==sha((ROOT/cfg['dataset']).read_bytes())
        assert not {r['topology'] for r in train}&{r['topology'] for r in dev}
    else:
        path = ROOT/cfg['dataset']
        assert all(sha((path/file).read_bytes())==digest for file,digest in data['hashes'].items())
    path = ROOT/'artifacts/v4'/name
    for run_id,r in data['runs'].items():
        checkpoint = path/r['checkpoint']
        variant = run_id.rsplit('-',1)[0]
        model = (CompactRanker(variant.split('_')[0],cfg['width']) if name=='rankers' else
                 ConditioningModel(variant,cfg['hidden']))
        assert sha(checkpoint.read_bytes())==r['sha256']
        model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
        assert all(torch.isfinite(x).all() for x in model.parameters())
        assert len(r.get('loss',r.get('losses')))==cfg['steps']
        assert measure(np.asarray(r['predictions']),dev)==r['metrics']


def verify_compiler(data,cfg):
    root = ROOT/'artifacts/v4/compiler'
    source = data['source_commit']
    committed = subprocess.check_output(['git','show',f'{source}:configs/v4/compiler_seal.json'],cwd=ROOT)
    assert sha(committed)==data['seal_sha256']
    seal = json.loads(committed)
    assert all(sha((ROOT/cfg[k]).read_bytes())==v for k,v in seal['checkpoints'].items())
    assert len(data['rows'])==len(cfg['families'])*len(cfg['widths'])
    for row in data['rows']:
        assert row==json.loads((root/f"case-{row['index']:02}.json").read_bytes())
        unitary = Operator(qasm(row['baseline']['original']))
        arcs = set(map(tuple,row['arcs']))
        assert Operator(qasm(row['candidates'][0])).equiv(Operator(qasm(row['baseline']['qiskit_3'])))
        for text in [*row['baseline'].values(),*row['candidates']]:
            native = qasm(text)
            assert unitary.equiv(Operator(native))
            assert all(tuple(native.find_bit(q).index for q in i.qubits) in arcs
                       for i in native.data if len(i.qubits)==2)
        for name,trace in row['traces'].items():
            complete = set()
            posted_atoms = set()
            actual = {}
            selected = 0
            for event in trace['events']:
                tag,value = event['event'],event['value']
                assert event['elapsed']<=cfg['online_seconds']
                if tag=='started_atom':
                    posted_atoms.add(tuple(value))
                elif tag=='atom':
                    i,j,k,_,y = value
                    assert (i,j,k) in posted_atoms and -1e-9<=y<=1+1e-9
                    actual.setdefault(i,{}).setdefault(j,[]).append(y)
                elif tag=='complete_candidate':
                    index,value,anchor,_ = value
                    for i,score in ((0,anchor),(index,value)):
                        assert len(actual[i])==len(cfg['scenarios'])
                        assert all(len(values)==cfg['selection_fields'] for values in actual[i].values())
                        assert np.isclose(score,min(lower_cvar(values,cfg['alpha']) for values in actual[i].values()))
                    complete.add(index)
                elif tag=='selected':
                    assert value in complete
                    selected = value
            assert len(posted_atoms)<=cfg['exact_atom_limit']
            assert selected==trace['selected'] and selected<len(row['candidates'])
        for outcome in row['outcomes'].values():
            assert len(outcome['samples'])==len(cfg['scenarios'])
            assert all(len(s)==cfg['evaluation_fields'] for s in outcome['samples'])
            assert np.isclose(outcome['cvar'],min(lower_cvar(s,cfg['alpha']) for s in outcome['samples']))
    assert statistics(data['rows'],cfg)==data['statistics']


def verify_wide(data,cfg):
    assert [r['width'] for r in data['rows']]==cfg['widths']
    for row in data['rows']:
        current = from_qiskit(qasm(row['original']))
        for rule in row['proof']:
            current = next(c for c, proof in local_successors(current) if list(proof)==rule)
        assert current==from_qiskit(qasm(row['candidate']))
        hist = [x['value'] for x in row['receipt']['events'] if x['event']=='history']
        assert len(hist)==row['histories']<=cfg['max_histories']
        assert row['tail']==precision(hist,cfg,row['width'])
    for row in data['simulator_checks']:
        assert row['mps_ideal_infidelity']<1e-10
        assert all(abs(x['mean']-x['reference'])<=5*x['standard_error']+.001 for x in row['reference'])


def audit():
    old_artifacts()
    torch.set_num_threads(1)
    data = {name:manifested(name) for name in STUDIES}
    configs = {name:configuration(name,record) for name,record in data.items()}
    serving = data['serving']
    assert serving['checkpoint_sha256']==sha((ROOT/configs['serving']['checkpoint']).read_bytes())
    reference = None
    for mode,groups in serving['modes'].items():
        received = [next(e['value'] for e in r['receipt']['events'] if e['event']=='rank')
                    for group in groups for r in group['requests']]
        values = [r['values'] for r in received]
        if mode=='cold_cpu':
            reference = values
        for i,row in enumerate(values):
            np.testing.assert_allclose(reference[i%len(reference)],row,atol=1e-5,rtol=1e-5)
    for name in ('rankers','topology'):
        verify_rankers(name,data[name],configs[name])
    verify_compiler(data['compiler'],configs['compiler'])
    verify_wide(data['wide'],configs['wide'])
    development = data['budget_development']
    cfg_dev = configs['budget_development']
    assert development['seal_sha256']==data['compiler']['seal_sha256']
    assert all(development['resources'][f'fixed-calls/{arm}']['call_cap']==cfg_dev['fixed_call_cap']
               for arm in cfg_dev['methods'])
    for row in development['rows']:
        for arm,trace in row['traces'].items():
            contract = development['resources'][arm]
            assert sum(e['event']=='started_atom' for e in trace['events'])<=contract['call_cap']
            assert all(e['elapsed']<=contract['max_wall'] for e in trace['events'])
            admitted = [e['value'] for e in trace['events'] if e['event']=='selected']
            assert (admitted[-1] if admitted else 0)==trace['selected']
            assert np.isclose(row['outcomes'][arm]['cvar'],
                              min(lower_cvar(x,configs['compiler']['alpha']) for x in row['outcomes'][arm]['samples']))
    cal = data['calibration']
    assert all(row['max_density_error']<1e-10 and row['max_readout_error']<1e-10
               for profile in cal['devices'].values() for row in profile['rows'])
    assert cal['dynamic']['flattened_proof']['equivalent']
    assert all(r['proof']['equivalent'] for r in cal['dynamic']['cases'])
    return data,configs


if __name__=='__main__':
    verified,_ = audit()
    print(f'V4 evidence audited for {len(verified)} studies with historical manifests retained.')
