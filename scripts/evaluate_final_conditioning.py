"""Evaluate preserved compact weights on sealed, unseen family/device labels."""

import json

import numpy as np
import torch

from generate_full_qsgt import ROOT,sha
from qcascade.noise.device import device_history,spatial_covariance
from qcascade.noise.evolution import Scenario
from qcascade.policy import lower_cvar
from qcascade.rewriting.actions import from_qiskit
from qcascade.scheduling import schedule_asap
from run_final_compiler import CONFIG,DeviceScorer,qasm
from run_advanced_conditioning import GATES


OUT=ROOT/"artifacts/final_conditioning"


def run():
    if OUT.exists(): raise RuntimeError("preserve existing transfer evidence")
    torch.set_num_threads(1)
    source=ROOT/"artifacts/final_compiler/results.json"
    records=json.loads(source.read_bytes())
    cfg=json.loads(CONFIG.read_bytes())
    train=ROOT/"artifacts/advanced_conditioning"
    catalog=json.loads((train/"results.json").read_bytes())
    models=[]
    for row in catalog['runs']:
        path=train/row['checkpoint']
        assert sha(path.read_bytes())==row['sha256']
        model=torch.nn.Sequential(torch.nn.Linear(27,32),torch.nn.SiLU(),torch.nn.Linear(32,1),torch.nn.Sigmoid()).eval()
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        models.append((row,model))
    assert not {r['family'] for r in records['rows']}&{r['family'] for r in catalog['train']}
    results=[]
    for case in records['rows']:
        scorer=DeviceScorer(qasm(case['input_qasm']),[tuple(x) for x in case['arcs']])
        degree=np.bincount(np.ravel(scorer.edges),minlength=case['width'])
        for j,parameters in enumerate(cfg['scenario']):
            scenario=Scenario(**parameters)
            x,truth=[],[]
            covariance=spatial_covariance(case['width'],scorer.edges,scenario.spatial)
            properties=[degree.mean()/4,degree.max()/4,len(scorer.edges)/case['width'],
                        np.mean([1/p[0] for p in scorer.thermal])*1000,np.mean([1/p[1] for p in scorer.thermal])*1000,
                        scenario.spatial,scenario.z*10,scenario.zz*10,scenario.gate_error*10,0.,
                        (covariance.sum()-len(covariance))/(len(covariance)*(len(covariance)-1))]
            for flag,method in enumerate(('original','qiskit_l3')):
                row=case['methods'][method]
                qc=qasm(row['qasm'])
                circuit=from_qiskit(qc)
                schedule=schedule_asap([(o.name.lower(),o.qubits) for o in circuit.operations],scorer.durations)
                ticks=int(max((o.end for o in schedule),default=0))
                counts=qc.count_ops()
                prefix=[case['width']/6,qc.size()/60,ticks/100,flag,*[counts.get(g,0)/30 for g in GATES]]
                keys=range(cfg['field_seed']+10000*case['index']+1000+200*j,
                           cfg['field_seed']+10000*case['index']+1000+200*j+cfg['evaluation_fields'])
                features=[]
                for key in keys:
                    h=device_history(case['width'],scorer.edges,ticks,scenario.spatial,scenario.correlation_ticks,key)
                    energies=[float(np.mean(h[:,:case['width']]**2)),float(np.mean(h[:,case['width']:]**2))] if ticks else [0.,0.]
                    features.append([*prefix,*properties,*energies])
                x.append(features)
                truth.append([r[0] for r in row['fidelity_tvd_trace'][j]])
            y=np.asarray(truth)
            valid=abs(y[1]-y[0])>1e-9
            for row,model in models:
                input_=torch.tensor(x,dtype=torch.float32)
                if row['method']=='device_masked': input_[...,14:-2]=0
                with torch.no_grad(): predicted=model(input_).squeeze(-1).numpy()
                results.append(dict(case=case['index'],family=case['family'],topology=case['topology'],scenario=j,
                                    method=row['method'],seed=row['seed'],sha256=row['sha256'],
                                    mae=float(abs(predicted-y).mean()),
                                    rank_pairs=int(valid.sum()),rank_accuracy=float(np.mean(np.sign((predicted[1]-predicted[0])[valid])==np.sign((y[1]-y[0])[valid]))) if valid.any() else None,
                                    tail_mae=float(np.mean([abs(lower_cvar(a,.1)-lower_cvar(b,.1)) for a,b in zip(predicted,y,strict=True)])),
                                    predictions=predicted.tolist()))
    OUT.mkdir()
    result=dict(source_sha256=sha(source.read_bytes()),rows=results,
                mean_mae={k:float(np.mean([r['mae'] for r in results if r['method']==k])) for k in ('device_masked','device_conditioned')})
    payload=(json.dumps(result,indent=2)+"\n").encode()
    (OUT/"results.json").write_bytes(payload)
    (OUT/"SHA256SUMS").write_bytes(f"{sha(payload)}  results.json\n".encode())
    print(result['mean_mae'],flush=True)


if __name__=='__main__': run()
