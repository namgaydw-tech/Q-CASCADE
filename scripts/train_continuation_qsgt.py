"""Fine-tune two existing QSGT copies with a topology-relation ablation."""

import json
import subprocess
import time

import numpy as np
import torch

from generate_full_qsgt import ROOT,sha
from qcascade.device_qsgt import device_tensors
from qcascade.full_qsgt import FullQSGT
from qcascade.noise.device import device_history
from qcascade.noise.evolution import Scenario,DURATIONS
from qcascade.policy import duration_ticks
from qcascade.rewriting.actions import from_qiskit
from run_final_compiler import qasm

CONFIG=ROOT/'configs/continuation_training.json'
OUT=ROOT/'artifacts/continuation_qsgt'


def batches(rows,conditioned):
    result=[]
    for row in rows:
        root,candidate=[from_qiskit(qasm(r['qasm'])) for r in row['records']]
        width=row['width']
        edges=tuple(sorted(tuple(a) for a in row['edges']))
        arcs=[(a,b) for u,v in edges for a,b in ((u,v),(v,u))]
        shifted=row['topology']=='grid'
        s=Scenario(.034 if shifted else .024,.042 if shifted else .032,.025 if shifted else .014,8 if shifted else 5,.67 if shifted else .38)
        ticks=int(max(duration_ticks(root),duration_ticks(candidate)))
        paths=np.stack([device_history(width,edges,ticks,s.spatial,s.correlation_ticks,key) for key in row['fields']])
        xs=[device_tensors(root,c,s,paths,arcs,DURATIONS,conditioned=conditioned) for c in (root,candidate)]
        y=torch.tensor([r['fidelity'] for r in row['records']],dtype=torch.float32)
        result.append((xs,y))
    return result


def load_seed(cfg):
    root=ROOT/'artifacts/full_qsgt_training'
    results=json.loads((root/'results.json').read_bytes())
    rows=[r for r in results['runs'] if r['name']==cfg['base_condition'] and r['regime']=='steps_exposure']
    row=min(rows,key=lambda v:(v['metrics']['mae'],v['seed']))
    path=root/row['checkpoint']
    assert sha(path.read_bytes())==row['checkpoint_sha256']
    return path,row


def fine_tune(model,train,dev,cfg):
    opt=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'])
    losses=[]
    order=np.random.default_rng(cfg['seed']).integers(len(train),size=cfg['steps'])
    start,cpu=time.perf_counter(),time.process_time()
    for index in order:
        xs,y=train[index]
        outputs=[model(*x) for x in xs]
        pred=torch.stack([x[0] for x in outputs])
        rank=(outputs[1][2]-outputs[0][2])*(y[1]-y[0]).sign()
        loss=torch.nn.functional.mse_loss(pred,y)+cfg['rank_weight']*torch.nn.functional.softplus(-rank).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    timing={'train_cpu_seconds':time.process_time()-cpu,'train_wall_seconds':time.perf_counter()-start}
    model.eval()
    with torch.no_grad():
        errors=[torch.abs(torch.stack([model(*x)[0] for x in xs])-y).flatten().numpy() for xs,y in dev]
    return dict(timing,development_mae=float(np.concatenate(errors).mean()),losses=losses)


def run():
    source=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    raw=CONFIG.read_bytes()
    if OUT.exists() or raw!=subprocess.check_output(['git','show',f'{source}:configs/{CONFIG.name}'],cwd=ROOT):
        raise RuntimeError('use the committed training protocol and a fresh output location')
    cfg=json.loads(raw)
    training_path=ROOT/cfg['training_artifact']
    records=json.loads(training_path.read_bytes())
    base,row=load_seed(cfg)
    torch.set_num_threads(1)
    OUT.mkdir()
    results={}
    for name,conditioned in (('conditioned',True),('masked',False)):
        start,cpu=time.perf_counter(),time.process_time()
        train,dev=(batches(records[k],conditioned) for k in ('train','development'))
        preparation=dict(feature_wall_seconds=time.perf_counter()-start,feature_cpu_seconds=time.process_time()-cpu)
        torch.manual_seed(cfg['seed'])
        model=FullQSGT(ablation='no_transformer')
        model.load_state_dict(torch.load(base,map_location='cpu',weights_only=True))
        result=fine_tune(model,train,dev,cfg)
        checkpoint=OUT/f'{name}.pt'
        torch.save(model.state_dict(),checkpoint)
        results[name]=dict(result,**preparation,checkpoint=checkpoint.name,sha256=sha(checkpoint.read_bytes()))
        print(name,result['development_mae'],result['train_wall_seconds'],flush=True)
    output=dict(source_commit=source,config_sha256=sha(raw),training_artifact_sha256=sha(training_path.read_bytes()),
                labels={k:sum(len(x['fields'])*2 for x in records[k]) for k in ('train','development')},
                new_label_simulations=0,parent_offline_gpu_wall_seconds=row['gpu_training_wall'],parent_sha256=row['checkpoint_sha256'],
                parent_artifact=base.relative_to(ROOT).as_posix(),runs=results)
    (OUT/'results.json').write_bytes((json.dumps(output,indent=2)+'\n').encode())
    (OUT/'SHA256SUMS').write_bytes(''.join(f"{sha(p.read_bytes())}  {p.name}\n" for p in sorted(OUT.iterdir()) if p.name!='SHA256SUMS').encode())


if __name__=='__main__': run()
