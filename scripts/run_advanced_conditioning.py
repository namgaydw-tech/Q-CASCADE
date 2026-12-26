"""Compact device-conditioned and masked-device controls on a fresh synthetic split."""

import json
import subprocess
import time

import numpy as np
import torch
from qiskit import qasm2, transpile
from qiskit.quantum_info import DensityMatrix, Operator, Statevector

from generate_full_qsgt import ROOT, inputs, sha
from qcascade.noise.device import DeviceCircuit, coupling_edges, device_history, spatial_covariance
from qcascade.noise.evolution import DURATIONS
from qcascade.policy import lower_cvar
from qcascade.rewriting.actions import to_qiskit
from qcascade.rewriting.routing import restore_virtual_output, route_restore


CONFIG=ROOT/"configs/advanced_conditioning.json"
OUT=ROOT/"artifacts/advanced_conditioning"
GATES=("h","sx","x","rx","rz","cx","swap","z","s","sdg")


def sample_case(family,width,topology,seed,fields):
    raw=to_qiskit(inputs(family,width,seed))
    basic=transpile(raw,basis_gates=list(GATES[:-3]),optimization_level=0,seed_transpiler=51)
    optimized=transpile(raw,basis_gates=list(GATES[:-3]),optimization_level=3,seed_transpiler=51)
    edges=coupling_edges(topology,width)
    circuits=[route_restore(restore_virtual_output(c),edges) for c in (basic,optimized)]
    assert all(Operator(raw).equiv(Operator(c)) for c in circuits)
    ideal=Statevector.from_instruction(raw).data
    initial=DensityMatrix.from_int(0,2**width)
    device=[DeviceCircuit(c,edges,DURATIONS) for c in circuits]
    ticks=max(c.ticks for c in device)
    shifted=topology=="grid"
    spatial, z, zz = (.67,.042,.025) if shifted else (.38,.032,.014)
    thermal=[(3000+400*q,4200+500*q,.05) for q in range(width)]
    rates={"h":.004,"sx":.005,"rx":.006,"x":.005,"rz":.001,"cx":.034 if shifted else .024,"swap":.075}
    deg=np.bincount(np.ravel(edges),minlength=width)
    covariance=spatial_covariance(width,edges,spatial)
    properties=[float(np.mean(deg)/4),float(np.max(deg)/4),len(edges)/width,
                np.mean([1/t[0] for t in thermal])*1000,np.mean([1/t[1] for t in thermal])*1000,
                spatial, z*10, zz*10,rates["cx"]*10,rates["swap"]*10,
                float((covariance.sum()-len(covariance))/(len(covariance)*(len(covariance)-1)))]
    records=[]
    for idx,(c,prepared) in enumerate(zip(circuits,device,strict=True)):
        counts=c.count_ops()
        base=[float(width/6),float(c.size()/60),float(prepared.ticks/100),float(idx),
              *[counts.get(g,0)/30 for g in GATES]]
        raw_model=[]
        fidelity=[]
        for key in fields:
            prefix=device_history(width,edges,ticks,spatial,8 if shifted else 5,key)[:prepared.ticks]
            value=prepared.evolve(initial,prefix,thermal=thermal,gate_error=rates,z=z,zz=zz)
            fidelity.append(float(np.vdot(ideal,value.data@ideal).real))
            raw_model.append([*base,*properties,float(np.mean(prefix[:,:width]**2)),float(np.mean(prefix[:,width:]**2))])
        records.append(dict(qasm=qasm2.dumps(c),features=raw_model,fidelity=fidelity))
    return dict(family=family,width=width,topology=topology,source_seed=seed,fields=fields,
                edges=edges,thermal=thermal,records=records)


def experiment(split,cfg):
    base=split=="development"
    return [sample_case(f,w,t,cfg["circuit_seed"]+100*base+i,
                        list(range(cfg["field_seed"]+10000*base+100*i,
                                   cfg["field_seed"]+10000*base+100*i+cfg["development_fields" if base else "train_fields"])))
            for i,(f,w,t) in enumerate(cfg[split])]


def arrays(rows):
    return (torch.tensor([x for root in rows for r in root["records"] for x in r["features"]],dtype=torch.float32),
            torch.tensor([x for root in rows for r in root["records"] for x in r["fidelity"]],dtype=torch.float32))


def run():
    raw=CONFIG.read_bytes()
    if raw!=subprocess.check_output(["git","show","HEAD:configs/advanced_conditioning.json"],cwd=ROOT) or (OUT/"results.json").exists():
        raise RuntimeError("commit the pilot protocol and use a fresh output directory")
    cfg=json.loads(raw)
    torch.set_num_threads(1)
    start=time.perf_counter()
    train,dev=(experiment(name,cfg) for name in ("train","development"))
    print('device-conditioned data complete',flush=True)
    x,y=arrays(train)
    target,truth=arrays(dev)
    n=x.shape[-1]
    hidden=cfg["hidden"]
    results=[]
    OUT.mkdir(parents=True,exist_ok=True)
    for name in ("device_conditioned","device_masked"):
        left=x.clone()
        right=target.clone()
        if name=="device_masked":
            left[:,14:-2]=0
            right[:,14:-2]=0
        for seed in cfg["seeds"]:
            torch.manual_seed(seed)
            model=torch.nn.Sequential(torch.nn.Linear(n,hidden),torch.nn.SiLU(),torch.nn.Linear(hidden,1),torch.nn.Sigmoid())
            optim=torch.optim.AdamW(model.parameters(),lr=.008)
            before=time.perf_counter()
            losses=[]
            for _ in range(cfg["updates"]):
                loss=torch.nn.functional.mse_loss(model(left).flatten(),y)
                optim.zero_grad()
                loss.backward()
                optim.step()
                losses.append(float(loss.detach()))
            elapsed=time.perf_counter()-before
            before=time.perf_counter()
            with torch.no_grad():
                output=model(right).flatten().numpy()
            inference=time.perf_counter()-before
            measured=truth.numpy().reshape(-1,2,cfg["development_fields"])
            predictions=output.reshape(measured.shape)
            true_rank=measured[:,1]-measured[:,0]
            pred_rank=predictions[:,1]-predictions[:,0]
            unique=np.abs(true_rank)>1e-8
            path=OUT/f"{name}-{seed}.pt"
            torch.save(model.state_dict(),path)
            results.append(dict(method=name,seed=seed,parameters=sum(p.numel() for p in model.parameters()),
                                dense_flops_per_row=2*hidden*(n+1),train_seconds=elapsed,inference_seconds=inference,
                                training_loss=losses,checkpoint=path.name,sha256=sha(path.read_bytes()),
                                mae=float(abs(output-truth.numpy()).mean()),rmse=float(np.sqrt(np.mean((output-truth.numpy())**2))),
                                rank_accuracy=float(np.mean(np.sign(true_rank[unique])==np.sign(pred_rank[unique]))),
                                tail_mae=float(np.mean([abs(lower_cvar(a,.1)-lower_cvar(b,.1)) for a,b in zip(predictions.reshape(-1,cfg["development_fields"]),
                                                                                                          measured.reshape(-1,cfg["development_fields"]),strict=True)])),
                                predictions=output.tolist()))
            print(name,seed,results[-1]['mae'],flush=True)
    result=dict(config_sha256=sha(raw),source_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                train=train,development=dev,runs=results,elapsed_seconds=time.perf_counter()-start,
                exact_calls=len(y)+len(truth))
    payload=(json.dumps(result,indent=2)+"\n").encode()
    (OUT/"results.json").write_bytes(payload)
    (OUT/"SHA256SUMS").write_bytes(''.join(f"{sha(p.read_bytes())}  {p.name}\n" for p in sorted(OUT.iterdir()) if p.name!='SHA256SUMS').encode())


if __name__=="__main__":
    run()
