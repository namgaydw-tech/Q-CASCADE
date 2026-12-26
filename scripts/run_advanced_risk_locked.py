"""Sealed transfer study for the fixed-threshold risk estimator only."""

import json
import subprocess
import time

import numpy as np
import torch
from qiskit import qasm2
from qiskit.quantum_info import Operator

from generate_full_qsgt import ROOT, archived_operators, sha
from qcascade.full_qsgt import FullQSGT
from qcascade.statistics import holm_adjust, paired_signflip
from qcascade.v3 import tail_score
from run_advanced_multilevel import evaluate


CONFIG=ROOT/"configs/advanced_risk_locked.json"
OUT=ROOT/"artifacts/advanced_risk_locked"


def summarize(cases,cfg):
    methods=("optimized","unit")
    names=("exact",*methods)
    rng=np.random.default_rng(cfg["analysis_seed"])
    cost_error=[]
    bootstrap=[]
    for case in cases:
        reference=case["risk_target"]
        data=np.array([[(r[name]["estimate"],r[name]["seconds"]) for name in names] for r in case["runs"]])
        cost_error.append(np.mean((data[:,:,0]-reference)**2,axis=0)*np.mean(data[:,:,1],axis=0))
        selected=data[rng.integers(len(data),size=(cfg["bootstrap_resamples"],len(data)))]
        reference_scores = tail_score(case["reference"],case["eta"],cfg["alpha"])
        reference_draws = reference_scores[rng.integers(len(reference_scores),size=(cfg["bootstrap_resamples"],len(reference_scores)))].mean(axis=1)
        boot=np.mean((selected[:,:,:,0]-reference_draws[:,None,None])**2,axis=1)*np.mean(selected[:,:,:,1],axis=1)
        boot=np.maximum(boot,1e-30)
        bootstrap.append(np.log(boot[:,1:]/boot[:,[0]]))
    point=np.maximum(cost_error,1e-30)
    ratios=np.log(point[:,1:]/point[:,[0]])
    effects=np.exp(ratios.mean(axis=0))
    clustered=[]
    for width in sorted({case["width"] for case in cases}):
        partition=[i for i,case in enumerate(cases) if case["width"]==width]
        indices=rng.choice(partition,size=(cfg["bootstrap_resamples"],len(partition)))
        clustered.append(np.stack(bootstrap)[indices,np.arange(cfg["bootstrap_resamples"])[:,None]])
    interval=np.exp(np.quantile(np.concatenate(clustered,axis=1).mean(axis=1),[.025,.975],axis=0))
    # Exploratory direction-free tests against equality across the two variants.
    raw_p=[paired_signflip(ratios[:,i]) for i in range(len(methods))]
    adjusted=holm_adjust(raw_p)
    return {name:dict(geometric_cost_error_ratio=float(effects[i]), interval=interval[:,i].tolist(),
                      p_value=float(raw_p[i]),holm_adjusted=float(adjusted[i])) for i,name in enumerate(methods)}


def run():
    raw=CONFIG.read_bytes()
    if raw!=subprocess.check_output(["git","show","HEAD:configs/advanced_risk_locked.json"],cwd=ROOT) or (OUT/"results.json").exists():
        raise RuntimeError("require a committed risk protocol and an unpopulated archive")
    cfg=json.loads(raw)
    torch.set_num_threads(1)
    record=ROOT/cfg["checkpoint"]
    freeze=json.loads(record.read_bytes())
    checkpoint=record.parent/freeze["alternating_checkpoint"]
    assert sha(checkpoint.read_bytes())==freeze["alternating_sha256"]
    model=FullQSGT().eval()
    model.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True))
    prior=archived_operators()
    prior.extend(Operator(qasm2.load(str(p))) for p in (ROOT/"artifacts/full_qsgt_locked").glob("case-*.qasm"))
    for split in ("train","development"):
        for row in json.loads((ROOT/"artifacts/full_qsgt_data"/f"{split}.json").read_bytes()):
            prior.append(Operator(qasm2.loads(row["original"])))
    for row in json.loads((ROOT/"artifacts/advanced_multilevel/results.json").read_bytes())["cases"]:
        prior.append(Operator(qasm2.loads(row["qasm"])))
    for row in json.loads((ROOT/"artifacts/advanced_width/results.json").read_bytes())["rows"]:
        if row["width"]<=6:
            prior.append(Operator(qasm2.loads(row["candidates"][0]["qasm"])))
    conditioning=json.loads((ROOT/"artifacts/advanced_conditioning/results.json").read_bytes())
    for split in ("train","development"):
        for row in conditioning[split]:
            prior.append(Operator(qasm2.loads(row["records"][0]["qasm"],custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS)))
    begin=time.perf_counter()
    cases=[]
    for index,case in enumerate(cfg["cases"]):
        row=evaluate(case,cfg,model,np.random.default_rng([cfg["seed"],index]),prior)
        cases.append(row)
        print(index,row["family"],row["width"],row["statistics"],flush=True)
    stats=summarize(cases,cfg)
    result=dict(source_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                config_sha256=sha(raw), checkpoint_sha256=freeze["alternating_sha256"],cases=cases,statistics=stats,
                criterion_met=stats["optimized"]["interval"][1]<cfg["meaningful_cost_error_ratio"],
                wall_seconds=time.perf_counter()-begin)
    OUT.mkdir(parents=True,exist_ok=True)
    payload=(json.dumps(result,indent=2)+"\n").encode()
    (OUT/"results.json").write_bytes(payload)
    (OUT/"SHA256SUMS").write_bytes(f"{sha(payload)}  results.json\n".encode())
    print(stats,flush=True)


if __name__=="__main__":
    run()
