"""Budget-limited wide optimization with a preregistered tail-precision gate."""

import json
import subprocess
import time

import numpy as np
import psutil
from qiskit import qasm2
from scipy.stats import t

from generate_full_qsgt import ROOT,sha
from qcascade.noise.evolution import Scenario,history
from qcascade.policy import duration_ticks,lower_cvar
from qcascade.rewriting.actions import to_qiskit
from qcascade.trajectories import trajectory_fidelities
from run_advanced_width import make_root,shortlist

CONFIG=ROOT/"configs/final_width_precision.json"
OUT=ROOT/"artifacts/final_width_precision"


def tail_precision(samples,cfg,seed):
    # samples are scenario, compiler arm, coherent history, inner trajectory.
    alpha=cfg["alpha"]
    outer=samples.mean(axis=-1)
    n=outer.shape[-1]
    rng=np.random.default_rng(seed)
    # Prespecified Bonferroni allowance for widths, scenarios and looks.
    checks=len(cfg["widths"])*len(cfg["scenario"])*(cfg["max_fields"]//cfg["batch_fields"])
    quantiles=[.05/(2*checks),1-.05/(2*checks)]
    resample=rng.integers(n,size=(8000,n))
    chosen=np.sort(outer[:,1][:,resample],axis=-1)
    original=np.sort(outer[:,0][:,resample],axis=-1)
    mass=n*alpha
    full=int(mass)
    tail=lambda x:(x[...,:full].sum(axis=-1)+(mass-full)*x[...,full])/mass
    interval=np.quantile(tail(chosen)-tail(original),quantiles,axis=-1).T
    midpoint=samples.shape[-1]//2
    halves=[]
    for lower,upper in ((0,midpoint),(midpoint,samples.shape[-1])):
        estimates=samples[...,lower:upper].mean(axis=-1)
        halves.append([lower_cvar(a[1],alpha)-lower_cvar(a[0],alpha) for a in estimates])
    gaps=np.abs(np.asarray(halves[0])-halves[1])
    passed=(n>=cfg["min_fields"] and np.max((interval[:,1]-interval[:,0])*.5)<=cfg["max_half_width"]
            and gaps.max()<=cfg["max_split_gap"])
    return dict(passed=bool(passed),interval=interval.tolist(),split_gap=gaps.tolist(),
                effect=[lower_cvar(x[1],alpha)-lower_cvar(x[0],alpha) for x in outer])


def run():
    raw=CONFIG.read_bytes()
    source=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    if raw!=subprocess.check_output(["git","show",f"{source}:configs/{CONFIG.name}"],cwd=ROOT) or OUT.exists():
        raise RuntimeError("run from committed protocol into an empty archive")
    cfg=json.loads(raw)
    scenes=[Scenario(**a) for a in cfg["scenario"]]
    OUT.mkdir()
    rows=[]
    for index,(width,draws,budget) in enumerate(zip(cfg["widths"],cfg["draws"],cfg["sample_seconds"],strict=True)):
        root=make_root(width,cfg["seed"])
        started=time.perf_counter()
        candidates,generated=shortlist(root,2,3)
        ticks=int(max(duration_ticks(c) for c,_ in candidates))
        base=cfg["field_base"]+index*10000

        def sample(c,s,key,k):
            return trajectory_fidelities(c,s,history(width,ticks,s,key),k,key+7621)

        selection=[]
        for c,_ in candidates:
            selection.append([np.asarray([sample(c,s,base+j*100+f,cfg["selection_draws"])
                                           for f in range(cfg["selection_fields"])]).tolist() for j,s in enumerate(scenes)])
        selected=int(np.argmax([min(np.mean(y) for y in v) for v in selection]))
        chosen=candidates[selected][0]
        compile_seconds=time.perf_counter()-started
        elapsed_start=time.perf_counter()
        samples=[]
        precision=None
        for f in range(cfg["max_fields"]):
            if f>=2 and time.perf_counter()-elapsed_start>=budget:
                break
            samples.append([[sample(c,s,base+1000+j*500+f,draws).tolist() for c in (root,chosen)] for j,s in enumerate(scenes)])
            if (f+1)%cfg["batch_fields"]==0 and f+1>=cfg["min_fields"]:
                precision=tail_precision(np.asarray(samples).transpose(1,2,0,3),cfg,base+f)
                if precision["passed"]: break
        elapsed=time.perf_counter()-elapsed_start
        cube=np.asarray(samples).transpose(1,2,0,3)
        delta=(cube[:,1]-cube[:,0]).mean(axis=-1)
        estimates=[dict(delta=float(x.mean()),half_width=float(t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x)))) for x in delta]
        memory=psutil.Process().memory_info()
        record=dict(width=width,fields=len(samples),draws_per_field=draws,selection_seconds=compile_seconds,
                    evaluation_seconds=elapsed,peak_mib=getattr(memory,'peak_wset',memory.rss)/2**20,
                    options=[dict(qasm=qasm2.dumps(to_qiskit(c)),proof_steps=steps) for c,steps in candidates],
                    selected=selected,generated=generated,selection=selection,measurements=samples,
                    conditional_means=estimates,tail=precision if precision and precision['passed'] else None,
                    last_precision_check=precision,first_field=base+1000,
                    trajectory_draws=len(samples)*draws*len(scenes)*2+len(candidates)*cfg["selection_fields"]*cfg["selection_draws"]*len(scenes))
        rows.append(record)
        (OUT/f"width-{width}.json").write_bytes((json.dumps(record,indent=2)+"\n").encode())
        print(width,len(samples),round(elapsed,2),estimates,bool(record['tail']),flush=True)
    result=dict(rows=rows,source_commit=source,config_sha256=sha(raw))
    (OUT/"results.json").write_bytes((json.dumps(result,indent=2)+"\n").encode())
    (OUT/"SHA256SUMS").write_bytes(''.join(f"{sha(p.read_bytes())}  {p.name}\n" for p in sorted(OUT.iterdir()) if p.name!='SHA256SUMS').encode())


if __name__=="__main__":
    run()
