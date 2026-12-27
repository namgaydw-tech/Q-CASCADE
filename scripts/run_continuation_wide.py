"""Hard-limited paired trajectory efficiency study with precision gating."""

from dataclasses import asdict
import json
import subprocess
import time

import numpy as np
from qiskit import qasm2
from scipy.stats import t

from generate_full_qsgt import ROOT,sha
from qcascade.deadline import DeadlineWorker
from qcascade.noise.evolution import Scenario,history
from qcascade.policy import duration_ticks,lower_cvar
from qcascade.rewriting.actions import to_qiskit
from qcascade.trajectories import trajectory_fidelities
from run_advanced_width import make_root,shortlist

CONFIG=ROOT/'configs/continuation_wide.json'
OUT=ROOT/'artifacts/continuation_wide'


def setup(cfg):
    roots={}
    for width in cfg['widths']:
        root=make_root(width,cfg['root_seed'])
        pool,_=shortlist(root,2,3)
        chosen,proof=min(pool,key=lambda pair:(duration_ticks(pair[0]),len(pair[0].operations)))
        roots[width]=(root,chosen,proof)
    return cfg,roots


def sample(resource,index,due,emit):
    cfg,roots=resource
    width,draws=cfg['widths'][index],cfg['draws'][index]
    root,chosen,_=roots[width]
    scenario=Scenario(**cfg['scenario'])
    ticks=int(max(duration_ticks(root),duration_ticks(chosen)))
    for i in range(cfg['max_histories']):
        if time.perf_counter()>=due: return
        key=cfg['field_seed']+1000*width+i
        path=history(width,ticks,scenario,key)
        emit(('started_history',key))
        a=trajectory_fidelities(root,scenario,path,draws,key+100000)
        paired=trajectory_fidelities(chosen,scenario,path,draws,key+100000)
        independent=trajectory_fidelities(chosen,scenario,path,draws,key+200000)
        emit(('history',[key,a.tolist(),paired.tolist(),independent.tolist()]))


def precision(rows,cfg,width):
    if len(rows)<cfg['minimum_histories']: return None
    observed=np.asarray([r[1:3] for r in rows])
    n=len(rows)
    rng=np.random.default_rng(cfg['bootstrap_seed']+width)
    indexes=rng.integers(n,size=(6000,n))
    values=observed.mean(axis=-1)
    m=n*cfg['alpha']
    k=int(m)
    def score(a):
        ordered=np.sort(a,axis=-1)
        return (ordered[...,:k].sum(axis=-1)+(m-k)*ordered[...,k])/m
    effects=score(values[:,1][indexes])-score(values[:,0][indexes])
    p=.05/(2*len(cfg['widths']))
    low,high=np.quantile(effects,[p,1-p]).tolist()
    first,second=np.split(observed,2,axis=-1)
    split=[lower_cvar(x[:,1].mean(axis=1),cfg['alpha'])-lower_cvar(x[:,0].mean(axis=1),cfg['alpha']) for x in (first,second)]
    if (high-low)/2>cfg['maximum_half_width'] or abs(split[1]-split[0])>cfg['maximum_split_gap']: return None
    return dict(effect=float(score(values[:,1])-score(values[:,0])),interval=[low,high],split_gap=abs(split[1]-split[0]))


def run():
    source=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    if OUT.exists() or CONFIG.read_bytes()!=subprocess.check_output(['git','show',f'{source}:configs/{CONFIG.name}'],cwd=ROOT):
        raise RuntimeError('registered resource protocol required')
    cfg=json.loads(CONFIG.read_bytes())
    _,roots=setup(cfg)
    worker=DeadlineWorker(setup,sample,cfg)
    rows=[]
    OUT.mkdir()
    try:
        for index,(width,seconds) in enumerate(zip(cfg['widths'],cfg['seconds'],strict=True)):
            result=worker.search(index,seconds)
            observed=[r['value'] for r in result.events if r['event']=='history']
            n=len(observed)
            means={}
            if n>=2:
                estimates=np.asarray([x[1:] for x in observed]).mean(axis=-1)
                for name,e in zip(('paired','independent'),(estimates[:,1]-estimates[:,0],estimates[:,2]-estimates[:,0]),strict=True):
                    means[name]=dict(mean=float(e.mean()),variance=float(e.var(ddof=1)),half_width=float(t.ppf(.975,n-1)*e.std(ddof=1)/np.sqrt(n)))
            root,chosen,proof=roots[width]
            row=dict(asdict(result),width=width,histories=n,draws=cfg['draws'][index],seconds=seconds,
                     original=qasm2.dumps(to_qiskit(root)),candidate=qasm2.dumps(to_qiskit(chosen)),proof=proof,
                     conditional=means,tail=precision(observed,cfg,width))
            rows.append(row)
            (OUT/f'width-{width}.json').write_bytes((json.dumps(row,indent=2)+'\n').encode())
            print(width,n,result.elapsed,means,flush=True)
    finally:
        worker.close()
    result=dict(rows=rows,setup_seconds=worker.setup_seconds,cleanup_seconds=worker.cleanup_seconds,
                source_commit=source,config_sha256=sha(CONFIG.read_bytes()))
    (OUT/'results.json').write_bytes((json.dumps(result,indent=2)+'\n').encode())
    (OUT/'SHA256SUMS').write_bytes(''.join(f"{sha(p.read_bytes())}  {p.name}\n" for p in sorted(OUT.iterdir()) if p.name!='SHA256SUMS').encode())


if __name__=='__main__': run()
