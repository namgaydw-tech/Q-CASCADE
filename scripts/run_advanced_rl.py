"""Budgeted development comparison with variable-sized verified action sets."""

import json
import subprocess
import time

import numpy as np
import torch
from qiskit import qasm2
from qiskit.quantum_info import Operator

from full_qsgt_select import features
from generate_full_qsgt import ROOT, archived_operators, inputs, sha
from qcascade.benchmarks import BASIS
from qcascade.budget import Allocation, BatchEvaluator, train_budgeted
from qcascade.full_qsgt import FullQSGT
from qcascade.noise.evolution import Scenario, edges
from qcascade.policy import RewriteEnvironment, lower_cvar, rollout
from qcascade.rewriting.actions import to_qiskit
from qcascade.rl_baselines import train_baseline
from run_budget_v2 import transpiler


CONFIG=ROOT/"configs/advanced_rl.json"
OUT=ROOT/"artifacts/advanced_rl"


def run():
    raw=CONFIG.read_bytes()
    if raw != subprocess.check_output(["git","show","HEAD:configs/advanced_rl.json"],cwd=ROOT) or (OUT/"results.json").exists():
        raise RuntimeError("commit the development study and use a new output directory")
    cfg=json.loads(raw)
    torch.set_num_threads(1)
    start=time.perf_counter()
    cases={split:[inputs(*row) for row in cfg[split]] for split in ("train","development")}
    seen=archived_operators()
    for split in ("train","development"):
        prior=json.loads((ROOT/"artifacts/full_qsgt_data"/f"{split}.json").read_bytes())
        seen.extend(Operator(qasm2.loads(row["original"])) for row in prior if row["width"] == 4)
    for circuit in [*cases["train"],*cases["development"]]:
        op=Operator(to_qiskit(circuit))
        assert not any(x.num_qubits==op.num_qubits and x.equiv(op) for x in seen)
        seen.append(op)
    coupling=frozenset(pair for a,b in edges(4) for pair in ((a,b),(b,a)))
    env=RewriteEnvironment(coupling,frozenset(g.upper() for g in BASIS),cfg["horizon"])
    scenes=[Scenario(**s) for s in cfg["scenarios"]]
    alpha=cfg["alpha"]
    episodes=cfg["episodes_per_scenario"]
    budget=cfg["rounds"]*episodes*len(scenes)
    calib=BatchEvaluator()
    thresholds=[float(np.quantile(calib.evaluate([(c,s,k) for c in cases["train"]
                                                  for k in range(615000031,615000055)]),alpha)) for s in scenes]
    learned=[]
    training=[]
    OUT.mkdir(parents=True,exist_ok=True)
    for seed in cfg["seeds"]:
        for method in ("dqn","ppo","robust_pg","counterfactual_pg"):
            before=time.perf_counter()
            evaluator=BatchEvaluator(deduplicate=False)
            if method in {"dqn","ppo"}:
                policy,trace=train_baseline(method,env,cases["train"],scenes,evaluator,seed=seed,rounds=cfg["rounds"],
                                            episodes=episodes,alpha=alpha,thresholds=thresholds)
            else:
                paired=episodes//2 if method=="counterfactual_pg" else 0
                plan=[Allocation(episodes-paired,paired)]*len(scenes)
                policy,trace=train_budgeted(env,cases["train"],scenes,evaluator,seed,plan,cfg["rounds"],alpha,method="robust")
            assert evaluator.actual==budget
            elapsed=time.perf_counter()-before
            path=OUT/f"{method}-{seed}.pt"
            torch.save(policy.state_dict(),path)
            state=torch.load(path,map_location="cpu",weights_only=True)
            assert all(torch.isfinite(p).all() for p in state.values())
            training.append(dict(method=method,seed=seed,exact_calls=evaluator.actual,seconds=elapsed,
                                 parameters=sum(p.numel() for p in policy.parameters()),trace=trace,
                                 checkpoint=path.name,sha256=sha(path.read_bytes())))
            learned.append((method,seed,policy.eval()))
            print(method,seed,evaluator.actual,elapsed,flush=True)

    frozen=ROOT/"artifacts/full_qsgt_freeze"
    frozen_info=json.loads((frozen/"results.json").read_bytes())
    weight=frozen/frozen_info["alternating_checkpoint"]
    assert sha(weight.read_bytes())==frozen_info["alternating_sha256"]
    surrogate=FullQSGT().eval()
    surrogate.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True))
    selections=0
    test=BatchEvaluator()
    rows=[]
    for i,root in enumerate(cases["development"]):
        key=616000031+1000*i
        before=time.perf_counter()
        optimized=transpiler(root,3)
        outputs=[("original",None,root,0.),("qiskit",None,optimized,time.perf_counter()-before)]
        before=time.perf_counter()
        options=[a.rewritten for a in env.actions(root)]
        options=sorted(options,key=lambda x:len(x.operations))[:5]
        selector=BatchEvaluator()
        greedy=max(options,key=lambda c:min(lower_cvar(selector.evaluate([(c,s,k) for k in range(key,key+8)]),alpha) for s in scenes))
        selections+=selector.actual
        outputs.append(("exact_greedy",None,greedy,time.perf_counter()-before))
        before=time.perf_counter()
        with torch.no_grad():
            def score(c):
                def predict(s):
                    tensors,rewrite=features(root,c,s,list(range(key,key+8)))
                    return lower_cvar(surrogate(*tensors,rewrite)[0].numpy(),alpha)
                return min(predict(s) for s in scenes)
            neural=max(options,key=score)
        outputs.append(("adversarial_qsgt",None,neural,time.perf_counter()-before))
        for method,seed,policy in learned:
            before=time.perf_counter()
            with torch.no_grad():
                chosen,_=rollout(env,policy,root,cfg["horizon"],None,deterministic=True)
            outputs.append((method,seed,chosen,time.perf_counter()-before))
        operator=Operator(to_qiskit(root))
        assert all(operator.equiv(Operator(to_qiskit(c))) for _,_,c,_ in outputs)
        count=cfg["evaluation_fields"]
        values=[np.array(test.evaluate([(c,s,k) for _,_,c,_ in outputs for k in range(key+200,key+200+count)])).reshape(len(outputs),count)
                for s in scenes]
        for j,(method,seed,circuit,elapsed) in enumerate(outputs):
            samples=[x[j].tolist() for x in values]
            rows.append(dict(root=i,method=method,training_seed=seed,seconds=elapsed,
                             qasm=qasm2.dumps(to_qiskit(circuit)),samples=samples,cvar=min(lower_cvar(y,alpha) for y in samples)))
    stats={method:float(np.mean([r["cvar"] for r in rows if r["method"]==method])) for method in sorted({r["method"] for r in rows})}
    result=dict(source_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                config_sha256=sha(raw), training=training, statistics=stats, rows=rows, threshold_calibration=thresholds,
                qasm_partitions={k:[qasm2.dumps(to_qiskit(c)) for c in v] for k,v in cases.items()},
                calibration_calls=calib.actual,selection_calls=selections,evaluation_calls=test.actual,
                exact_calls=calib.actual+selections+test.actual+sum(r["exact_calls"] for r in training),
                elapsed_seconds=time.perf_counter()-start)
    payload=(json.dumps(result,indent=2)+"\n").encode()
    (OUT/"results.json").write_bytes(payload)
    (OUT/"SHA256SUMS").write_bytes(''.join(f"{sha(p.read_bytes())}  {p.name}\n" for p in sorted(OUT.iterdir()) if p.name!='SHA256SUMS').encode())
    print(stats,flush=True)


if __name__=="__main__":
    run()
