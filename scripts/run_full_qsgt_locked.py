"""Independent hybrid-compiler study using an immutable model-selection record."""

from collections import defaultdict
import json
from pathlib import Path
import subprocess
import time

import numpy as np
from qiskit import qasm2
from qiskit.quantum_info import Operator
import psutil
import torch

from full_qsgt_select import build_models, predict
from generate_full_qsgt import ROOT, archived_operators, inputs, sha
from qcascade.attribution import prepare
from qcascade.benchmarks import BASIS
from qcascade.budget import BatchEvaluator
from qcascade.noise.evolution import Scenario, edges
from qcascade.policy import RewriteEnvironment, lower_cvar, make_policy, rollout
from qcascade.qsgt import projected_noise
from qcascade.rewriting.actions import to_qiskit
from qcascade.v3 import GraphNet, multifidelity
from run_budget_v2 import transpiler, write
from run_v3_locked import choose as legacy_selector
from run_v3_pilot import candidates, duration

OUT = ROOT / "artifacts/full_qsgt_locked"
FREEZE = ROOT / "artifacts/full_qsgt_freeze"
CONFIG = ROOT / "configs/full_qsgt_compiler.json"

LEARNED = {
    "B07_mlp": "mlp", "B08_gnn": "gnn", "B09_transformer": "transformer",
    "B10_qsgt": "qsgt", "B11_corrected": "qsgt", "B12_adverse": "qsgt_adversarial",
    "B13_full": "alternating", "A_unpaired": "qsgt", "A_mean": "alternating",
    "A_no_correction": "alternating", "A_robust_data": "qsgt_robust",
}


def select(root, pool, scenarios, models, method, seed, config, allocation):
    evaluator = BatchEvaluator()
    before = time.perf_counter()
    deadline = before + config["online_scoring_seconds"]
    scored, discarded = {}, 0
    used = [*scenarios]
    if method in {"B12_adverse", "B13_full", "A_mean", "A_no_correction"}:
        # The selector's plausible scenario bank is fixed. A bounded trained
        # adversary was computed during model refinement on training roots.
        used.append(projected_noise(scenarios[-1], [.5, .5, .5, 0, .5]))
    order = list(pool)
    if method == "B13_full":
        priorities = {root: float("inf")}
        for item in list(pool)[1:]:
            if time.perf_counter() >= deadline:
                break
            _, rank, delta = predict(models["alternating"], root, item, scenarios[-1], [seed+900])
            priorities[item] = float(rank[0] + delta[0])
        order = sorted(order, key=lambda item: priorities.get(item, -float("inf")), reverse=True)
    for item in order:
        depth = pool[item]
        if time.perf_counter() >= deadline:
            break
        if method == "B02_robust_greedy" and depth > 1:
            continue
        count = evaluator.actual
        points = []
        for j, s in enumerate(used):
            if time.perf_counter() >= deadline:
                break
            start = seed + 1000*j
            if method in {"B14_exact_beam", "B02_robust_greedy"}:
                y = evaluator.evaluate([(item, s, k) for k in range(start, start+8)])
                value = lower_cvar(y, .1)
            else:
                model = models[LEARNED[method]]
                if method in {"B11_corrected", "A_unpaired"}:
                    y = evaluator.evaluate([(item, s, k) for k in range(start, start+6)])
                    pair_start = start if method == "B11_corrected" else start+300
                    ids = list(range(pair_start, pair_start+6)) + list(range(start+80, start+100))
                    low, _, _ = predict(model, root, item, s, ids)
                    eta = float(np.quantile(low[6:14], .1))
                    value = multifidelity(y, low[:6], low[14:], eta, 1.)
                elif method == "B13_full" and allocation["cheap"] > 0:
                    n, m = min(8, allocation["high"]), min(24, allocation["cheap"])
                    ids = list(range(start, start+n)) + list(range(start+80, start+88+m))
                    low, _, _ = predict(model, root, item, s, ids)
                    eta = float(np.quantile(low[n:n+8], .1))
                    y = evaluator.evaluate([(item,s,k) for k in ids[:n]])
                    value = multifidelity(y, low[:n], low[n+8:], eta, allocation["coefficient"])
                elif method == "B13_full":
                    y = evaluator.evaluate([(item, s, k) for k in range(start,start+8)])
                    value = lower_cvar(y,.1)
                else:
                    low, ranking, delta = predict(model, root, item, s, list(range(start,start+12)))
                    value = float(low.mean()) if method == "A_mean" else lower_cvar(low,.1)
                    # Use the trained ranking head as a deterministic tie break.
                    value += 1e-7 * float(np.tanh(ranking.mean()))
            points.append(value)
        if len(points) != len(used) or time.perf_counter() > deadline:
            discarded += evaluator.actual-count
            break
        scored[item] = min(points)
    outcome = max(scored, key=scored.get) if scored else root
    elapsed = time.perf_counter()-before
    return outcome, dict(seconds=elapsed, admitted=len(scored), discarded_calls=discarded,
                         requested_calls=evaluator.requested, actual_calls=evaluator.actual)


def load_rl():
    models = []
    root = ROOT / "artifacts/budget_v2_confirmatory"
    methods = {"robust":"B04_robust_rl", "v1":"B05_v1", "adaptive":"B06_v2"}
    for row in json.loads((root/"results.json").read_bytes())["training"]:
        if row["seed"] != 137:
            continue
        raw = (root/row["checkpoint"]).read_bytes()
        assert sha(raw)==row["sha256"]
        model = make_policy(row["seed"])
        model.load_state_dict({k:torch.tensor(v) for k,v in json.loads(raw).items()})
        models.append((methods[row["method"]], model))
    dev = ROOT/"artifacts/budget_v2"
    row = next(r for r in json.loads((dev/"results.json").read_bytes())["training"]
               if r["method"]=="standard" and r["seed"]==17)
    raw = (dev/row["checkpoint"]).read_bytes()
    assert sha(raw)==row["checkpoint_sha256"]
    model = make_policy(row["seed"])
    model.load_state_dict({k:torch.tensor(v) for k,v in json.loads(raw).items()})
    models.append(("B03_conventional", model))
    return models


def summarize(rows, config):
    visible = [r for r in rows if r["initialization"]=="raw"]
    comparison = []
    scores = defaultdict(list)
    for row in visible:
        outcomes = {m["method"]:m for m in row["outcomes"]}
        for name, outcome in outcomes.items():
            scores[name].append(outcome["cvar"])
        a,b = outcomes["B13_full"],outcomes["B14_exact_beam"]
        p = row["preparation_seconds"]
        comparison.append((a["cvar"]-b["cvar"],np.log((a["seconds"]+p)/(b["seconds"]+p))))
    differences = np.asarray(comparison)
    rng = np.random.default_rng(config["bootstrap_seed"])
    draws = np.concatenate([rng.choice([i for i,r in enumerate(visible) if r["width"]==w],
                                       (10000,sum(r["width"]==w for r in visible)))
                            for w in sorted({r["width"] for r in visible})],axis=1)
    boot = differences[draws].mean(axis=1)
    return dict(mean_cvar={k:float(np.mean(v)) for k,v in scores.items()}, delta=float(differences[:,0].mean()),
                paired_interval=np.quantile(boot[:,0],[.025,.975]).tolist(),
                cost_ratio=float(np.exp(differences[:,1].mean())),
                cost_interval=np.exp(np.quantile(boot[:,1],[.025,.975])).tolist())


def run():
    torch.set_num_threads(1)
    if (OUT/"results.json").exists():
        raise RuntimeError("locked study already complete")
    raw = CONFIG.read_bytes()
    config = json.loads(raw)
    committed = subprocess.check_output(["git","show","HEAD:artifacts/full_qsgt_freeze/results.json"],cwd=ROOT)
    freeze = json.loads(committed)
    if freeze["config_sha256"] != sha(raw):
        raise RuntimeError("model freeze does not match the evaluation configuration")
    models = build_models(freeze["selected"])
    checkpoint = FREEZE/freeze["alternating_checkpoint"]
    assert sha(checkpoint.read_bytes())==freeze["alternating_sha256"]
    from qcascade.full_qsgt import FullQSGT
    model = FullQSGT().cuda().eval()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    models["alternating"] = model
    allocation = freeze["risk"][0]["allocation"]
    original_locked = ROOT/"artifacts/v3_pilot"
    legacy = GraphNet("spatiotemporal").eval()
    legacy.load_state_dict({k:torch.tensor(v) for k,v in json.loads(
        (original_locked/"spatiotemporal.weights.json").read_bytes()).items()})
    beta = json.loads((original_locked/"results.json").read_bytes())["risk"]["beta"]
    rl = load_rl()
    seen = archived_operators()
    from qiskit.qasm2 import loads
    for name in ("train","development"):
        seen.extend(Operator(loads(r["original"])) for r in json.loads(
            (ROOT/"artifacts/full_qsgt_data"/f"{name}.json").read_bytes()))
    scenes = [Scenario(**s) for s in config["scenarios"]]
    OUT.mkdir(parents=True,exist_ok=True)
    rng = np.random.default_rng(config["root_seed"])
    rows = []
    started = time.perf_counter()
    process = psutil.Process()
    for i,(family,width) in enumerate(config["width_cases"]):
        original = inputs(family,width,int(rng.integers(2**31)))
        op = Operator(to_qiskit(original))
        assert not any(x.num_qubits==width and x.equiv(op) for x in seen)
        seen.append(op)
        (OUT/f"case-{i:02}.qasm").write_bytes(qasm2.dumps(to_qiskit(original)).encode())
        env = RewriteEnvironment(frozenset(pair for a,b in edges(width) for pair in ((a,b),(b,a))),
                                 frozenset(g.upper() for g in BASIS),2)
        before = time.perf_counter()
        qiskit = transpiler(original,3)
        qtime = time.perf_counter()-before
        zero = dict(seconds=0, actual_calls=0, requested_calls=0)
        for initialization,root in (("raw",original),("qiskit",qiskit)):
            before = time.perf_counter()
            pool = candidates(root, depth=2, branching=2)
            for item in pool:
                prepare(item)
            preparation = time.perf_counter()-before
            results = [("B00_original",original,zero),("B01_qiskit",qiskit,dict(**{**zero,"seconds":qtime}))]
            ids = config["selection_base"] + i*10000
            for method in rng.permutation([*LEARNED,"B02_robust_greedy","B14_exact_beam"]):
                out,info = select(root,pool,scenes,models,str(method),ids,config,allocation)
                results.append((str(method),out,info))
            legacy_evaluator = BatchEvaluator()
            legacy_config = {"selection_seconds_per_circuit":config["online_scoring_seconds"],"alpha":.1}
            out,info = legacy_selector(root,pool,scenes,legacy,beta,legacy_config,ids,
                                       "multifidelity",legacy_evaluator)
            results.append(("B15_v3_validation",out,dict(seconds=info["scoring_seconds"],
                           admitted=info["scored"],discarded_calls=info["discarded_calls"],
                           actual_calls=legacy_evaluator.actual,requested_calls=legacy_evaluator.requested)))
            with torch.no_grad():
                for method,policy in rl:
                    before = time.perf_counter()
                    out,_ = rollout(env,policy,root,2,None,deterministic=True)
                    results.append((method,out,dict(**{**zero,"seconds":time.perf_counter()-before})))
            for candidate in {r[1] for r in results}:
                assert op.equiv(Operator(to_qiskit(candidate)))
            evaluate = BatchEvaluator()
            paths = config["fields"][str(width)]
            samples = []
            for j,s in enumerate(scenes):
                first = config["evaluation_base"]+10000*i+1000*j
                requests = [(c,s,l) for _,c,_ in results for l in range(first,first+paths)]
                samples.append(np.asarray(evaluate.evaluate(requests)).reshape(len(results),paths))
            output = []
            for k,(method,circuit,info) in enumerate(results):
                values = [x[k] for x in samples]
                qc = to_qiskit(circuit)
                output.append(dict(method=method, **info, cvar=min(lower_cvar(x,.1) for x in values),
                    mean_fidelity=float(np.mean(values)), samples=[v.tolist() for v in values],
                    gates=qc.size(), depth=qc.depth(), two_qubit=sum(len(x.qubits)==2 for x in qc.data),
                    ticks=duration(circuit), qasm=qasm2.dumps(qc)))
            rows.append(dict(case=i,family=family,width=width,initialization=initialization,
                             preparation_seconds=preparation, evaluation_actual=evaluate.actual,
                             evaluation_requested=evaluate.requested,outcomes=output))
        write(OUT/f"case-{i:02}.json",rows[-2:])
        print("locked",i,family,width,flush=True)
    report = dict(rows=rows,statistics=summarize(rows,config),wall_seconds=time.perf_counter()-started,
                  peak_working_set_mib=process.memory_info().peak_wset/2**20,
                  source_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                  config_sha256=sha(raw),freeze_sha256=sha(committed))
    write(OUT/"results.json",report)
    (OUT/"SHA256SUMS").write_bytes("".join(f"{sha(p.read_bytes())}  {p.name}\n" for p in sorted(OUT.iterdir())
                                          if p.name!="SHA256SUMS").encode())
    print(report["statistics"],flush=True)


if __name__=="__main__":
    run()
