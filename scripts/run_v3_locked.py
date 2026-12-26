"""Single locked V3 comparison under a common online scoring deadline."""

import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import torch
from qiskit import qasm2
from qiskit.quantum_info import Operator

from qcascade.attribution import prepare
from qcascade.benchmarks import BASIS
from qcascade.budget import BatchEvaluator
from qcascade.noise.evolution import Scenario, edges
from qcascade.policy import RewriteEnvironment, lower_cvar, make_policy, rollout
from qcascade.rewriting.actions import from_qiskit, to_qiskit
from qcascade.v3 import GraphNet, multifidelity
from run_budget_v2 import transpiler, write
from run_v3_pilot import candidates, graphs_for, inference, roots

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/v3_locked"


def choose(root, pool, scenarios, predictor, beta, configuration, base_seed, method, evaluator):
    start = time.perf_counter()
    deadline = start + configuration["selection_seconds_per_circuit"]
    scored = {}
    discarded = 0
    for c, depth in pool.items():
        if method == "robust_greedy" and depth > 1:
            continue
        if time.perf_counter() >= deadline:
            break
        scenario_scores = []
        start_count = evaluator.actual
        for j, s in enumerate(scenarios):
            offset = base_seed + 100 * j
            if method in {"exact_beam", "robust_greedy"}:
                exact = evaluator.evaluate([(c, s, k) for k in range(offset, offset+16)])
                score = lower_cvar(exact, configuration["alpha"])
            else:
                ids = list(range(offset, offset+24))
                low = inference(predictor, graphs_for(c, s, ids, root))[:, 0]
                if method == "surrogate_only":
                    score = lower_cvar(low, configuration["alpha"])
                else:
                    eta = float(np.quantile(low[8:16], configuration["alpha"]))
                    exact = evaluator.evaluate([(c, s, k) for k in ids[:8]])
                    score = multifidelity(exact, low[:8], low[16:], eta, beta)
            scenario_scores.append(score)
        if time.perf_counter() > deadline:
            discarded = evaluator.actual - start_count
            break
        scored[c] = min(scenario_scores)
    return (max(scored, key=scored.get) if scored else root,
            dict(scored=len(scored), discarded_calls=discarded, scoring_seconds=time.perf_counter()-start))


def summarize(rows, init, bootstrap_seed):
    chosen = [x for x in rows if x["initialization"] == init]
    methods = {a["method"] for r in chosen for a in r["outcomes"]}
    scores = {name: [np.mean([a["worst_cvar"] for a in r["outcomes"] if a["method"] == name])
                     for r in chosen] for name in sorted(methods)}
    delta = np.asarray(scores["multifidelity"]) - scores["exact_beam"]
    ratio = []
    for row in chosen:
        times = {x["method"]: x["scoring_seconds"] + row["prep_seconds"] for x in row["outcomes"]
                 if x["method"] in {"exact_beam", "multifidelity"}}
        ratio.append(np.log(times["multifidelity"] / times["exact_beam"]))
    rng = np.random.default_rng(bootstrap_seed)
    strata = [[i for i, r in enumerate(chosen) if r["family"] == family]
              for family in sorted({r["family"] for r in chosen})]
    boot = np.concatenate([rng.choice(group, (10000, len(group))) for group in strata], axis=1)
    return dict(scores={k: float(np.mean(v)) for k, v in scores.items()}, delta=float(delta.mean()),
                paired_interval=np.quantile(delta[boot].mean(axis=1), [.025, .975]).tolist(),
                paired_cost_ratio=float(np.exp(np.mean(ratio))),
                cost_ratio_interval=np.exp(np.quantile(np.asarray(ratio)[boot].mean(axis=1), [.025, .975])).tolist())


def run():
    torch.set_num_threads(1)
    if (OUT / "results.json").exists():
        raise RuntimeError("locked evaluation already exists")
    if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT).strip():
        raise RuntimeError("locked evaluation requires committed tracked files")
    start = time.perf_counter()
    config_raw = (ROOT / "configs/v3_locked.json").read_bytes()
    configuration = json.loads(config_raw)
    scenarios = [Scenario(**s) for s in configuration["scenarios"]]
    pilot = ROOT / "artifacts/v3_pilot"
    payload = (pilot / "spatiotemporal.weights.json").read_bytes()
    predictor = GraphNet("spatiotemporal")
    predictor.load_state_dict({k: torch.tensor(v) for k, v in json.loads(payload).items()})
    predictor.eval()
    beta = json.loads((pilot / "results.json").read_bytes())["risk"]["beta"]
    archive = ROOT / "artifacts/budget_v2_confirmatory"
    policies = []
    for r in json.loads((archive / "results.json").read_bytes())["training"]:
        policy = make_policy(r["seed"])
        weights = (archive / r["checkpoint"]).read_bytes()
        assert hashlib.sha256(weights).hexdigest() == r["sha256"]
        policy.load_state_dict({k: torch.tensor(v) for k, v in json.loads(weights).items()})
        policies.append((r["method"], r["seed"], policy))
    previous = []
    for part in ("train", "development", "pilot_test"):
        rows = json.loads((pilot / f"{part}.json").read_bytes())
        seen = set()
        for row in rows:
            if row["circuit_sha256"] not in seen:
                previous.append(Operator(qasm2.loads(row["circuit_qasm"])))
                seen.add(row["circuit_sha256"])
    for subset in ("final_extension", "budget_v2_confirmatory"):
        previous.extend(Operator(qasm2.load(str(f))) for f in (ROOT / "artifacts" / subset).glob("*.qasm"))
    OUT.mkdir(parents=True, exist_ok=True)
    results = []
    administrative = BatchEvaluator()
    for i, (family, source) in enumerate(roots(configuration["widths"], configuration["root_seed"])):
        qc = to_qiskit(source)
        operator = Operator(qc)
        assert not any(p.num_qubits == operator.num_qubits and p.equiv(operator) for p in previous)
        previous.append(operator)
        (OUT / f"case-{i:02}.qasm").write_bytes(qasm2.dumps(qc).encode())
        width = source.qubit_count
        env = RewriteEnvironment(frozenset((a, b) for e in edges(width) for a, b in (e, e[::-1])),
                                 frozenset(g.upper() for g in BASIS), 2)
        q_start = time.perf_counter()
        qiskit = transpiler(source, 3)
        transpiler_seconds = time.perf_counter() - q_start
        for init, root in (("raw", source), ("preoptimized", qiskit)):
            prep_start = time.perf_counter()
            pool = candidates(root, depth=2, branching=2)
            for c in pool:
                prepare(c)
            prep_seconds = time.perf_counter() - prep_start
            inference(predictor, graphs_for(root, scenarios[0], [66000000+i], root))
            administrative.evaluate([(root, scenarios[0], 66000000+i)])
            compiled = [("original", None, source, dict(scoring_seconds=0, selection_calls=0)),
                        ("qiskit_3", None, qiskit, dict(scoring_seconds=transpiler_seconds, selection_calls=0))]
            method_names = ["robust_greedy", "exact_beam", "surrogate_only", "multifidelity"]
            for method in np.random.default_rng(67000000+i).permutation(method_names):
                evaluator = BatchEvaluator()
                out, info = choose(root, pool, scenarios, predictor, beta, configuration,
                                   configuration["selection_seed_base"] + 1000*i, str(method), evaluator)
                compiled.append((str(method), None, out, dict(**info, selection_calls=evaluator.actual)))
            with torch.no_grad():
                for method, seed, policy in policies:
                    before = time.perf_counter()
                    out, _ = rollout(env, policy, root, env.horizon, None, deterministic=True)
                    compiled.append((method, seed, out, dict(selection_calls=0,
                                                            scoring_seconds=time.perf_counter()-before)))
            evaluator = BatchEvaluator()
            outcomes = []
            for method, seed, c, extra in compiled:
                assert operator.equiv(Operator(to_qiskit(c)))
                raw = []
                for j, s in enumerate(scenarios):
                    first = configuration["evaluation_seed_base"] + i*1000 + j*100
                    n = configuration["evaluation_paths"]
                    raw.append(evaluator.evaluate([(c, s, key) for key in range(first, first+n)]))
                outcomes.append(dict(method=method, seed=seed, **extra, raw=raw,
                                     output_qasm=qasm2.dumps(to_qiskit(c)),
                                     worst_cvar=min(lower_cvar(v, configuration["alpha"]) for v in raw)))
            results.append(dict(case=i, family=family, width=width, initialization=init, prep_seconds=prep_seconds,
                                evaluation_calls=evaluator.actual, outcomes=outcomes))
        print("locked case", i, family, width, flush=True)
    statistics = {init: summarize(results, init, configuration["bootstrap_seed"])
                  for init in ("raw", "preoptimized")}
    write(OUT / "results.json", dict(rows=results, statistics=statistics, beta=beta,
                                     config_sha256=hashlib.sha256(config_raw).hexdigest(),
                                     checkpoint_sha256=hashlib.sha256(payload).hexdigest(),
                                     source_commit=subprocess.check_output(["git","rev-parse","HEAD"], cwd=ROOT, text=True).strip(),
                                     administrative_calls=administrative.actual,
                                     seconds=time.perf_counter()-start))
    (OUT / "SHA256SUMS").write_bytes("".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in sorted(OUT.iterdir())
        if p.name != "SHA256SUMS").encode())
    print(statistics, flush=True)


if __name__ == "__main__":
    run()
