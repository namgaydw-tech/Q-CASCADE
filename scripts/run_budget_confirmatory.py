"""Run the locked study once and save the circuit-level analysis."""

import hashlib
import json
import math
import platform
from pathlib import Path
import subprocess
import time

import numpy as np
import psutil
import torch
from qiskit import qasm2
from qiskit.quantum_info import Operator

from qcascade.attribution import prepare
from qcascade.benchmarks import BASIS, benchmark
from qcascade.budget import BatchEvaluator, allocations, train_budgeted
from qcascade.noise.evolution import Scenario, edges
from qcascade.policy import RewriteEnvironment, lower_cvar, rollout
from qcascade.rewriting.actions import from_qiskit, to_qiskit
from run_budget_v2 import pick_search, transpiler, write

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/budget_v2_confirmatory"


def check_and_commit_id():
    if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT).strip():
        raise RuntimeError("the locked study requires a committed clean tracked tree")
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def holdout(config):
    width = config["width"]
    root_seed = config["holdout_circuit_seed"]
    rng = np.random.default_rng(root_seed)
    seen = []
    for family in config["families"]:
        for _ in range(config["circuits_per_family"]):
            seed = int(rng.integers(2**31))
            circuit = to_qiskit(benchmark(family, width, seed))
            for q in range(width):
                circuit.rz(float(rng.uniform(-math.pi, math.pi)), q)
            operator = Operator(circuit)
            if any(operator.equiv(previous) for previous in seen):
                raise RuntimeError("unexpected duplicate in the holdout")
            seen.append(operator)
            text = qasm2.dumps(circuit)
            yield family, seed, text, from_qiskit(circuit)


def analysis(rows, config):
    rng = np.random.default_rng(config["bootstrap_seed"])
    by_circuit = []
    for row in rows:
        grouped = {}
        for item in row["outcomes"]:
            grouped.setdefault(item["method"], []).append(min(x["cvar"] for x in item["scenarios"]))
        by_circuit.append({name: float(np.mean(vals)) for name, vals in grouped.items()})
    differences = np.asarray([r["adaptive"] - r["robust"] for r in by_circuit])
    index_groups = [np.array([i for i, row in enumerate(rows) if row["family"] == f])
                    for f in config["families"]]
    boot = np.concatenate([rng.choice(group, (config["bootstrap_replicates"], len(group)))
                           for group in index_groups], axis=1)
    ci = np.quantile(differences[boot].mean(axis=1), [0.025, 0.975])
    return dict(by_circuit=by_circuit, differences=differences.tolist(),
                primary_difference=float(differences.mean()), paired_interval=ci.tolist(),
                methods={name: float(np.mean([row[name] for row in by_circuit]))
                         for name in by_circuit[0]})


def run():
    if (OUT / "results.json").exists():
        raise RuntimeError("the locked study has already been evaluated")
    start = time.perf_counter()
    torch.set_num_threads(1)
    commit = check_and_commit_id()
    config_raw = (ROOT / "configs/budget_v2_confirmatory.json").read_bytes()
    config = json.loads(config_raw)
    dev = json.loads((ROOT / "configs/budget_v2.json").read_bytes())
    dev_raw = (ROOT / "artifacts/budget_v2/results.json").read_bytes()
    if config["adaptive_fractions"] != json.loads(dev_raw)["adaptive_fractions"]:
        raise RuntimeError("frozen allocation does not match development calibration")
    OUT.mkdir(parents=True, exist_ok=True)
    train_scenarios = [Scenario(**item) for item in dev["train_scenarios"]]
    scenarios = [Scenario(**item) for item in config["scenarios"]]
    env = RewriteEnvironment(frozenset((a, b) for edge in edges(config["width"])
                                       for a, b in (edge, edge[::-1])), frozenset(x.upper() for x in BASIS), 2)
    train_cases = [benchmark(f, 3, dev["design_seeds"]["train"] + i)
                   for i, f in enumerate(dev["training_families"])]
    checkpoints, training = {}, []
    for method, fractions in (("robust", [0, 0]), ("adaptive", config["adaptive_fractions"]),
                              ("v1", [2/3, 2/3])):
        for seed in config["training_seeds"]:
            started = time.perf_counter()
            evaluator = BatchEvaluator(deduplicate=False)
            schedule = allocations(dev["total_per_scenario_round"], fractions, "total")
            policy, trace = train_budgeted(env, train_cases, train_scenarios, evaluator, seed, schedule,
                                           dev["rounds"], config["alpha"], all_steps=method == "v1")
            expected = dev["rounds"] * len(scenarios) * dev["total_per_scenario_round"]
            assert evaluator.requested == evaluator.actual == expected
            path = OUT / f"{method}-{seed}.weights.json"
            write(path, {k: v.tolist() for k, v in policy.state_dict().items()})
            training.append(dict(method=method, seed=seed, checkpoint=path.name, trace=trace,
                                 sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                 requested=evaluator.requested, actual=evaluator.actual,
                                 parameters=sum(p.numel() for p in policy.parameters()),
                                 seconds=time.perf_counter() - started))
            checkpoints[method, seed] = policy
        print(f"trained locked {method}", flush=True)
    search, evaluation = BatchEvaluator(), BatchEvaluator()
    rows = []
    for i, (family, seed, qasm, source) in enumerate(holdout(config)):
        (OUT / f"circuit-{i:02}.qasm").write_bytes(qasm.encode())
        greedy = pick_search(env, source, train_scenarios, search, 482000 + i * 100, config["alpha"])
        candidates = [("original", None, source), ("qiskit_3", None, transpiler(source, 3)),
                      ("robust_greedy", None, greedy["robust_greedy"])]
        with torch.no_grad():
            for (name, model_seed), policy in checkpoints.items():
                candidate, _ = rollout(env, policy, source, env.horizon, None, deterministic=True)
                candidates.append((name, model_seed, candidate))
        counts = config["samples_per_scenario"]
        values = []
        for j, scenario in enumerate(scenarios):
            first = config["holdout_noise_seed"] + 10_000 * i + 1000 * j
            requests = [(candidate, scenario, k) for _, _, candidate in candidates
                        for k in range(first, first + counts)]
            values.append(np.asarray(evaluation.evaluate(requests)).reshape(len(candidates), counts))
        items = []
        for k, (method, model_seed, candidate) in enumerate(candidates):
            items.append(dict(method=method, seed=model_seed, gates=len(candidate.operations),
                              ticks=prepare(candidate).duration,
                              scenarios=[dict(cvar=lower_cvar(v[k], config["alpha"]),
                                              mean=float(v[k].mean()), samples=v[k].tolist())
                                         for v in values]))
        rows.append(dict(family=family, seed=seed, qasm_file=f"circuit-{i:02}.qasm",
                         sha256=hashlib.sha256(qasm.encode()).hexdigest(), outcomes=items))
        print(f"evaluated locked case {i + 1}", flush=True)
    result = analysis(rows, config)
    write(OUT / "results.json", dict(
        source_commit=commit, config_sha256=hashlib.sha256(config_raw).hexdigest(),
        development_results_sha256=hashlib.sha256(dev_raw).hexdigest(),
        training=training, cases=rows, statistics=result, cpu=platform.processor(),
        gpu_used=False, peak_process_working_set_mib=psutil.Process().memory_info().peak_wset / 2**20,
        seconds=time.perf_counter() - start,
        evaluation=dict(requested=evaluation.requested, actual=evaluation.actual),
        search=dict(requested=search.requested, actual=search.actual)))
    (OUT / "SHA256SUMS").write_bytes("".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in sorted(OUT.iterdir())
        if p.name != "SHA256SUMS").encode())
    print(result, flush=True)


if __name__ == "__main__":
    run()
