"""Execute restartable development experiments for BA-CCA."""

import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import psutil
import torch
from qiskit import transpile
from qiskit.quantum_info import Operator
from qiskit.transpiler import CouplingMap

from qcascade.attribution import prepare
from qcascade.benchmarks import BASIS, FAMILIES, benchmark
from qcascade.budget import BatchEvaluator, allocations, train_budgeted
from qcascade.noise.evolution import Scenario, edges
from qcascade.policy import RewriteEnvironment, lower_cvar, make_policy, rollout, tail_utility
from qcascade.rewriting.actions import from_qiskit, to_qiskit

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/budget_v2.json"
OUT = ROOT / "artifacts/budget_v2"


def write(path, value):
    path.write_bytes((json.dumps(value, indent=2, allow_nan=False) + "\n").encode())


def transpiler(circuit, level):
    width = circuit.qubit_count
    coupling = CouplingMap([list(pair) for e in edges(width) for pair in (e, e[::-1])])
    qc = to_qiskit(circuit)
    result = transpile(qc, basis_gates=BASIS, coupling_map=coupling, initial_layout=list(range(width)),
                       routing_method="none", optimization_level=level, seed_transpiler=25)
    if not Operator(qc).equiv(Operator(result)):
        raise RuntimeError("transpilation changed the ideal unitary")
    return from_qiskit(result)


def gradient_diagnostic(env, circuits, scenarios, evaluator, seed, alpha):
    rng = np.random.default_rng(seed)
    policy = make_policy(seed)
    summaries = []
    for scenario in scenarios:
        requests, scores = [], []
        for i in range(36):
            circuit = circuits[i % len(circuits)]
            terminal, trace = rollout(env, policy, circuit, env.horizon, rng)
            with torch.no_grad():
                alternative, _ = rollout(env, policy, circuit, env.horizon - 1, rng)
            s, independent = map(int, rng.integers(2**63, size=2))
            requests.extend(((terminal, scenario, s), (alternative, scenario, s),
                             (alternative, scenario, independent)))
            parts = torch.autograd.grad(trace[0][2], tuple(policy.parameters()))
            scores.append(torch.cat([p.flatten() for p in parts]).numpy())
        values = np.asarray(evaluator.evaluate(requests)).reshape(-1, 3)
        utility = -np.maximum(0.5 - values, 0) / alpha
        gradient = np.asarray(scores)
        variants = [utility[:, 0], utility[:, 0] - utility[:, 1], utility[:, 0] - utility[:, 2]]
        summaries.append(dict(
            n=len(values), threshold=0.5,
            gradient_trace_variance=[float((gradient * v[:, None]).var(axis=0, ddof=1).sum())
                                     for v in variants],
            fidelity_difference_variance=[float((values[:, 0] - values[:, j]).var(ddof=1))
                                          for j in (1, 2)],
            utility_difference_variance=[float(v.var(ddof=1)) for v in variants[1:]]))
    return summaries


def pick_search(env, circuit, scenarios, evaluator, seed, alpha):
    rng = np.random.default_rng(seed)
    actions = list(env.actions(circuit))
    proposals = [actions[i].rewritten for i in rng.permutation(len(actions))[:6]]
    keys = [[(c, scenario, seed + i) for scenario in scenarios for i in range(8)] for c in proposals]
    results = np.asarray(evaluator.evaluate(sum(keys, []))).reshape(len(proposals), len(scenarios), 8)
    return {"random": proposals[0],
            "greedy": proposals[np.argmax(results.mean(axis=(1, 2)))],
            "robust_greedy": proposals[np.argmax([min(lower_cvar(x, alpha) for x in row) for row in results])]}


def run():
    torch.set_num_threads(1)
    start = time.perf_counter()
    process = psutil.Process()
    config = json.loads(CONFIG.read_bytes())
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    config_hash = hashlib.sha256(CONFIG.read_bytes()).hexdigest()
    OUT.mkdir(parents=True, exist_ok=True)
    env = RewriteEnvironment(frozenset((a, b) for e in edges(5) for a, b in (e, e[::-1])),
                             frozenset(g.upper() for g in BASIS), 2)
    train_scenarios = [Scenario(**s) for s in config["train_scenarios"]]
    shifted = [Scenario(**s) for s in config["development_scenarios"]]
    alpha = config["alpha"]
    names = config["design_seeds"]
    families = config["training_families"]
    train_cases = [benchmark(f, 3, names["train"] + i) for i, f in enumerate(families)]
    calibration = [benchmark(f, 3, names["calibration"] + i) for i, f in enumerate(families)]
    dev_specs = [(f, 3 + int(f in ("bell", "ghz", "qaoa", "random")), names["development"] + i)
                 for i, f in enumerate(FAMILIES)]
    dev = [benchmark(*spec) for spec in dev_specs]
    eval_cal = BatchEvaluator()
    diagnostics = gradient_diagnostic(env, calibration, train_scenarios, eval_cal, 160287, alpha)
    gains = [x["gradient_trace_variance"][0] - x["gradient_trace_variance"][1] for x in diagnostics]
    best = int(np.argmax(gains))
    adaptive = [0.1, 0.1]
    adaptive[best] = 0.3
    choices = [(f"fixed_{round(100*f)}", "raw", "total", [f, f], "robust", False, False)
               for f in config["proportions"]]
    choices += [
        ("adaptive", "raw", "total", adaptive, "robust", False, False),
        ("independent_20", "raw", "total", [0.2, 0.2], "robust", True, False),
        ("v1", "raw", "total", [2/3, 2/3], "robust", False, True),
        ("standard", "raw", "total", [0, 0], "standard", False, False),
        ("noise_aware", "raw", "total", [0, 0], "noise_aware", False, False),
        ("fixed_0", "raw", "factual", [0, 0], "robust", False, False),
        ("fixed_20", "raw", "factual", [0.2, 0.2], "robust", False, False),
        ("adaptive", "raw", "factual", adaptive, "robust", False, False),
        ("fixed_0", "qiskit3", "total", [0, 0], "robust", False, False),
        ("adaptive", "qiskit3", "total", adaptive, "robust", False, False),
        ("v1", "qiskit3", "total", [2/3, 2/3], "robust", False, True),
    ]
    training, models = [], []
    preoptimized = [transpiler(c, 3) for c in train_cases]
    for label, init, design, fractions, method, independent, all_steps in choices:
        limit = config["total_per_scenario_round" if design == "total" else "equal_factual_per_scenario_round"]
        budget = allocations(limit, fractions, design)
        for seed in config["seeds"]:
            base = f"{label}-{init}-{design}-{seed}"
            weights = OUT / (base + ".weights.json")
            metadata = OUT / (base + ".run.json")
            cached = json.loads(metadata.read_bytes()) if metadata.exists() else {}
            if (cached.get("source_commit") == commit and cached.get("config_sha256") == config_hash
                    and weights.exists() and cached.get("checkpoint_sha256") == hashlib.sha256(weights.read_bytes()).hexdigest()):
                policy = make_policy(seed)
                policy.load_state_dict({k: torch.tensor(v) for k, v in json.loads(weights.read_bytes()).items()})
                record = cached
            else:
                before = time.perf_counter()
                counter = BatchEvaluator()
                policy, trace = train_budgeted(env, train_cases if init == "raw" else preoptimized,
                                               train_scenarios, counter, seed, budget, config["rounds"], alpha,
                                               method=method, independent=independent, all_steps=all_steps)
                write(weights, {k: v.tolist() for k, v in policy.state_dict().items()})
                record = dict(method=label, seed=seed, init=init, design=design, trace=trace,
                              source_commit=commit, config_sha256=config_hash,
                              requested=counter.requested, actual=counter.actual,
                              seconds=time.perf_counter() - before,
                              peak_process_working_set_mib=process.memory_info().peak_wset / 2**20,
                              parameters=sum(p.numel() for p in policy.parameters()),
                              checkpoint=weights.name, checkpoint_sha256=hashlib.sha256(weights.read_bytes()).hexdigest())
                write(metadata, record)
            models.append((policy, record))
            training.append(record)
        print(f"trained {label} {init} {design}", flush=True)
    evaluate, drift = BatchEvaluator(), BatchEvaluator(config["drift"]["tick"], config["drift"]["scale"])
    search = BatchEvaluator()
    outcomes = []
    for case, (circuit, spec) in enumerate(zip(dev, dev_specs, strict=True)):
        compiled = {level: transpiler(circuit, level) for level in (1, 2, 3)}
        candidates = [("original", "raw", "total", None, circuit)]
        candidates.extend((f"qiskit_{k}", "raw", "total", None, v) for k, v in compiled.items())
        candidates.extend((k, "raw", "total", None, v) for k, v in
                          pick_search(env, circuit, train_scenarios, search, 900000 + case * 100, alpha).items())
        with torch.no_grad():
            for policy, row in models:
                first = circuit if row["init"] == "raw" else compiled[3]
                # The mean noise-aware policy is evaluated separately per scenario below.
                if row["method"] == "noise_aware":
                    continue
                final, _ = rollout(env, policy, first, env.horizon, None, deterministic=True)
                candidates.append((row["method"], row["init"], row["design"], row["seed"], final))
        for j, scenario in enumerate(shifted):
            evaluated = candidates.copy()
            with torch.no_grad():
                for policy, row in models:
                    if row["method"] == "noise_aware":
                        final, _ = rollout(env, policy, circuit, env.horizon, None, scenario, deterministic=True)
                        evaluated.append(("noise_aware", "raw", "total", row["seed"], final))
            seeds = range(300000 + case * 1000 + j * 100, 300000 + case * 1000 + j * 100 + config["samples"])
            keys = [(out, scenario, s) for _, _, _, _, out in evaluated for s in seeds]
            values = np.asarray(evaluate.evaluate(keys)).reshape(len(evaluated), -1)
            shifted_values = np.asarray(drift.evaluate(keys)).reshape(len(evaluated), -1)
            for (label, init, design, seed, out), samples, drift_samples in zip(evaluated, values, shifted_values, strict=True):
                outcomes.append(dict(family=spec[0], width=spec[1], instance_seed=spec[2], scenario=j,
                                     method=label, init=init, design=design, seed=seed,
                                     gates=len(out.operations), ticks=prepare(out).duration,
                                     cx=sum(op.name == "CX" for op in out.operations),
                                     mean=float(samples.mean()), cvar=lower_cvar(samples, alpha),
                                     drift_cvar=lower_cvar(drift_samples, alpha),
                                     samples=samples.tolist(), drift_samples=drift_samples.tolist()))
    counters = {k: dict(requested=v.requested, actual=v.actual) for k, v in
                (("calibration", eval_cal), ("evaluation", evaluate), ("drift", drift), ("search", search))}
    write(OUT / "results.json", dict(source_commit=commit, config_sha256=config_hash, training=training,
                                      outcomes=outcomes, counters=counters, gradient_diagnostics=diagnostics,
                                      adaptive_fractions=adaptive, wall_seconds=time.perf_counter() - start,
                                      peak_process_working_set_mib=process.memory_info().peak_wset / 2**20,
                                      cpu_threads=torch.get_num_threads(), gpu_used=False))
    files = sorted(p for p in OUT.glob("*.json"))
    (OUT / "SHA256SUMS").write_bytes("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n"
                                            for p in files).encode())


if __name__ == "__main__":
    run()
