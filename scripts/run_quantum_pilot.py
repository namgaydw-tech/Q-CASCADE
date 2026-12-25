"""Run exploratory fidelity, attribution, and matched training experiments."""

import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import psutil
import torch
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Operator
from qiskit.transpiler import CouplingMap

from qcascade.attribution import Evaluator, effect_summary, prepare
from qcascade.noise.evolution import Scenario, TICK_NS, edges, history
from qcascade.policy import RewriteEnvironment, lower_cvar, rollout, train
from qcascade.rewriting.actions import from_qiskit, to_qiskit

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/quantum_pilot.json"
OUTPUT = ROOT / "artifacts/quantum_pilot"
BASIS = ["h", "x", "z", "s", "sdg", "rz", "rx", "sx", "cx"]


def instances(seed):
    rng = np.random.default_rng(seed)
    for family, width in (("ghz", 3), ("phase", 4), ("random", 3)):
        qc = QuantumCircuit(width)
        qc.h(0)
        qc.rz(float(rng.uniform(-2, 2)), 0)
        for q in range(width - 1):
            qc.cx(q, q + 1)
            qc.cx(q, q + 1)
            qc.cx(q, q + 1)
            if family != "ghz":
                for _ in range(2):
                    qc.rz(float(rng.uniform(-2, 2)), q)
                qc.h(q + 1)
                qc.z(q + 1)
                qc.h(q + 1)
            if family == "random":
                qc.rx(float(rng.normal()), q)
        qc.s(width - 1)
        qc.s(width - 1)
        qc.x(0)
        qc.x(0)
        yield family, from_qiskit(qc)


def shape(candidate, original_unitary):
    qc = to_qiskit(candidate)
    unitary = Operator(qc).data
    overlap = np.vdot(original_unitary, unitary)
    error = np.max(np.abs(unitary - (overlap / abs(overlap)) * original_unitary))
    if error > 1e-9:
        raise ValueError(f"semantic error {error}")
    return {"gates": qc.size(), "depth": qc.depth(),
            "two_qubit_gates": sum(len(i.qubits) == 2 for i in qc.data),
            "duration_ns": prepare(candidate).duration * TICK_NS,
            "unitary_error_max": float(error)}


def search(env, circuit, scenarios, evaluator, method, alpha, rng):
    # All three methods score the same six proposals and spend 48 evaluations.
    proposals = []
    for _ in range(6):
        item = circuit
        for _ in range(env.horizon):
            actions = env.actions(item)
            item = actions[rng.integers(len(actions))].rewritten
        proposals.append(item)
    fields = [[history(circuit.qubit_count, prepare(circuit).duration + 24, scenario,
                       rng.integers(2**63)) for _ in range(4)] for scenario in scenarios]
    scores = []
    for item in proposals:
        values = [[evaluator.fidelity(item, s, f) for f in fields[j]]
                  for j, s in enumerate(scenarios)]
        scores.append(float(np.mean(values)) if method == "greedy"
                      else min(lower_cvar(v, alpha) for v in values))
    return proposals[0 if method == "random" else np.argmax(scores)]


def main():
    torch.set_num_threads(1)
    start = time.perf_counter()
    process = psutil.Process()
    begin_cpu = process.cpu_times()
    if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT).strip():
        raise RuntimeError("commit pilot code and configuration before running")
    config = json.loads(CONFIG.read_text())
    alpha = config["alpha"]
    scenarios = [Scenario(**item) for item in config["scenarios"]]
    test_scenario = Scenario(**config["pilot_shift"])
    train_circuits = [c for _, c in instances(102)]
    test_circuits = list(instances(220))
    env = RewriteEnvironment(frozenset((a, b) for edge in edges(4)
                                       for a, b in (edge, edge[::-1])),
                             frozenset(g.upper() for g in BASIS), config["horizon"])
    evaluator = Evaluator()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    data = {"source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "config_sha256": hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
            "training": [], "evaluation": [], "attribution": []}
    policies = {}
    for method in ("standard", "noise_aware", "robust", "paired"):
        for seed in config["training_seeds"]:
            offset = evaluator.evaluations
            before = time.perf_counter()
            policy, curve = train(env, train_circuits, scenarios, evaluator, seed, method,
                                  config["training_rounds"], config["batch_per_scenario"], alpha)
            policies[method, seed] = policy
            checkpoint = OUTPUT / f"{method}-{seed}.json"
            checkpoint.write_text(json.dumps({k: v.tolist() for k, v in policy.state_dict().items()}))
            data["training"].append(dict(method=method, seed=seed, curve=curve,
                                         calls=evaluator.evaluations - offset,
                                         seconds=time.perf_counter() - before,
                                         parameters=sum(p.numel() for p in policy.parameters()),
                                         checkpoint=checkpoint.name))
    for case, (family, original) in enumerate(test_circuits):
        offset = evaluator.evaluations
        qc = to_qiskit(original)
        unitary = Operator(qc).data
        size = original.qubit_count
        coupling = CouplingMap(couplinglist=[list(e) for e in sorted(env.coupling) if max(e) < size])
        candidates = [("original", None, original, 0, 0)]
        for level in (1, 3):
            before = time.perf_counter()
            result = transpile(qc, basis_gates=BASIS, coupling_map=coupling, optimization_level=level,
                               initial_layout=list(range(size)), routing_method="none", seed_transpiler=220)
            candidates.append((f"qiskit_{level}", None, from_qiskit(result), 0, time.perf_counter() - before))
        for method in ("random", "greedy", "robust_greedy"):
            before = time.perf_counter()
            candidate = search(env, original, scenarios, evaluator, method, alpha,
                               np.random.default_rng(440 + case))
            candidates.append((method, None, candidate, 48, time.perf_counter() - before))
        with torch.no_grad():
            for (method, seed), policy in policies.items():
                before = time.perf_counter()
                candidate, _ = rollout(env, policy, original, env.horizon, None,
                                       test_scenario if method == "noise_aware" else None,
                                       deterministic=True)
                candidates.append((method, seed, candidate, 0, time.perf_counter() - before))
        maximum = max(prepare(row[2]).duration for row in candidates)
        fields = [history(size, maximum, test_scenario, 10_000 + case * 1000 + i)
                  for i in range(config["pilot_test_samples"])]
        for name, seed, circuit, budget, latency in candidates:
            samples = [evaluator.fidelity(circuit, test_scenario, field) for field in fields]
            data["evaluation"].append(dict(family=family, method=name, seed=seed,
                                           **shape(circuit, unitary), mean=float(np.mean(samples)),
                                           cvar=lower_cvar(samples, alpha), samples=samples,
                                           optimization_calls=budget, evaluation_calls=len(samples),
                                           compilation_seconds=latency))
        assert evaluator.evaluations - offset == 144 + len(candidates) * len(fields)
        action = next(a for a in env.actions(original) if a.rule_id == "inverse_pair_cancellation")
        selected = action.rewritten
        terminal = next((a.rewritten for a in env.actions(selected)
                         if a.rule_id == "inverse_pair_cancellation"), selected)
        reference = action.rewritten  # no-op now, same cancellation selected on next step
        for label, left, right in (("immediate", selected, original), ("terminal", terminal, reference)):
            before = evaluator.evaluations
            horizon = max(prepare(left).duration, prepare(right).duration)
            paired, independent = [], []
            for i in range(config["attribution_samples"]):
                seed = 20_000 + case * 1000 + i
                a = history(size, horizon, test_scenario, seed)
                b = history(size, horizon, test_scenario, seed + 10_000)
                paired.append(evaluator.paired(left, right, test_scenario, a))
                independent.append(evaluator.fidelity(left, test_scenario, a)
                                   - evaluator.fidelity(right, test_scenario, b))
            data["attribution"].append(dict(family=family, horizon=label,
                                           paired=effect_summary(paired),
                                           independent=effect_summary(independent),
                                           paired_samples=paired, independent_samples=independent,
                                           calls=evaluator.evaluations - before))
    end_cpu = process.cpu_times()
    data["resources"] = {"wall_seconds": time.perf_counter() - start,
                         "cpu_seconds": end_cpu.user + end_cpu.system - begin_cpu.user - begin_cpu.system,
                         "peak_working_set_mib": process.memory_info().peak_wset / 2**20,
                         "gpu_used": False}
    data["simulator_evaluations"] = evaluator.evaluations
    (OUTPUT / "results.json").write_text(json.dumps(data, indent=2) + "\n")
    files = [OUTPUT / "results.json", *(OUTPUT / row["checkpoint"] for row in data["training"])]
    (OUTPUT / "SHA256SUMS").write_text("".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in files))
    print(data["simulator_evaluations"], data["resources"])


if __name__ == "__main__":
    main()
