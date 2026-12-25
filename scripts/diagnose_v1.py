"""Replay the archived Bell-pair failure and profile equivalent simulators."""

import json
from pathlib import Path
import statistics
import time

import numpy as np
import torch

from qcascade.attribution import prepare
from qcascade.benchmarks import BASIS
from qcascade.budget import BatchEvaluator, field
from qcascade.noise.evolution import Scenario, edges
from qcascade.policy import RewriteEnvironment, lower_cvar, make_policy
from qcascade.rewriting.actions import from_qiskit
from run_ood_pilot import benchmark
from run_budget_v2 import transpiler

ROOT = Path(__file__).resolve().parents[1]


def diagnose():
    ood = json.loads((ROOT / "artifacts/ood_pilot/results.json").read_bytes())
    qc = benchmark("bell_pairs", 4, 141)
    source = from_qiskit(qc)
    env = RewriteEnvironment(frozenset((a, b) for e in edges(4) for a, b in (e, e[::-1])),
                             frozenset(g.upper() for g in BASIS), 2)
    replay = []
    for method in ("robust", "paired"):
        for seed in (17, 29, 43):
            weights = json.loads((ROOT / "artifacts/quantum_pilot" / f"{method}-{seed}.json").read_bytes())
            policy = make_policy(seed)
            policy.load_state_dict({k: torch.tensor(v) for k, v in weights.items()})
            circuit, actions_taken, entropy = source, [], []
            with torch.no_grad():
                for remaining in (2, 1):
                    actions = env.actions(circuit)
                    logits = policy(env.features(circuit, actions, remaining, None)).flatten()
                    probs = logits.softmax(0)
                    entropy.append(float(-(probs * probs.log()).sum()))
                    action = actions[int(logits.argmax())]
                    actions_taken.append((action.rule_id, action.affected_operations))
                    circuit = action.rewritten
            rows = [r for r in ood["outcomes"] if r["case"] == 0 and r["seed"] == seed and r["method"] == method]
            replay.append(dict(method=method, seed=seed, actions=actions_taken,
                               gates=len(circuit.operations), ticks=prepare(circuit).duration,
                               entropy_nats=statistics.mean(entropy),
                               worst_cvar=min(r["cvar"] for r in rows)))
    config = json.loads((ROOT / "configs/ood_pilot.json").read_bytes())
    rows = []
    evaluation = BatchEvaluator()
    for case, spec in enumerate(config["circuits"]):
        original = from_qiskit(benchmark(**spec))
        for level in (1, 2, 3):
            circuit = transpiler(original, level)
            cvars = []
            for j, data in enumerate(config["scenarios"]):
                scenario = Scenario(**data)
                first_seed = config["noise_seed_base"] + 1000 * case + 100 * j
                values = evaluation.evaluate([(circuit, scenario, seed)
                                              for seed in range(first_seed, first_seed + config["samples"])])
                cvars.append(dict(samples=values, cvar=lower_cvar(values, config["alpha"])))
            rows.append(dict(case=case, level=level, gates=len(circuit.operations),
                             ticks=prepare(circuit).duration, scenarios=cvars,
                             worst_cvar=min(v["cvar"] for v in cvars)))
    return dict(replay=replay, qiskit=rows, requested=evaluation.requested, actual=evaluation.actual)


def profile():
    scenario = Scenario(0.01, 0.045, 0.026, 7, 0.65)
    circuit = from_qiskit(benchmark("brickwork", 5, 145))
    prepared = prepare(circuit)
    paths = [field(5, prepared.duration, scenario, i + 100) for i in range(96)]
    expected, scalar, batch = None, [], []
    for _ in range(3):
        start = time.perf_counter()
        expected = [prepared.metrics(scenario, p)[0] for p in paths]
        scalar.append(time.perf_counter() - start)
        start = time.perf_counter()
        result = BatchEvaluator().evaluate([(circuit, scenario, i + 100) for i in range(96)])
        batch.append(time.perf_counter() - start)
        np.testing.assert_allclose(result, expected, rtol=0, atol=1e-12)
    return dict(circuits=1, histories=96, repetitions=3, width=5,
                scalar_seconds=statistics.median(scalar), batch_seconds=statistics.median(batch),
                max_error=float(np.max(np.abs(np.asarray(result) - expected))), compared_evolutions=576)


if __name__ == "__main__":
    torch.set_num_threads(1)
    output = ROOT / "artifacts/budget_v2_diagnostics"
    output.mkdir(parents=True, exist_ok=True)
    result = diagnose()
    result["profiling"] = profile()
    (output / "v1_replay.json").write_bytes((json.dumps(result, indent=2) + "\n").encode())
    print(result["profiling"])
