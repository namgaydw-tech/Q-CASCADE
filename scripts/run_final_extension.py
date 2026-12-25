"""Reproducible, resumable benchmark extension with frozen policies."""

import hashlib
import json
from pathlib import Path
import subprocess
import time

from mqt.bench import BenchmarkLevel, get_benchmark
import numpy as np
import psutil
import torch
from qiskit import qasm2
from qiskit.quantum_info import Operator

from qcascade.attribution import prepare
from qcascade.benchmarks import BASIS, benchmark
from qcascade.budget import BatchEvaluator, field
from qcascade.noise.evolution import Scenario, edges
from qcascade.policy import RewriteEnvironment, lower_cvar, make_policy, rollout
from qcascade.rewriting.actions import from_qiskit, to_qiskit
from run_budget_v2 import transpiler, write

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/final_extension"
LOCKED = ROOT / "artifacts/budget_v2_confirmatory"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def instance(family, width, seed):
    if family == "mqt_ghz":
        qc = get_benchmark("ghz", BenchmarkLevel.ALG, width).remove_final_measurements(inplace=False)
    else:
        qc = to_qiskit(benchmark(family, width, seed))
    rng = np.random.default_rng(seed)
    for q in range(width):
        qc.rz(float(rng.uniform(-1, 1)), q)
    return qc


def baseline(env, circuit, scenarios, config, seed, evaluator):
    current = circuit
    rng = np.random.default_rng(seed)
    for step in range(env.horizon):
        actions = env.actions(current)
        count = config["search_proposals"]
        others = rng.permutation(np.arange(1, len(actions)))[:count - 1]
        proposals = [actions[i].rewritten for i in [0, *others]]
        n = config["search_samples_per_scenario"]
        requests = [(c, s, seed + step * 100 + j * n + i)
                    for c in proposals for j, s in enumerate(scenarios) for i in range(n)]
        scores = np.asarray(evaluator.evaluate(requests)).reshape(len(proposals), len(scenarios), n)
        current = proposals[int(np.argmax([min(lower_cvar(s, config["alpha"]) for s in x)
                                          for x in scores]))]
    return current


def run():
    torch.set_num_threads(1)
    raw = (ROOT / "configs/final_extension.json").read_bytes()
    config = json.loads(raw)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    frozen = subprocess.check_output(["git", "show", "HEAD:configs/final_extension.json"], cwd=ROOT)
    script = subprocess.check_output(["git", "show", "HEAD:scripts/run_final_extension.py"], cwd=ROOT)
    if raw != frozen or Path(__file__).read_bytes().replace(b"\r\n", b"\n") != script:
        raise RuntimeError("commit extension protocol and runner before generating test data")
    locked = json.loads((LOCKED / "results.json").read_bytes())
    policies = []
    for row in locked["training"]:
        payload = (LOCKED / row["checkpoint"]).read_bytes()
        if sha(payload) != row["sha256"]:
            raise RuntimeError("locked checkpoint hash mismatch")
        model = make_policy(row["seed"])
        model.load_state_dict({k: torch.tensor(v) for k, v in json.loads(payload).items()})
        policies.append((row["method"], row["seed"], row["sha256"], model))
    scenarios = [Scenario(**x) for x in config["scenarios"]]
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "results.json").exists():
        raise RuntimeError("completed extension already exists")
    rng = np.random.default_rng(config["seed"])
    rows = []
    for i, (family, width) in enumerate(config["cases"]):
        seed = int(rng.integers(2**31))
        filename = OUT / f"case-{i:02}.json"
        if filename.exists():
            row = json.loads(filename.read_bytes())
            assert row["source_commit"] == commit and row["config_sha256"] == sha(raw)
            rows.append(row)
            continue
        start = time.perf_counter()
        qc = instance(family, width, seed)
        original = from_qiskit(qc)
        prefix = config["noise_seed_base"] + i * 10000
        archived_qasm = qasm2.dumps(qc).encode()
        (OUT / f"case-{i:02}.qasm").write_bytes(archived_qasm)
        env = RewriteEnvironment(frozenset(pair for a, b in edges(width) for pair in ((a, b), (b, a))),
                                 frozenset(x.upper() for x in BASIS), 2)
        search = BatchEvaluator()
        before = time.perf_counter()
        qiskit = transpiler(original, 3)
        qiskit_time = time.perf_counter() - before
        before = time.perf_counter()
        greedy = baseline(env, original, scenarios, config, prefix + 6000, search)
        candidates = [("original", None, None, original, 0.0),
                      ("qiskit_3", None, None, qiskit, qiskit_time),
                      ("robust_greedy", None, None, greedy, time.perf_counter() - before)]
        with torch.no_grad():
            for name, model_seed, digest, model in policies:
                before = time.perf_counter()
                output, _ = rollout(env, model, original, env.horizon, None, deterministic=True)
                candidates.append((name, model_seed, digest, output, time.perf_counter() - before))
        expected = Operator(qc)
        for candidate in {row[3] for row in candidates}:
            if not expected.equiv(Operator(to_qiskit(candidate)), atol=1e-9, rtol=0):
                raise RuntimeError(f"non-equivalent output in case {i}")
        n = config["samples_by_width"][str(width)]
        evaluator = BatchEvaluator()
        outcomes = [dict(method=name, seed=s, checkpoint_sha256=digest, gates=len(c.operations),
                         cx=sum(op.name == "CX" for op in c.operations), ticks=prepare(c).duration,
                         latency_seconds=latency, scenarios=[])
                    for name, s, digest, c, latency in candidates]
        max_error = 0.0
        for j, scenario in enumerate(scenarios):
            first = prefix + j * 1000
            requests = [(c, scenario, s) for _, _, _, c, _ in candidates for s in range(first, first + n)]
            values = np.asarray(evaluator.evaluate(requests)).reshape(len(candidates), n)
            prepared = prepare(original)
            reference = prepared.metrics(scenario, field(width, prepared.duration, scenario, first))[0]
            max_error = max(max_error, abs(reference - values[0, 0]))
            for result, samples in zip(outcomes, values, strict=True):
                result["scenarios"].append(dict(seed_start=first, mean=float(samples.mean()),
                                                cvar=lower_cvar(samples, config["alpha"]),
                                                samples=samples.tolist()))
        assert max_error < 1e-12
        row = dict(source_commit=commit, config_sha256=sha(raw), family=family, width=width,
                   instance_seed=seed, qasm=f"case-{i:02}.qasm", qasm_sha256=sha(archived_qasm),
                   outcomes=outcomes, search_requested=search.requested, search_actual=search.actual,
                   evaluation_requested=evaluator.requested, evaluation_actual=evaluator.actual,
                   reference_evolutions=len(scenarios), scalar_batch_max_error=max_error,
                   wall_seconds=time.perf_counter() - start,
                   peak_process_working_set_mib=psutil.Process().memory_info().peak_wset / 2**20)
        write(filename, row)
        rows.append(row)
        print(f"{family} {width} qubits: {row['wall_seconds']:.2f}s", flush=True)
    write(OUT / "results.json", dict(source_commit=commit, config_sha256=sha(raw), cases=rows))
    (OUT / "SHA256SUMS").write_bytes("".join(f"{sha(p.read_bytes())}  {p.name}\n"
                                            for p in sorted(OUT.iterdir()) if p.name != "SHA256SUMS").encode())


if __name__ == "__main__":
    run()
