"""Exploratory out-of-family and shifted-noise evaluation of frozen checkpoints."""

import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import torch
from qiskit import QuantumCircuit, qasm2

from qcascade.attribution import Evaluator, prepare
from qcascade.noise.evolution import Scenario, history
from qcascade.policy import RewriteEnvironment, lower_cvar, make_policy, rollout
from qcascade.rewriting.actions import from_qiskit
from run_quantum_pilot import BASIS, edges

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "artifacts/quantum_pilot"
OUTPUT = ROOT / "artifacts/ood_pilot"


def benchmark(family, width, seed):
    """Original synthetic templates on line coupling with deliberate rewrite opportunities."""
    rng = np.random.default_rng(seed)
    circuit = QuantumCircuit(width)
    if family == "bell_pairs":
        for q in range(0, width - 1, 2):
            circuit.h(q)
            for _ in range(3):
                circuit.cx(q, q + 1)
    elif family == "ising":
        for q in range(width):
            circuit.h(q)
        for q in range(width - 1):
            circuit.cx(q, q + 1)
            circuit.rz(float(rng.uniform(-2, 2)), q + 1)
            circuit.rz(float(rng.uniform(-2, 2)), q + 1)
            circuit.cx(q, q + 1)
        for q in range(width):
            circuit.rx(float(rng.uniform(-2, 2)), q)
    elif family == "brickwork":
        for layer in range(3):
            for q in range(width):
                circuit.rx(float(rng.uniform(-2, 2)), q)
                circuit.h(q)
                circuit.z(q)
                circuit.h(q)
            for q in range(layer % 2, width - 1, 2):
                circuit.cx(q, q + 1)
    else:
        raise ValueError(f"unknown family {family}")
    return circuit


def main():
    torch.set_num_threads(1)
    config_path = ROOT / "configs/ood_pilot.json"
    raw_config = config_path.read_bytes()
    config = json.loads(raw_config)
    scenarios = [Scenario(**row) for row in config["scenarios"]]
    source = json.loads((PILOT / "results.json").read_text())
    policies = {}
    for row in source["training"]:
        if row["method"] in ("paired", "robust"):
            policy = make_policy(row["seed"])
            path = PILOT / row["checkpoint"]
            raw = path.read_bytes()
            policy.load_state_dict({k: torch.tensor(v) for k, v in json.loads(raw).items()})
            policies[row["method"], row["seed"]] = (policy, hashlib.sha256(raw).hexdigest())
    env = RewriteEnvironment(frozenset((a, b) for pair in edges(5)
                                       for a, b in (pair, pair[::-1])),
                             frozenset(g.upper() for g in BASIS), 2)
    evaluator = Evaluator()
    outputs = []
    circuits = []
    for case, spec in enumerate(config["circuits"]):
        qc = benchmark(**spec)
        circuits.append({**spec, "qasm_sha256": hashlib.sha256(qasm2.dumps(qc).encode()).hexdigest()})
        circuit = from_qiskit(qc)
        width = spec["width"]
        horizon = prepare(circuit).duration + 24
        with torch.no_grad():
            candidates = {key: rollout(env, policy, circuit, 2, None, deterministic=True)[0]
                          for key, (policy, _) in policies.items()}
        for scenario_id, scenario in enumerate(scenarios):
            fields = [history(width, horizon, scenario,
                              config["noise_seed_base"] + 1000 * case + 100 * scenario_id + i)
                      for i in range(config["samples"])]
            reference = [evaluator.fidelity(circuit, scenario, f) for f in fields]
            outputs.append({"case": case, "scenario": scenario_id, "method": "original",
                            "seed": None, "samples": reference,
                            "cvar": lower_cvar(reference, config["alpha"])})
            for (method, seed), candidate in candidates.items():
                samples = [evaluator.fidelity(candidate, scenario, f) for f in fields]
                outputs.append({"case": case, "scenario": scenario_id, "method": method,
                                "seed": seed, "samples": samples,
                                "checkpoint_sha256": policies[method, seed][1],
                                "cvar": lower_cvar(samples, config["alpha"])})
    result = dict(source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"],
                  cwd=ROOT, text=True).strip(), config_sha256=hashlib.sha256(raw_config).hexdigest(),
                  circuits=circuits, evaluations=evaluator.evaluations, outcomes=outputs)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    target = OUTPUT / "results.json"
    payload = (json.dumps(result, indent=2) + "\n").encode()
    target.write_bytes(payload)
    (OUTPUT / "SHA256SUMS").write_text(f"{hashlib.sha256(payload).hexdigest()}  results.json\n")
    print(f"{evaluator.evaluations} noisy evolutions")


if __name__ == "__main__":
    main()
