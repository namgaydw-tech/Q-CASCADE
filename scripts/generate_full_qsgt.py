"""Build new root-disjoint, paired fidelity records with explicit provenance."""

import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np
from qiskit import QuantumCircuit, qasm2, transpile
from qiskit.quantum_info import Operator

from qcascade.benchmarks import BASIS, benchmark
from qcascade.budget import BatchEvaluator
from qcascade.noise.evolution import Scenario, edges
from qcascade.policy import lower_cvar
from qcascade.qsgt import projected_noise
from qcascade.rewriting.actions import from_qiskit, to_qiskit, valid_actions
from run_budget_v2 import write
from run_v3_pilot import duration

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/full_qsgt_data"
CONFIG = ROOT / "configs/full_qsgt.json"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def inputs(family, width, seed):
    rng = np.random.default_rng(seed)
    if family == "vqe":
        qc = QuantumCircuit(width)
        for q in range(width):
            qc.ry(float(rng.uniform(-np.pi, np.pi)), q)
            qc.rz(float(rng.uniform(-np.pi, np.pi)), q)
        for q in range(width-1):
            qc.cx(q, q+1)
        qc = transpile(qc, basis_gates=BASIS, optimization_level=0, seed_transpiler=17)
    else:
        qc = to_qiskit(benchmark(family, width, seed))
    q = int(rng.integers(width))
    angle = float(rng.uniform(-2, 2))
    qc.rx(angle * .3, q)
    qc.rx(angle * .7, q)
    return from_qiskit(qc)


def actions(circuit):
    coupling = frozenset(pair for a, b in edges(circuit.qubit_count) for pair in ((a, b), (b, a)))
    return valid_actions(circuit, coupling, frozenset(x.upper() for x in BASIS))


def archived_operators():
    circuits = []
    for folder in ("budget_v2_confirmatory", "final_extension", "v3_locked"):
        circuits.extend(Operator(qasm2.load(str(p))) for p in (ROOT / "artifacts" / folder).glob("*.qasm"))
    for name in ("train", "development", "pilot_test"):
        rows = json.loads((ROOT / "artifacts/v3_pilot" / f"{name}.json").read_bytes())
        circuits.extend(Operator(qasm2.loads(r["circuit_qasm"])) for r in rows
                        if r["variant"] == 0 and r["scenario"] == 0)
    return circuits


def run():
    if (OUT / "results.json").exists():
        raise RuntimeError("data archive already generated")
    raw = CONFIG.read_bytes()
    frozen = subprocess.check_output(["git", "show", "HEAD:configs/full_qsgt.json"], cwd=ROOT)
    assert frozen == raw
    cfg = json.loads(raw)
    seen = archived_operators()
    scenarios = [Scenario(**row) for row in cfg["scenarios"]]
    counter = BatchEvaluator()
    search = BatchEvaluator()
    splits = {}
    start = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    for split in ("train", "development"):
        rng = np.random.default_rng(cfg["root_seeds"][split])
        out = []
        for i in range(cfg[f"{split}_roots"]):
            family = cfg["families"][i % len(cfg["families"])]
            width = 5 + ((i // 8) % 2)
            if family in ("bell", "ghz") and i % 3 == 0:
                width = 7 + (i % 2)
            if family == "grover":
                width = 4
            seed = int(rng.integers(2**31))
            root = inputs(family, width, seed)
            original = qasm2.dumps(to_qiskit(root))
            op = Operator(to_qiskit(root))
            if any(x.num_qubits == width and op.equiv(x) for x in seen):
                raise RuntimeError("root overlaps an archived or new partition")
            seen.append(op)
            shortlist = []
            for rule in ("inverse_pair_cancellation", "adjacent_rotation_fusion", "clifford"):
                candidate = next((a for a in actions(root) if a.rule_id == rule), None)
                if candidate is not None:
                    shortlist.append(candidate)
            shortlist = shortlist[:2]
            if not shortlist:
                raise RuntimeError("generated root has no paired rewrite")
            variants = [("noop", [], root), *((a.rule_id, list(a.affected_operations), a.rewritten) for a in shortlist)]
            for _, _, c in variants:
                assert op.equiv(Operator(to_qiskit(c)))
            first = cfg["noise_seeds"][split] + 10000*i
            coordinates = rng.uniform(-1, 1, (4, 5))
            adverse_options = [projected_noise(scenarios[-1], x) for x in coordinates]
            if split == "train":
                pilot = [[(root, s, k) for k in range(first+1000, first+1004)] for s in adverse_options]
                estimates = [lower_cvar(search.evaluate(rows), .1) for rows in pilot]
                adv_index = int(np.argmin(estimates))
            else:
                adv_index = 0
            root_result = dict(family=family, width=width, seed=seed, original=original,
                               root_sha256=sha(original.encode()), coupling=list(edges(width)),
                               adverse_coordinates=coordinates[adv_index].tolist(), records=[])
            for j, scenario in enumerate([*scenarios, adverse_options[adv_index]]):
                keys = list(range(first + j*100, first+j*100+cfg["fields"]))
                reference = counter.evaluate([(root, scenario, k) for k in keys])
                for rule, affected, candidate in variants:
                    values = reference if rule == "noop" else counter.evaluate([(candidate, scenario, k) for k in keys])
                    qc = to_qiskit(candidate)
                    root_result["records"].append(dict(rule=rule, affected_operations=affected,
                        qasm=qasm2.dumps(qc), depth=qc.depth(), duration_ticks=duration(candidate),
                        scenario=vars(scenario), adverse=j == 2, field_seeds=keys,
                        fidelity=values, original_fidelity=reference,
                        delta=(np.asarray(values)-reference).tolist()))
            out.append(root_result)
            print(split, i, family, width, flush=True)
        write(OUT / f"{split}.json", out)
        splits[split] = dict(roots=len(out), labels=sum(len(x["fidelity"])
                            for r in out for x in r["records"]))
    result = dict(splits=splits, actual_labels=counter.actual, adverse_selection_calls=search.actual,
                  wall_seconds=time.perf_counter()-start, config_sha256=sha(raw),
                  source_commit=subprocess.check_output(["git","rev-parse","HEAD"], cwd=ROOT, text=True).strip())
    write(OUT / "results.json", result)
    (OUT / "SHA256SUMS").write_bytes("".join(f"{sha(p.read_bytes())}  {p.name}\n"
                                           for p in sorted(OUT.glob("*.json"))).encode())
    print(result, flush=True)


if __name__ == "__main__":
    run()
