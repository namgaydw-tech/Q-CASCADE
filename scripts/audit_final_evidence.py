"""Reconcile archived evidence and independently check the frozen extension."""

from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import torch
from qiskit import qasm2
from qiskit.quantum_info import Operator

from qcascade.policy import lower_cvar, make_policy
from verify_budget_v2 import verify_manifest, verify_config

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def audit():
    unchanged = subprocess.check_output([
        "git", "diff", "957cff5ef29c9897d1b2a081d8971fe7cd19e981", "--",
        "configs/budget_v2_confirmatory.json", "artifacts/budget_v2_confirmatory"], cwd=ROOT)
    assert not unchanged, "locked study changed"
    legacy = ARTIFACTS / "pilot/pilot_metrics.json"
    expected_legacy = legacy.with_suffix(".json.sha256").read_text().split()[0]
    payload = legacy.read_bytes()
    # This Windows pilot was hashed as CRLF before Git stored LF.
    windows_payload = payload.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    assert digest(payload) == expected_legacy or digest(windows_payload) == expected_legacy
    diagnostic = read(ARTIFACTS / "budget_v2_diagnostics/v1_replay.json")
    mqt = read(ARTIFACTS / "budget_v2_diagnostics/mqt_profile.json")
    assert diagnostic["actual"] == sum(len(s["samples"]) for r in diagnostic["qiskit"] for s in r["scenarios"])
    assert mqt["actual"] == 2 * sum(len(x["samples"]) for p in ("serial", "parallel") for x in mqt[p])
    partial_calls = 0
    partial = ARTIFACTS / "budget_v2_initial_profile"
    for file in partial.glob("*.run.json"):
        row = read(file)
        raw = (partial / row["checkpoint"]).read_bytes()
        assert digest(raw) == row["checkpoint_sha256"]
        policy = make_policy(row["seed"])
        policy.load_state_dict({k: torch.tensor(v) for k, v in json.loads(raw).items()})
        assert all(torch.isfinite(p).all() for p in policy.parameters())
        partial_calls += row["actual"]
    ext_dir = ARTIFACTS / "final_extension"
    ext = verify_manifest(ext_dir)
    config = verify_config(ext, "final_extension.json")
    locked = read(ARTIFACTS / "budget_v2_confirmatory/results.json")
    checkpoints = {(r["method"], r["seed"]): r["sha256"] for r in locked["training"]}
    operators = [(x["qasm_file"], Operator(qasm2.load(str(ARTIFACTS / "budget_v2_confirmatory" / x["qasm_file"]))))
                 for x in locked["cases"]]
    prior_noise = set(range(789442, 789442 + 120000)) | set(range(0, 1_000_000))
    extension_noise = set()
    groups = defaultdict(list)
    extension_calls = 0
    assert len(ext["cases"]) == len(config["cases"])
    for i, case in enumerate(ext["cases"]):
        assert case == read(ext_dir / f"case-{i:02}.json")
        assert [case["family"], case["width"]] == config["cases"][i]
        path = ext_dir / case["qasm"]
        assert digest(path.read_bytes()) == case["qasm_sha256"]
        op = Operator(qasm2.load(str(path)))
        assert all(other.num_qubits != op.num_qubits or not op.equiv(other) for _, other in operators)
        operators.append((case["qasm"], op))
        n = config["samples_by_width"][str(case["width"])]
        assert case["scalar_batch_max_error"] < 1e-12
        for j, scenario in enumerate(case["outcomes"][0]["scenarios"]):
            start = scenario["seed_start"]
            assert start == config["noise_seed_base"] + 10000 * i + 1000 * j
            seeds = set(range(start, start + n))
            assert not seeds & (extension_noise | prior_noise)
            extension_noise.update(seeds)
        per_method = defaultdict(list)
        for row in case["outcomes"]:
            if row["seed"] is not None:
                assert row["checkpoint_sha256"] == checkpoints[row["method"], row["seed"]]
            for j, scenario in enumerate(row["scenarios"]):
                assert scenario["seed_start"] == case["outcomes"][0]["scenarios"][j]["seed_start"]
                samples = np.asarray(scenario["samples"])
                assert len(samples) == n and np.all((-1e-12 <= samples) & (samples <= 1 + 1e-12))
                assert np.isclose(lower_cvar(samples, config["alpha"]), scenario["cvar"])
            per_method[row["method"]].append(min(s["cvar"] for s in row["scenarios"]))
        assert case["evaluation_requested"] == n * len(config["scenarios"]) * len(case["outcomes"])
        assert case["evaluation_actual"] <= case["evaluation_requested"]
        assert case["search_actual"] <= case["search_requested"]
        extension_calls += case["evaluation_actual"] + case["search_actual"] + case["reference_evolutions"]
        for method, values in per_method.items():
            groups[method].append(float(np.mean(values)))
    with (ROOT / "reports/EXPERIMENT_TRACKER.csv").open(encoding="utf-8") as stream:
        separate = {row["experiment_id"]: int(row["simulator_evaluations"])
                    for row in csv.DictReader(stream) if row["simulator_evaluations"]}
    historical = sum(separate[key] for key in ("PILOT-QUANTUM-001", "PILOT-OOD-001",
                                              "V2-DEVELOPMENT-001", "V2-CONFIRMATORY-001"))
    ancillary = diagnostic["actual"] + diagnostic["profiling"]["compared_evolutions"] + mqt["actual"] + partial_calls
    print(json.dumps(dict(core_before_extension=historical, extension=extension_calls,
                          complete_core=historical + extension_calls, archived_ancillary=ancillary,
                          archived_all=historical + extension_calls + ancillary,
                          checkpoints=72, additional_partial_checkpoints=2,
                          extension_methods={k: float(np.mean(v)) for k, v in groups.items()}), indent=2))


if __name__ == "__main__":
    audit()
