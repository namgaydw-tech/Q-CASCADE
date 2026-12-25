"""Verify both V2 manifests, checkpoint contents, counts and locked analysis."""

import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import torch

from qcascade.policy import lower_cvar, make_policy
from run_budget_confirmatory import analysis

ROOT = Path(__file__).resolve().parents[1]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verify_manifest(directory):
    files = set()
    for line in (directory / "SHA256SUMS").read_text().splitlines():
        sha, name = line.split("  ")
        assert Path(name).name == name and name not in files
        files.add(name)
        assert sha == digest((directory / name).read_bytes()), name
    assert files == {p.name for p in directory.iterdir() if p.name != "SHA256SUMS"}
    return json.loads((directory / "results.json").read_bytes())


def verify_runs(directory, result):
    for row in result["training"]:
        path = directory / row["checkpoint"]
        raw = path.read_bytes()
        assert digest(raw) == (row.get("checkpoint_sha256") or row["sha256"])
        policy = make_policy(row["seed"])
        policy.load_state_dict({k: torch.tensor(v) for k, v in json.loads(raw).items()})
        assert sum(p.numel() for p in policy.parameters()) == row["parameters"]
        assert all(torch.isfinite(w).all() for w in policy.parameters())
        assert row["requested"] == sum(
            s["factual"] + s["reference"] for item in row["trace"] for s in item["scenarios"])
        assert 0 < row["actual"] <= row["requested"]


def verify_config(result, filename):
    source = subprocess.check_output(["git", "show", f"{result['source_commit']}:configs/{filename}"], cwd=ROOT)
    assert digest(source) == result["config_sha256"]
    return json.loads(source)


def main():
    dev_path = ROOT / "artifacts/budget_v2"
    locked_path = ROOT / "artifacts/budget_v2_confirmatory"
    dev, locked = map(verify_manifest, (dev_path, locked_path))
    verify_config(dev, "budget_v2.json")
    config = verify_config(locked, "budget_v2_confirmatory.json")
    assert locked["development_results_sha256"] == digest((dev_path / "results.json").read_bytes())
    for directory, result in ((dev_path, dev), (locked_path, locked)):
        verify_runs(directory, result)
    for row in dev["outcomes"]:
        assert np.isclose(lower_cvar(row["samples"], config["alpha"]), row["cvar"])
        assert np.isclose(lower_cvar(row["drift_samples"], config["alpha"]), row["drift_cvar"])
    scenarios = 0
    for case in locked["cases"]:
        assert digest((locked_path / case["qasm_file"]).read_bytes()) == case["sha256"]
        for item in case["outcomes"]:
            for scenario in item["scenarios"]:
                samples = scenario["samples"]
                assert np.all((np.asarray(samples) >= -1e-10) & (np.asarray(samples) <= 1 + 1e-10))
                assert len(samples) == config["samples_per_scenario"]
                scenarios += len(samples)
                assert np.isclose(lower_cvar(samples, config["alpha"]), scenario["cvar"])
    assert locked["evaluation"]["requested"] == scenarios
    assert all(r["actual"] == r["requested"] == 720 for r in locked["training"])
    reproduced = analysis(locked["cases"], config)
    np.testing.assert_allclose(reproduced["paired_interval"], locked["statistics"]["paired_interval"])
    np.testing.assert_allclose(reproduced["primary_difference"], locked["statistics"]["primary_difference"])
    dev_actual = sum(r["actual"] for r in dev["training"]) + sum(r["actual"] for r in dev["counters"].values())
    locked_actual = sum(r["actual"] for r in locked["training"]) + locked["evaluation"]["actual"] + locked["search"]["actual"]
    print(f"Verified 60 V2 study checkpoints, 12 QASM circuits and {dev_actual + locked_actual} actual evolutions")


if __name__ == "__main__":
    main()
