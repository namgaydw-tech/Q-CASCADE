"""Check provenance, checkpoint loading, and statistics for the saved pilot."""

import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import torch

from qcascade.policy import lower_cvar, make_policy

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts" / "quantum_pilot"


def main():
    data = json.loads((ARTIFACTS / "results.json").read_text())
    config_path = ROOT / "configs" / "quantum_pilot.json"
    config = json.loads(config_path.read_text())
    expected_files = {"results.json", *(row["checkpoint"] for row in data["training"])}
    seen = set()
    for line in (ARTIFACTS / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ")
        assert name in expected_files and name not in seen
        assert hashlib.sha256((ARTIFACTS / name).read_bytes()).hexdigest() == expected
        seen.add(name)
    assert seen == expected_files
    source_config = subprocess.check_output(
        ["git", "show", f"{data['source_commit']}:configs/quantum_pilot.json"], cwd=ROOT)
    assert hashlib.sha256(source_config).hexdigest() == data["config_sha256"]
    budget = (config["training_rounds"] * len(config["scenarios"])
              * config["batch_per_scenario"] * (1 + config["horizon"]))
    for row in data["training"]:
        assert row["calls"] == budget
        policy = make_policy(row["seed"])
        weights = json.loads((ARTIFACTS / row["checkpoint"]).read_text())
        policy.load_state_dict({k: torch.tensor(v) for k, v in weights.items()}, strict=True)
        assert all(torch.isfinite(p).all() for p in policy.parameters())
        assert sum(p.numel() for p in policy.parameters()) == row["parameters"]
    calls = sum(row["calls"] for row in data["training"])
    for row in data["evaluation"]:
        samples = np.asarray(row["samples"])
        assert np.all((samples >= -1e-10) & (samples <= 1 + 1e-10))
        assert np.isclose(samples.mean(), row["mean"])
        assert np.isclose(lower_cvar(samples, config["alpha"]), row["cvar"])
        assert row["evaluation_calls"] == len(samples)
        assert row["unitary_error_max"] <= 1e-9
        calls += row["evaluation_calls"] + row["optimization_calls"]
    calls += sum(row["calls"] for row in data["attribution"])
    assert calls == data["simulator_evaluations"]
    ood_dir = ROOT / "artifacts" / "ood_pilot"
    raw = (ood_dir / "results.json").read_bytes()
    declared = (ood_dir / "SHA256SUMS").read_text().split()[0]
    assert declared == hashlib.sha256(raw).hexdigest()
    ood = json.loads(raw)
    ood_config = subprocess.check_output(
        ["git", "show", f"{ood['source_commit']}:configs/ood_pilot.json"], cwd=ROOT)
    assert ood["config_sha256"] == hashlib.sha256(ood_config).hexdigest()
    for row in ood["outcomes"]:
        assert np.isclose(lower_cvar(row["samples"], config["alpha"]), row["cvar"])
        if row["method"] != "original":
            path = ARTIFACTS / f"{row['method']}-{row['seed']}.json"
            assert row["checkpoint_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert ood["evaluations"] == sum(len(row["samples"]) for row in ood["outcomes"])
    total = calls + ood["evaluations"]
    print(f"Verified both studies, {len(data['training'])} checkpoints and {total} simulator evaluations")


if __name__ == "__main__":
    main()
