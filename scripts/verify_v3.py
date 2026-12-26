"""Verify V3 manifests, model loading, paired results, and release isolation."""

import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from qiskit import qasm2
from qiskit.quantum_info import Operator
import torch

from qcascade.policy import lower_cvar
from qcascade.qsgt import TemporalSurrogate
from qcascade.v3 import GraphNet
from run_v3_locked import summarize
from run_v3_pilot import metrics

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
V2 = "46b958e73cec69b84b146d6ad286ba272e4751d4"


def read(path):
    return json.loads(path.read_bytes())


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def manifest(directory, result_name="results.json"):
    names = set()
    for line in (directory / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        assert Path(name).name == name and name not in names
        assert sha((directory / name).read_bytes()) == digest, name
        names.add(name)
    assert names == {x.name for x in directory.iterdir() if x.name != "SHA256SUMS"}
    return read(directory / result_name)


def config(result, filename):
    raw = subprocess.check_output(["git", "show", f"{result['source_commit']}:configs/{filename}"], cwd=ROOT)
    assert sha(raw) == result["config_sha256"]
    return json.loads(raw)


def load_weights(model, payload):
    model.load_state_dict({k: torch.tensor(v) for k, v in json.loads(payload).items()}, strict=True)
    assert all(torch.isfinite(x).all() for x in model.parameters())
    return sum(p.numel() for p in model.parameters())


def main():
    torch.set_num_threads(1)
    out = subprocess.check_output(["git", "diff", V2, "--", "artifacts/budget_v2_confirmatory",
                                  "artifacts/final_extension", "configs/budget_v2_confirmatory.json"], cwd=ROOT)
    assert not out, "prior locked evidence changed"
    pilot_dir = ART / "v3_pilot"
    pilot = manifest(pilot_dir)
    config(pilot, "v3_pilot.json")
    locked_dir = ART / "v3_locked"
    locked = manifest(locked_dir)
    locked_config = config(locked, "v3_locked.json")
    dev = ART / "qsgt_development"
    development = manifest(dev)
    config(development, "qsgt_development.json")
    assert development["source_pilot_sha256"] == sha((pilot_dir / "results.json").read_bytes())
    root_sets = [set(r["root_sha256"] for r in read(pilot_dir / f"{name}.json"))
                 for name in ("train", "development", "pilot_test")]
    assert sum(map(len, root_sets)) == len(set.union(*root_sets))
    assert [len(x) for x in root_sets] == [18, 6, 8]
    for kind in ("mlp", "graph", "spatiotemporal"):
        count = load_weights(GraphNet(kind), (pilot_dir / f"{kind}.weights.json").read_bytes())
        assert count == pilot["models"][kind]["parameters"]
    assert locked["checkpoint_sha256"] == sha((pilot_dir / "spatiotemporal.weights.json").read_bytes())
    rows = read(pilot_dir / "pilot_test.json")
    truth = np.asarray([s for r in rows for s in r["truth"]])
    for row in development["models"]:
        payload = (dev / row["checkpoint"]).read_bytes()
        assert row["checkpoint_sha256"] == sha(payload)
        assert load_weights(TemporalSurrogate(row["model"]), payload) == row["parameters"]
        prediction = np.asarray(row["predictions"])
        scores = metrics(rows, prediction[:, 0], truth)
        assert np.isclose(row["mae"], scores["mae"]) and np.isclose(row["tail_mae"], scores["tail_mae"])
    operators = {}
    verified = set()
    for row in locked["rows"]:
        case = row["case"]
        if case not in operators:
            operators[case] = Operator(qasm2.load(str(locked_dir / f"case-{case:02}.qasm")))
        for item in row["outcomes"]:
            store = (case, item["output_qasm"])
            if store not in verified:
                assert operators[case].equiv(Operator(qasm2.loads(item["output_qasm"])), atol=1e-9, rtol=0)
                verified.add(store)
            assert all(len(x) == locked_config["evaluation_paths"] for x in item["raw"])
            assert np.isclose(item["worst_cvar"], min(lower_cvar(x, .1) for x in item["raw"]))
    for init, reported in locked["statistics"].items():
        actual = summarize(locked["rows"], init, locked_config["bootstrap_seed"])
        assert np.isclose(actual["delta"], reported["delta"])
        np.testing.assert_allclose(actual["paired_interval"], reported["paired_interval"])
    hardware = ART / "v3_hardware"
    trajectory = manifest(hardware, "trajectory_validation.json")
    cuda = read(hardware / "cuda_smoke.json")
    assert cuda["device_capability"] == [8, 9] and cuda["loss_after"] < cuda["loss_before"]
    assert trajectory["draws"] == sum(len(row["samples"]) for row in trajectory["rows"])
    assert all(row["absolute_error"] <= row["hoeffding_radius"] for row in trajectory["rows"]
               if row["reference"] is not None)
    print(f"Verified 24 V3 checkpoints, {len(verified)} unique locked candidate unitaries, "
          f"{len(operators)} locked input circuits, separate partitions and unchanged V2 archive")


if __name__ == "__main__":
    main()
