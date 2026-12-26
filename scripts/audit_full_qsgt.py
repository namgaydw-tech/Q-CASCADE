"""Verify released hybrid evidence and summarize actual quantum expenditures."""

import json
import subprocess

import numpy as np
from qiskit import qasm2
from qiskit.quantum_info import Operator
import torch

from generate_full_qsgt import ROOT, sha
from qcascade.full_qsgt import FullQSGT
from qcascade.policy import lower_cvar
from qcascade.rewriting.actions import to_qiskit
from generate_full_qsgt import archived_operators, inputs
from run_full_qsgt_locked import summarize

ART = ROOT/"artifacts"


def manifest(folder):
    path = ART/folder
    listed = set()
    for line in (path/"SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ",1)
        assert name not in listed and (path/name).resolve().parent==path.resolve()
        assert sha((path/name).read_bytes())==digest, name
        listed.add(name)
    assert listed=={p.name for p in path.iterdir() if p.name!="SHA256SUMS"}
    return json.loads((path/"results.json").read_bytes())


def read(folder):
    return json.loads((ART/folder/"results.json").read_bytes())


def main():
    torch.set_num_threads(1)
    prior = subprocess.check_output(["git","diff","7621860fd49f4b20808f3164da27b9be331f5030","--",
                                    "artifacts/budget_v2_confirmatory","artifacts/v3_locked",
                                    "artifacts/qsgt_development","artifacts/v3_pilot"],cwd=ROOT)
    assert not prior
    data = manifest("full_qsgt_data")
    analytical = manifest("full_qsgt_analytical")
    assert analytical["development_sha256"] == sha((ART/"full_qsgt_data/development.json").read_bytes())
    training = manifest("full_qsgt_training")
    locked = manifest("full_qsgt_locked")
    freeze = read("full_qsgt_freeze")
    scale = read("full_qsgt_scale")
    assert freeze["alternating_sha256"]==sha((ART/"full_qsgt_freeze"/freeze["alternating_checkpoint"]).read_bytes())
    assert locked["freeze_sha256"]==sha((ART/"full_qsgt_freeze/results.json").read_bytes())
    raw = (ROOT/"configs/full_qsgt_compiler.json").read_bytes()
    assert sha(raw)==locked["config_sha256"]
    cfg = json.loads(raw)
    roots, fields = set(), set()
    seen = archived_operators()
    for split in ("train","development"):
        rows = json.loads((ART/"full_qsgt_data"/f"{split}.json").read_bytes())
        count = 0
        for root in rows:
            assert root["root_sha256"]==sha(root["original"].encode()) and root["root_sha256"] not in roots
            roots.add(root["root_sha256"])
            op = Operator(qasm2.loads(root["original"]))
            assert not any(x.num_qubits == op.num_qubits and x.equiv(op) for x in seen)
            seen.append(op)
            used = set()
            for row in root["records"]:
                used.update(row["field_seeds"])
                count += len(row["fidelity"])
                np.testing.assert_allclose(row["delta"],np.asarray(row["fidelity"])-row["original_fidelity"])
            assert not fields & used
            fields.update(used)
        assert count==data["splits"][split]["labels"]
    assert sha((ART/"full_qsgt_data/results.json").read_bytes())==training["data_sha256"]
    assert len(training["runs"]) == 57
    verified_runs = set()
    for row in training["runs"]:
        identity = (row["name"], row["regime"], row["seed"])
        assert identity not in verified_runs
        verified_runs.add(identity)
        checkpoint = ART/"full_qsgt_training"/row["checkpoint"]
        assert row["checkpoint_sha256"]==sha(checkpoint.read_bytes())
        model=FullQSGT(row["kind"],32,row["ablation"])
        model.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True))
        assert all(torch.isfinite(p).all() for p in model.parameters())
        assert row["parameters"]==sum(p.numel() for p in model.parameters())
        assert row["exposure"]==32*row["steps"]
        assert row["metrics"]["candidate_labels"] == analytical["metrics"]["candidate_labels"]
        recovery = checkpoint.with_name(checkpoint.name.replace(".weights.pt", ".recovery.pt"))
        state = torch.load(recovery, map_location="cpu", weights_only=True)
        assert 0 < state["step"] <= row["steps"] and state["examples"] == 32*state["step"]
        assert state["optimizer"]["param_groups"] and isinstance(json.loads(state["rng"]), dict)
        for saved in (state["latest"], state["best_state"]):
            model.load_state_dict(saved)
            assert all(torch.isfinite(p).all() for p in model.parameters())
    alternating = FullQSGT()
    alternating.load_state_dict(torch.load(ART/"full_qsgt_freeze"/freeze["alternating_checkpoint"],
                                           map_location="cpu", weights_only=True))
    assert all(torch.isfinite(p).all() for p in alternating.parameters())
    operators={}
    checked=set()
    for row in locked["rows"]:
        case=row["case"]
        if case not in operators:
            qasm=(ART/"full_qsgt_locked"/f"case-{case:02}.qasm").read_text()
            assert sha(qasm.encode()) not in roots
            op = Operator(qasm2.loads(qasm))
            assert not any(x.num_qubits == op.num_qubits and x.equiv(op) for x in seen)
            seen.append(op)
            operators[case] = op
        for out in row["outcomes"]:
            identity=(case,out["qasm"])
            if identity not in checked:
                assert operators[case].equiv(Operator(qasm2.loads(out["qasm"])))
                checked.add(identity)
            assert np.isclose(out["cvar"],min(lower_cvar(s,.1) for s in out["samples"]))
            assert all(len(s)==cfg["fields"][str(row["width"])] for s in out["samples"])
    rng = np.random.default_rng(cfg["root_seed"])
    from run_full_qsgt_locked import LEARNED
    for case, (family, width) in enumerate(cfg["width_cases"]):
        regenerated = Operator(to_qiskit(inputs(family, width, int(rng.integers(2**31)))))
        assert regenerated.equiv(operators[case])
        for _ in range(2):
            rng.permutation([*LEARNED, "B02_robust_greedy", "B14_exact_beam"])
    stats=summarize(locked["rows"],cfg)
    assert stats.keys() == locked["statistics"].keys()
    for key in ("delta", "cost_ratio"):
        np.testing.assert_allclose(stats[key], locked["statistics"][key])
    assert stats["mean_cvar"].keys() == locked["statistics"]["mean_cvar"].keys()
    for key, value in stats["mean_cvar"].items():
        np.testing.assert_allclose(value, locked["statistics"]["mean_cvar"][key])
    np.testing.assert_allclose(stats["paired_interval"],locked["statistics"]["paired_interval"])
    np.testing.assert_allclose(stats["cost_interval"],locked["statistics"]["cost_interval"])
    compiler_calls=sum(r["evaluation_actual"]+sum(x["actual_calls"] for x in r["outcomes"]) for r in locked["rows"])
    total=data["actual_labels"]+data["adverse_selection_calls"]+freeze["risk_calls"]+freeze["refinement"]["exact_calls"]+freeze["trajectory_probe"]["exact_calls"]+compiler_calls
    print(json.dumps(dict(checkpoints=len(training["runs"])+1,recovery_checkpoints=len(verified_runs),verified_outputs=len(checked),
                          independent_roots=len(operators),exact_calls=total,compiler_calls=compiler_calls,
                          trajectory_draws=sum(r["trial_count"] for r in scale["rows"]),
                          paired_trajectory_probe_draws=freeze["trajectory_probe"]["exact_calls"]*freeze["trajectory_probe"]["micro_draws"],
                          gpu_models=training["hardware"],statistics=stats),indent=2))


if __name__ == "__main__":
    main()
