"""Alternate circuit and noise on training roots, then lock checkpoint choice."""

import json
import subprocess
import time

import numpy as np
from qiskit import qasm2
import torch

from full_qsgt_select import development_risk, features, load_models, predict, stress
from generate_full_qsgt import CONFIG as TRAIN_CONFIG, ROOT, sha
from qcascade.budget import BatchEvaluator, field
from qcascade.full_qsgt import training_loss
from qcascade.noise.evolution import Scenario
from qcascade.policy import lower_cvar
from qcascade.qsgt import batch, example
from qcascade.rewriting.actions import from_qiskit, to_qiskit
from qcascade.trajectories import trajectory_fidelities
from run_budget_v2 import write
from run_v3_pilot import candidates, duration
from train_full_qsgt import DATA, PairedData, device_batch

FREEZE = ROOT / "artifacts/full_qsgt_freeze"
CONFIG = ROOT / "configs/full_qsgt_compiler.json"


def pair_tensors(root, candidate, scenario, seeds, reference, values):
    inputs, attributes, truth, delta = [], [], [], []
    ticks = max(duration(root), duration(candidate))
    for seed, p, y in zip(seeds, reference, values, strict=True):
        path = field(root.qubit_count, ticks, scenario, seed)
        inputs.extend([example(root, scenario, path, root), example(candidate, scenario, path, root)])
        attributes.extend([[0,0,0],[1, (len(candidate.operations)-len(root.operations))/8,
                                    (duration(candidate)-duration(root))/16]])
        truth.extend([p, y])
        delta.extend([0, y-p])
    return device_batch((*batch(inputs), torch.tensor(attributes, dtype=torch.float32),
                         torch.tensor(truth, dtype=torch.float32), torch.tensor(delta, dtype=torch.float32)))


def refine(model, center):
    train_index = PairedData("train", 32)
    rows = json.loads((DATA/"train.json").read_bytes())
    examples = [next(r for r in rows if r["family"] == f and r["width"] == 5) for f in ("random", "qaoa")]
    roots = [from_qiskit(qasm2.loads(r["original"])) for r in examples]
    critic = BatchEvaluator()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0008)
    rng = np.random.default_rng(6781)
    evidence = []
    losses = []
    for round_no in range(2):
        batches = []
        for i, root in enumerate(roots):
            keys = range(87000000 + 10000*round_no + 1000*i, 87000008 + 10000*round_no + 1000*i)
            model.eval()
            options = list(candidates(root, depth=1, branching=3))[1:]
            options = [c for c in options] or [root]
            prior = center if not round_no else Scenario(**evidence[i]["selected_scenario"])
            selected = max(options, key=lambda c: min(lower_cvar(predict(model, root, c, s, keys)[0], .1)
                                                      for s in (center, prior)))
            adverse, search = stress(selected, center, keys.start+200, critic)
            fields = list(range(keys.start+500, keys.start+516))
            base = critic.evaluate([(root, adverse, seed) for seed in fields])
            target = critic.evaluate([(selected, adverse, seed) for seed in fields])
            evidence.append(dict(round=round_no, original=qasm2.dumps(to_qiskit(root)),
                                 candidate=qasm2.dumps(to_qiskit(selected)), selected_scenario=vars(adverse),
                                 search=search, paired_seed=fields, reference=base, fidelity=target))
            batches.append(pair_tensors(root, selected, adverse, fields, base, target))
        # A fixed two-stage curriculum with replay from nominal training data.
        for j in range(48):
            training = batches[(j//2) % len(batches)] if j % 2 == 0 else device_batch(
                train_index.get(int(rng.integers(len(train_index.pairs)))))
            model.train()
            optimizer.zero_grad(set_to_none=True)
            value, terms = training_loss(model(*training[:-2]), *training[-2:])
            value.backward()
            optimizer.step()
            losses.append(float(value.detach()))
    model.eval()
    return dict(exact_calls=critic.actual, records=evidence, losses=losses, gpu_steps=len(losses))


def low_quantum_probe():
    select = json.loads((DATA/"development.json").read_bytes())
    row = next(x for x in select if x["family"] == "ghz" and x["width"] == 6)
    circuit = from_qiskit(qasm2.loads(row["original"]))
    s = Scenario(**row["records"][0]["scenario"])
    seeds = list(range(89100000, 89100072))
    evaluator = BatchEvaluator()
    before = time.perf_counter()
    exact = evaluator.evaluate([(circuit, s, seed) for seed in seeds])
    exact_seconds = time.perf_counter() - before
    before = time.perf_counter()
    cheap = [float(trajectory_fidelities(circuit, s, field(6, duration(circuit), s, seed),
                                         32, 89200000+i).mean()) for i, seed in enumerate(seeds)]
    return dict(exact=exact, trajectories=cheap, fields=seeds, micro_draws=32, exact_calls=evaluator.actual,
                exact_seconds=exact_seconds, trajectory_seconds=time.perf_counter()-before,
                rank_correlation=float(np.corrcoef(exact, cheap)[0,1]),
                mean_error=float(np.mean(np.asarray(cheap)-exact)),
                tail_error=lower_cvar(cheap,.1)-lower_cvar(exact,.1))


def run():
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError("use CUDA training environment")
    raw = CONFIG.read_bytes()
    config = json.loads(raw)
    FREEZE.mkdir(parents=True, exist_ok=True)
    if (FREEZE/"results.json").exists():
        raise RuntimeError("freeze already exists")
    before = time.perf_counter()
    records, models = load_models()
    nominal = json.loads(TRAIN_CONFIG.read_bytes())["scenarios"][-1]
    experiment = refine(models["qsgt_adversarial"], Scenario(**nominal))
    risk, calls = development_risk(models["qsgt_adversarial"], config["temperature_beta_budget_seconds"])
    checkpoint = FREEZE/"alternating.weights.pt"
    torch.save({k:v.detach().cpu() for k,v in models["qsgt_adversarial"].state_dict().items()}, checkpoint)
    write(FREEZE/"results.json", dict(selected=records, risk=risk, risk_calls=calls,
          refinement=experiment, trajectory_probe=low_quantum_probe(), alternating_checkpoint=checkpoint.name,
          alternating_sha256=sha(checkpoint.read_bytes()), config_sha256=sha(raw),
          source_commit=subprocess.check_output(["git","rev-parse","HEAD"], cwd=ROOT,text=True).strip(),
          wall_seconds=time.perf_counter()-before))
    print("frozen", {x["family"]:x["allocation"] for x in risk}, flush=True)


if __name__ == "__main__":
    run()
