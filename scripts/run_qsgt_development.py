"""Reuse the archived labeled pilot to train and stress-test temporal baselines."""

import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import psutil
from qiskit import qasm2
import torch

from qcascade.budget import BatchEvaluator, field
from qcascade.noise.evolution import Scenario
from qcascade.policy import lower_cvar
from qcascade.qsgt import TemporalSurrogate, batch, example, projected_noise
from qcascade.rewriting.actions import from_qiskit
from run_budget_v2 import write
from run_v3_pilot import duration, metrics

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "artifacts/v3_pilot"
OUT = ROOT / "artifacts/qsgt_development"
CONFIG = ROOT / "configs/qsgt_development.json"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def load_partition(name, scenarios):
    rows = read(PILOT / f"{name}.json")
    originals = {r["root"]: from_qiskit(qasm2.loads(r["circuit_qasm"]))
                 for r in rows if r["variant"] == 0}
    features, y = [], []
    for row in rows:
        circuit = from_qiskit(qasm2.loads(row["circuit_qasm"]))
        scenario = scenarios[row["scenario"]]
        features.extend(example(circuit, scenario, field(circuit.qubit_count, duration(circuit), scenario, seed),
                                originals[row["root"]]) for seed in row["seeds"])
        y.extend(row["truth"])
    return rows, originals, features, np.asarray(y)


def predict(model, data):
    chunks = []
    with torch.no_grad():
        for i in range(0, len(data), 48):
            chunks.append(model(*batch(data[i:i+48])).numpy())
    return np.concatenate(chunks)


def train(kind, seed, examples, truth, config):
    torch.manual_seed(seed)
    model = TemporalSurrogate(kind)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
    rng = np.random.default_rng(seed)
    steps = 0
    begin = time.process_time()
    wall = time.perf_counter()
    while steps < config["max_steps"] and time.process_time() - begin < config["cpu_seconds_per_model"]:
        selected = rng.choice(len(examples), size=config["batch"], replace=False)
        target = torch.tensor(truth[selected], dtype=torch.float32)
        pred = model(*batch([examples[i] for i in selected]))
        residual = target - pred[:, 1]
        loss = (target - pred[:, 0]).square().mean() + .2 * torch.maximum(.1*residual, -.9*residual).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        steps += 1
    return model.eval(), {"steps": steps, "cpu_seconds": time.process_time()-begin,
                           "wall_seconds": time.perf_counter()-wall}


def stress(circuit, center, budget, case, design):
    """Search a compact parameter set, then score selected parameters on fresh fields."""
    begin = time.perf_counter()
    exact = BatchEvaluator(deduplicate=False)
    n = budget["optimization_paths"]
    first = budget["seed_base"] + 10000 * case
    records = []

    def score(point):
        scenario = projected_noise(center, point)
        values = exact.evaluate([(circuit, scenario, s) for s in range(first, first + n)])
        records.append(dict(coordinates=point.tolist(), scenario=vars(scenario),
                            cvar=lower_cvar(values, .1), samples=values))
        return records[-1]["cvar"]

    origin = np.zeros(5)
    point = origin
    best = score(origin)
    axes = np.eye(5)
    if design == "projected":
        for radius in budget["round_steps"]:
            proposals = [np.clip(point + sign * radius * axis, -1, 1)
                         for axis in axes for sign in (-1, 1)]
            for next_point in proposals:
                value = score(next_point)
                if value < best:
                    point, best = next_point, value
    elif design == "random":
        rng = np.random.default_rng(first)
        for next_point in rng.uniform(-1, 1, (10 * len(budget["round_steps"]), 5)):
            value = score(next_point)
            if value < best:
                point, best = next_point, value
    else:
        raise ValueError("unknown search")
    stop = time.perf_counter()
    search_calls = exact.actual
    n_valid = budget["validation_paths"]
    validation = {}
    for name, coordinates in (("nominal", origin), ("selected", point)):
        scenario = projected_noise(center, coordinates)
        begin_validation = first + 1000
        raw = exact.evaluate([(circuit, scenario, s) for s in range(begin_validation, begin_validation+n_valid)])
        validation[name] = dict(scenario=vars(scenario), coordinates=coordinates.tolist(),
                                cvar=lower_cvar(raw, .1), samples=raw)
    return dict(case=case, design=design, search_calls=search_calls, verification_calls=exact.actual-search_calls,
                search_seconds=stop-begin, selected_score=best, search=records, validation=validation)


def run():
    torch.set_num_threads(1)
    if (OUT / "results.json").exists():
        raise RuntimeError("development archive already exists")
    raw = CONFIG.read_bytes()
    config = json.loads(raw)
    committed = subprocess.check_output(["git", "show", "HEAD:configs/qsgt_development.json"], cwd=ROOT)
    if committed != raw:
        raise RuntimeError("commit the experiment configuration before execution")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    start = time.perf_counter()
    process = psutil.Process()
    scenarios = [Scenario(**s) for s in read(ROOT / "configs/v3_pilot.json")["scenarios"]]
    _, _, train_x, train_y = load_partition("train", scenarios)
    rows, _, dev_x, dev_y = load_partition("pilot_test", scenarios)
    _, dev_roots, _, _ = load_partition("development", scenarios)
    OUT.mkdir(parents=True, exist_ok=True)
    models = []
    for kind in config["models"]:
        for seed in config["seeds"]:
            model, resource = train(kind, seed, train_x, train_y, config)
            before = time.perf_counter()
            prediction = predict(model, dev_x)
            infer = time.perf_counter() - before
            checkpoint = OUT / f"{kind}-{seed}.weights.json"
            write(checkpoint, {k: v.tolist() for k, v in model.state_dict().items()})
            error = dev_y - prediction[:, 1]
            models.append(dict(model=kind, seed=seed, **resource, **metrics(rows, prediction[:, 0], dev_y),
                              pinball=float(np.maximum(.1*error, -.9*error).mean()),
                              quantile_coverage=float(np.mean(error < 0)), predictions=prediction.tolist(),
                              inference_seconds=infer, checkpoint=checkpoint.name,
                              parameters=sum(p.numel() for p in model.parameters()),
                              checkpoint_sha256=sha(checkpoint.read_bytes())))
        print("development trained", kind, flush=True)
    robustness = [stress(dev_roots[case], scenarios[-1], config["adversarial"], case, design)
                  for case in config["adversarial"]["development_roots"]
                  for design in ("projected", "random")]
    write(OUT / "results.json", dict(source_commit=commit, config_sha256=sha(raw), models=models,
                                     archived_train_labels=len(train_y), reused_exploratory_labels=len(dev_y),
                                     training_label_calls=0, stress=robustness, backend="cpu",
                                     seconds=time.perf_counter()-start,
                                     peak_working_set_mib=process.memory_info().peak_wset/2**20,
                                     source_pilot_sha256=sha((PILOT / "results.json").read_bytes())))
    (OUT / "SHA256SUMS").write_bytes("".join(f"{sha(p.read_bytes())}  {p.name}\n"
                                            for p in sorted(OUT.glob("*.json"))).encode())


if __name__ == "__main__":
    run()
