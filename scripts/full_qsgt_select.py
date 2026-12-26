"""Inference bridge, bounded adversarial search and independent risk calibration."""

import json
import time

import numpy as np
from qiskit import qasm2
import torch

from qcascade.budget import BatchEvaluator, field
from qcascade.full_qsgt import FullQSGT
from qcascade.fast_qsgt import single_features
from qcascade.noise.evolution import Scenario
from qcascade.policy import lower_cvar
from qcascade.qsgt import batch, example, projected_noise
from qcascade.rewriting.actions import from_qiskit
from qcascade.risk_allocation import allocate, estimate
from qcascade.v3 import tail_score
from generate_full_qsgt import ROOT, sha
from run_v3_pilot import duration

TRAINING = ROOT / "artifacts/full_qsgt_training"


def load_models():
    results = json.loads((TRAINING / "results.json").read_bytes())
    names = ["mlp", "gnn", "transformer", "qsgt", "qsgt_robust", "qsgt_adversarial"]
    records = {name: min((x for x in results["runs"] if x["name"] == name and x["regime"] == "steps_exposure"),
                         key=lambda row: (row["metrics"]["mae"], row["seed"])) for name in names}
    return records, build_models(records)


def build_models(records):
    models = {}
    for name, row in records.items():
        path = TRAINING / row["checkpoint"]
        if sha(path.read_bytes()) != row["checkpoint_sha256"]:
            raise RuntimeError("checkpoint digest changed")
        model = FullQSGT(row["kind"], 32, row["ablation"])
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        models[name] = model.cuda().eval()
    return models


def features(root, candidate, scenario, ids):
    ticks = max(duration(root), duration(candidate))
    paths = np.stack([field(candidate.qubit_count, ticks, scenario, seed) for seed in ids])
    tensors = single_features(root, candidate, scenario, paths)
    rewrite = torch.tensor([float(root != candidate), (len(candidate.operations)-len(root.operations))/8,
                            (duration(candidate)-duration(root))/16], dtype=torch.float32).repeat(len(ids), 1)
    return tensors, rewrite


@torch.no_grad()
def predict(model, root, candidate, scenario, ids):
    tensors, rewrite = features(root, candidate, scenario, ids)
    outputs = model(*(t if i == 5 else t.cuda() for i, t in enumerate(tensors)), rewrite.cuda())
    return outputs[0].cpu().numpy(), outputs[2].cpu().numpy(), outputs[3].cpu().numpy()


def checkpoint_fingerprint(circuit):
    from qcascade.rewriting.actions import to_qiskit
    return sha(qasm2.dumps(to_qiskit(circuit)).encode())


def stress(circuit, center, seed, evaluator, n=6):
    """One projected coordinate step, always scored on the same selection fields."""
    candidates = [np.zeros(5), *np.eye(5), *(-np.eye(5))]
    rows = []
    for x in candidates:
        scenario = projected_noise(center, x)
        y = evaluator.evaluate([(circuit, scenario, s) for s in range(seed, seed+n)])
        rows.append(dict(coordinates=x.tolist(), parameters=vars(scenario), score=lower_cvar(y, .1), samples=y))
    chosen = min(rows, key=lambda r: r["score"])
    return Scenario(**chosen["parameters"]), rows


def development_risk(model, budget):
    """Cost calibration, finite-sample risk error and independent-reference coverage."""
    data = json.loads((ROOT/"artifacts/full_qsgt_data/development.json").read_bytes())
    # A moderate-width QAOA and shallow GHZ are fixed development diagnostics.
    cases = [next(x for x in data if x["family"] == f and x["width"] <= 6) for f in ("ghz", "qaoa")]
    evaluator = BatchEvaluator()
    results = []
    for j, row in enumerate(cases):
        root = from_qiskit(qasm2.loads(row["original"]))
        scenario = Scenario(**row["records"][-1]["scenario"])
        first = 88000000 + 100000*j
        def exact(ids):
            return np.asarray(evaluator.evaluate([(root, scenario, s) for s in ids]))

        def low(ids):
            return predict(model, root, root, scenario, list(ids))[0]

        eta = float(np.quantile(exact(range(first, first+64)), .1))
        indices = list(range(first+100, first+196))
        exact(indices[:4])
        low(indices[:4])
        before = time.perf_counter()
        high = tail_score(exact(indices), eta)
        high_cost = (time.perf_counter()-before)/len(indices)
        before = time.perf_counter()
        cheap = tail_score(low(indices), eta)
        low_cost = (time.perf_counter()-before)/len(indices)
        active_budget = max(budget, 10*high_cost)
        allocation = allocate(high, cheap, high_cost, low_cost, active_budget)
        n_exact = max(6, int(active_budget/high_cost))
        reference = tail_score(exact(range(first+1000, first+1512)), eta)
        target = float(reference.mean())
        ref_se = float(reference.std(ddof=1)/np.sqrt(len(reference)))
        runs = []
        for i in range(24):
            start = first + 3000 + 1000*i
            before = time.perf_counter()
            y = tail_score(exact(range(start, start+n_exact)), eta)
            classical = estimate(y, None, None, 0)
            exact_seconds = time.perf_counter()-before
            n, m = allocation.high, allocation.cheap
            before = time.perf_counter()
            paired_high = tail_score(exact(range(start, start+n)), eta)
            if m:
                paired = tail_score(low(range(start, start+n)), eta)
                independent = tail_score(low(range(start+200, start+200+m)), eta)
                corrected = estimate(paired_high, paired, independent, allocation.coefficient)
                detached = tail_score(low(range(start+500, start+500+n)), eta)
                unpaired = estimate(paired_high, detached, independent, allocation.coefficient)
            else:
                corrected = unpaired = estimate(paired_high, None, None, 0)
            corrected_seconds = time.perf_counter()-before
            cheap_scores = tail_score(low(range(start+700, start+732)), eta)
            low_only = (float(cheap_scores.mean()), float(cheap_scores.std(ddof=1)/np.sqrt(32)))
            runs.append(dict(exact=classical, adaptive=corrected, unpaired=unpaired, surrogate=low_only,
                             exact_seconds=exact_seconds, adaptive_seconds=corrected_seconds))
        statistics = {}
        for name in ("exact", "adaptive", "unpaired", "surrogate"):
            values = np.asarray([x[name] for x in runs])
            error = values[:, 0] - target
            statistics[name] = dict(mean_error=float(error.mean()), mse=float(np.square(error).mean()),
                variance=float(values[:, 0].var(ddof=1)),
                reference_coverage=float(np.mean(np.abs(error) <= 1.96*np.hypot(values[:, 1], ref_se))))
        results.append(dict(family=row["family"], width=root.qubit_count, eta=eta, target=target,
                            reference_se=ref_se, high_seconds=high_cost, low_seconds=low_cost,
                            budget=active_budget, n_exact=n_exact, allocation=vars(allocation),
                            statistics=statistics, replications=runs))
    return results, evaluator.actual
