"""Evaluate the existing no-fit analytical baseline on the new development rows."""

import json
import time

import numpy as np
from qiskit import qasm2
from scipy.stats import spearmanr

from generate_full_qsgt import ROOT, sha
from qcascade.noise.evolution import Scenario
from qcascade.policy import lower_cvar
from qcascade.rewriting.actions import from_qiskit
from qcascade.v3 import analytical
from run_budget_v2 import write


def main():
    source = ROOT / "artifacts/full_qsgt_data/development.json"
    out = ROOT / "artifacts/full_qsgt_analytical"
    out.mkdir(exist_ok=True)
    payload = source.read_bytes()
    start = time.perf_counter()
    truth, predictions, matches, deltas, tails, rows = [], [], [], [], [], []
    inference_seconds = 0.
    for root in json.loads(payload):
        parent = from_qiskit(qasm2.loads(root["original"]))
        for record in root["records"]:
            if record["rule"] == "noop":
                continue
            circuit = from_qiskit(qasm2.loads(record["qasm"]))
            noise = Scenario(**record["scenario"])
            before = time.perf_counter()
            pred, original = analytical(circuit, noise), analytical(parent, noise)
            inference_seconds += time.perf_counter() - before
            y = np.asarray(record["fidelity"])
            change = np.asarray(record["delta"])
            nonzero = np.abs(change) > 1e-12
            truth.extend(y)
            predictions.extend([pred] * len(y))
            matches.extend(np.sign(pred-original)==np.sign(change[nonzero]))
            deltas.extend(abs(pred-original-change))
            tails.append(abs(pred-lower_cvar(y, .1)))
            rows.append(dict(root_sha256=root["root_sha256"], rule=record["rule"], scenario=record["scenario"],
                             fields=record["field_seeds"], candidate=pred, parent=original))
    y, pred = np.asarray(truth), np.asarray(predictions)
    squared = (y-pred)**2
    metrics = dict(mae=float(np.mean(abs(y-pred))), rmse=float(np.sqrt(squared.mean())),
                   r2=float(1-squared.sum()/np.square(y-y.mean()).sum()),
                   spearman=float(spearmanr(y, pred).statistic), rank_accuracy=float(np.mean(matches)),
                   rank_pairs=len(matches), delta_mae=float(np.mean(deltas)), tail_mae=float(np.mean(tails)),
                   candidate_labels=len(y), inference_seconds=inference_seconds)
    write(out/"results.json", dict(metrics=metrics, development_sha256=sha(payload), rows=rows,
                                  wall_seconds=time.perf_counter()-start, exact_calls=0))
    result = out/"results.json"
    (out/"SHA256SUMS").write_bytes(f"{sha(result.read_bytes())}  {result.name}\n".encode())
    print(metrics)


if __name__ == "__main__":
    main()
