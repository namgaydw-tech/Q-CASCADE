"""Paired fidelity and cost accounting for verified counterfactual branches."""

from functools import lru_cache

import numpy as np

from qcascade.noise.evolution import PreparedCircuit
from qcascade.rewriting.actions import to_qiskit


@lru_cache(maxsize=512)
def prepare(circuit):
    return PreparedCircuit(to_qiskit(circuit))


class Evaluator:
    def __init__(self):
        self.evaluations = 0

    def fidelity(self, circuit, scenario, field):
        value, _, _ = prepare(circuit).metrics(scenario, field)
        self.evaluations += 1
        return value

    def paired(self, selected, reference, scenario, field):
        return (self.fidelity(selected, scenario, field)
                - self.fidelity(reference, scenario, field))


def effect_summary(differences):
    values = np.asarray(differences, dtype=float)
    return {
        "mean": float(values.mean()),
        "variance": float(values.var(ddof=1)),
        "standard_error": float(values.std(ddof=1) / np.sqrt(len(values))),
    }
