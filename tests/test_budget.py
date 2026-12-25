import numpy as np
import pytest
from qiskit import QuantumCircuit

from qcascade.attribution import prepare
from qcascade.budget import BatchEvaluator, allocations, field
from qcascade.noise.evolution import Scenario
from qcascade.rewriting.actions import from_qiskit


def test_batched_paths_match_scalar_and_deduplicate():
    qc = QuantumCircuit(4)
    qc.h(0)
    qc.cx(0, 1)
    qc.rx(0.4, 2)
    circuit = from_qiskit(qc)
    prepared = prepare(circuit)
    scenario = Scenario(0.03, 0.12, 0.08, 5, 0.3)
    seeds = [10, 11, 10]
    evaluator = BatchEvaluator()
    got = evaluator.evaluate([(circuit, scenario, s) for s in seeds])
    expected = [prepared.metrics(scenario, field(4, prepared.duration, scenario, s))[0]
                for s in seeds]
    assert np.allclose(got, expected, atol=1e-13, rtol=0)
    assert (evaluator.requested, evaluator.actual) == (3, 2)


@pytest.mark.parametrize("fraction", [0, 0.05, 0.1, 0.2, 0.3, 0.5])
def test_allocation_preserves_matching_condition(fraction):
    total, = allocations(40, [fraction], "total")
    factual, = allocations(40, [fraction], "factual")
    assert total.factual + total.reference == 40
    assert factual.factual == 40


def test_action_dependent_gate_can_bias_baseline():
    # Equiprobable two-action policy with Bernoulli-logit scores [-.5, .5].
    score = np.array([-0.5, 0.5])
    # A pre-action allocation probability works for either realized action.
    assert np.mean(score * 0.4 * 0.7) == pytest.approx(0)
    assert np.mean(score * np.array([0.2, 0.6]) * 0.7) == pytest.approx(0.07)
