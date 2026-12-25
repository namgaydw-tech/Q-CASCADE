import numpy as np
import pytest
from qiskit import QuantumCircuit

from qcascade.attribution import prepare
from qcascade.noise.evolution import Scenario, history
from qcascade.rewriting.actions import from_qiskit
from qcascade.trajectories import trajectory_fidelities
from qcascade.v3 import GraphNet, collate, graph, multifidelity


def test_graph_and_unraveling():
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.rx(0.27, 1)
    qc.cx(1, 2)
    circuit = from_qiskit(qc)
    noise = Scenario(.04, .12, .045, 5, .4)
    prepared = prepare(circuit)
    path = history(3, prepared.duration, noise, 741)
    features = graph(circuit, noise, path)
    assert np.allclose(features.edges.sum(axis=1), 1)
    assert features.edges[0, 1] > 0
    assert GraphNet("spatiotemporal")(*collate([features])).shape == (1, 2)
    reference = prepared.metrics(noise, path)[0]
    draws = trajectory_fidelities(circuit, noise, path, 6000, 22)
    assert draws.mean() == pytest.approx(reference, abs=.012)
    ideal = Scenario(0, 0, 0, 5, 0)
    assert np.allclose(trajectory_fidelities(circuit, ideal, path, 2, 22), 1)


def test_reference_correction_for_perfect_paired_control():
    values = np.array([.1, .4, .8])
    correction = multifidelity(values, values, [.2, .7], .5, 1, alpha=.5)
    assert correction == pytest.approx(.2)
    with pytest.raises(ValueError):
        multifidelity(values, [.2], [.4], .5, 1)
