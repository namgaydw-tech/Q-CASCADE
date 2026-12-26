import numpy as np
import pytest
from qiskit import QuantumCircuit
import torch

from qcascade.noise.evolution import Scenario, history
from qcascade.qsgt import TemporalSurrogate, batch, example, projected_noise, spatial_covariance
from qcascade.rewriting.actions import from_qiskit
from qcascade.v3 import multifidelity, tail_score


@pytest.mark.parametrize("kind", ["mlp", "gnn", "gru", "transformer", "qsgt", "qsgt_no_field", "qsgt_no_edges"])
def test_surrogate_masks_padding_and_backpropagates(kind):
    qc = QuantumCircuit(2)
    qc.h(0)
    short = from_qiskit(qc)
    qc.cx(0, 1)
    long = from_qiskit(qc)
    scenario = Scenario(.02, .04, .03, 5, .4)
    path = history(2, 5, scenario, 1234)
    a, b = example(short, scenario, path, long), example(long, scenario, path, long)
    model = TemporalSurrogate(kind)
    output = model(*batch([a, b]))
    assert torch.allclose(output[0], model(*batch([a]))[0], atol=1e-6)
    output.mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert b.relations[0, 1, 0] > 0
    assert b.relations[0, 0, 1] == 0


def test_projected_noise_preserves_physical_conditions():
    center = Scenario(.02, .04, .03, 5, .4)
    scenario = projected_noise(center, [80, -40, 0, -3, 6])
    assert scenario.gate_error == pytest.approx(.03)
    assert scenario.z == pytest.approx(.04/1.5)
    assert scenario.correlation_ticks > 0
    assert np.linalg.eigvalsh(spatial_covariance(5, scenario.spatial)).min() >= -1e-12


def test_multifidelity_fixed_threshold_unbiased_by_enumeration():
    high = np.array([.1, .4, .9])
    low = np.array([.3, .7, .6])
    scores = [multifidelity([high[i]], [low[i]], [j], .5, .83)
              for i in range(len(high)) for j in low]
    assert np.mean(scores) == pytest.approx(tail_score(high, .5).mean())
