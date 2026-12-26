import numpy as np
import pytest
import torch
from qiskit import QuantumCircuit

from qcascade.full_qsgt import FullQSGT, training_loss
from qcascade.noise.evolution import Scenario, history
from qcascade.qsgt import batch, example
from qcascade.rewriting.actions import from_qiskit


@pytest.mark.parametrize("kind", ["mlp", "gnn", "gat", "gru", "lstm", "transformer",
                                  "gnn_gru", "gnn_transformer", "full", "cnn", "autoencoder"])
def test_full_architectures_and_four_losses(kind):
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    candidate = from_qiskit(qc)
    qc.x(2)
    qc.x(2)
    source = from_qiskit(qc)
    s = Scenario(.02, .03, .02, 5, .4)
    path = history(3, 5, s, 112)
    inputs = batch([example(source, s, path, source), example(candidate, s, path, source)])
    rewrite = torch.tensor([[0., 0., 0.], [1., -.25, 0.]])
    model = FullQSGT(kind, width=16).eval()
    outputs = model(*inputs, rewrite)
    assert torch.all(outputs[1][:, 1:] >= outputs[1][:, :-1])
    assert all(torch.isfinite(x).all() for x in outputs)
    value, terms = training_loss(outputs, torch.tensor([.6, .8]), torch.tensor([0., .2]))
    assert len(terms) == 5
    value.backward()
    assert model.fidelity.weight.grad.norm() > 0
    assert model.quantile.weight.grad.norm() > 0
    assert model.ranking.weight.grad.norm() > 0
    assert model.counterfactual.weight.grad.norm() > 0
