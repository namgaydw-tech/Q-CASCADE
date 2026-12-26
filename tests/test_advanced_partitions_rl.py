import numpy as np
import pytest
from qiskit import QuantumCircuit

from qcascade.benchmarks import BASIS, benchmark
from qcascade.budget import BatchEvaluator
from qcascade.noise.evolution import Scenario
from qcascade.policy import RewriteEnvironment
from qcascade.rl_baselines import train_baseline
from qcascade.verification.partitions import permutation_fingerprint


def test_partition_key_is_invariant_to_consistent_qubit_relabeling():
    a, b = QuantumCircuit(3), QuantumCircuit(3)
    a.rx(.25, 0)
    a.cx(0, 1)
    a.z(2)
    b.compose(a,qubits=[2,0,1],inplace=True)
    b.global_phase=.27
    assert permutation_fingerprint(a)==permutation_fingerprint(b)
    b.rx(.11,1)
    assert permutation_fingerprint(a)!=permutation_fingerprint(b)


@pytest.mark.parametrize("method",["ppo","dqn"])
def test_learning_uses_one_exact_return_per_episode(method):
    case=benchmark("bell",2,97)
    env=RewriteEnvironment(frozenset({(0,1),(1,0)}),frozenset(x.upper() for x in BASIS),2)
    backend=BatchEvaluator()
    model,log=train_baseline(method,env,[case],[Scenario(.02,.03,.01,4,.5)],backend,seed=12,
                             rounds=2,episodes=4,alpha=.25,thresholds=[.93])
    assert backend.actual==8 and len(log)==2
    assert np.isfinite([r["loss"] for r in log]).all()
    assert sum(p.numel() for p in model.parameters())==641
