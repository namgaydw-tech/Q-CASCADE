import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit.library import QFTGate
from qiskit.quantum_info import Operator, random_unitary
from qiskit_aer import AerSimulator
from qiskit.quantum_info import Kraus

from qcascade.noise import depolarizing_kraus
from qcascade.noise.evolution import PreparedCircuit, Scenario, history
from qcascade.rewriting.actions import from_qiskit, to_qiskit, valid_actions


def examples():
    bell = QuantumCircuit(2)
    bell.h(0)
    bell.cx(0, 1)
    yield bell
    ghz = QuantumCircuit(3)
    ghz.h(0)
    ghz.cx(0, 1)
    ghz.cx(1, 2)
    yield ghz
    qft = QuantumCircuit(4)
    qft.x(0)
    qft.append(QFTGate(4), range(4))
    yield qft.decompose(reps=2)
    rng = np.random.default_rng(12)
    random = QuantumCircuit(3)
    for index in range(9):
        random.append(random_unitary(2, seed=rng), [index % 3])
        random.cx(index % 2, index % 2 + 1)
    yield random.decompose(reps=1)


@pytest.mark.parametrize("source", list(examples()))
def test_zero_noise_and_noisy_density(source):
    from qiskit import transpile

    circuit = transpile(source, basis_gates=["rz", "sx", "x", "cx"], optimization_level=0)
    prepared = PreparedCircuit(circuit)
    for scenario in (Scenario(0, 0, 0, 4, 0.3), Scenario(0.04, 0.2, 0.1, 4, 0.3)):
        field = history(circuit.num_qubits, prepared.duration, scenario, 42)
        rho = prepared.evolve(scenario, field)
        fidelity, probabilities, tvd = prepared.metrics(scenario, field)
        assert np.allclose(rho, rho.conj().T)
        assert np.trace(rho) == pytest.approx(1)
        assert np.linalg.eigvalsh(rho).min() >= -1e-12
        assert probabilities.sum() == pytest.approx(1)
        assert 0 <= tvd <= 1
        assert np.array_equal(rho, prepared.evolve(scenario, field))
        if scenario.gate_error == 0:
            assert fidelity == pytest.approx(1)
            assert tvd == pytest.approx(0, abs=1e-12)
    original = from_qiskit(circuit)
    assert Operator(to_qiskit(original)).equiv(Operator(source))


def test_bell_against_aer_and_analytic_phase():
    bell = next(examples())
    prepared = PreparedCircuit(bell)
    p = 0.14
    aer = QuantumCircuit(2)
    for item in bell.data:
        aer.append(item.operation, item.qubits)
        for qubit in item.qubits:
            aer.append(Kraus(list(depolarizing_kraus(p))).to_instruction(), [qubit])
    aer.save_density_matrix()
    reference = AerSimulator(method="density_matrix", device="CPU").run(aer).result()
    assert np.allclose(prepared.evolve(Scenario(p, 0, 0, 1, 0), np.zeros((5, 3))),
                       reference.data()["density_matrix"])
    # H ends at tick 1. A control Z rotation in tick 2 shifts the Bell phase.
    field = np.zeros((5, 3))
    field[1, 0] = 0.7
    fidelity, probs, tvd = prepared.metrics(Scenario(0, 1, 0, 1, 0), field)
    assert fidelity == pytest.approx(np.cos(0.35)**2)
    assert np.allclose(probs, [0.5, 0, 0, 0.5])
    assert tvd == pytest.approx(0, abs=1e-12)


def test_physical_history_covariance_and_shared_prefix():
    scenario = Scenario(0, 1, 1, 4, 0.35)
    values = history(3, 20_000, scenario, 546)
    assert np.array_equal(values[:31], history(3, 31, scenario, 546))
    target = 0.65 * np.eye(5) + 0.35
    assert np.max(np.abs(np.cov(values.T) - target)) < 0.09
    assert np.corrcoef(values[:-1, 0], values[1:, 0])[0, 1] == pytest.approx(
        np.exp(-0.25), abs=0.025
    )


def test_generated_action_equivalence_and_constraints():
    rng = np.random.default_rng(33)
    basis = frozenset(("X", "Z", "SX", "H", "S", "SDG", "RX", "RZ", "CX"))
    coupling = frozenset(((0, 1), (1, 0)))
    observed = set()
    for _ in range(20):
        q = int(rng.integers(2))
        c = QuantumCircuit(2)
        c.h(q)
        c.z(q)
        c.h(q)
        c.s(q)
        c.s(q)
        c.x(1 - q)
        c.rx(float(rng.normal()), q)
        c.rx(float(rng.normal()), q)
        c.cx(q, 1 - q)
        c.cx(q, 1 - q)
        for action in valid_actions(from_qiskit(c), coupling, basis):
            observed.add(action.rule_id)
            assert Operator(c).equiv(Operator(to_qiskit(action.rewritten)))
    assert observed == {"noop", "inverse_pair_cancellation", "adjacent_rotation_fusion",
                        "commute", "clifford", "decompose_x"}
    c = QuantumCircuit(1)
    c.h(0)
    c.x(0)
    assert len(valid_actions(from_qiskit(c), coupling, basis)) == 2  # noop and X decomposition
