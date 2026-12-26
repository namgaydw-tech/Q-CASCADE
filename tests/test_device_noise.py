import numpy as np
import pytest
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import QFTGate
from qiskit.quantum_info import DensityMatrix, Kraus, Operator, SuperOp
from qiskit_aer.noise import thermal_relaxation_error

from qcascade.noise.channels import phase_damping_kraus, thermal_kraus
from qcascade.noise.device import DeviceCircuit, Drift, coupling_edges, device_history, readout, spatial_covariance
from qcascade.rewriting.routing import restore_virtual_output, route_restore


@pytest.mark.parametrize("excited", [0., .16])
def test_thermal_matches_aer(excited):
    ours = SuperOp(Kraus(list(thermal_kraus(160, 200, 37, excited))))
    reference = SuperOp(thermal_relaxation_error(160, 200, 37, excited))
    assert ours.is_cptp() and np.allclose(ours.data, reference.data, atol=1e-12)
    assert Kraus(list(phase_damping_kraus(.8))).is_cptp()
    with pytest.raises(ValueError):
        thermal_kraus(1, 2.5, 1)


def test_topologies_history_and_drift():
    assert len(coupling_edges("heavy_hex", 19)) == 20
    assert coupling_edges("grid", 4) == ((0, 1), (0, 2), (1, 3), (2, 3))
    edges = coupling_edges("ring", 5)
    assert np.linalg.eigvalsh(spatial_covariance(5, edges, 1.)).min() > -1e-12
    assert np.array_equal(device_history(5, edges, 3, .4, 4, 13), device_history(5, edges, 8, .4, 4, 13)[:3])
    assert [Drift(2, 2, 3).rate(tick) for tick in range(5)] == [1, 1, 1, 2, 3]
    assert [Drift(2, 0, 3).rate(tick) for tick in range(3)] == [1, 1, 3]


def test_idle_relaxation_measurement_and_noiseless_limit():
    circuit = QuantumCircuit(2)
    circuit.h(1)
    workload = DeviceCircuit(circuit, [(0, 1)], {"h": 3})
    initial = DensityMatrix.from_label("01")
    path = np.zeros((3, 3))
    state = workload.evolve(initial, path, thermal=[(100,200), (np.inf,np.inf)], gate_error={})
    assert state.probabilities([0])[1] == pytest.approx(np.exp(-60/100))
    no_noise = workload.evolve(initial, path, thermal=[(np.inf,np.inf)]*2, gate_error={})
    assert np.allclose(no_noise.data, initial.evolve(circuit).data)
    assert np.allclose(readout([1,0,0,0], [(0.2,0.3),(0.1,0.4)]), [.72,.18,.08,.02])


def test_routing_and_physical_layout_preserve_external_wire_order():
    circuit = QuantumCircuit(4)
    circuit.h(0)
    circuit.cx(0, 3)
    circuit.cp(.4, 2, 0)
    circuit.global_phase = .3
    edges = coupling_edges("line", 4)
    routed = route_restore(circuit, edges, layout=[3, 1, 0, 2])
    assert Operator(circuit).equiv(Operator(routed))
    assert all(tuple(sorted(routed.find_bit(q).index for q in op.qubits)) in edges
               for op in routed.data if len(op.qubits) == 2)
    with pytest.raises(ValueError, match="no device path"):
        route_restore(circuit, [(0,1), (2,3)])


def test_materialize_qiskit_virtual_qft_output_permutation():
    circuit=QuantumCircuit(4)
    circuit.append(QFTGate(4),range(4))
    native=transpile(circuit,basis_gates=["h","rx","rz","sx","x","cx"],optimization_level=3,seed_transpiler=182)
    assert native.layout is not None and not Operator(native).equiv(Operator(circuit))
    assert Operator(restore_virtual_output(native)).equiv(Operator(circuit))
