import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import DensityMatrix, Operator
from qiskit_aer.noise import depolarizing_error, thermal_relaxation_error

from qcascade.noise.device import DeviceCircuit
from qcascade.rewriting.routing import route_directed
from qcascade.verification.partitions import exact_permutation_match


def test_directed_routing_keeps_logical_mapping_and_uses_native_arcs():
    circuit = QuantumCircuit(4)
    circuit.h(1)
    circuit.cx(3,0)
    circuit.rz(.71,3)
    circuit.cx(3,0)
    circuit.cx(0,2)
    arcs=[(0,1),(0,2),(1,3)]
    for persist in (True,False):
        routed=route_directed(circuit,arcs,persistent=persist)
        assert Operator(circuit).equiv(Operator(routed),atol=1e-8,rtol=0)
        assert all(tuple(routed.find_bit(q).index for q in item.qubits) in arcs
                   for item in routed.data if item.operation.name=='cx')


def test_native_joint_cx_channel_and_per_operand_schedule_against_aer():
    circuit=QuantumCircuit(2)
    circuit.cx(0,1)
    fixture=DeviceCircuit(circuit,[(0,1)],{'cx':1,('cx',(0,1)):3})
    rho=DensityMatrix.from_label('+1')
    expected=rho
    for q in (0,1):
        expected=expected.evolve(thermal_relaxation_error(1200,1500,60),qargs=[q])
    expected=expected.evolve(circuit).evolve(depolarizing_error(.24,2))
    actual=fixture.evolve(rho,np.zeros((3,3)),thermal=[(1200,1500)]*2,gate_error={},
                          native_error={('cx',(0,1)):.24})
    assert fixture.ticks==3 and np.allclose(expected.data,actual.data,atol=1e-12,rtol=0)


def test_exact_permutation_with_changed_rotation_and_global_phase():
    a=QuantumCircuit(3)
    a.rx(.24,0); a.cx(0,1); a.z(2)
    b=QuantumCircuit(3)
    b.compose(a,[2,0,1],inplace=True); b.global_phase=.82
    assert exact_permutation_match(a,b)==(2,0,1)
    b.rz(.2,1)
    assert exact_permutation_match(a,b) is None
