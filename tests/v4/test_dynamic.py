from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
import pytest

from qcascade.scheduling.dynamic import compile_dynamic
from qcascade.verification.instruments import compare_instruments


def fixtures():
    circuit = QuantumCircuit(2,1)
    body = QuantumCircuit(2,1)
    step = Parameter('i')
    body.ry(step,0)
    body.measure(0,0)
    with body.if_test((body.clbits[0],1)):
        body.x(1)
    body.reset(0)
    circuit.for_loop(range(1,4),step,body,[0,1],[0])
    flat = QuantumCircuit(2,1)
    for value in (1,2,3):
        flat.compose(body.assign_parameters({step:value}),inplace=True)
    return circuit,flat


def test_static_loop_instrument_and_timing():
    circuit,flat = fixtures()
    assert compare_instruments(circuit,flat)['equivalent']
    basis = ('sx','rz','x','cx')
    durations = dict(sx=3,rz=0,x=3,cx=8,measure=18,reset=15)
    _,events,proof = compile_dynamic(circuit,basis,durations,feedback_ticks=9)
    assert proof['equivalent']
    loop, = events
    assert len(loop.blocks)==3
    for part in loop.blocks:
        measurement = next(e for e in part if e.operation=='measure')
        condition = next(e for e in part if e.operation=='if_else')
        assert condition.start>=measurement.end+9
    assert all(max(e.end for e in first)<=min(e.start for e in second)
               for first,second in zip(loop.blocks,loop.blocks[1:]))


def test_static_loop_bound_is_enforced():
    circuit=QuantumCircuit(1,1)
    body=QuantumCircuit(1,1)
    body.x(0)
    circuit.for_loop(range(17),None,body,[0],[0])
    with pytest.raises(ValueError,match='iteration bound'):
        compare_instruments(circuit,circuit)
