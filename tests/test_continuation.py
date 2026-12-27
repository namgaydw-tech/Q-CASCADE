import time

import numpy as np

from qcascade.circuits import Circuit,Operation
from qcascade.deadline import DeadlineWorker
from qcascade.device_qsgt import device_tensors
from qcascade.noise.evolution import Scenario
from qcascade.scheduling.dynamic import compile_dynamic
from qiskit import QuantumCircuit


def prepare():
    return None


def delayed(resource,payload,due,emit):
    emit(('selected',2))
    time.sleep(payload)
    emit(('selected',3))


def test_watchdog_preserves_admission_and_stops_unfinished_work():
    worker=DeadlineWorker(prepare,delayed)
    try:
        result=worker.search(.8,.25)
        assert result.killed and result.selected==2 and result.elapsed<.65
        result=worker.search(0.,1.)
        assert not result.killed and result.selected==3
    finally:
        worker.close()


def test_topology_ablation_changes_only_physical_relation():
    c=Circuit(3,(Operation('CX',(0,2)),))
    s=Scenario(.02,.04,.02,5,.4)
    path=np.ones((2,3,5))
    arcs=[(0,2),(1,2)]
    a=device_tensors(c,c,s,path,arcs,{('cx',(0,2)):3})
    b=device_tensors(c,c,s,path,arcs,{('cx',(0,2)):3},conditioned=False)
    assert any((a[1]!=b[1]).flatten())
    assert all((x==y).all() for i,(x,y) in enumerate(zip(a,b)) if i!=1)
    assert a[0][0,0,-11]==.75


def test_dynamic_feedback_delay_and_native_translation():
    qc=QuantumCircuit(2,1)
    qc.h(0); qc.measure(0,0)
    with qc.if_test((qc.clbits[0],True)) as otherwise:
        qc.x(1); qc.delay(3,1)
    with otherwise:
        qc.reset(1)
    qc.x(1)
    compiled,events,check=compile_dynamic(qc,('sx','rz','x','cx'),{'sx':2,'rz':0,'x':3,'cx':5,'measure':4,'reset':5},feedback_ticks=7)
    assert check['equivalent']
    assert events[-2].start==events[-3].end+7
    assert events[-1].start==events[-2].end
    assert events[-2].end-events[-2].start==6
    assert 'h' not in compiled.count_ops()
