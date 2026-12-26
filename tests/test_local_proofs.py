from qcascade.circuits import Circuit, Operation
from qcascade.rewriting.local_proofs import local_successors
from qcascade.verification import equivalent_up_to_global_phase


def test_local_certificates_skip_disjoint_wires_and_respect_overlap():
    operations = (Operation("CX", (0,1)), Operation("H", (2,)), Operation("CX", (0,1)),
                  Operation("RZ", (1,),.8), Operation("X", (1,)), Operation("RZ", (1,),.2))
    wide = Circuit(16, operations)
    variant, pair = next(iter(local_successors(wide)))
    assert pair == (0,2) and len(list(local_successors(wide))) == 1
    assert equivalent_up_to_global_phase(Circuit(3,wide.operations).unitary(),
                                         Circuit(3,variant.operations).unitary())
