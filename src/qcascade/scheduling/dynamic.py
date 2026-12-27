"""Feedback-aware ideal scheduling for the small verified dynamic subset."""

from dataclasses import dataclass

from qiskit import transpile
from qiskit.circuit import ClassicalRegister, Clbit, ForLoopOp, Gate, IfElseOp

from qcascade.scheduling.bounded import MAX_EXPANSION, iterations
from qcascade.verification.instruments import _equality_condition, compare_instruments


@dataclass(frozen=True)
class Entry:
    operation: str
    start: int
    end: int
    wires: tuple
    bits: tuple
    blocks: tuple = ()


def schedule_dynamic(circuit,durations,*,feedback_ticks):
    """Track classical and quantum dependencies with conservative branch joins.

    Times are integer dt ticks. Conditions start after dependencies and the
    declared feedback delay. All branch-bound operands synchronize at the
    longest branch end. Timing is metadata and does not model idle channels.
    """
    if not isinstance(feedback_ticks,int) or feedback_ticks<0:
        raise ValueError('feedback duration must be a nonnegative integer')

    def visit(block,qmap,cmap,start,budget):
        qfree={q:start for q in qmap}
        cfree={c:start for c in cmap}
        events=[]
        for item in block.data:
            op=item.operation
            wires=tuple(qmap[block.find_bit(q).index] for q in item.qubits)
            bits=tuple(cmap[block.find_bit(c).index] for c in item.clbits)
            when=max((start,*[qfree[q] for q in wires],*[cfree[c] for c in bits]))
            sub=()
            if isinstance(op,IfElseOp):
                target,_=_equality_condition(op.condition)
                if not isinstance(target,(ClassicalRegister,Clbit)):
                    raise ValueError('unsupported classical condition')
                target_bits=(target,) if isinstance(target,Clbit) else tuple(target)
                reads=tuple(cmap[block.find_bit(c).index] for c in target_bits)
                when=max(when,*(cfree[c]+feedback_ticks for c in reads))
                sub=tuple(visit(branch,wires,bits,when,budget) for branch in op.blocks)
                end=max((when,*[ev.end for payload in sub for ev in payload]))
                bits=tuple(sorted(set(bits)|set(reads)))
            elif isinstance(op,ForLoopOp):
                bodies,remaining=iterations(op,budget)
                end=when
                timed=[]
                for body in bodies:
                    part=visit(body,wires,bits,end,remaining)
                    timed.append(part)
                    end=max((end,*[event.end for event in part]))
                sub=tuple(timed)
            else:
                if op.name=='barrier':
                    duration=0
                elif op.name=='delay' and op.unit=='dt':
                    duration=op.duration
                elif isinstance(op,Gate) or op.name in {'measure','reset'}:
                    duration=durations.get((op.name,wires),durations.get(op.name))
                else:
                    raise ValueError(f'unsupported timed dynamic instruction {op.name}')
                if not isinstance(duration,(float,int)) or duration<0 or int(duration)!=duration:
                    raise ValueError(f'missing or invalid integer dt duration: {op.name}')
                end=when+int(duration)
            qfree.update(dict.fromkeys(wires,end))
            cfree.update(dict.fromkeys(bits,end))
            events.append(Entry(op.name,when,end,wires,bits,sub))
        return tuple(events)

    return visit(circuit,tuple(range(circuit.num_qubits)),tuple(range(circuit.num_clbits)),0,MAX_EXPANSION)


def compile_dynamic(circuit,basis,durations,*,feedback_ticks):
    """Translate a supplied native basis and verify the full instrument."""
    compiled=transpile(circuit,basis_gates=list(basis),optimization_level=0,seed_transpiler=31)
    events=schedule_dynamic(compiled,durations,feedback_ticks=feedback_ticks)
    check=compare_instruments(circuit,compiled)
    if not check['equivalent']:
        raise RuntimeError('native dynamic translation changed an outcome map')
    return compiled,events,check
