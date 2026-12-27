"""Exact, outcome-conditioned verification for small dynamic circuits."""

import numpy as np
from qiskit.circuit import ClassicalRegister, Clbit, ForLoopOp, Gate, IfElseOp
from qiskit.circuit.classical import expr
from qiskit.quantum_info import Choi, Kraus, SuperOp
from qcascade.scheduling.bounded import MAX_EXPANSION, iterations


PROJECTORS = tuple(Kraus(np.diag(p)) for p in ([1, 0], [0, 1]))
RESET = Kraus([np.array([[1, 0], [0, 0]]), np.array([[0, 1], [0, 0]])])


def _equality_condition(condition):
    if isinstance(condition, tuple):
        return condition
    if isinstance(condition, expr.Binary) and condition.op == expr.Binary.Op.EQUAL:
        left, right = condition.left, condition.right
        if isinstance(left, expr.Value):
            left, right = right, left
        if isinstance(left, expr.Var) and isinstance(right, expr.Value) and isinstance(right.value, int):
            return left.var, right.value
    raise ValueError("only classical bit and register equality are supported")


def _compile(circuit, qubits, bits, budget=MAX_EXPANSION):
    for item in circuit.data:
        op = item.operation
        qargs = tuple(qubits[circuit.find_bit(q).index] for q in item.qubits)
        cargs = tuple(bits[circuit.find_bit(c).index] for c in item.clbits)
        if op.name in {"barrier", "delay"}:
            continue
        if isinstance(op, IfElseOp):
            target, value = _equality_condition(op.condition)
            if not isinstance(target, (Clbit, ClassicalRegister)):
                raise ValueError("unsupported classical condition")
            targets = (target,) if isinstance(target, Clbit) else tuple(target)
            positions = tuple(bits[circuit.find_bit(c).index] for c in targets)
            blocks = tuple(tuple(_compile(b, qargs, cargs, budget)) for b in op.blocks)
            yield "if", positions, int(value), blocks
        elif isinstance(op, ForLoopOp):
            bodies, remaining = iterations(op,budget)
            for body in bodies:
                yield from _compile(body,qargs,cargs,remaining)
        elif op.name == "measure":
            yield "measure", qargs, cargs[0]
        elif op.name == "reset":
            yield "channel", qargs, SuperOp(RESET)
        elif isinstance(op, Gate) or op.name == "kraus":
            try:
                channel = SuperOp(op)
            except Exception as exc:
                raise ValueError(f"cannot construct a channel for {op.name}") from exc
            if not channel.is_cptp():
                raise ValueError(f"instruction {op.name} is not CPTP")
            yield "channel", qargs, channel
        else:
            raise ValueError(f"unsupported instruction: {op.name}")


def _accumulate(target, key, channel):
    target[key] = target[key] + channel if key in target else channel


def _execute(program, branches):
    for instruction, args, *payload in program:
        updated = {}
        for key, channel in branches.items():
            if instruction == "channel":
                _accumulate(updated, key, channel.compose(payload[0], qargs=args))
            elif instruction == "measure":
                mask = 1 << payload[0]
                for outcome, projector in enumerate(PROJECTORS):
                    result = (key & ~mask) | (outcome * mask)
                    _accumulate(updated, result, channel.compose(SuperOp(projector), qargs=args))
            else:
                expected, blocks = payload
                observed = sum(((key >> bit) & 1) << index for index, bit in enumerate(args))
                branch = 0 if observed == expected else 1
                children = _execute(blocks[branch], {key: channel}) if branch < len(blocks) else {key: channel}
                for outcome, child in children.items():
                    _accumulate(updated, outcome, child)
        branches = updated
    return branches


def instrument(circuit):
    """Map final classical values to CP maps on arbitrary quantum inputs.

    Classical bits start at zero. Overwritten outcomes are traced over, while
    the last value of every classical bit is retained in little-endian order.
    """
    width, bits = circuit.num_qubits, circuit.num_clbits
    if not 1 <= width <= 4 or bits > 8:
        raise ValueError("dense verification supports 1–4 qubits and up to 8 classical bits")
    program = tuple(_compile(circuit, range(width), range(bits)))
    return _execute(program, {0: SuperOp(np.eye(4**width, dtype=complex))})


def compare_instruments(first, second, tolerance=1e-9):
    """Return maximum entrywise Choi error and the worst classical outcome."""
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be finite and nonnegative")
    if (first.num_qubits, first.num_clbits) != (second.num_qubits, second.num_clbits):
        raise ValueError("quantum and classical signatures must match")
    left, right = instrument(first), instrument(second)
    worst_outcome, max_error = None, 0.0
    for outcome in sorted(left.keys() | right.keys()):
        a = Choi(left[outcome]).data if outcome in left else 0
        b = Choi(right[outcome]).data if outcome in right else 0
        error = float(np.max(np.abs(a-b)))
        if error > max_error:
            worst_outcome, max_error = outcome, error
    return dict(equivalent=max_error <= tolerance, max_choi_error=max_error, worst_outcome=worst_outcome)
