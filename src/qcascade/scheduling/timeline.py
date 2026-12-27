"""Physical-time scheduling primitives."""

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True, slots=True)
class ScheduledOperation:
    name: str
    qubits: tuple[int, ...]
    start: float
    duration: float

    @property
    def end(self) -> float:
        return self.start + self.duration


def schedule_asap(
    operations: Iterable[tuple[str, tuple[int, ...]]],
    durations: dict[str | tuple[str, tuple[int, ...]], float],
) -> list[ScheduledOperation]:
    """Schedule operations as soon as all their qubits are available."""
    available: dict[int, float] = {}
    result: list[ScheduledOperation] = []
    for name, qubits in operations:
        if not qubits:
            raise ValueError("an operation must act on at least one qubit")
        key = (name, qubits)
        duration = float(durations[key] if key in durations else durations[name])
        if duration <= 0:
            raise ValueError("gate durations must be positive")
        start = max((available.get(q, 0.0) for q in qubits), default=0.0)
        item = ScheduledOperation(name, qubits, start, duration)
        result.append(item)
        for q in qubits:
            available[q] = item.end
    return result

