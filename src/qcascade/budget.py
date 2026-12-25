"""Batched evaluation and budgeted policy-gradient training."""

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch

from qcascade.attribution import prepare
from qcascade.noise.evolution import history
from qcascade.policy import lower_cvar, make_policy, rollout, tail_utility


@lru_cache(maxsize=1024)
def field(width, ticks, scenario, seed):
    values = history(width, ticks, scenario, seed)
    values.flags.writeable = False
    return values


def batched_fidelity(prepared, scenario, histories):
    """Same channel and timing convention as PreparedCircuit.evolve."""
    n = len(prepared.ideal)
    rho = np.zeros((len(histories), n, n), dtype=complex)
    rho[:, 0, 0] = 1
    paths = np.stack([path[:prepared.duration] for path in histories])
    angle = scenario.z * (paths[..., :prepared.width] @ prepared.signs)
    if len(prepared.zz_signs):
        angle += scenario.zz * (paths[..., prepared.width:] @ prepared.zz_signs)
    diagonal = np.exp(-0.5j * angle)
    p = scenario.gate_error
    z_signs = [np.outer(s, s) for s in prepared.signs]
    for tick, events in enumerate(prepared.events):
        phase = diagonal[:, tick]
        rho *= phase[:, :, None] * phase.conj()[:, None, :]
        for gate, qubits in events:
            rho = gate @ rho @ gate.conj().T
            if p:
                for q in qubits:
                    flips = prepared.flips[q]
                    z = z_signs[q]
                    rho = (1 - 3 * p / 4) * rho + p / 4 * (
                        z * rho + (1 + z) * rho[:, flips[:, None], flips[None, :]])
    return np.einsum("i,bij,j->b", prepared.ideal.conj(), rho, prepared.ideal).real


class BatchEvaluator:
    """Deduplicate exact scheduled-circuit/scenario/field requests within a batch."""

    def __init__(self, drift_tick=None, drift_multiplier=1.0, *, deduplicate=True):
        self.requested = 0
        self.actual = 0
        self.drift_tick = drift_tick
        self.drift_multiplier = drift_multiplier
        self.deduplicate = deduplicate

    def evaluate(self, requests):
        self.requested += len(requests)
        groups = defaultdict(list)
        for circuit, scenario, seed in requests:
            groups[circuit, scenario].append(seed)
        results = {}
        for (circuit, scenario), seeds in groups.items():
            prepared = prepare(circuit)
            ordered = sorted(set(seeds) if self.deduplicate else seeds)
            for start in range(0, len(ordered), 24):
                chunk = ordered[start:start + 24]
                histories = [field(circuit.qubit_count, prepared.duration, scenario, s) for s in chunk]
                if self.drift_tick is not None:
                    time = np.arange(prepared.duration)
                    scale = np.where(time < self.drift_tick, 1.0, self.drift_multiplier)
                    histories = [path * scale[:, None] for path in histories]
                values = batched_fidelity(prepared, scenario, histories)
                self.actual += len(chunk)
                results.update({(circuit, scenario, s): float(v) for s, v in zip(chunk, values, strict=True)})
        return [results[item] for item in requests]


@dataclass(frozen=True)
class Allocation:
    factual: int
    reference: int


def allocations(budget, fractions, design):
    if design not in {"total", "factual"} or budget < 1 or any(not 0 <= f < 1 for f in fractions):
        raise ValueError("invalid budget allocation")
    if design == "total":
        return [Allocation(budget - round(budget * f), round(budget * f)) for f in fractions]
    return [Allocation(budget, round(budget * f / (1 - f))) for f in fractions]


def train_budgeted(env, circuits, scenarios, evaluator, seed, schedule, rounds, alpha,
                   method="robust", independent=False, all_steps=False):
    """Intervene at presampled decision slots, using no-op as the reference."""
    policy = make_policy(seed)
    optimizer = torch.optim.Adam(policy.parameters(), lr=0.01)
    thresholds = [1.0] * len(scenarios)
    adverse = seed % len(scenarios)
    records = []
    for step in range(rounds):
        losses, records_by_scenario = [], []
        for index, (scenario, budget) in enumerate(zip(scenarios, schedule, strict=True)):
            exposed = scenario if method == "noise_aware" else None
            robust = method == "robust"
            factual_rng, slots_rng, reference_rng = [
                np.random.default_rng(np.random.SeedSequence([seed, step, index, stream]))
                for stream in range(3)
            ]
            # Decide reference slots before any actions or factual outcomes.
            if all_steps:
                slots = set(range(budget.factual * env.horizon))
            else:
                slots = set(slots_rng.choice(budget.factual * env.horizon, budget.reference, replace=False))
            if len(slots) != budget.reference:
                raise ValueError("reference count does not match allocated slots")
            requests, traces = [], []
            entropies = []
            for episode in range(budget.factual):
                circuit = circuits[factual_rng.integers(len(circuits))]
                noise_seed = int(factual_rng.integers(2**63))
                terminal, states = rollout(env, policy, circuit, env.horizon, factual_rng, exposed)
                factual_index = len(requests)
                requests.append((terminal, scenario, noise_seed))
                terms = []
                for position, (state, remaining, log_prob) in enumerate(states):
                    reference_index = None
                    with torch.no_grad():
                        actions = env.actions(state)
                        logits = policy(env.features(state, actions, remaining, exposed)).flatten()
                        log_probs = logits.log_softmax(0)
                        entropies.append(float(-(log_probs.exp() * log_probs).sum()))
                        if episode * env.horizon + position in slots:
                            alternate, _ = rollout(env, policy, state, remaining - 1, reference_rng, exposed)
                            ref_seed = int(reference_rng.integers(2**63)) if independent else noise_seed
                            reference_index = len(requests)
                            requests.append((alternate, scenario, ref_seed))
                    terms.append((log_prob, reference_index))
                traces.append((factual_index, terms))
            values = evaluator.evaluate(requests)
            observed = [values[i] for i, _ in traces]
            eta = thresholds[index]
            if not robust or index == adverse:
                for factual, terms in traces:
                    value = tail_utility(values[factual], eta, alpha) if robust else values[factual]
                    losses.append(sum(
                        -log_prob * (value - (0 if ref is None else tail_utility(values[ref], eta, alpha)))
                        for log_prob, ref in terms))
            records_by_scenario.append(dict(
                cvar=lower_cvar(observed, alpha), threshold_used=eta,
                nonzero_tail=sum(x < eta for x in observed),
                entropy=float(np.mean(entropies)), factual=budget.factual, reference=len(slots)))
            thresholds[index] = float(np.quantile(observed, alpha, method="inverted_cdf"))
        loss = torch.stack(losses).mean()
        optimizer.zero_grad()
        loss.backward()
        norm = sum(float(p.grad.square().sum()) for p in policy.parameters())**0.5
        optimizer.step()
        records.append(dict(round=step, adverse=adverse, gradient_norm=norm, scenarios=records_by_scenario))
        adverse = int(np.argmin([row["cvar"] for row in records_by_scenario]))
    return policy, records
