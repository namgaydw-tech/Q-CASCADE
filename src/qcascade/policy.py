"""Finite-horizon masked policy and worst-scenario CVaR training."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
from torch import nn

from qcascade.attribution import prepare
from qcascade.noise.evolution import history
from qcascade.noise.evolution import DURATIONS
from qcascade.rewriting.actions import valid_actions
from qcascade.scheduling import schedule_asap


def lower_cvar(values, alpha):
    """Equal-weight empirical lower tail with fractional boundary mass."""
    ordered = np.sort(np.asarray(values, dtype=float))
    if not ordered.size or not 0 < alpha <= 1:
        raise ValueError("expected samples and alpha in (0, 1]")
    mass = alpha * len(ordered)
    full = int(mass)
    boundary = ordered[min(full, len(ordered) - 1)]
    return float((ordered[:full].sum() + (mass - full) * boundary) / mass)


def tail_utility(fidelity, threshold, alpha):
    return -max(threshold - fidelity, 0) / alpha


RULES = ("noop", "inverse_pair_cancellation", "adjacent_rotation_fusion",
         "commute", "clifford", "decompose_x")


@lru_cache(maxsize=4096)
def duration_ticks(circuit):
    ops = [("id" if op.name == "I" else op.name.lower(), op.qubits) for op in circuit.operations]
    return max((op.end for op in schedule_asap(ops, DURATIONS)), default=0)


@dataclass(frozen=True)
class RewriteEnvironment:
    coupling: frozenset
    basis: frozenset
    horizon: int

    def actions(self, circuit):
        return valid_actions(circuit, self.coupling, self.basis)

    def features(self, circuit, actions, remaining, scenario):
        count = len(circuit.operations)
        duration = duration_ticks(circuit)
        noise = [0.] * 5 if scenario is None else list(vars(scenario).values())
        return torch.tensor([
            [circuit.qubit_count / 5, count / 20, duration / 50, remaining / self.horizon,
             (len(a.rewritten.operations) - count) / 4,
             (duration_ticks(a.rewritten) - duration) / 10,
             (a.affected_operations[0] / max(count, 1)) if a.affected_operations else 0,
             *(float(a.rule_id == rule) for rule in RULES), *noise]
            for a in actions
        ], dtype=torch.float32)


def make_policy(seed):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(18, 32), nn.Tanh(), nn.Linear(32, 1))


def rollout(env, policy, circuit, steps, rng, scenario=None, deterministic=False):
    visited = []
    for remaining in range(steps, 0, -1):
        actions = env.actions(circuit)
        logits = policy(env.features(circuit, actions, remaining, scenario)).flatten()
        logs = logits.log_softmax(dim=0)
        probabilities = logs.detach().exp().numpy().astype(float)
        index = (int(logits.argmax()) if deterministic
                 else int(rng.choice(len(actions), p=probabilities / probabilities.sum())))
        visited.append((circuit, remaining, logs[index]))
        circuit = actions[index].rewritten
    return circuit, visited


def train(env, circuits, scenarios, evaluator, seed, method, rounds, batch, alpha):
    """Use a lagged adversary and separate scenario quantiles from previous batches."""
    if method not in {"standard", "noise_aware", "robust", "paired"}:
        raise ValueError("unknown training method")
    policy = make_policy(seed)
    optimizer = torch.optim.Adam(policy.parameters(), lr=0.01)
    rng = np.random.default_rng(seed)
    thresholds = [1.0] * len(scenarios)
    adverse = seed % len(scenarios)
    logs = []
    for step in range(rounds):
        losses, scores = [], []
        for index, scenario in enumerate(scenarios):
            observations = []
            paired = method == "paired"
            robust = method in {"robust", "paired"}
            exposed = scenario if method == "noise_aware" else None
            for _ in range(batch if paired else batch * (1 + env.horizon)):
                circuit = circuits[rng.integers(len(circuits))]
                maximum_ticks = prepare(circuit).duration + 12 * env.horizon
                field = history(circuit.qubit_count, maximum_ticks, scenario, rng.integers(2**63))
                terminal, states = rollout(env, policy, circuit, env.horizon, rng, exposed)
                reward = evaluator.fidelity(terminal, scenario, field)
                observations.append(reward)
                utility = tail_utility(reward, thresholds[index], alpha) if robust else reward
                terms = []
                for state, remaining, log_probability in states:
                    baseline = 0.0
                    if paired:
                        # Force no-op, then resample a continuation from the
                        # current policy with a fresh action draw at each state.
                        with torch.no_grad():
                            alternative, _ = rollout(env, policy, state, remaining - 1, rng)
                        reference = evaluator.fidelity(alternative, scenario, field)
                        baseline = tail_utility(reference, thresholds[index], alpha)
                    terms.append(-log_probability * (utility - baseline))
                if not robust or index == adverse:
                    losses.append(torch.stack(terms).sum())
            scores.append(lower_cvar(observations, alpha))
            thresholds[index] = float(np.quantile(observations, alpha, method="inverted_cdf"))
        loss = torch.stack(losses).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        logs.append({"round": step, "active_scenario": adverse,
                     "scenario_cvar": scores, "loss": float(loss.detach())})
        adverse = int(np.argmin(scores))
    return policy, logs
