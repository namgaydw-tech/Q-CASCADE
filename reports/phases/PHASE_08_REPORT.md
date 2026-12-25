# Phase 08 — Baseline comparisons

## Implementation

Evaluate original circuits, level-1 and level-3 Qiskit transpilation, random and two scoring-based searches, and four learned policies. Qiskit uses the same line target and gate basis. Search methods use the same six proposals and 48 per-circuit scoring calls. Random ignores scores.

## Results

Qiskit level 3 led pilot CVaR at 0.133457. Its average two-qubit gate count was 2.33, versus 7.00 originally and 5.67 for Q-CASCADE. Quantum evaluation uses the same exogenous fields per circuit across methods.

## Acceptance and next work

PARTIAL. Search methods and trained policies have different online/offline budgets. Exact published reproductions, DQN and PPO remain pending.
