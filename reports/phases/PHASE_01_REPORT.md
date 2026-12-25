# Phase 01 — Formal mathematical framework

## Objective and implementation

Define semantic, scheduling, noise, constrained-MDP, robust-objective, and
statistical contracts before RL development. Drafts are in `docs/`. The code
implements an explicit ASAP physical timeline and a small-unitary equivalence
check up to global phase.

## Experiments and quantitative results

No research performance experiment has been run. Ten unit tests passed with 87%
package coverage. No algorithmic baseline comparison exists.

## Resources

Target host: Ryzen 7 7840HS (8 cores/16 threads), 15.31 GB RAM, Windows 11,
Python 3.13.11, RTX 4050 Laptop GPU (6,141 MiB), driver 617.48. Qiskit 2.6.3 and
Aer 0.18.4 were subsequently installed; LaTeX remains absent. GPU simulation was
not validated.


## Findings, limitations, and gate

The semantic contract must branch between unitary and channel/observable
equivalence. Exact unitary checks do not scale. The protocol is draft and has
not been preregistered. **Acceptance: PARTIAL. Next: complete Phase 0 evidence
review, validate the minimal engine, and expand Phase II/III.**

## Continuation

The physical-time, finite-horizon and action-independent baseline assumptions
are now specified. Protocol v0.2 was committed before quantum pilot execution.
The fixed-threshold gradient and simulator contract passed their pilot checks.
Acceptance for exploratory use: PASS. Confirmatory freeze remains pending.

