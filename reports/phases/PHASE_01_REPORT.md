# Phase 01 — Formal mathematical framework

## Objective and implementation

Define semantic, scheduling, noise, constrained-MDP, robust-objective, and
statistical contracts before RL development. Drafts are in `docs/`. The code
implements an explicit ASAP physical timeline and a small-unitary equivalence
check up to global phase.

## Experiments and quantitative results

No research performance experiment has been run. Unit-test measurements will be
recorded after environment setup. No baseline comparison exists.

## Resources

Target host: Ryzen 7 7840HS (8 cores/16 threads), 15.31 GB RAM, Windows 11,
Python 3.13.11. GPU details require a corrected probe. Qiskit/Aer and LaTeX were
not installed at inspection time.

## Findings, limitations, and gate

The semantic contract must branch between unitary and channel/observable
equivalence. Exact unitary checks do not scale. The protocol is draft and has
not been preregistered. **Acceptance: PARTIAL. Next: complete Phase 0 evidence
review, validate the minimal engine, and expand Phase II/III.**

