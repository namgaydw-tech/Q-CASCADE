# Phase 03 — Quantum circuit rewriting engine

## Objective and implementation

Build conservative local rewrites with explicit results and numerical unitary
verification up to global phase. Implemented rules are adjacent inverse-pair
cancellation and adjacent same-axis RX/RZ fusion for a small internal circuit
model.

## Experiments and results

Two deterministic pilot rewrites were attempted and both passed equivalence.
Three Qiskit transpilation diagnostics were run with optimization level 3 and a
fixed transpiler seed: the rotation chain changed from 4 gates/depth 4 to 1/1;
the redundant Bell and GHZ toys remained at 4/4 and 5/5 respectively under the
selected basis. These are diagnostics, not fair compiler benchmarks.

## Limitations and gate

Dynamic action masks, commutation, Clifford rules, alternative decompositions,
scheduling rewrites, remapping, measurement/channel contracts, and large-circuit
compositional proofs are absent. The internal model supports only a small gate
set and exact unitaries scale exponentially.

**Tests: 3 rewrite-focused tests passed, 0 failed. Acceptance: PARTIAL. Next:
implement action enumeration/masking and Qiskit adapters before attribution.**

## Continuation

Masked actions now include cancellation, rotation merging, commutation,
Clifford reduction and decomposition. Every accepted rewrite is checked up to
global phase, and generated examples were cross-checked against Qiskit
operators. Pilot outputs had maximum elementwise error below 7.03e-16.
The Phase 08 report carries transpiler comparisons. Acceptance remains PARTIAL
for measurement semantics, remapping and larger compositional verification.

