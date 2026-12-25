# Final validation and publication

## Phase 1 — Evidence audit

The prior two pilot quantum studies, V2 development study and locked V2 study
account for 99,914 actual evolutions. The fifth completed core quantum study,
the final extension, adds 1,808. The zero-call synthetic statistics pilot is
tracked separately. Secondary archived runs account for 4,608 further
evolutions: 2,400 retrospective Qiskit calls, 576 scalar/batch profile calls,
192 MQT profile calls and 1,440 completed calls in an interrupted profiling
run. This gives 101,722 core and 106,330 total auditable archived evolutions.
Partial-run work without a finished record is excluded. Re-running a verifier
does not count as a new research experiment.

The original synthetic pilot checksum predates the Git line-ending attributes.
Its recorded hash matches the original Windows CRLF bytes. The verifier checks
that representation when starting from Git LF text. Both historical files and
the recorded checksum were preserved.

The manifest audit checks 72 checkpoints for completed studies and two
retained partial-run checkpoints, cross-checks saved CVaR calculations and the
locked paired bootstrap, and verifies QASM and configuration hashes. A Git
diff confirms unchanged locked data and protocol. Extension evaluation and
search seed ranges are independently scheduled. Prior random training seeds
are derived from separate seeded streams. The manifest and equivalence checks
cover the tested partitions, rather than establishing novelty of all possible
circuit templates. All nine repository DOI records matched Crossref titles.
[Registry audit](../../references/final_crossref_audit.json).

## Phase 2 — Independent width extension

The extension uses eight distinct 5–8-qubit instances frozen before
generation. It includes QFT, GHZ, Grover, QAOA, random circuits, and two
seed-dressed MQT Bench GHZ circuits. All six requested baseline roles were
evaluated. Circuit preparation and greedy search were included in wall time.
The extension requested 4,336 and executed 1,808 evolutions, including 16
scalar checks. Maximum scalar/batch difference was 7.22e-16. All unique
candidate outputs were numerically verified up to global phase. The study
took 139.78 s and peaked at 816.07 MiB, with no GPU execution. The locked
confirmatory interval was not recalculated with extension data.

| Method | Locked CVaR | Extension CVaR |
|---|---:|---:|
| Original | 0.104095 | 0.072170 |
| Qiskit level 3 | 0.128331 | 0.070913 |
| Robust greedy | 0.104978 | 0.071178 |
| Robust RL | 0.106202 | 0.072404 |
| Q-CASCADE V1 | 0.110831 | 0.072637 |
| Q-CASCADE V2 | 0.106654 | 0.072182 |

Both columns are means of circuit-level worst-scenario lower-10% CVaR.
The extension is descriptive, with 16–24 histories per scenario and case.
Its comparison does not establish that the small rank changes generalize.

## Phase 3 — Model and computational analysis

The 18–32–1 masked MLP contains 641 trainable parameters. Locked training
consumed 720 actual calls per policy seed. Per seed, robust RL spent 720
factual calls, V1 240 factual and 480 reference calls, and V2 576 factual and
144 reference calls. The locked study took 80.93 s and peaked at 416.27 MiB.
Per-checkpoint training time and counts are in the manifest. Extension
median measured latencies were 40.14 ms for Qiskit level 3, 1,800.22 ms for
robust greedy, 81.00 ms for robust RL, 0.81 ms for V1 and 0.82 ms for V2.
These are sequential process timings with shared, warmed caches and baseline
order effects. They are not isolated comparisons of inference speed.

The higher-noise calibration's gradient trace variance multiplied by requested
calls was 0.07397 for factual-only, 0.00255 paired, and 0.28043 independent.
The paired probe achieved measurable first-action variance reduction at equal
cost in that scenario, conditional on a fixed threshold and policy. The
weaker scenario had no nonzero gradients in this diagnostic. V2 still
displaced factual rollouts, and the estimate of worst-scenario tail fidelity
remains noisy. The locked effect was +0.000452 with a paired 95% interval
[−0.000007, +0.001230], below the predeclared +0.01 meaningful gain.

## Phase 4 — Figures

The ten-panel figure atlas includes architecture, the recorded Bell-pair
rewrite, sampled physical-time noise correlations, stored fidelity and CVaR,
paired effect size, development budget sweep, cost-adjusted gradient variance,
Bell-pair replay and MQT GHZ simulator timing. Architecture and rewrite
diagrams are labeled schematics. Numerical panels use archived samples or
reproducibly sampled synthetic noise fields.

## Phase 5 — Manuscript and venue

The five-page research manuscript compiled from LaTeX and was visually
inspected with the ten-page figure atlas. The public research manuscript uses
a general article layout. The official historical VIT QUICK’26 brochure
specified ACM format, up to 12 pages in English and double-blind review.
VIT records that the meeting took place on 19–20 March 2026. A current
applicable VIT call and template could not be verified, so venue-specific
readiness remains blocked. This does not alter the research archive's release
status. [Official brochure](https://chennai.vit.ac.in/files/QUICK%20Conference-Brochure-V7-20-11-25.pdf)
· [VIT event record](https://chennai.vit.ac.in/school-of-computer-science-and-engineering-scope/ug-b-tech-computer-science-and-engineering-quantum-computing/).

## Phase 6 — Public research archive

The distribution contains source, deterministic synthetic experiments,
generated circuit inputs, checkpoint JSON, figures and manuscript. It includes
no externally downloaded papers, device calibration, private research data,
or bundled benchmark package source. MQT Bench is separately installed
and attributed. The release audit scans the full outgoing Git tree and history
for common credential formats and sensitive filenames. The final remote state
is independently checked after publication.
