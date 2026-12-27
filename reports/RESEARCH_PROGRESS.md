# Research progress

## V4 computational validation

| Gate | Status | Evidence |
|---|---|---|
| Persistent inference | COMPLETE WITHIN TESTED SCOPE | Cold/prewarmed/cached medians 0.8431 / 0.0309 / 0.0108 s |
| Sealed compiler and superiority | COMPLETE WITHIN TESTED SCOPE / FAILED | 8 roots, 0 paired CVaR difference, practical margin +0.01 |
| Wide precision | FAILED | No effect passed all 24 width-by-tail gates |
| Dynamic loops and calibrated fixture replays | COMPLETE WITHIN TESTED SCOPE | Exact bounded loop checks and two added historical profiles |
| Lifetime fairness and broad ablations | PARTIAL | [V4 acceptance matrix](../docs/V4_ACCEPTANCE_MATRIX.md) |
| Applicable VIT submission | BLOCKED | [VIT verification](../docs/v4/venue.md) |

## Bounded continuation

| Gate | Status | Evidence |
|---|---|---|
| Sealed same-initializer search | COMPLETE | Six fresh roots, paired difference −0.011098, 95% interval [−0.039779, 0] |
| Practical superiority | FAILED | Guided search retained all six reference outputs |
| Calibrated replay and native dynamic fixtures | COMPLETE within registered scope | Quito and Lima simulator agreement, four exact native translation checks |
| Realized lifetime compute and wide tail precision | PARTIAL | Incremental budget matched at 100 uses, all four tail gates unmet |
| Original broad publication and integration gates | PARTIAL | [Continuation matrix](../docs/continuation_matrix.md) |

## Final advanced validation

| Gate | Status | Evidence |
|---|---|---|
| Independent external compiler study | COMPLETE for the declared cohort | Seven circuits, five families, two directed synthetic topology profiles |
| Primary superiority criterion | FAILED | Paired CVaR delta −0.161177, 95% interval [−0.473645, +0.000395] |
| Calibration-informed reference | COMPLETE for the Manila fixture | 23 gate profiles and independent density/readout comparisons |
| Wider tail precision and lifetime compute | PARTIAL | Explicit wide precision gates and separate online/offline measurements |
| Venue and main branch | BLOCKED / PARTIAL | Current VIT call remains unverified. Master acceptance is still open. |

[Final validation evidence](phases/V3_FINAL_VALIDATION_REPORT.md) ·
[Acceptance gaps](../docs/final_validation_matrix.md)

## Advanced V3 continuation

| Work | Status | Evidence |
|---|---|---|
| Bounded instrument semantics | COMPLETE | Arbitrary-input outcome Choi checks, typed/classical equality, reset and measurement |
| Device noise and metrics | PARTIAL | Aer reference match, line/ring/grid controls and a historical IBM calibration-informed simulation |
| Fixed-threshold three-level transfer | COMPLETE | Independent six-root sealed study. The preregistered efficiency criterion failed. |
| External suites, RL and neural transfer | PARTIAL | MQT Bench and QASMBench, PyZX, DQN/PPO and compact topology/family-transfer evidence |
| Wide search | PARTIAL | Equivalent selected outputs through 16 qubits. Tail precision remains open. |
| Publication | PARTIAL | Advanced archive and compiled manuscripts. Current VIT venue requirements remain blocked. |

The completed advanced studies archive 37,072 exact fidelity evaluations and
361,760 statevector trajectory draws. The 12 new CPU model checkpoints are
separate from the 57 historical RTX 4050 training runs. The full suite passed
70 tests. [Advanced report](phases/V3_ADVANCED_REPORT.md) ·
[Acceptance matrix](../docs/advanced_completion_matrix.md)

## Expanded V3 hybrid continuation

| Work | Status | Evidence |
|---|---|---|
| Paired data and graph encodings | COMPLETE | 9,144 exact labels across 44 disjoint development roots |
| CUDA architectures and ablations | COMPLETE | 57 runs, including 38 at equal exposure, plus one alternating refinement checkpoint |
| Physical adverse search and fixed-threshold estimator | COMPLETE for the tested synthetic conditions | Two alternating rounds and two 24-replication estimator probes |
| Locked compiler | COMPLETE | Eight fresh 6–8-qubit roots, both starts and frozen primary contrast |
| Fidelity superiority or cost-efficient noninferiority | FAILED | Neither preregistered criterion was met |
| Wide-circuit scalability | PARTIAL | Conditional mean trajectories at 10, 12 and 16 qubits |
| Manuscript and venue | PARTIAL | Compiled research paper and source. Current VIT submission readiness is blocked. |
| Original master research scope | PARTIAL | Open requirements are itemized in the traceability matrix. |

[Hybrid report](phases/V3_FULL_HYBRID_REPORT.md) ·
[Evidence audit](validation/full_qsgt_evidence.json) ·
[Traceability](../docs/requirements_traceability.md)

## Final validation

Evidence audit, independent 5–8-qubit extension, model analysis, scientific
figures and research manuscript complete. Venue-specific readiness remains
blocked pending a current VIT call. See the
[final phase report](phases/FINAL_VALIDATION_REPORT.md) for evidence and
limitations. The locked superiority hypothesis remains unsupported.

## V2 continuation

| Work | Status | Evidence |
|---|---|---|
| V1 root-cause replay | PASS | Bell-pair decisions reconstructed and all historical cases retained |
| Budget-adaptive allocation and CPU batching | PASS | Action-independent slot proof, requested/actual counts and scalar agreement |
| Development and baseline sweep | PASS at pilot scale | 51 runs with separate equal-total and equal-factual conditions |
| Locked confirmatory study | COMPLETE | 12 five-qubit circuits, three seeds, 720 actual training calls per policy and seed |
| Meaningful V2 improvement | UNSUPPORTED | +0.000452 CVaR, paired interval [−0.000007, +0.001230] |
| External benchmark scaling | PARTIAL | MQT Bench GHZ verified up to eight qubits, without large-width policy training |
| Manuscript | COMPLETE as research manuscript | Generic LaTeX format, with a current official conference template still unverified |

The records below describe the prior exploratory milestone. The V2 locked
experiment supersedes the earlier statement that confirmatory evaluation
remains pending at every scale. Broader validation and release remain pending.

See [root cause](phases/PHASE_V2_01_ROOT_CAUSE.md),
[development](phases/PHASE_V2_02_DEVELOPMENT.md), and
[locked comparison](phases/PHASE_V2_03_CONFIRMATORY.md).

Last updated: 2026-12-25

| Phase | Status | Evidence / blocker |
|---|---|---|
| 0 — Literature and novelty | PARTIAL | Focused review and nine candidate records complete; database and full-text coverage incomplete |
| I — Formal framework | PASS for pilot | Frozen v0.2 protocol and estimator assumptions |
| II — Noise engine | PARTIAL | Scheduled CPTP evolution validated; measured calibrations and drift channels absent |
| III — Rewriting | PARTIAL | Six verified action classes including no-op; unitary-only line-device pilot |
| IV — Attribution | PASS for pilot | Immediate and terminal paired comparisons measured across three circuits |
| V–VI — Robust RL and architecture | PARTIAL | 12 MLP checkpoints across four methods; GNN and additional RL baselines pending |
| VII–X — Data, baselines, protocol, metrics | PARTIAL | Two exploratory studies and synthetic provenance; confirmatory corpus and freeze pending |
| XI–XIII — Ablation, statistics, figures | PARTIAL | Matched-budget attribution ablation and exploratory figure; full ablation and inference pending |
| XIV–XV — Application and manuscript | NOT STARTED | Optional application deferred; current official venue template unverified |

Latest software verification: 19 tests passed and 0 failed. The two exploratory
quantum runs account for 18,224 noisy evolutions, in addition to the historical
synthetic-statistics pilot. Confirmatory testing is pending a sealed corpus and
frozen model-selection and inference plans.

