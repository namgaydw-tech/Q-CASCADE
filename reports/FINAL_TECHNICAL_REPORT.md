# Q-CASCADE final technical report

## V4 computational validation

Persistent prewarming reduced median CPU request wall time from 0.8431 s
cold to 0.0309 s. Batched caching reached 0.0108 s on repeated archived
inputs. Cold worker initialization alone averaged 7.370 s across six
processes. The sealed comparison charged online execution and recorded
process setup separately.

The practical-superiority criterion **FAILED**. Structural and warm
QSGT returned the same Qiskit Level 3 output on all eight roots across
four families. Both averaged 0.213898 worst-scenario CVaR at 10%.
The paired effect and 95% family-bootstrap interval were 0 and [0, 0].
This interval reflects identical returned circuits on paired fields.
The sealed study completed 672 held-out exact evolutions and 106 online
atoms out of 129 recorded starts. On separate development roots the
0.25–5 s grid and eight-call cap completed 77 online atoms and 96
held-out evolutions. Neither search changed a development output.

Fifteen compact-ranker and eighteen conditioning checkpoints are
manifested. The latter used six synthetic training roots and four
family- and topology-disjoint development roots. Combined conditioning
lowered mean CVaR MAE from 0.78937 to 0.65056 over three seeds, while
ranking regret rose from approximately 0.0008 to 0.0013. The V3 checkpoint
selection remains intact. Athens and Belem replays were simulation
checks. Bounded dynamic loop translation agreed with exact instruments
in both tested bases.

The six trajectory widths completed 200, 200, 200, 200, 101 and 4
outer histories, collectively admitting 139,392 inner draws. All 24
preregistered width-by-tail precision gates failed, so wide CVaR
effects are withheld. The software suite passed 82 tests with zero
failures. Full realized lifetime matching, matched robust RL, broad
hardware-model transfer and the full module ablations remain PARTIAL.
VIT submission remains BLOCKED pending the venue and policies listed in
the [official-source check](../docs/v4/venue.md).

[Measured results](phases/v4/V4_COMPUTATIONAL_VALIDATION.md) ·
[Acceptance matrix](../docs/V4_ACCEPTANCE_MATRIX.md) ·
[Research draft](../manuscript/v4/main.pdf) ·
[Reproduction instructions](../docs/v4/reproduce.md)

## Bounded continuation

The sealed comparison starts both search arms from the same Qiskit Level 3
native initializer and provides identical equivalent rewrite proposals.
Structural search reached 0.211112 worst-scenario CVaR at 10%, compared
with 0.200014 for topology-QSGT. The paired difference was −0.011098
(95% family-bootstrap interval [−0.039779, 0]). Practical superiority
failed. Guided search returned the initializer six times. Structural search
changed two outputs. Individual historical candidate timestamps cannot be
recovered, and new observations retain the candidate events needed to
diagnose admission and expiry.

The sealed search archived 448 held-out exact evolutions and 110 completed
online atoms from 116 posted starts. The factorial study added 768 exact
evolutions. The wide precision study admitted 24,540 trajectory draws
across complete triplets. It withheld CVaR at 8, 10, 12 and 16 qubits under
the registered gates. These categories count distinct stages and keep
partially executed work separate.

Two topology fine-tunes reused archived labels and ran on CPU. The
conditioned model's independent transfer MAE was 0.15664, versus 0.12407
for the masked control. Quito and Lima replays matched independent Aer
density calculations to better than 3.2e-14 in the exercised scenarios.
Four dynamic translations passed outcome-map equivalence. All 76 software
tests passed. The lifetime comparison matches incremental allocation at
100 uses and separates realized CPU, GPU and historical combined costs.

The manuscript, supplement, figure atlas and Overleaf source document the
bounded findings. Current VIT venue readiness remains BLOCKED pending an
independently verified applicable call and format. Full lifetime compute
matching, wider tail precision and general dynamic coverage remain PARTIAL.
The [phase report](phases/V3_BOUNDED_CONTINUATION_REPORT.md) and
[matrix](../docs/continuation_matrix.md) retain the measured limits.

## Final advanced validation

Seven external roots from five unseen families were evaluated across two
directed synthetic topology profiles. The focal compiler reached 0.121738
family-weighted worst-scenario lower-10% CVaR against 0.282915 for Qiskit
level 3. The paired difference was −0.161177, with a 95% interval of
[−0.473645, +0.000395]. The practical criterion failed. The full arm
kept the original routed output in seven of seven cases. Its mean online
time was 1.213 s versus 0.035 s for Qiskit. The 0.90 s admission deadline
was common, and late simulator operations were recorded as elapsed wall time.

The compiler comparison used 2,024 exact field evolutions and ran for
444.61 s with a 355.2 MiB peak working set. The held-out case tables retain
three distribution/state metrics and all four CVaR levels. New wide studies
report only conditional means at widths with unmet tail-precision gates.
The previous sealed three-level correction failure remains unchanged.

[Final evidence and all compiler arms](phases/V3_FINAL_VALIDATION_REPORT.md) ·
[Final acceptance matrix](../docs/final_validation_matrix.md)

## Advanced continuation

The sealed advanced estimator study measured a geometric cost-error ratio of
7.621 for optimized three-level correction relative to exact sampling (95%
interval [2.371, 25.165]). The preregistered upper bound was 0.80. The unit
coefficient ratio was 28.165. Holm-adjusted sign-flip p-values for the two
secondary comparisons were 0.0625 each. This is evidence for the evaluated
estimator and budget, with the complete advanced compiler still unconfirmed.

The expanded device reference agreed with an independent Aer Choi matrix to
5.27 × 10⁻¹⁵ maximum entrywise error. Eight completed advanced studies include
37,072 exact fidelity evaluations and 361,760 statevector trajectory draws.
The audited CPU archive contains eight RL and four compact neural checkpoints.
There were 70 passing tests. The dynamic instrument verifier and bounded wide
search were exercised independently. At 16 qubits, paired held-out mean
fidelity gains were 0.18492 and 0.23151 across the two synthetic scenarios,
with 95% half-widths of 0.10196 and 0.08519. The sample size was below the
predeclared tail requirement.

In the development RL comparison, PPO reached worst-scenario lower-10%
CVaR 0.268591, versus 0.280359 for exact greedy and 0.322176 for Qiskit level
3. Device conditioning increased held-out MAE in both compact-model seeds.
The resource comparison is restricted to matched training simulator calls,
explicit online wall times and the documented CPU host. The broader master
acceptance criteria remain partial and current VIT submission is blocked.

[Advanced technical results](phases/V3_ADVANCED_REPORT.md) ·
[Requirements](../docs/advanced_completion_matrix.md) ·
[Research manuscript](../manuscript/advanced/main.pdf)

## Expanded V3 hybrid study

The frozen compiler study completed with both success criteria unmet. On raw
starts, mean worst-scenario lower-10% CVaR was 0.080749 for full V3, 0.082233
for exact beam, 0.127440 for robust RL and V2, and 0.132194 for Qiskit level 3.
The paired full-minus-exact difference was −0.001484 (95% interval
[−0.004197, 0.000000]). The geometric online cost ratio was 1.0375
(95% interval [1.0039, 1.0721]). Full V3 admitted three candidate scores
across the eight raw starts, versus nine for exact beam. The timing rule
counted overrun work and discarded late scores. The result is specific to
the declared pipeline, scenario bank, and host budget.

The RTX 4050 ran 57 CUDA training conditions, with 38 fixed at 240 updates
and 7,680 exposures each. Full QSGT has 37,766 trainable parameters. Peak
allocated GPU memory across the sweep was 4,324.9 MiB, and summed measured
training-loop time was 881.30 seconds. The audit verified 58 model weights,
57 recovery checkpoints, eight independent roots, and 59 distinct equivalent
outputs. This continuation used 27,126 exact simulations. The earlier V2
archive accounted for 106,330 exact evaluations including diagnostics and
partial runs. Earlier V3 reported 64,983 additional exact evaluations.
Together these archived accounting scopes contain 198,439 exact evaluations.
The current 4,384 wide local-rewrite trajectories and 2,304 trajectory-calibration
draws are separate from exact calls.

The primary analysis is limited by eight test roots, shared construction
families, sparse tail samples at 7–8 qubits, synthetic observed fields,
one training host, and one selected checkpoint per compiler model. The
development study found mixed ablation benefits and no observed adaptive
correction speedup on either calibration trace. The 10–16-qubit pilot
supports conditional means only. The master scope stays **PARTIAL**,
including broader literature and external benchmark coverage, nonunitary
semantics, calibrated hardware/channel integration, full baseline coverage,
and precise wide-circuit risk validation. Current VIT submission is **BLOCKED**.

[Complete neural, compiler and ablation tables](phases/V3_FULL_HYBRID_REPORT.md) ·
[Requirements](../docs/requirements_traceability.md) ·
[Hybrid manuscript](../manuscript/full_qsgt/main.pdf)

Final evidence audit, independent benchmark extension, model analysis,
visualization and research manuscript are complete. VIT venue readiness is
blocked by the absence of a verifiable current call. The locked practical
superiority hypothesis remains unsupported. The extension's paired descriptive
mean was 0.072182 for V2 and 0.072404 for robust RL, without reuse of the
locked holdout as new evidence. Five completed core quantum experiments
account for 101,722 actual evolutions. With separately identified diagnostic
and partial runs, the archived total is 106,330.

The [final phase report](phases/FINAL_VALIDATION_REPORT.md) contains reconciled
counts, all six baselines, variance per computational cost, latency caveats,
the venue check and the release audit scope.

## V2 confirmatory continuation

The frozen confirmatory study found no meaningful improvement from the tested
adaptive allocation policy at equal simulator budgets. Worst-scenario lower-10%
CVaR was 0.106654 versus 0.106202 for the robust control, giving a paired effect
of +0.000452 and a 95% interval of [−0.000007, +0.001230]. The +0.01 threshold
was set before generating the held-out cases. V1 scored 0.110831 and Qiskit
level 3 led with 0.128331. Eight circuits tied for V2 and the primary control.

The development and locked studies ran 81,690 actual noisy evolutions across
194,828 requests and retained 60 new study checkpoints, each with 641
parameters. Diagnostic simulations and archived partial profiling runs are
reported separately. The locked run took 80.93 s and peaked at 416.27 MiB on
CPU. All results, raw fidelities, QASM circuits, code and manifests are local.
The measured primary outcome was retained without tuning the holdout.

The [V2 phase records](RESEARCH_PROGRESS.md) give the root cause, drift,
preoptimization, equal-factual diagnostic and baseline details. The
[manuscript](../manuscript/main.pdf) reports the bounded negative finding.
The result generalizes only to the tested synthetic setting. Broad external
corpus validation, full literature coverage, larger-width training and venue
format validation remain open.

## Historical exploratory milestone

Project status is PARTIAL. The first protocol and attribution gates passed for
pilot use. The exploratory experiments establish a working CPU pipeline with
19 passing tests, 12 checkpoints and 18,224 counted noisy circuit evolutions.
See the progress record and individual phase reports for outstanding gates.

| Method | Initial mean fidelity | Initial CVaR | OOD worst-scenario CVaR |
|---|---:|---:|---:|
| Original | 0.411350 | 0.086655 | 0.018917 |
| Qiskit level 3 | 0.624653 | 0.133457 | — |
| Mean-reward RL | 0.518305 | 0.123363 | — |
| Robust RL without attribution | 0.458627 | 0.097380 | 0.028480 |
| Q-CASCADE | 0.438271 | 0.096686 | 0.023690 |

The initial table averages three circuit cases and all available training
seeds under one evaluation scenario. The OOD column averages five cases and
three seeds after taking the lower of two scenario-specific CVaRs per output.
The original output uses a single value per case. All tails use alpha 0.10.

Paired simulation reduced estimator variance in five of six diagnostic
comparisons. The robust policy with paired credit underperformed the
budget-matched robust control in both studies. The initial sample cost design
trades factual rollouts for counterfactual continuations, so the contrast
estimates the combined effect of paired attribution and that allocation.
The OOD difference is concentrated in one Bell-pair instance.

Both studies use synthetic scheduled density-matrix noise. Further work
requires a broader corpus, comparisons at matched factual rollout counts,
full ablations, and a sealed confirmatory analysis. The verified QUICK'26 call
was for March 2026. An applicable current official submission template
remains unverified. No conference submission or public release was made.
