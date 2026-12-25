# Q-CASCADE final technical report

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
