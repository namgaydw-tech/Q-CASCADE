# Bounded continuation evidence

## Archived deadline diagnosis

The previous full compiler overran in 5 of 7 cases. It launched 48 exact field evolutions and 768 trajectory draws, and admitted 3 scores. The original routed circuit was evaluated first. The old archive provides method-level elapsed time and counts. It cannot resolve individual candidate stages or recover discarded candidate timings.

## Sealed matched-initializer comparison

Guided minus structural was **-0.011098** (95% paired family-bootstrap interval **[-0.039779, +0.000000]**). The frozen practical-superiority criterion was unmet. The experiment used 448 held-out exact fields, 110 completed online atoms, and 116 posted online atom starts. A started atom can be interrupted before a fidelity is returned.

| Arm | Worst-scenario CVaR .10 | Changed outputs | Worker interruptions | Search wall s / root | Worker CPU s / root | Setup + cleanup s / root |
|---|---:|---:|---:|---:|---:|---:|
| initializer | 0.200014 | 0 | 0 | 0.0000 | 0.0000 | 0.000 |
| structural | 0.211112 | 2 | 0 | 0.4798 | 0.4609 | 0.797 |
| guided | 0.200014 | 0 | 6 | 0.7281 | 0.7083 | 5.072 |
| structural_lifetime | 0.211112 | 2 | 0 | 0.4843 | 0.4635 | 0.852 |

Rank readiness took 0.585–0.659 s in the guided workers. This includes per-case graph construction and the first forward pass. The process cutoff preserved a valid initializer on interruption. The cutoff has measured OS/IPC overhead and is not a hard-real-time guarantee.

Holm-adjusted secondary p-values were 1.0000 versus the initializer and 1.0000 versus the structural lifetime arm.

## Compute ownership and topology transfer

The shared initializer used mean 0.0295 s wall per root. The shared proposal pool added 0.0274 s per search root. The registered incremental lifetime design gave the structural arm 0.03037 s additional CPU wall allowance per use across 100 uses. Actual consumption is reported separately. The comparison did not equalize physical CPU/GPU usage.

Device data generation and earlier compact-model fit together used 69.64 s of archived host wall. The inherited QSGT dataset generation used 455.77 s host wall, and the selected parent used 25.53 s of GPU training-loop wall. The new run generated no labels and used no GPU. Its conditioned feature/training work used 3.037 s host wall and 2.938 s process CPU.

On independent scored candidates, the fine-tuned topology model reached MAE **0.15664** versus **0.12407** for the topology-masked control. The result is descriptive and does not change the frozen checkpoint choice.

## Calibration, dynamics and factorial controls

- Quito · 23 calibrated native profiles and Aer max density error 3.18e-14 across three drift conditions.
- Lima · 23 calibrated native profiles and Aer max density error 1.71e-14 across three drift conditions.
- Dynamic translation · 4 native translations passed complete outcome-map equivalence checks. The scheduler accounts for measurement completion, classical feedback, branches, delays and reset.
- Factorial controls · 64 root-by-cell combinations, 768 exact field evolutions, four CVaR levels and ten prespecified main or two-way contrasts. Exact Holm tests used four root clusters.

A separate development warm-up fixture took 0.5591 s for its first model forward and median 0.0031 s subsequently. The cold/warm probe does not replace any sealed outcome.

| Factorial effect | Mean contrast | Root sign-flip p | Holm p |
|---|---:|---:|---:|
| spatial | -0.016692 | 0.1250 | 1.0000 |
| temporal | -0.141553 | 0.1250 | 1.0000 |
| clock | -0.153414 | 0.1250 | 1.0000 |
| credit | +0.000000 | 1.0000 | 1.0000 |
| spatial × temporal | -0.012498 | 0.1250 | 1.0000 |
| spatial × clock | -0.005252 | 0.2500 | 1.0000 |
| spatial × credit | +0.000000 | 1.0000 | 1.0000 |
| temporal × clock | -0.072900 | 0.1250 | 1.0000 |
| temporal × credit | +0.000000 | 1.0000 | 1.0000 |
| clock × credit | +0.000000 | 1.0000 | 1.0000 |

## Hard-capped wide trajectory precision

The study admitted 24,540 trajectory draws across complete history triplets. Interrupted histories were withheld. Independent and common inner random-number policies use the same outer histories.

| Width | Complete histories | Configured / observed s | Paired variance | Independent variance | Tail gate |
|---:|---:|---|---:|---:|---|
| 8 | 120 | 8.00 / 2.241 | 0.0148099 | 0.0150458 | unmet |
| 10 | 120 | 12.00 / 6.631 | 0.0158095 | 0.0289187 | unmet |
| 12 | 89 | 19.00 / 19.009 | 0.0116066 | 0.0250561 | unmet |
| 16 | 3 | 32.00 / 32.012 | 0.000266798 | 0.00461603 | unmet |

The reported raw evidence retains complete conditional mean diagnostics. Unreliable CVaR effects are withheld when the gate is unmet.

[Protocol](../../docs/continuation_protocol.md) · [Acceptance scope](../../docs/continuation_matrix.md) · [Manuscript](../../manuscript/continuation/main.pdf)
