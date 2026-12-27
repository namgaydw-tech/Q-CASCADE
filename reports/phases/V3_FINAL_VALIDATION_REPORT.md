# Final advanced validation evidence

The sealed external compiler study evaluated 7 circuits in 5 held-out families across two directed topology profiles. It used 2,024 exact field evolutions. The compiler selection and wide studies used 77,856 trajectory draws in total.

Full advanced minus Qiskit Level 3 was **-0.161177** in worst-scenario lower-10% CVaR (95% interval [-0.473645, +0.000395]). The +0.01 superiority criterion was unmet. The interval resamples paired roots and families. It reflects the evaluated finite scenario bank and circuit cohort.

## External benchmarks and semantics

| Family | Width | Held-out topology | Full CVaR | Qiskit CVaR |
|---|---:|---|---:|---:|
| graphstate | 4 | outward_star | 0.04452 | 0.04408 |
| graphstate | 5 | alternating_chord | 0.02454 | 0.02353 |
| wstate | 4 | alternating_chord | 0.13979 | 0.17473 |
| wstate | 5 | outward_star | 0.04155 | 0.04100 |
| superdense_coding | 3 | outward_star | 0.19867 | 0.98807 |
| fredkin | 3 | alternating_chord | 0.22650 | 0.22650 |
| error-correction | 5 | alternating_chord | 0.05832 | 0.05834 |

Excluded benchmark rows: 1. The independent MQT teleportation instrument check passed. Dataset partition and source/notice hashes are recorded in the pinned protocol. Directed graph profiles are synthetic.

## Compiler comparisons and compute

| Method | Family-weighted CVaR .10 | Mean online s | Deadline overruns | Changed outputs | Exact selection calls | Mean TVD | Mean trace distance | Offline s | Amortized s/use at 1 / 100 / 10,000 uses |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| original | 0.121738 | 0.00627 | 0 | 0 | 0 | 0.45150 | 0.75998 | 0.000 | 0.006 / 0.006 / 0.006 |
| qiskit_l3 | 0.282915 | 0.03516 | 0 | 6 | 0 | 0.41025 | 0.70427 | 0.000 | 0.035 / 0.035 / 0.035 |
| pyzx | 0.238942 | 0.05703 | 0 | 7 | 0 | 0.50826 | 0.79449 | 0.000 | 0.057 / 0.057 / 0.057 |
| dqn | 0.121738 | 0.00829 | 0 | 0 | 0 | 0.45150 | 0.75998 | 0.258 | 0.267 / 0.011 / 0.008 |
| ppo | 0.119166 | 0.03973 | 0 | 4 | 0 | 0.45159 | 0.76094 | 0.507 | 0.546 / 0.045 / 0.040 |
| robust_pg | 0.121738 | 0.04279 | 0 | 0 | 0 | 0.45150 | 0.75998 | 0.461 | 0.504 / 0.047 / 0.043 |
| counterfactual_pg | 0.121738 | 0.01061 | 0 | 0 | 0 | 0.45150 | 0.75998 | 0.327 | 0.338 / 0.014 / 0.011 |
| exact_greedy | 0.121738 | 1.15336 | 5 | 0 | 60 | 0.45150 | 0.75998 | 0.000 | 1.153 / 1.153 / 1.153 |
| exact_beam | 0.121738 | 1.15093 | 5 | 0 | 60 | 0.45150 | 0.75998 | 0.000 | 1.151 / 1.151 / 1.151 |
| surrogate_qsgt | 0.120464 | 0.22433 | 0 | 3 | 0 | 0.44755 | 0.75541 | 28.555 | 28.779 / 0.510 / 0.227 |
| adversarial_qsgt | 0.119486 | 0.14549 | 0 | 3 | 0 | 0.45150 | 0.76015 | 24.705 | 24.850 / 0.393 / 0.148 |
| full_advanced | 0.121738 | 1.21265 | 5 | 0 | 48 | 0.45150 | 0.75998 | 48.289 | 49.502 / 1.696 / 1.217 |

The online ceiling was common. Actual wall times and offline costs differ by method. Amortization uses historical fitted model seconds and excludes shared dataset generation and architecture sweeps. GPU training-loop and CPU host seconds remain separately identified in the raw metadata. Amortization is an accounting comparison, with equal lifetime resource use still open.

The full compiler changed 0 of 7 outputs and Qiskit changed 6. Full correction completed few candidate scores within the deadline. Timed units are nonpreemptable, so completed late work appears in cost and cannot improve the chosen output.

Holm-adjusted secondary sign-flip p-values: full minus exact beam 1.0000, full minus adversarial QSGT 1.0000.

| Method | Root mean CVaR .05 | .10 | .20 | .25 |
|---|---:|---:|---:|---:|
| original | 0.08312 | 0.10484 | 0.13266 | 0.14307 |
| qiskit_l3 | 0.21678 | 0.22232 | 0.22998 | 0.23387 |
| pyzx | 0.18184 | 0.18323 | 0.18548 | 0.18639 |
| dqn | 0.08312 | 0.10484 | 0.13266 | 0.14307 |
| ppo | 0.08025 | 0.10184 | 0.13023 | 0.14097 |
| robust_pg | 0.08312 | 0.10484 | 0.13266 | 0.14307 |
| counterfactual_pg | 0.08312 | 0.10484 | 0.13266 | 0.14307 |
| exact_greedy | 0.08312 | 0.10484 | 0.13266 | 0.14307 |
| exact_beam | 0.08312 | 0.10484 | 0.13266 | 0.14307 |
| surrogate_qsgt | 0.08519 | 0.10458 | 0.13326 | 0.14551 |
| adversarial_qsgt | 0.08143 | 0.10318 | 0.13110 | 0.14161 |
| full_advanced | 0.08312 | 0.10484 | 0.13266 | 0.14307 |

## Physical simulation and device transfer

The pinned Manila data supplied 23 per-operand profiles at 10 ns resolution. Maximum independent Aer state-matrix error across the three drift fixtures was 3.03e-15. The calibrated residual depolarization subtracts the portion attributable to scheduled relaxation in average-fidelity units. Clipped residual rates and virtual durations rounded to one tick are archived. Readout probabilities were checked independently. No quantum device was used.

The frozen compact model's external MAE was **0.13635** with device features and **0.11401** with device features masked. Both historical seeds were evaluated. No model was retrained on these labels.

The paired native-noise fixture used 96 exact field evolutions and 16 separate channel-basis evolutions. Its process fidelity was 0.842316, with normalized Choi trace distance 0.219615 against its ideal channel.

| Paired fixture contrast | Mean fidelity difference | 95% interval | Holm-adjusted p |
|---|---:|---:|---:|
| space_independent minus stationary | +0.003673 | [-0.000455, +0.008255] | 0.1361 |
| time_independent minus stationary | +0.026504 | [+0.011156, +0.044541] | 0.0042 |
| gradual minus abrupt | +0.004616 | [+0.003410, +0.005849] | 0.0001 |
| gate_index minus stationary | +0.032303 | [+0.019715, +0.048590] | 0.0001 |

## Wide-circuit risk precision

| Width | Histories per scenario | Inner draws | Selection s | Evaluation s | Mean paired effects by scenario | Tail gate |
|---:|---:|---:|---:|---:|---|---|
| 8 | 140 | 64 | 0.08 | 6.93 | +0.18590 ± 0.02162 / +0.21061 ± 0.02654 | partial |
| 10 | 124 | 64 | 0.18 | 35.19 | +0.14447 ± 0.02133 / +0.19074 ± 0.02329 | partial |
| 12 | 45 | 48 | 0.60 | 45.51 | +0.20439 ± 0.04123 / +0.16529 ± 0.04790 | partial |
| 16 | 3 | 24 | 18.27 | 97.00 | +0.11894 ± 0.26825 / +0.20521 ± 0.19288 | partial |

The wide search uses independently evaluated, equivalent local rewrites. Conditional means and t intervals use coherent histories as units. Tail effects are suppressed when the prespecified outer-history, interval, or inner-split checks fail.

## Status and artifacts

[Protocol](../../docs/final_compiler_protocol.md) · [Acceptance matrix](../../docs/final_validation_matrix.md) · [Advanced history](V3_ADVANCED_REPORT.md) · [Manuscript](../../manuscript/final_validation/main.pdf)
