# Advanced Q-CASCADE evidence report

The eight archived studies used 37,072 exact fidelity evaluations and 361,760 statevector trajectory draws. The 16 channel-construction basis evolutions, independent Aer superoperator execution, and one calibration-informed density evolution are counted separately.

## A–E and L · Semantics, literature, noise and metrics

The scheduled device channel matched the independent Aer Choi reference to maximum entrywise error 5.27e-15. Process fidelity was 0.913417 and average gate fidelity was 0.930734.

| Topology | Compiler | Condition | CVaR .05 | CVaR .10 | CVaR .20 | CVaR .25 | Mean readout TVD | Scheduled ticks |
|---|---|---|---:|---:|---:|---:|---:|---:|
| line | route_restore | stationary | 0.14855 | 0.15612 | 0.17381 | 0.18680 | 0.38324 | 70 |
| line | route_restore | half_amplitude | 0.24127 | 0.27142 | 0.30079 | 0.31225 | 0.38321 | 70 |
| line | route_restore | independent_space | 0.16894 | 0.19084 | 0.21319 | 0.22271 | 0.38323 | 70 |
| line | route_restore | gradual_drift | 0.16447 | 0.16565 | 0.16763 | 0.16836 | 0.48747 | 70 |
| line | route_restore | abrupt_drift | 0.16441 | 0.16569 | 0.16760 | 0.16832 | 0.48747 | 70 |
| line | route_restore | gate_index_clock | 0.44752 | 0.45854 | 0.46678 | 0.46919 | 0.31619 | 13 |
| line | qiskit_l3_then_route | stationary | 0.08657 | 0.09551 | 0.11719 | 0.12494 | 0.38351 | 71 |
| line | qiskit_l3_then_route | half_amplitude | 0.20578 | 0.23185 | 0.25708 | 0.26642 | 0.38351 | 71 |
| line | qiskit_l3_then_route | independent_space | 0.08325 | 0.10244 | 0.13056 | 0.14437 | 0.38351 | 71 |
| line | qiskit_l3_then_route | gradual_drift | 0.08708 | 0.09085 | 0.09739 | 0.09939 | 0.49001 | 71 |
| line | qiskit_l3_then_route | abrupt_drift | 0.08713 | 0.09088 | 0.09726 | 0.09933 | 0.49001 | 71 |
| line | qiskit_l3_then_route | gate_index_clock | 0.44486 | 0.45842 | 0.47322 | 0.47835 | 0.30083 | 15 |
| ring | route_restore | stationary | 0.12018 | 0.14699 | 0.20377 | 0.22885 | 0.33798 | 34 |
| ring | route_restore | half_amplitude | 0.38478 | 0.40300 | 0.43412 | 0.44578 | 0.33795 | 34 |
| ring | route_restore | independent_space | 0.12837 | 0.16233 | 0.21977 | 0.24329 | 0.33798 | 34 |
| ring | route_restore | gradual_drift | 0.02618 | 0.05142 | 0.07268 | 0.08205 | 0.44638 | 34 |
| ring | route_restore | abrupt_drift | 0.02548 | 0.05074 | 0.07173 | 0.08056 | 0.44455 | 34 |
| ring | route_restore | gate_index_clock | 0.59114 | 0.60662 | 0.62152 | 0.62862 | 0.26656 | 9 |
| ring | qiskit_l3_then_route | stationary | 0.10371 | 0.13797 | 0.19277 | 0.21478 | 0.33527 | 36 |
| ring | qiskit_l3_then_route | half_amplitude | 0.37298 | 0.39672 | 0.42811 | 0.43906 | 0.33527 | 36 |
| ring | qiskit_l3_then_route | independent_space | 0.11872 | 0.16388 | 0.22896 | 0.24765 | 0.33527 | 36 |
| ring | qiskit_l3_then_route | gradual_drift | 0.03251 | 0.05082 | 0.06884 | 0.07631 | 0.44484 | 36 |
| ring | qiskit_l3_then_route | abrupt_drift | 0.03256 | 0.05048 | 0.06832 | 0.07543 | 0.44604 | 36 |
| ring | qiskit_l3_then_route | gate_index_clock | 0.62687 | 0.62966 | 0.63987 | 0.64404 | 0.24899 | 11 |
| grid | route_restore | stationary | 0.18552 | 0.21927 | 0.25410 | 0.26632 | 0.28148 | 35 |
| grid | route_restore | half_amplitude | 0.46881 | 0.48585 | 0.50329 | 0.50911 | 0.28144 | 35 |
| grid | route_restore | independent_space | 0.19067 | 0.24316 | 0.30343 | 0.32242 | 0.28147 | 35 |
| grid | route_restore | gradual_drift | 0.04893 | 0.05772 | 0.07966 | 0.08921 | 0.38464 | 35 |
| grid | route_restore | abrupt_drift | 0.04874 | 0.05801 | 0.07961 | 0.08926 | 0.38464 | 35 |
| grid | route_restore | gate_index_clock | 0.60315 | 0.61281 | 0.64202 | 0.65291 | 0.24013 | 9 |
| grid | qiskit_l3_then_route | stationary | 0.20743 | 0.22732 | 0.26751 | 0.28166 | 0.26996 | 35 |
| grid | qiskit_l3_then_route | half_amplitude | 0.48806 | 0.49868 | 0.51854 | 0.52464 | 0.26996 | 35 |
| grid | qiskit_l3_then_route | independent_space | 0.27517 | 0.28184 | 0.31422 | 0.33325 | 0.26996 | 35 |
| grid | qiskit_l3_then_route | gradual_drift | 0.05255 | 0.06061 | 0.08548 | 0.09720 | 0.36998 | 35 |
| grid | qiskit_l3_then_route | abrupt_drift | 0.05347 | 0.06092 | 0.08580 | 0.09751 | 0.36998 | 35 |
| grid | qiskit_l3_then_route | gate_index_clock | 0.67431 | 0.68395 | 0.69162 | 0.69444 | 0.22206 | 11 |

The historical IBM snapshot's thermal-only population-transfer simulation recorded fidelity 0.997896 over 313 ns using published pulse durations. Synthetic-device and physical hardware claims are separate. Readout, thermal relaxation, gate-rate, topology and drift controls are explicitly recorded.

| Root | ZX baseline | Gate count | Depth | CVaR .10 | Online seconds |
|---|---|---:|---:|---:|---:|
| ghz | original | 8 | 8 | 0.40604 | 0.0045 |
| ghz | qiskit_l3 | 5 | 5 | 0.58679 | 0.0215 |
| ghz | pyzx | 17 | 12 | 0.28820 | 0.0164 |
| qft | original | 129 | 115 | 0.05648 | 0.0173 |
| qft | qiskit_l3 | 116 | 93 | 0.05839 | 0.0262 |
| qft | pyzx | 127 | 86 | 0.04824 | 0.0354 |
| qaoa | original | 26 | 18 | 0.15284 | 0.0078 |
| qaoa | qiskit_l3 | 22 | 14 | 0.16931 | 0.0120 |
| qaoa | pyzx | 82 | 49 | 0.04716 | 0.0186 |
| random | original | 33 | 11 | 0.40157 | 0.0079 |
| random | qiskit_l3 | 28 | 11 | 0.41965 | 0.0102 |
| random | pyzx | 70 | 27 | 0.20177 | 0.0163 |

## F and M · Multifidelity and sealed estimator transfer

The optimized three-level estimator's geometric MSE × seconds ratio versus exact was 7.621 (95% interval [2.371, 25.165]). An upper bound below 0.80 was required. The criterion was unmet. This sub-study covers fixed-threshold estimation only.

| Stage | Family | Width | Estimator | MSE | Mean error | Variance | Coverage | Seconds |
|---|---|---:|---|---:|---:|---:|---:|---:|
| development | ghz | 6 | exact | 0.000274996 | -0.00050 | 0.000286692 | 0.875 | 0.17769 |
| development | ghz | 6 | optimized | 0.000582023 | -0.00385 | 0.000591858 | 0.833 | 0.12442 |
| development | ghz | 6 | paired_l1 | 0.000274996 | -0.00050 | 0.000286692 | 0.875 | 0.17704 |
| development | ghz | 6 | unit | 0.00147666 | +0.00745 | 0.00148294 | 0.958 | 0.13604 |
| development | qaoa | 5 | exact | 0.000136458 | +0.00347 | 0.000129809 | 0.917 | 0.16210 |
| development | qaoa | 5 | optimized | 0.000679017 | +0.00228 | 0.000703117 | 0.875 | 0.14815 |
| development | qaoa | 5 | paired_l1 | 0.000136458 | +0.00347 | 0.000129809 | 0.917 | 0.16043 |
| development | qaoa | 5 | unit | 0.000981962 | +0.00001 | 0.00102466 | 0.958 | 0.14086 |
| sealed | vqe | 5 | exact | 0.000819368 | -0.00602 | 0.000817139 | 1.000 | 0.13451 |
| sealed | vqe | 5 | optimized | 0.015856 | -0.02379 | 0.0159547 | 0.875 | 0.13617 |
| sealed | vqe | 5 | unit | 0.0325051 | -0.02027 | 0.0334896 | 0.958 | 0.12250 |
| sealed | random | 5 | exact | 0.00105223 | +0.01622 | 0.000823617 | 0.792 | 0.19396 |
| sealed | random | 5 | optimized | 0.00369559 | +0.01398 | 0.00365242 | 0.917 | 0.19152 |
| sealed | random | 5 | unit | 0.00929612 | +0.00436 | 0.00968049 | 0.958 | 0.17956 |
| sealed | ghz | 5 | exact | 2.57123e-06 | -0.00134 | 8.15587e-07 | 1.000 | 0.06912 |
| sealed | ghz | 5 | optimized | 0.000407457 | -0.00983 | 0.000324378 | 0.833 | 0.07375 |
| sealed | ghz | 5 | unit | 0.000665741 | -0.00298 | 0.000685448 | 0.708 | 0.06874 |
| sealed | bell | 6 | exact | 0.00470902 | +0.02544 | 0.00423838 | 0.792 | 0.12879 |
| sealed | bell | 6 | optimized | 0.00674146 | +0.01585 | 0.0067725 | 0.667 | 0.11994 |
| sealed | bell | 6 | unit | 0.00847166 | -0.02197 | 0.00833653 | 0.875 | 0.11887 |
| sealed | ghz | 6 | exact | 3.56061e-06 | +0.00086 | 2.94083e-06 | 0.833 | 0.15318 |
| sealed | ghz | 6 | optimized | 4.80871e-05 | +0.00329 | 3.88576e-05 | 0.792 | 0.13889 |
| sealed | ghz | 6 | unit | 0.00125017 | +0.01251 | 0.00114112 | 0.958 | 0.14146 |
| sealed | vqe | 6 | exact | 0.00143387 | +0.01130 | 0.00136305 | 0.833 | 0.36190 |
| sealed | vqe | 6 | optimized | 0.00195539 | +0.00301 | 0.00203099 | 0.750 | 0.27734 |
| sealed | vqe | 6 | unit | 0.0224624 | +0.04965 | 0.0208663 | 0.958 | 0.28152 |

| Prespecified comparison | Cost-error ratio | 95% interval | Sign-flip p | Holm adjusted |
|---|---:|---:|---:|---:|
| optimized | 7.621 | [2.371, 25.165] | 0.0312 | 0.0625 |
| unit | 28.165 | [5.977, 136.082] | 0.0312 | 0.0625 |

## G and I · External benchmark and device transfer

| Collection circuit | Width | Role | Routings CVaR .10 (level 0 / level 3) |
|---|---:|---|---:|
| ghz | 4 | development | 0.37346 / 0.37346 |
| qft | 4 | development | 0.04249 / 0.03051 |
| grover | 4 | development | 0.06136 / 0.06124 |
| bv | 4 | development | 0.38297 / 0.42189 |
| qaoa | 4 | development | 0.19926 / 0.18630 |
| vqe_su2 | 4 | development | 0.16049 / 0.27596 |
| randomcircuit | 4 | development | 0.06258 / 0.06378 |
| ghz_dynamic | 4 | family-reserved | 64 outcome maps, exact comparison passed |
| ghz | 5 | development | 0.46105 / 0.46105 |
| vqe_su2 | 5 | development | 0.08907 / 0.12005 |
| adder_n4 | 4 | family-reserved | 0.11477 / 0.11477 |
| qft_n4 | 4 | development | 0.03874 / 0.03767 |

The older QSGT checkpoints remained frozen. Native routing preserved the output ordering for Qiskit's virtual QFT permutation.

| Frozen model | Parameters | MAE | RMSE | Tail MAE | Weighted rank accuracy | Mean pair forward s |
|---|---:|---:|---:|---:|---:|---:|
| no_cross | 33542 | 0.13064 | 0.15020 | 0.06618 | 0.6750 | 0.0532 |
| no_transformer | 29222 | 0.11715 | 0.13811 | 0.06354 | 0.6750 | 0.0762 |
| qsgt | 37766 | 0.13303 | 0.15268 | 0.06969 | 0.6813 | 0.1393 |
| qsgt_adversarial | 37766 | 0.11354 | 0.13594 | 0.04743 | 0.6625 | 0.0998 |
| qsgt_robust | 37766 | 0.11660 | 0.13562 | 0.07558 | 0.6813 | 0.0952 |
| single_task | 37766 | 0.12538 | 0.14393 | 0.08447 | 0.6125 | 0.0977 |

| Compact device model | Seed | Parameters | Dense FLOPs/row | MAE | RMSE | Rank | Tail MAE | Train s | Forward s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| device_conditioned | 113 | 929 | 1792 | 0.12297 | 0.15193 | 0.7969 | 0.14573 | 0.147 | 0.00024 |
| device_conditioned | 181 | 929 | 1792 | 0.14532 | 0.18140 | 0.7969 | 0.17435 | 0.132 | 0.00018 |
| device_masked | 113 | 929 | 1792 | 0.04902 | 0.06119 | 0.7969 | 0.05874 | 0.145 | 0.00019 |
| device_masked | 181 | 929 | 1792 | 0.06317 | 0.07681 | 0.7969 | 0.07882 | 0.141 | 0.00018 |

## H · Reinforcement learning development

| Method | Worst-scenario CVaR .10 | Mean training seconds |
|---|---:|---:|
| adversarial_qsgt | 0.262453 | — |
| counterfactual_pg | 0.262453 | 0.3403 |
| dqn | 0.260620 | 1.2975 |
| exact_greedy | 0.280359 | — |
| original | 0.262453 | — |
| ppo | 0.268591 | 0.5847 |
| qiskit | 0.322176 | — |
| robust_pg | 0.262453 | 0.5070 |

Each learned run used 288 actual exact training calls. The DQN and PPO implementations use the existing verified action sets, sparse terminal rewards, fixed calibration thresholds, and a lagged worst-scenario selector. The older policy-gradient controls update scenario thresholds per training round. Their reward policies and realized runtime differ.

## J · Wide circuit optimization

| Width | Verified generated candidates | Chosen gates / original | Mean delta scenario 1 ± 95% half-width | Mean delta scenario 2 ± 95% half-width | Selection seconds |
|---:|---:|---:|---:|---:|---:|
| 5 | 8 | 13 / 18 | +0.13770 ± 0.03929 | +0.21810 ± 0.06027 | 0.16 |
| 8 | 8 | 20 / 25 | +0.18475 ± 0.05892 | +0.24576 ± 0.07995 | 0.51 |
| 10 | 8 | 27 / 30 | +0.12831 ± 0.03991 | +0.17256 ± 0.06822 | 1.04 |
| 12 | 8 | 30 / 35 | +0.16691 ± 0.05851 | +0.17156 ± 0.09570 | 4.13 |
| 16 | 8 | 40 / 45 | +0.18492 ± 0.10196 | +0.23151 ± 0.08519 | 88.44 |

Selection optimized the worst empirical scenario mean on its own fields. The held-out intervals treat coherent histories as sampling units. Seeded, shallow circuits intentionally contained rewrite opportunities. The width study fell below its predeclared field count for tail inference and reports conditional means.

## K–Q · Acceptance and publication scope

Only the multilevel estimator received a new sealed transfer test. Whole-family compiler generalization, topology-conditioned QSGT, broader dynamic semantics and external partitions, matched total compute for all learners, wide tail precision, and the remaining original ablation taxonomy stay open. No physical hardware jobs were run. Current VIT venue acceptance remains blocked.

[Traceability](../../docs/advanced_completion_matrix.md) · [Reproduction](../../docs/advanced_method.md) · [Sealed protocol](../../docs/advanced_risk_locked_protocol.md) · [Literature](../../docs/advanced_literature.md)
