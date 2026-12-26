# Expanded V3 hybrid reports

## I–III. Literature, dataset and graphs

Prior GNN, sequence and multifidelity work overlaps substantially. The scoped contribution is the measured coupling of equivalent rewrite selection, paired conditional tail correction and bounded adverse training.
See [literature and method](../../docs/v3_method.md), [traceability](../../docs/requirements_traceability.md), and the [frozen protocol](../../docs/full_qsgt_protocol.md).

Generated 6,624 training and 2,520 development labels across 32 and 12 roots. Cost was 9,144 exact label calls, 512 separate adverse-selection calls, and 455.8 seconds. The records include verified paired labels, QASM and immutable field seeds.

## IV–V. CUDA models, four-head architecture and architectural ablations

Backend: NVIDIA GeForce RTX 4050 Laptop GPU, PyTorch 2.9.1+cu128, CUDA 12.8.
Device-wide utilization samples: 1344. Device-wide sampling can include other desktop workloads. Tensor allocations below are process-specific.

The 57 model runs recorded 881.30 summed measured training-loop seconds, 369,024 exposed rows, and a maximum 4324.9 MiB allocated. Validation, pause/recovery intervals, and workstation overhead fall outside summed training-loop time.

| Model | Regime | Seeds | Trainable / total | Updates | Exposure | Loop s | Peak MiB | Forward ms / row | MAE | RMSE | R² | Rank acc. | Spearman | Tail MAE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| autoencoder | steps_exposure | 2 | 10414/10414 | 240.0 | 7680 | 14.99 | 41.0 | 0.428 | 0.11008 | 0.16457 | 0.7316 | 0.7347 | 0.9005 | 0.19074 |
| autoencoder | wall | 1 | 10414/10414 | 142.0 | 4544 | 6.02 | 41.6 | 0.296 | 0.12784 | 0.21421 | 0.5463 | 0.7347 | 0.8846 | 0.26066 |
| cnn | steps_exposure | 2 | 10230/10230 | 240.0 | 7680 | 15.47 | 101.3 | 0.536 | 0.10791 | 0.16556 | 0.7287 | 0.7347 | 0.8923 | 0.19626 |
| cnn | wall | 1 | 10230/10230 | 190.0 | 6080 | 6.08 | 103.5 | 0.433 | 0.11296 | 0.17066 | 0.7120 | 0.7347 | 0.8771 | 0.19972 |
| gat | steps_exposure | 2 | 14150/14150 | 240.0 | 7680 | 16.74 | 210.9 | 0.236 | 0.11224 | 0.16070 | 0.7444 | 0.7347 | 0.8984 | 0.17137 |
| gat | wall | 1 | 14150/14150 | 173.0 | 5536 | 6.00 | 50.8 | 0.404 | 0.11286 | 0.16556 | 0.7289 | 0.7347 | 0.8871 | 0.17483 |
| gnn | steps_exposure | 2 | 11942/11942 | 240.0 | 7680 | 23.22 | 172.8 | 0.178 | 0.11365 | 0.16079 | 0.7441 | 0.7347 | 0.8991 | 0.17153 |
| gnn | wall | 1 | 11942/11942 | 181.0 | 5792 | 6.05 | 41.2 | 0.298 | 0.11296 | 0.16599 | 0.7276 | 0.7347 | 0.8850 | 0.18666 |
| gnn_gru | steps_exposure | 2 | 18630/18630 | 240.0 | 7680 | 9.94 | 292.9 | 0.252 | 0.11510 | 0.16515 | 0.7296 | 0.7347 | 0.9044 | 0.18340 |
| gnn_gru | wall | 1 | 18630/18630 | 167.0 | 5344 | 6.01 | 61.5 | 0.422 | 0.11318 | 0.17332 | 0.7030 | 0.7347 | 0.8933 | 0.20726 |
| gnn_transformer | steps_exposure | 2 | 20838/20838 | 240.0 | 7680 | 16.90 | 4299.8 | 0.639 | 0.11383 | 0.16325 | 0.7358 | 0.7347 | 0.9022 | 0.17715 |
| gnn_transformer | wall | 1 | 20838/20838 | 125.0 | 4000 | 6.02 | 556.1 | 0.589 | 0.11171 | 0.17116 | 0.7103 | 0.7347 | 0.8871 | 0.19654 |
| gru | steps_exposure | 2 | 16550/16550 | 240.0 | 7680 | 9.79 | 286.7 | 0.222 | 0.10757 | 0.16070 | 0.7445 | 0.7347 | 0.9021 | 0.18484 |
| gru | wall | 1 | 16550/16550 | 173.0 | 5536 | 6.06 | 61.5 | 0.383 | 0.11630 | 0.16712 | 0.7238 | 0.7347 | 0.8842 | 0.19762 |
| lstm | steps_exposure | 2 | 18662/18662 | 240.0 | 7680 | 9.79 | 293.3 | 0.237 | 0.10952 | 0.16011 | 0.7463 | 0.7347 | 0.9020 | 0.18951 |
| lstm | wall | 1 | 18662/18662 | 167.0 | 5344 | 6.01 | 61.6 | 0.402 | 0.11451 | 0.16568 | 0.7285 | 0.7347 | 0.8781 | 0.18691 |
| mlp | steps_exposure | 2 | 9862/9862 | 240.0 | 7680 | 26.36 | 172.6 | 0.145 | 0.10609 | 0.15968 | 0.7476 | 0.7347 | 0.9031 | 0.18777 |
| mlp | wall | 1 | 9862/9862 | 142.0 | 4544 | 6.07 | 41.0 | 0.280 | 0.10790 | 0.16623 | 0.7267 | 0.7347 | 0.8856 | 0.19331 |
| no_cf | steps_exposure | 2 | 37733/37733 | 240.0 | 7680 | 27.68 | 72.6 | 1.000 | 0.10171 | 0.15207 | 0.7654 | 0.7347 | 0.9115 | 0.13269 |
| no_cf | wall | 1 | 37733/37733 | 90.0 | 2880 | 6.14 | 71.0 | 0.903 | 0.12673 | 0.17920 | 0.6824 | 0.7347 | 0.8634 | 0.18766 |
| no_cross | steps_exposure | 2 | 33542/33542 | 240.0 | 7680 | 25.69 | 72.1 | 1.145 | 0.08320 | 0.12468 | 0.8457 | 0.7350 | 0.9275 | 0.08051 |
| no_cross | wall | 1 | 33542/33542 | 101.0 | 3232 | 6.11 | 71.0 | 0.706 | 0.12494 | 0.18534 | 0.6603 | 0.6937 | 0.8495 | 0.16751 |
| no_graph_attention | steps_exposure | 2 | 33478/33478 | 240.0 | 7680 | 26.62 | 64.3 | 1.154 | 0.09641 | 0.14799 | 0.7760 | 0.7347 | 0.9062 | 0.13595 |
| no_graph_attention | wall | 1 | 33478/33478 | 85.0 | 2720 | 6.02 | 65.0 | 0.813 | 0.15624 | 0.19862 | 0.6099 | 0.7347 | 0.8610 | 0.20147 |
| no_gru | steps_exposure | 2 | 31430/31430 | 240.0 | 7680 | 25.94 | 60.1 | 1.223 | 0.09196 | 0.13679 | 0.8145 | 0.7360 | 0.9277 | 0.07635 |
| no_gru | wall | 1 | 31430/31430 | 94.0 | 3008 | 6.01 | 58.1 | 0.831 | 0.12359 | 0.17210 | 0.7071 | 0.7347 | 0.8980 | 0.17357 |
| no_transformer | steps_exposure | 2 | 29222/29222 | 240.0 | 7680 | 24.55 | 68.2 | 1.185 | 0.07798 | 0.12150 | 0.8539 | 0.7344 | 0.9308 | 0.07286 |
| no_transformer | wall | 1 | 29222/29222 | 103.0 | 3296 | 6.01 | 67.4 | 0.771 | 0.12561 | 0.19017 | 0.6424 | 0.7347 | 0.8786 | 0.14158 |
| qsgt | steps_exposure | 2 | 37766/37766 | 240.0 | 7680 | 27.44 | 68.3 | 1.244 | 0.09112 | 0.13414 | 0.8213 | 0.7350 | 0.9241 | 0.08516 |
| qsgt | wall | 1 | 37766/37766 | 94.0 | 3008 | 6.13 | 69.7 | 0.894 | 0.12789 | 0.18059 | 0.6775 | 0.7347 | 0.8662 | 0.16503 |
| qsgt_adversarial | steps_exposure | 2 | 37766/37766 | 240.0 | 7680 | 25.73 | 69.0 | 1.298 | 0.08901 | 0.13461 | 0.8208 | 0.7353 | 0.9208 | 0.09675 |
| qsgt_adversarial | wall | 1 | 37766/37766 | 78.0 | 2496 | 6.13 | 70.2 | 0.824 | 0.12571 | 0.17644 | 0.6922 | 0.7347 | 0.8831 | 0.14148 |
| qsgt_robust | steps_exposure | 2 | 37766/37766 | 240.0 | 7680 | 26.95 | 68.5 | 1.251 | 0.08954 | 0.13443 | 0.8213 | 0.7347 | 0.9205 | 0.09200 |
| qsgt_robust | wall | 1 | 37766/37766 | 77.0 | 2464 | 6.01 | 70.1 | 0.880 | 0.11922 | 0.17078 | 0.7116 | 0.7347 | 0.8845 | 0.14997 |
| single_task | steps_exposure | 2 | 37766/37766 | 240.0 | 7680 | 17.86 | 69.3 | 0.920 | 0.08660 | 0.12534 | 0.8443 | 0.5202 | 0.9355 | 0.07706 |
| single_task | wall | 1 | 37766/37766 | 97.0 | 3104 | 6.06 | 71.0 | 0.870 | 0.13528 | 0.18118 | 0.6754 | 0.5589 | 0.8619 | 0.17349 |
| transformer | steps_exposure | 2 | 18758/18758 | 240.0 | 7680 | 11.46 | 4324.9 | 0.450 | 0.11537 | 0.16136 | 0.7424 | 0.7347 | 0.9001 | 0.18108 |
| transformer | wall | 1 | 18758/18758 | 133.0 | 4256 | 6.10 | 556.9 | 0.573 | 0.11859 | 0.17561 | 0.6950 | 0.7347 | 0.8717 | 0.20807 |

The existing static analytical estimator used the same 1,656 candidate labels. Its MAE was 0.10339, RMSE 0.18917, Spearman 0.8921, paired rank accuracy 0.7349, and lower-tail MAE 0.22743. It predicts one value per circuit and scenario and uses zero new exact calls.

Wall comparisons use the post-profiling vectorized feature builder and microbatching. The earliest fixed-step timings use the initial feature builder; compare their equal-exposure quality separately. Forward time is synchronized CUDA inference per parent or candidate row, with inputs already on device. Model fitting used fresh initializations. Checkpoint selection used development MAE without locked cases. Each run's JSON retains component losses, the validation trace, and device-memory measurements.

## VI–VII. Adverse refinement and risk correction

The alternating routine completed 96 optimization updates and used 392 exact calls. Candidate and noise selections used training roots only. Risk calibration and repeated evaluation used 3,584 exact calls.

| Development trace | Rule | MSE vs reference | Variance | Mean error | Coverage vs estimated target |
|---|---|---:|---:|---:|---:|
| ghz | exact | 0.000179 | 0.000179 | +0.002824 | 0.500 |
| ghz | adaptive | 0.000181 | 0.000180 | +0.002917 | 0.500 |
| ghz | unpaired | 0.000176 | 0.000175 | +0.002958 | 0.500 |
| ghz | surrogate | 0.000120 | 0.000120 | +0.002170 | 0.708 |
| ghz | unit_residual | 0.000709 | 0.000728 | +0.003329 | 0.667 |
| ghz | calibrated_fixed | 0.000261 | 0.000260 | +0.003481 | 0.333 |
| qaoa | exact | 0.000484 | 0.000423 | -0.008849 | 0.917 |
| qaoa | adaptive | 0.001333 | 0.001139 | -0.015523 | 0.917 |
| qaoa | unpaired | 0.002043 | 0.001845 | -0.016591 | 0.917 |
| qaoa | surrogate | 0.000835 | 0.000167 | +0.025982 | 0.292 |
| qaoa | unit_residual | 0.003012 | 0.003142 | +0.001249 | 0.583 |
| qaoa | calibrated_fixed | 0.003049 | 0.003181 | -0.000417 | 0.625 |

ghz calibrated allocation: 10 high, 8 independent cheap, coefficient -0.0214. Mean observed call-loop time was 0.0541 s for the adaptive rule and 0.0323 s for exact. Both methods used the same leading field seeds and started with an empty field cache.
qaoa calibrated allocation: 26 high, 72 independent cheap, coefficient 1.1281. Mean observed call-loop time was 0.0830 s for the adaptive rule and 0.0739 s for exact. Both methods used the same leading field seeds and started with an empty field cache.

The low-level quantum comparison used 72 coherent histories and 32 Pauli paths per history. Conditional mean error: -0.00971; empirical tail discrepancy: +0.00475. A trajectory mean is unbiased per field, but a nonlinear tail score of a finite trajectory average is not guaranteed unbiased.
Threshold estimation used independent reference fields. Candidate and scenario selection use extrema of noisy scores and can introduce selection bias. The confirmatory evaluation independently scores the selected circuits on new histories across the declared scenarios.

## VIII–XIII. Compiler, benchmarks, scaling and locked study

| Baseline | Raw-start CVaR | Qiskit-start CVaR |
|---|---:|---:|
| A_mean | 0.130138 | 0.132194 |
| A_no_correction | 0.129198 | 0.132194 |
| A_robust_data | 0.129226 | 0.132194 |
| A_unpaired | 0.080749 | 0.132194 |
| B00_original | 0.082147 | 0.082147 |
| B01_qiskit | 0.132194 | 0.132194 |
| B02_robust_greedy | 0.082233 | 0.132194 |
| B03_conventional | 0.082147 | 0.132194 |
| B04_robust_rl | 0.127440 | 0.132194 |
| B05_v1 | 0.104292 | 0.132194 |
| B06_v2 | 0.127440 | 0.132194 |
| B07_mlp | 0.095951 | 0.132194 |
| B08_gnn | 0.095921 | 0.132194 |
| B09_transformer | 0.096868 | 0.132194 |
| B10_qsgt | 0.129702 | 0.132194 |
| B11_corrected | 0.080749 | 0.132194 |
| B12_adverse | 0.104620 | 0.132194 |
| B13_full | 0.080749 | 0.132194 |
| B14_exact_beam | 0.082233 | 0.132194 |
| B15_v3_validation | 0.081278 | 0.132194 |

| Raw-start method | Mean online seconds with preparation | Candidates admitted | Selection calls | Discarded calls |
|---|---:|---:|---:|---:|
| A_mean | 0.6711 | 47 | 0 | 0 |
| A_no_correction | 0.6628 | 47 | 0 | 0 |
| A_robust_data | 0.6071 | 47 | 0 | 0 |
| A_unpaired | 0.9537 | 9 | 228 | 66 |
| B00_original | 0.0000 | — | 0 | — |
| B01_qiskit | 0.0256 | — | 0 | — |
| B02_robust_greedy | 1.0166 | 7 | 264 | 96 |
| B03_conventional | 0.1654 | — | 0 | — |
| B04_robust_rl | 0.0029 | — | 0 | — |
| B05_v1 | 0.0003 | — | 0 | — |
| B06_v2 | 0.0003 | — | 0 | — |
| B07_mlp | 0.5165 | 47 | 0 | 0 |
| B08_gnn | 0.5157 | 47 | 0 | 0 |
| B09_transformer | 0.5381 | 47 | 0 | 0 |
| B10_qsgt | 0.5951 | 47 | 0 | 0 |
| B11_corrected | 0.9946 | 9 | 240 | 78 |
| B12_adverse | 0.7447 | 41 | 0 | 0 |
| B13_full | 1.0896 | 3 | 224 | 128 |
| B14_exact_beam | 1.0717 | 9 | 328 | 112 |
| B15_v3_validation | 1.7767 | 6 | 336 | 192 |

Full-QSGT minus exact-beam CVaR was -0.001484 (paired 95% interval [-0.004197, +0.000000]). The paired online cost ratio was 1.037 (95% interval [1.004, 1.072]).
The superiority threshold is +0.01. The efficiency condition needs a lower CVaR bound above −0.01 and an upper cost bound below 0.80. At this scale the tail sample size limits generalization.

Preregistered superiority criterion: not met. Preregistered efficiency with noninferiority: not met. Across both starts, observed selection and evaluation used 3,078 and 10,344 reference calls. The locked run took 442.9 s and peaked at 1533.5 MiB CPU working set.

The 10–16-qubit local CNOT experiment used conditional fidelity means. It has no large-width confirmation of lower-tail fidelity. Calibration and circuit optimization overhead are included in the records; offline neural training is reported separately.

- 10 qubits: 2048 statevector paths, paired mean delta +0.12568, SE 0.14264.
- 12 qubits: 2048 statevector paths, paired mean delta -0.00777, SE 0.10087.
- 16 qubits: 288 statevector paths, paired mean delta -0.21606, SE 0.14644.

## XIV–XV. Figures, reproducibility and publication

The figure atlas uses archived benchmarks and a replay of checkpoint attention. The capsule manuscript and Overleaf source accompany the research archive. The original study and V3 validation tags remain separate. See the traceability matrix for pending venue, broader baselines, and nonunitary and hardware scope.
