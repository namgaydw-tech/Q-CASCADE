# V4 computational validation

Sealed warm QSGT minus structural CVaR was **+0.000000** with 95% paired interval **[+0.000000, +0.000000]** across 8 roots in 4 families. The superiority criterion was **unmet**.

## Serving and workload

| Mode | Requests | Startup s | First online forward s | p50 s | p90 s | p95 s | p99 s | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cold_cpu | 6 | 7.370 | 0.81885 | 0.84314 | 0.86725 | 0.87517 | 0.88151 | 325.3 |
| persistent_cpu | 24 | 7.207 | 0.86974 | 0.03298 | 0.04177 | 0.04231 | 0.69514 | 326.9 |
| prewarm_cpu | 24 | 8.445 | 0.02282 | 0.03091 | 0.04077 | 0.04130 | 0.04398 | 326.5 |
| batch_cpu | 24 | 7.420 | 0.00672 | 0.02417 | 0.02894 | 0.03161 | 0.03424 | 327.8 |
| batch_cache_cpu | 24 | 8.476 | 0.00637 | 0.01084 | 0.02580 | 0.02720 | 0.02788 | 327.8 |

Persistent quantiles exclude startup and teardown. Cold deployment total includes both.
Amortized projections and per-stage CPU, wall and checkpoint timing are in the audited evidence JSON.
Serving inputs are repeated archived requests. Unique requests in the sealed compiler receive no feature-cache credit.

## Sealed compiler

| Arm | CVaR | Mean | Median | Worst mean | Gates | Depth | Two-qubit | Ticks | Wall s | CPU s | Changed | Expired |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| original | 0.21586 | 0.40587 | 0.41661 | 0.35596 | 37.500 | 28.750 | 14.750 | 82.500 | 0.025 | 0.025 | 0 | 0 |
| qiskit_1 | 0.21096 | 0.40530 | 0.41376 | 0.35077 | 35.375 | 27.250 | 14.750 | 81.000 | 0.024 | 0.021 | 0 | 0 |
| qiskit_2 | 0.21390 | 0.43446 | 0.44390 | 0.37577 | 32.375 | 24.625 | 13.000 | 71.625 | 0.031 | 0.037 | 0 | 0 |
| qiskit_3 | 0.21390 | 0.43446 | 0.44390 | 0.37577 | 32.375 | 24.625 | 13.000 | 71.625 | 0.026 | 0.049 | 0 | 0 |
| structural | 0.21390 | 0.43446 | 0.44390 | 0.37577 | 32.375 | 24.625 | 13.000 | 71.625 | 0.406 | 0.373 | 0 | 4 |
| random | 0.21390 | 0.43446 | 0.44390 | 0.37577 | 32.375 | 24.625 | 13.000 | 71.625 | 0.409 | 0.393 | 0 | 4 |
| noise_proxy | 0.21390 | 0.43446 | 0.44390 | 0.37577 | 32.375 | 24.625 | 13.000 | 71.625 | 0.440 | 0.424 | 0 | 3 |
| v3_cold | 0.21390 | 0.43446 | 0.44390 | 0.37577 | 32.375 | 24.625 | 13.000 | 71.625 | 0.457 | 0.400 | 0 | 5 |
| v4_warm | 0.21390 | 0.43446 | 0.44390 | 0.37577 | 32.375 | 24.625 | 13.000 | 71.625 | 0.443 | 0.426 | 0 | 4 |
| v4_fixed | 0.21390 | 0.43446 | 0.44390 | 0.37577 | 32.375 | 24.625 | 13.000 | 71.625 | 0.405 | 0.389 | 0 | 4 |
| compact | 0.21390 | 0.43446 | 0.44390 | 0.37577 | 32.375 | 24.625 | 13.000 | 71.625 | 0.444 | 0.438 | 0 | 4 |

Held-out exact evolutions: 672. Completed online atoms: 106 out of 129 received start events.

Prespecified secondary Holm p-values: v4_warm/v4_fixed = 1.0000, v4_warm/v3_cold = 1.0000, compact/structural = 1.0000, v4_warm/qiskit_3 = 1.0000.

## Separate development budget sensitivity

| Contract / arm | Mean actual wall s | Exact atoms | Completed candidates | Admitted |
|---|---:|---:|---:|---:|
| wall-0.25/structural | 0.131 | 3 | 0 | 0 |
| wall-0.25/v4_warm | 0.134 | 2 | 0 | 0 |
| wall-0.50/structural | 0.175 | 4 | 0 | 0 |
| wall-0.50/v4_warm | 0.201 | 4 | 0 | 0 |
| wall-1.00/structural | 0.423 | 8 | 1 | 0 |
| wall-1.00/v4_warm | 0.409 | 8 | 1 | 0 |
| wall-2.00/structural | 0.402 | 8 | 1 | 0 |
| wall-2.00/v4_warm | 0.477 | 8 | 1 | 0 |
| wall-5.00/structural | 0.423 | 8 | 1 | 0 |
| wall-5.00/v4_warm | 0.402 | 8 | 1 | 0 |
| fixed-calls/structural | 0.388 | 8 | 1 | 0 |
| fixed-calls/v4_warm | 0.405 | 8 | 1 | 0 |

The fixed-call contract is a common cap. A method may use fewer calls. The development roots are separate from the sealed cohort.

## Lightweight rankers and topology

| Study | Model | CVaR MAE | CVaR RMSE | Spearman | Kendall | Top-1 recall | Regret |
|---|---|---:|---:|---:|---:|---:|---:|
| rankers | mlp_regression | 0.25305 | 0.26260 | 0.69444 | 0.66667 | 0.83333 | 0.00280 |
| rankers | mlp_paired | 0.25303 | 0.26265 | 0.69444 | 0.66667 | 0.83333 | 0.00280 |
| rankers | gnn_paired | 0.27825 | 0.32733 | 0.02778 | 0.00000 | 0.33333 | 0.01280 |
| rankers | sage_paired | 0.26515 | 0.30094 | -0.22222 | -0.22222 | 0.16667 | 0.01505 |
| rankers | gat_paired | 0.37465 | 0.42993 | 0.02778 | 0.00000 | 0.33333 | 0.01280 |
| rankers | structural | — | — | 0.93301 | 0.90825 | 1.00000 | 0.00000 |
| rankers | boosted | 0.20247 | 0.24528 | — | — | 0.00000 | 0.01920 |
| rankers | hybrid | — | — | 0.83333 | 0.77778 | 1.00000 | 0.00000 |
| topology | masked | 0.78937 | 0.81302 | -0.33333 | -0.33333 | 0.33333 | 0.00078 |
| topology | explicit | 0.74389 | 0.75998 | -0.33333 | -0.33333 | 0.33333 | 0.00078 |
| topology | learned | 0.75947 | 0.78006 | -0.33333 | -0.33333 | 0.33333 | 0.00078 |
| topology | edge_conditioned | 0.71785 | 0.73120 | -0.33333 | -0.33333 | 0.33333 | 0.00078 |
| topology | profile | 0.72008 | 0.73244 | -0.33333 | -0.33333 | 0.33333 | 0.00078 |
| topology | combined | 0.65056 | 0.65633 | -0.33333 | -0.33333 | 0.33333 | 0.00131 |

Dataset counts: rankers train = 24 roots / 5184 labels, rankers heldout = 2 roots / 360 labels, topology train = 6 roots / 288 labels, topology heldout = 4 roots / 256 labels.

## Wide simulations

| Width | Histories | Inner draws per arm/history | Cap s | Measured s | Accepted levels |
|---:|---:|---:|---:|---:|---|
| 4 | 200 | 96 | 12 | 2.010 | none |
| 6 | 200 | 64 | 18 | 3.264 | none |
| 8 | 200 | 40 | 20 | 6.336 | none |
| 10 | 200 | 24 | 30 | 14.551 | none |
| 12 | 101 | 16 | 30 | 30.004 | none |
| 16 | 4 | 12 | 36 | 36.008 | none |

Admitted independent and common-random-number inner draws across full triplets: 139,392.
Effective sample size for tail inference follows the independent outer histories. The exact-reference checks retain finite Monte Carlo error.

## Calibration and dynamics

- Athens historical profile max Aer density difference 3.51e-14.
- Belem historical profile max Aer density difference 3.27e-14.
- Maximum Choi difference from dynamic native translation 1e-15.
- The selective factorial power analysis requires at least 9 roots for this sign-flip resolution. The paired normal approximation uses a variable requirement from 9 to 36 roots.

[Acceptance matrix](../../../docs/V4_ACCEPTANCE_MATRIX.md) · [Audit and reproduction](../../../docs/v4/reproduce.md)
