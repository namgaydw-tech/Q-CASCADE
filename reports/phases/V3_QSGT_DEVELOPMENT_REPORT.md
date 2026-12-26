# V3 QSGT, CUDA, trajectory and physical stress validation

## Graphs and training

QSGT has two typed graph-message layers, one four-head attention layer over
the physical execution grid and a learned fusion gate. It has 12,530
trainable parameters. The ablations zero field observations or typed edges
while preserving parameter count. The study reused 1,296 archived training
labels and 1,152 archived exploratory evaluation labels. It made no new
labeling simulations. Each architecture was trained with three seeds and
approximately 3.5 CPU seconds per seed. Final updates can cross the cutoff
by one step. Metrics average the three seeds on previously examined roots.

| Model | MAE | RMSE | Tail MAE | Within-root tail rank | Mean updates |
|---|---:|---:|---:|---:|---:|
| MLP | 0.07651 | 0.12726 | 0.09240 | 0.46651 | 671.3 |
| GNN | 0.07632 | 0.12269 | 0.09730 | 0.34300 | 252.7 |
| GRU | 0.13125 | 0.17047 | 0.20467 | 0.13113 | 124.3 |
| Transformer | 0.12432 | 0.17140 | 0.15165 | 0.46651 | 109.3 |
| QSGT | 0.13294 | 0.17611 | 0.16432 | −0.13337 | 88.7 |
| QSGT without field | 0.15153 | 0.19503 | 0.27183 | −0.13896 | 86.7 |
| QSGT without graph edges | 0.15105 | 0.18607 | 0.18422 | 0.08667 | 85.3 |

QSGT's two ablations worsened MAE, while its rank did not improve consistently
and both smaller models outperformed it under the same compute allowance.
Average QSGT conditional quantile coverage was 0.08854. All quantiles and
per-seed predictions are archived. The full development process took 112.20 s
and peaked at 459.56 MiB. The QSGT model is a development result. The locked
compiler study evaluated the original spatiotemporal GNN that was frozen
before the QSGT runs.

## Physically constrained adverse scenarios

Each arm used 336 exact evolutions to rank bounded physical scenarios and
256 to evaluate the nominal and selected scenarios on fresh fields.
Projected coordinate search versus equal-call random search gave:

| Development root | Nominal CVaR | Projected stress CVaR | Random stress CVaR |
|---|---:|---:|---:|
| 0 | 0.08527 | 0.07124 | 0.07413 |
| 2 | 0.13699 | 0.04193 | 0.04733 |
| 4 | 0.01398 | 0.00492 | 0.00541 |

The archived search took 0.33–6.30 s per circuit and arm. Scenario families
preserve CPTP evolution and positive-semidefinite spatial covariance.
The three selected stress cases show sensitivity, with no conclusion of
global optimality or transfer to physical hardware. The stress study used
3,552 exact calls, counting each arm's nominal verification separately.

## Trajectory validation

The new check used 6,352 Pauli trajectory draws and three dense reference
calls. Against density matrices, the five-qubit GHZ, five-qubit random and
eight-qubit GHZ means differed by 0.000890, 0.013738 and 0.010210, respectively.
All fell inside the simultaneous 99% Hoeffding radius. For ten, twelve and
sixteen qubits, statevector-only timing was 0.051 s, 0.273 s and 1.586 s,
respectively, with 96, 96 and 16 draws. The validation process peaked at
369.67 MiB. These upper-width runs profile conditional fidelity means and
lack dense validation. They do not yield lower-tail fidelity estimates.

## CUDA and publication scope

PyTorch 2.9.1+cu128 successfully executed CUDA 12.8 kernels and 20
backpropagation/optimizer steps on the RTX 4050 Laptop GPU, SM 8.9.
The smoke loss decreased from 1.036424 to 0.938951 with 18.17 MiB peak
tensor allocation. The model and simulator comparisons used CPU.
Package installation instructions and exact replay commands are in
[V3 reproducibility](../../docs/v3_reproduction.md).

The V3 archives account for 64,983 exact evaluations: 5,552 pilot batched
calls, two pilot scalar references, 55,874 locked calls, 3,552 adverse-scenario
calls, and three trajectory references. Count statevector draws separately.
There are 24 verified V3 surrogate checkpoints. The V3 validation branch is
ready for public verification as a research continuation. QSGT transfer
to a new sealed corpus and venue-specific submission validation remain open.
The separate [V3 research manuscript](../../manuscript/v3/main.pdf) and
[Overleaf source](../../manuscript/v3/overleaf_v3.zip) retain the negative results.
