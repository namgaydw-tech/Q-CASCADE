# QSGT development and physical stress test

The frozen V3 compiler comparison uses the original spatiotemporal GNN
checkpoint and its pilot-calibrated control coefficient. This architecture
study reuses the eighteen archived training roots and treats the eight
previously examined pilot-test roots as exploratory evaluation. It does
not use any locked V2 or V3 circuit, outcome, or checkpoint for fitting.

Each model receives the same labeled examples and three independent
initialization seeds. Each run has a 3.5-second CPU training allowance.
The final in-flight update is included in measured time. Windows process
time is sampled at finite granularity. Inference timing includes padding
and batching.

MLP pools gate and qubit features. GNN adds typed message passing over
directed gate predecessors, incidence and physical qubit coupling.
GRU and Transformer add physical-time encoders to a pooled circuit
representation. QSGT fuses typed graph messages and masked attention
over physical ticks using a learned gate. Two ablations zero realized
field features or remove graph messages while retaining their weights.
The analysis reports mean prediction error, rank, lower-tail error and
10% quantile pinball loss and empirical coverage. Roots and rewrites
stay grouped. Candidate ranking is evaluated within root and scenario.

The stress test uses development roots only. An optimization candidate
is a bounded displacement in gate depolarization, coherent Z and ZZ
amplitude, OU time constant and spatial correlation. Positive parameters
scale by 1.5 to a power in [-1,1], spatial correlation shifts within
±0.2 and is clipped to [0,1], and gate depolarization stays in [0,1].
The covariance (1−rho)I+rho 11^T is positive semidefinite. Conditional
evolution remains a product of unitaries and CPTP channels.
Projected coordinate search and uniform random search each score 21
scenarios using 16 shared development fields. Evaluate their selected
and nominal scenarios on 128 new fields for each of three circuits.
This is a bounded synthetic stress test, without a physical device
calibration or a claim of a global worst case.

The trajectory validation averages independently drawn Pauli channels
within a fixed coherent-noise history. Its conditional fidelity mean is
unbiased for the density-matrix fidelity. Tail scoring individual Pauli
trajectory fidelities would target a different quantity, so the upper-width
profiles do not report CVaR. Three small-width comparisons use simultaneous
99% Hoeffding bounds. Ten-, twelve- and sixteen-qubit runs profile the
statevector implementation and have no dense reference.
