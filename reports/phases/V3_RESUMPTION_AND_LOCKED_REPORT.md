# V3 resumption and locked evidence

## Interruption point

The branch was at 45517f08015abfbefb87ea6f6893e36433960531. The original pilot
had completed and written its manifest, dataset, predictions and three models.
The working tree contained the unpublished pilot and the draft locked
runner, protocol and configuration. The locked output directory did not
exist. The manifest was checked, the pilot was committed as written,
and the existing runner was frozen at
f6eaea59abf1d8c65819088ae5f3da0bd843996f before generating locked circuits.
The prior public research-v2 tag still identifies
46b958e73cec69b84b146d6ad286ba272e4751d4.

## Data and representations

The original pilot generated 2,880 exact labels over 18 training, 6 development
and 8 exploratory test roots, with descendants grouped by root. Across all its
data, risk and search stages it executed 5,552 batched exact evolutions and
two separate scalar references for trajectory scaling. No V2 locked outputs
were used as training labels. See the [archived-data audit](../../docs/v3_data_audit.md).
The QSGT development experiment reuses the pilot and reserves the locked
V3 comparison as a separate experiment. Typed graph relations model directed
gate predecessors, gate/qubit incidence and physical qubit covariance and
coupling. The physical-time branch uses field amplitude and activity
summaries at each tick. The stochastic fields remain synthetic observables.

## Estimator and locked comparison

Under fixed independent calibration, the paired residual and independent
surrogate mean cancel the surrogate expectation exactly. Finite threshold
estimation, scenario minimization and winner selection are separate sources
of error. Unit-coefficient and fitted-coefficient pilot estimators had MSE
0.007369 and 0.005809, respectively, versus 0.004877 for exact-only, relative
to a 512-draw reference with standard error 0.00959. This single-circuit
diagnostic did not show a variance or cost benefit. The surrogate-only
reference discrepancy should not be read as its true population bias.

Nine separate 5–6-qubit roots entered the frozen compiler study. The primary
comparison had a 250 ms common online scoring deadline and shared verified
candidate preparation. Include all selection calls, including work finishing
after the deadline, and score final circuits on fresh common fields.

| Raw starting circuit | Mean worst-scenario lower-10% CVaR |
|---|---:|
| Original | 0.097058 |
| Qiskit level 3 | 0.108026 |
| Robust greedy | 0.101439 |
| Robust RL | 0.098076 |
| V1 all-step | 0.099473 |
| V2 adaptive | 0.098076 |
| Surrogate-only | 0.101053 |
| Exact beam | 0.101439 |
| Multifidelity V3 | 0.099914 |

The difference against exact beam was −0.001526, paired 95% interval
[−0.003780, +0.000025]. For these nine circuits, it was inside the frozen
±0.01 descriptive quality margin. The scoring-plus-preparation geometric
cost ratio was 1.016 (paired 95% interval 0.878–1.158). It did not meet the
prespecified 20% time saving. With Qiskit level-3 initialization, all rewrite
methods had the same mean CVaR to numerical tolerance. Offline policy and
surrogate training costs were excluded from the online scoring deadline.
The study used 55,874 exact calls across its selection, evaluation and
administrative warm-up. The measured deadline admission depends on the host
and concurrent work. No reported significance or hardware result is inferred
from the small synthetic experiment.
