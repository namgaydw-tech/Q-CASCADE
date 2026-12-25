# Budget-adaptive counterfactual credit

At a fixed scenario and threshold, use terminal utility
`G(F) = -max(eta - F, 0) / alpha`. The update averages
`score_t * (G(F) - indicator_t * G(F_noop_t))` over factual rollouts.
Draw reference slots before any actions. In a chosen slot, force no-op and
independently sample subsequent actions. Reuse the exogenous field for the
paired arm. Conditional on pre-action history, the field, the slot, and
reference randomness, the baseline is constant across the factual action.
The conditional mean score is zero, so the detached baseline has zero mean
gradient contribution. A gate dependent on the sampled action generally
breaks this result. Inverse inclusion weighting can restore it with positive
propensities and an action-independent reference. The implemented gate is
pre-action and requires no importance weights.

Threshold and active scenario lag one batch. Finite tails and changes in policy
can still degrade the approximation to the composite min-CVaR objective.
Paired reduction of fidelity variance gives no guarantee for score-weighted
tail gradients.

The adaptive arm uses 20% references overall under equal total budgets.
A separate calibration bank estimates first-decision gradient trace covariance
at threshold 0.5. Allocate 30% to the scenario with greater absolute paired
variance reduction and 10% to the other. Fixed 20% ablates the redistribution.
Run separate equal-factual diagnostics. Count both requested and actual calls.

Control variates and adaptive simulation allocation have precedents in
[factorized policy-gradient baselines](https://arxiv.org/abs/1803.07246)
and [instance-level REINFORCE sampling](https://arxiv.org/abs/2511.22177).
The proposed contribution concerns their application to equivalence-preserving
rewriting and physical-time noise. Publication priority remains unverified.

## Locked limited confirmatory comparison

Use the adaptive rule and development-chosen scenario split, with the committed
development rounds, MLP and per-scenario budget. Train raw-initialized V2,
zero-reference robust control and all-step V1 with the three new configured
seeds before materializing holdout circuits. Evaluate duplicate training
requests in every arm so actual training budgets match. Evaluation uses the
same batched simulator and common noise seeds for every method. Qiskit and
robust greedy are secondary comparisons, with greedy online calls reported
separately.

Generate 12 previously unmaterialized five-qubit instances, four in each of
three families. Append seeded single-qubit rotations to distinguish instances.
Reject accidental equivalences up to global phase and archive QASM hashes.
The primary estimand is the mean circuit-level V2-minus-control difference
in worst-scenario lower-10% CVaR. Average within each circuit over training
seeds after taking the minimum over scenarios. Report a percentile paired
95% bootstrap interval resampling circuits within each family, conditional on
the family mix and training seeds. Use the predeclared +0.01 meaningful effect.
Secondary contrasts are descriptive. Run once after freezing code and
configuration. Preserve the outcome regardless of sign.
