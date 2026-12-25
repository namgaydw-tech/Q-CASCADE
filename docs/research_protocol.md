# Versioned research protocol v0.1

## Primary question

Does paired counterfactual credit improve worst-scenario lower-tail fidelity over
a budget-matched robust RL compiler without that credit on sealed circuits and
unseen synthetic noise scenarios?

## Primary endpoint

Circuit-level difference in worst-scenario lower-tail CVaR at a predeclared
\(\alpha\), initially 0.10. The minimum meaningful absolute improvement is 0.01;
this threshold must be frozen before confirmatory evaluation and must not be
changed in response to pilot results.

## Pilot and confirmatory separation

Pilot work validates noise statistics, equivalence, resource limits, and effect
variance. Confirmatory circuits and noise seeds remain sealed until the
implementation, baseline budgets, hypotheses, sample sizes, stopping rule, and
analysis code are frozen. Generated variants and permutations are grouped by
progenitor to prevent leakage.

## Planned analysis

Use paired, circuit-level bootstrap intervals and paired tests. Resampling is at
the circuit/progenitor level, not individual correlated simulator shots. Apply
Holm correction within each declared hypothesis family and report standardized
and raw effect sizes, confidence intervals, and negative results.

## Stop gates

Do not begin confirmatory testing if noise validation, semantic equivalence,
dataset isolation, estimator consistency, or budget comparability fails.

## Frozen initial pilot protocol v0.2

Use the versioned quantum pilot configuration exactly as committed. Use
instance-generator seeds 102 and 220 for training and pilot evaluation,
respectively. These circuits share family templates and therefore provide a
development check only. Run every configured training seed for eight updates,
using two scenarios for training and a third for pilot evaluation. Score
12 training runs under identical budgets of 288 noisy evolutions per run.
Use state fidelity against the ideal zero-input output, and count each noisy
density-matrix evolution. Evaluate attribution over 256 replicates per
circuit, horizon and sampling condition. Select final checkpoints by fixed
iteration and report results for every seed. No confirmatory sample size can
be fixed until the pilot estimates variability and the sealed corpus exists.

## Policy gradient

For a fixed scenario and threshold, the utility is
`g(F) = -max(eta - F, 0) / alpha`. Apply the score-function gradient
to terminal utility. A no-op reference action and freshly sampled continuation
produce a baseline in the same utility units. Conditional on state and
exogenous field, the reference is independent of the sampled factual action.
The reference is detached. Consequently its expected score term is zero under
the stated sampling assumptions. Thresholds and the active worst scenario
are chosen from the preceding batch. This alternating, lagged approximation
does not establish convergence or unbiasedness for the composite min-CVaR
objective at finite sample size. Pilot stopping is fixed; results do not feed
back into configuration within the run.

