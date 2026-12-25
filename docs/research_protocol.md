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

