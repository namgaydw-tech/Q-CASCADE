# Phase 05 — Distributionally robust policy optimization

## Implementation

Train a masked score-function policy on terminal lower-tail utility using prior-batch scenario quantiles and the prior-batch lowest-CVaR scenario. Subtract detached no-op continuation utility for the attribution variant.

## Results

Four methods and three seeds yielded 12 checkpoints, each using 288 noisy evolutions. Paired versus robust-control averaged CVaR was 0.096686 versus 0.097380 on shifted pilot noise. The fixed-threshold baseline cancellation identity passed a finite-difference check.

## Acceptance and next work

PARTIAL. Small quantile batches, lagged scenario selection and fewer factual rollouts in the paired arm limit interpretation. Larger batches and controls matched by factual rollout and total cost remain pending.
