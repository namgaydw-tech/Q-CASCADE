# Phase 04 — Counterfactual attribution

## Implementation

A verified cancellation is compared with a no-op at the same physical-time origin. The terminal diagnostic re-enumerates the next cancellation independently on each branch. Training reference branches resample valid policy continuations.

## Results

Across six circuit/horizon comparisons, ratios of paired to independent estimator variance ranged from 0.55 to 1.11 with 256 replicates per condition. Pairing reduced variance in five comparisons. The Phase-family immediate comparison increased variance. Both arms spent two evolutions per replicate.

## Acceptance and next work

PASS for pilot. These are local diagnostic actions. The results do not establish policy-gradient variance reduction or additive attribution. Measure gradient variance under matched factual rollouts next.
