# Phase 11 — Ablation

## Implementation

Compare paired counterfactual credit with robust RL under identical total training simulator costs. Use three training seeds and fixed evaluation histories.

## Results

Average worst-scenario CVaR across the five OOD circuits was 0.023690 for paired and 0.028480 for robust control. The largest family-instance difference came from the Bell-pair circuit at −0.024250 across seeds.

## Acceptance and next work

PARTIAL. Credit allocation changes the factual rollout count. A separate ablation needs to hold the factual rollout count constant. Full module ablations remain pending.
