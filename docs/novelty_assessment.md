# Novelty assessment

## Confirmed prior work

- RL and graph representations for semantics-preserving quantum rewrites:
  Quarl.
- Fidelity/noise-aware RL mapping and routing: CARL and the
  Saravanan--Saeed mapper.
- Calibration-aware, crosstalk-aware, and context-aware quantum compilation:
  Murali et al. and Seif et al.
- Noise-adaptive circuit/mapping co-search: QuantumNAS.
- Distributionally robust optimization under shifted quantum noise: He et al.
- CVaR objectives in variational quantum optimization: Barkoutsos et al.
- Difference-reward/counterfactual policy-gradient credit: Castellini et al.

## Partial methodological overlap

The component methods are not individually new. CARL overlaps strongly with the
hardware/noise-aware RL goal; Quarl overlaps with rewrite actions and graph
encoding; Seif et al. overlap with spatiotemporal instruction context; He et al.
overlap with distributional robustness; and difference rewards overlap with
counterfactual credit.

## Inferred research gap

Within the focused records reviewed, no single verified study jointly applies:
(1) dynamically masked semantics-preserving rewrites, (2) a validated
physical-time spatial/temporal correlated-noise generator, (3) common-random-
number paired terminal rewrite attribution, and (4) direct worst-scenario
lower-tail CVaR policy optimization. This inference may change after systematic
full-text screening.

## Proposed contribution, subject to falsification

Q-CASCADE proposes to integrate these elements and test whether paired
counterfactual credit adds measurable value over a budget-matched robust RL
compiler. The contribution is only defensible if semantic/noise validity tests
pass and confirmatory ablations show an effect. If the counterfactual module has
no benefit, it must be reported as a negative result and the framework reduced.

## Claims prohibited at this stage

- “world first” or equivalent priority claims;
- superior fidelity, robustness, sample efficiency, or generalization;
- unbiased policy-gradient credit without an action-independence proof;
- hardware validity from synthetic-noise experiments.

