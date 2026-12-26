# Sealed fixed-threshold risk transfer study

This confirmatory sub-study is confined to estimator accuracy per unit cost.
It does not test the complete advanced compiler, neural topology transfer,
adversarial training or wide-circuit tail optimization. It separates the
estimator question from candidate and scenario optimization.

Use exactly the circuits, field namespaces, fixed scenario, alpha, sample
counts, checkpoint, inner trajectory count, coefficients and resampling seed
in `configs/advanced_risk_locked.json`. Candidate roots must be unitary-
disjoint from the listed historical experiments and advanced development
roots. Thresholds are separately estimated per root from the declared
128 independent fields, with sample counts and threshold rule fixed. The
L1 checkpoint remains frozen. Counts and coefficients are carried forward
by width from the GHZ and QAOA development probes. Record exact simulations
without adaptive substitution. The two-level development rule fell back to
exact at both widths and is the same comparator in this transfer study.

Primary endpoint is the geometric mean, across six circuit roots, of
`(three-level MSE × mean online seconds) / (exact MSE × mean online seconds)`.
MSE uses the 24 repeated estimates against each root's separate exact
768-field reference value at fixed threshold. Include reference uncertainty by
resampling the exact reference fields independently of the paired repetitions.
Resample paired repetitions within roots and roots within width. Use the
percentile 95% interval from 12,000 replicates. Meaningful efficiency
requires the upper bound below 0.80. No retuning is allowed on this cohort.

Report a prespecified exploratory family of two-sided sign-flip comparisons
against cost-error equality for optimized and unit-coefficient correction,
adjusted by Holm. The sign-flip interpretation requires exchangeable cluster
signs under the null. Report unadjusted effect intervals, observed timing and
reference-adjusted coverage as descriptive evidence. Do not infer exact
nominal coverage or general device improvement from a six-root trial.
