# Research hypotheses (draft; not preregistered)

- **H1 (primary):** Q-CASCADE improves worst-scenario lower-tail fidelity CVaR
  over robust RL without counterfactual attribution by at least 0.01 on the
  sealed test set.
- **H2:** Common-random-number paired attribution has lower estimator variance
  than independently sampled attribution under equal simulator budgets.
- **H3:** Physical-time noise simulation changes optimization rankings relative
  to gate-index simulation when gate durations and concurrency vary.
- **H4:** Explicit spatial and temporal features improve performance under
  unseen correlated drift relative to a matched independent-noise model.

Falsification occurs when confidence intervals include zero or exclude the
minimum meaningful threshold in the unfavorable direction, as applicable. This
document remains a draft until Phase IX protocol freeze.

