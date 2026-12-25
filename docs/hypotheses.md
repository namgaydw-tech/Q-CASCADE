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

A confidence interval that includes zero is inconclusive about the sign.
An upper bound below 0.01 rules out the predeclared meaningful improvement
at the selected coverage level. A lower bound above 0.01 supports H1 at that
coverage level. The exploratory pilot protocol is frozen separately from the
future confirmatory protocol.

