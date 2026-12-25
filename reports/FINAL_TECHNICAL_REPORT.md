# Technical report — exploratory milestone

Project status is PARTIAL. The first protocol and attribution gates passed for
pilot use. The exploratory experiments establish a working CPU pipeline with
19 passing tests, 12 checkpoints and 18,224 counted noisy circuit evolutions.
See the progress record and individual phase reports for outstanding gates.

| Method | Initial mean fidelity | Initial CVaR | OOD worst-scenario CVaR |
|---|---:|---:|---:|
| Original | 0.411350 | 0.086655 | 0.018917 |
| Qiskit level 3 | 0.624653 | 0.133457 | — |
| Mean-reward RL | 0.518305 | 0.123363 | — |
| Robust RL without attribution | 0.458627 | 0.097380 | 0.028480 |
| Q-CASCADE | 0.438271 | 0.096686 | 0.023690 |

The initial table averages three circuit cases and all available training
seeds under one evaluation scenario. The OOD column averages five cases and
three seeds after taking the lower of two scenario-specific CVaRs per output.
The original output uses a single value per case. All tails use alpha 0.10.

Paired simulation reduced estimator variance in five of six diagnostic
comparisons. The robust policy with paired credit underperformed the
budget-matched robust control in both studies. The initial sample cost design
trades factual rollouts for counterfactual continuations, so the contrast
estimates the combined effect of paired attribution and that allocation.
The OOD difference is concentrated in one Bell-pair instance.

Both studies use synthetic scheduled density-matrix noise. Further work
requires a broader corpus, comparisons at matched factual rollout counts,
full ablations, and a sealed confirmatory analysis. The verified QUICK'26 call
was for March 2026. An applicable current official submission template
remains unverified. No conference submission or public release was made.
