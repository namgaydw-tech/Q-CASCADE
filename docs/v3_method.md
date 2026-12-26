# Q-CASCADE V3 pilot protocol and estimator

## Prior work

The focused question is whether path-conditioned graph predictions can reduce
the cost of evaluating robust, semantics-preserving quantum rewrites.

| Evidence | Established result | V3 question |
|---|---|---|
| [Quarl, Li et al., 2024](https://doi.org/10.1145/3649831) | Learned equivalent circuit rewriting | Can path-conditioned fidelity guide the choice? |
| [Saravanan and Saeed, 2024](https://doi.org/10.1109/TCAD.2023.3340608) | GNN reliability models for noise-adaptive mapping | Can same-path prediction reduce sampling error in rewrite search? |
| [QuEst, Wang et al., 2022 preprint](https://arxiv.org/abs/2210.16724) | Graph transformer for noisy circuit reliability | Does observed synthetic field information help model individual realizations? |
| [Peherstorfer et al., 2016](https://doi.org/10.1137/15M1046472) | Optimal multifidelity model management and unbiased mean estimation | Is compute allocation useful for fixed-threshold fidelity scores? |
| [Han et al., 2024](https://doi.org/10.1137/23M1584307) | Approximate control variates for distribution estimation | How much correlation survives the quantum fidelity tail transform? |
| [Lee and Lee, 2026 preprint](https://arxiv.org/abs/2608.29222) | Multifidelity tail-region correction for risk-averse design | Does correction help rank semantically valid rewrites under finite scenarios? |

The individual statistical and graph components have precedents. The proposed
contribution is an application and controlled evaluation of paired
fixed-threshold risk scores for equivalent circuits under aligned noise
histories. The focused search and SciSpace comparison table are insufficient
to establish priority.

The expanded audit also recovered [Q-fid](https://doi.org/10.1002/qute.202500022),
Mao, Shresthamali and Kondo's 2025 LSTM-based fidelity predictor, and
[QuFid](https://arxiv.org/abs/2601.14713), Li, Zhao and Yin's 2026
graph-guided adaptive measurement-budget approach. QuEst's evaluated
probability of successful trials uses a circuit/inverse construction.
Q-CASCADE targets conditional state fidelity for a fixed synthetic field.
Q-fid and QuFid establish prior sequence prediction and adaptive budget
purposes. Neither predicts the value of the expanded hybrid on the
prospective equal-budget compiler comparison. The project does not claim
that graph-guided noise modeling or budget allocation is original.

## Variables and control estimate

For high fidelity H and frozen surrogate L evaluated on the same field X, let
q_eta(y) = eta − max(eta − y, 0)/alpha. Its expectation is a lower-CVaR
variational bound at fixed eta. For n paired draws A and m independent
low-only draws B, estimate it by

    T = mean_A(q_eta(H) − beta q_eta(L)) + beta mean_B(q_eta(L)).

Independent calibration or a frozen constant sets beta and eta. Conditional
on calibration, the two low expectations cancel. With IID fields, conditional
variance is Var(q_eta(H) − beta q_eta(L))/n + beta² Var(q_eta(L))/m.
The optimal coefficient for these counts is Cov(q_eta(H),q_eta(L)) divided
by Var(q_eta(L)) times m/(m+n). Setting beta to zero recovers high-only
Monte Carlo. Unit coefficient is a residual-correction baseline. Nonzero
beta can increase variance if the low score correlates poorly with the true
tail. A classical known-mean control variate is the limiting formula with a
known low mean. Estimating that mean from finite independent draws contributes
the second variance term.

Fixing thresholds does not estimate optimized CVaR without error. Scenario
minimization can introduce downward selection bias and candidate maximization
can produce upward selection bias over sampled scores. The pilot evaluates
chosen outputs on fresh fields. Its risk Monte Carlo probe uses an independent
512-draw high-fidelity reference, whose standard error is retained. Even that
reference is an estimate of the fixed-threshold expectation.

## Graph and complexity

Build chronological gate dependencies, gate-to-qubit incidence and weighted
qubit couplings reflecting the stationary covariance. Nodes encode gate
identity, angle, physical start and duration, operands, path integrals and
noise energies. The graph-level features include scenario parameters and
gate-count change from the base circuit. The temporal ablation zeroes fields
while keeping the graph and training rule. Quantile pinball loss is auxiliary.
Dense padded adjacency uses quadratic node storage; two message-passing steps
are linear in nonzero edges in a sparse implementation and quadratic in the
current dense representation. Path simulation uses O(B 2^q) complex memory
for B statevector draws, versus O(B 4^q) for B density matrices.

The pilot is exploratory. Separate exact budget and measured wall time are
reported. A fixed request count does not match computational cost. Inputs
include synthetic coherent trajectories which would be latent on hardware.
