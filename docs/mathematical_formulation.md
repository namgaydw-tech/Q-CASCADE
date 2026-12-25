# Mathematical formulation

## Circuit and semantic contract

A circuit is represented by \(C=(V,E,G,Q,T)\), where \((V,E)\) is an
operation-dependency DAG, \(G\) labels gates, \(Q\) maps logical operands to
physical qubits, and \(T\) is an explicit schedule in physical time. For a
unitary-only circuit, an accepted rewrite \(C'=\mathcal T_a(C)\) must satisfy

\[
U(C')=e^{i\phi}U(C).
\]

Small circuits are checked numerically using the phase inferred from the complex
inner product of vectorized unitaries. Circuits containing measurement, reset,
or general channels are outside this initial checker and require channel or
observable equivalence; the implementation must not silently apply the unitary
contract to them.

## Noise process

Let \(\xi(t)\in\mathbb R^d\) describe synthetic control fluctuations. Its
spatiotemporal covariance is

\[
K_{ij}^{ab}(\tau)=\operatorname{Cov}[\xi_i^a(t),\xi_j^b(t+\tau)].
\]

For the stationary multivariate OU model with covariance \(\Sigma\) and
correlation time \(\tau_c\), an exact discrete transition over physical interval
\(\Delta t\) is

\[
\xi_{k+1}=\rho_k\xi_k+\epsilon_k,\quad
\rho_k=e^{-\Delta t/\tau_c},\quad
\epsilon_k\sim\mathcal N(0,(1-\rho_k^2)\Sigma).
\]

The covariance must be symmetric positive semidefinite. Identical seeds and
time grids define common random numbers for paired evaluations.

## Constrained decision process

The compiler is a constrained MDP \(\mathcal M=(S,A,P,R,\gamma)\). A state
contains the circuit DAG, schedule, hardware graph, and observable noise
features. \(A(s)\) is a dynamically masked set of transformations whose
preconditions and hardware constraints hold. A deterministic transition applies
the rewrite and rejects it unless the semantic contract passes. Episodes end
at a rewrite budget, no valid improving action, or an invalidity guard. Noise
realizations remain latent except for explicitly declared calibration features.

The intended robust endpoint is

\[
\max_\pi\min_{\theta\in\Theta}\operatorname{CVaR}^{\mathrm{lower}}_\alpha
[F(C_\pi;\xi,\theta)],
\]

with a scenario-specific threshold \(\eta_\theta\). No RL implementation or
optimization claim is made in the initial phase.

