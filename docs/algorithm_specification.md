# Q-CASCADE algorithm specification (pre-implementation draft)

1. Encode the current circuit DAG, physical schedule, hardware constraints, and
   declared observable noise features.
2. Enumerate locally applicable rewrites and mask every action that violates a
   rule precondition or hardware constraint.
3. Apply a selected action and require semantic equivalence before evaluation.
4. Construct a valid reference continuation, using no-op where appropriate.
5. Evaluate candidate and reference with the same exogenous noise history and
   aligned physical timeline.
6. Treat the paired difference as an auxiliary credit signal unless the
   action-independence conditions for an unbiased policy-gradient baseline are
   established.
7. For every noise scenario, estimate its own lower-tail CVaR threshold; optimize
   the adverse scenario under a budget matched to all baselines.

Counterfactual effects are not assumed additive. Downstream actions must be
revalidated after the alternative history diverges. Complexity is dominated by
paired simulator evaluations and candidate enumeration; exact unitary checking
costs exponential time and memory and is limited to small circuits.

