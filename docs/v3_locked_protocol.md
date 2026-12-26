# V3 locked small-scale comparison

Freeze the development checkpoint and pilot-calibrated coefficient before
generating nine new five- and six-qubit roots. Compare exact two-depth beam
selection with the spatiotemporal graph and multifidelity selection on the
same verified pool. Other baselines are original, Qiskit level 3, exact greedy,
robust RL and the archived V1/V2 policies. Secondary evaluation starts from
Qiskit level 3. Every compiler output must pass full unitary verification.

All three beam selectors share a 250 ms scoring deadline and the same
precomputation of the candidate pool and exact scheduling preparation. Include
graph building, inference and simulation within the deadline. Complete
in-flight work for accounting but discard a score that finishes after the
deadline. Record actual elapsed times and discarded scoring calls. The policy
costs are evaluated separately with offline training costs reported. This is
an equal online scoring deadline, not an equal amortized end-to-end budget.

Exact scoring takes 16 fields per scenario and graph scoring takes 24.
Multifidelity scoring uses eight paired fields, eight independent fields for
threshold selection and eight further independent fields for the low mean.
Use the pilot-calibrated coefficient unchanged. Comparators are deterministic
once a timing-dependent set of scores is admitted. Warm up evaluators on
separate administrative seeds before starting each deadline.

Evaluate on 96 fresh fields per scenario, paired across methods within circuit.
Primary contrast is mean circuit-level V3 minus exact beam in worst-scenario
lower-10% CVaR (meaningful gain +0.01). Use a within-family paired percentile
bootstrap, 10,000 draws. A descriptive equal-quality finding requires the
entire 95% interval inside ±0.01. A speed claim also needs a paired 95% interval
for log end-to-end scoring-plus-shared-preparation ratio wholly below log(0.8).
Report the locked result regardless of sign. Do not retune using the locked
circuits or create another version to obtain significance.
