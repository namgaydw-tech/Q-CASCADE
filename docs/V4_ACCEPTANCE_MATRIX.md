# V4 acceptance matrix

Historical status remains documented in the
[V3 continuation matrix](continuation_matrix.md),
[advanced matrix](advanced_completion_matrix.md), and
[original traceability matrix](requirements_traceability.md).

| V4 requirement | Status and observed scope |
|---|---|
| Historical evidence | COMPLETE. The V3 parent, six historical tags, protected files and historical manifests are retained. |
| Persistent CPU, prewarm, batching, cache and inference mode | COMPLETE WITHIN TESTED SCOPE. Cold and four CPU modes measured, with startup separate. Repeated-request cache results and fresh-request evidence are separate. |
| GPU inference, Torch compilation and ONNX | PARTIAL. The installed V4 runtime is CPU-only. No deployment comparison using CUDA, Torch compilation or ONNX was performed. |
| Deadline-aware search | COMPLETE WITHIN TESTED SCOPE. Fixed and adaptive policies share the same seal, with verified fallback and bounded admission. Exact scoring missed the deadline in several cases. |
| Efficient candidate rankers | COMPLETE WITHIN TESTED SCOPE. Three seeds per compact MLP regression, paired MLP, GNN, SAGE and GAT. Boosted, structural and hybrid held-family controls. The matched compiler evaluates frozen QSGT and the predeclared compact ranker. A common held-family accuracy table with frozen full QSGT and uncertainty-aware training remain open. |
| Dataset engineering and topology conditioning | PARTIAL. Archived fidelity labels were grouped by family and audited. Six compact conditioning variants ran on a line/ring to grid holdout with three seeds. Broader new supervised data, a full topology-conditioned QSGT refresh, and model transfer to real calibrated profiles remain open. |
| Lifetime fairness | PARTIAL. Wall and common-call-cap controls, realized CPU and wall accounting, inherited GPU training and five explicitly projected deployment scales. Actual matched all-in CPU/GPU spending, CPU/GPU energy, and repeated deployment at large scale remain open. |
| Wide simulation | COMPLETE WITHIN TESTED SCOPE. Exact small-width trajectory checks, ideal statevector and MPS checks, and bounded stochastic simulation at 4–16 qubits. No noisy correlated MPS, GPU Aer, antithetic, stratified, importance-weighted or parallel-trajectory validation. |
| CVaR precision | FAILED for the registered gates. No width-by-tail estimate met the fixed quota, precision and inner agreement requirements jointly. Conditional means and admissible precision diagnostics are retained. |
| Calibration and dynamics | COMPLETE WITHIN TESTED SCOPE for the pinned Athens and Belem replays and exact static-loop verification in two native bases. PARTIAL for arbitrary dynamic routing, while loops and noisy conditional idles. |
| Factorial controls | PARTIAL. Power planning quantified the exact sign-flip resolution and an assumption-dependent sample range. No new powered factorial was registered or scored. |
| Fresh sealed compiler | COMPLETE WITHIN TESTED SCOPE. Eight new roots across four synthetic families. Prespecified practical superiority FAILED. Baselines include Qiskit levels 1–3, random, structural, a noise proxy, cold QSGT, warm/fixed QSGT and compact ranking. Full robust RL, exact greedy and full alternate proposal workflows remain open for a new matched study. |
| Module ablations and analysis | PARTIAL. Fixed versus adaptive, causal serving modes and topology ablations were exercised. The full counterfactual, uncertainty, DRO, scheduling and noise-factor ablation suite was not run in V4. |
| Statistical and artifact audit | COMPLETE WITHIN TESTED SCOPE. Manifests, split hashes, checkpoint tensors, outcome maps, CVaR, paired family bootstrap, Holm tests, precision gates and historical integrity were checked. |
| Figures, manuscript and archive | COMPLETE WITHIN TESTED SCOPE. Audited figures, conference-format research draft, supplement, portable LaTeX package, phase reports and checksums. The broader acceptance gates remain open. |
| Current VIT submission | BLOCKED. VIT Vellore has an official quantum-compilation track. The intended venue, its page limit, peer-review anonymity, supplementary policy and prior-publication treatment remain unresolved. [Venue verification](v4/venue.md) |
| Physical hardware | NOT APPLICABLE to the calibration-informed V4 scope. |
