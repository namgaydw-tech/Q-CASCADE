# Requirements traceability matrix

**Statuses describe acceptance evidence.** COMPLETE means the named scope
has verified evidence. PARTIAL means a narrower version exists. Historic
V2 and V3-validation results remain separate from the expanded hybrid study.

The [advanced acceptance matrix](advanced_completion_matrix.md) maps every
remaining original and hybrid gate to new evidence and open dependencies.
The statuses below preserve the hybrid release baseline.
The [final validation matrix](final_validation_matrix.md) records the sealed
external compiler and the remaining acceptance gaps.

## Original master requirements

| Requirement | Implementation | Evidence | Status | Remaining work |
|---|---|---|---|---|
| Phase 00 scholarly source screening, verified titles/DOIs, gap matrix | Literature review and candidate tables | `docs/literature_review.md`, `references/final_crossref_audit.json` | PARTIAL | Coverage across all named indexes and full texts remains incomplete. No priority claim. |
| Phase 01 DAG, semantic contract, constrained MDP, hypotheses and protocol | `docs/mathematical_formulation.md`, `docs/research_protocol.md` | V2 and V3 locked commits | COMPLETE | The contract is unitary for the evaluated compiler; nonunitary handling is a separate gap below. |
| Phase 02 independent and physical-time correlated noise | OU, AR(1), depolarizing and amplitude-damping primitives, scheduled Z/ZZ | `tests/test_evolution.py`, V2 stress experiments | PARTIAL | Readout, phase damping integration, measured calibration, and direct time-dependent gate channels. |
| Hardware graph, covariance, physical idle/concurrency, CRN | Schedule, weighted line interaction, shared history prefixes | Scalar/Aer and prefix tests | COMPLETE | Applies to modeled line hardware and declared synthetic channels. |
| Phase 03 rewrite rules, mask and numerical equivalence | `rewriting/actions.py` | Generated unitary tests and locked equivalence audits | PARTIAL | Broader scheduling, general mapping and alternative decompositions. |
| Nonunitary circuit semantic contract | Reject measurements from unitary verifier | Validation tests and model contract | PARTIAL | Channel/observable equivalence for supported measurement/reset transformations. |
| Phase 04 immediate and terminal paired counterfactual | Paired fidelity and valid no-op continuations | V2 attribution raw arrays | COMPLETE | No additive interpretation. |
| Phase 05 directly optimize robust CVaR | Masked policy, scenario-specific lagged thresholds | Locked equal-actual-budget comparison | COMPLETE | Finite-sample approximation and synthetic conditions are explicit. |
| Phase 06 model architecture, MLP/GNN comparison, cost | V2 masked MLP and V3 surrogate studies | Model manifests and measured resource logs | PARTIAL | Device-generalized embedding evidence and FLOP accounting. |
| Phase 07 independent/provenanced benchmark partitions | Synthetic split hashes, MQT GHZ profile | Archived QASM and audits | PARTIAL | Broad MQT/QASMBench suite and permutation-aware deduplication across external collections. |
| Phase 08 standard transpile, search, mean/noise-aware RL, robust without credit | V2 runners and V3 locked evaluation | Development and locked results | PARTIAL | DQN/PPO and faithful reproductions of published compilers. |
| Phase 09 E01–E04 noise, rewrite, correlation and Qiskit pilots | Noise/correctness tests and benchmark analyses | V2 phase reports and reconcilable call counts | COMPLETE | Main evidence synthetic. |
| Phase 09 E05–E08 RL, credit, risk, robust comparator | Development and locked V2 studies | Raw phase artifacts | COMPLETE | Model conclusions remain negative or bounded. |
| Phase 09 E09–E14 noise shift, abrupt/gradual drift, unseen families, timing, pairing, scale | Shift, abrupt change, OOD, pairing and runtime measurements | Archived V2/V3 experiments | PARTIAL | Matched gradual-drift and gate-index timing controls. |
| Phase 09 E15–E17 resource, CVaR sensitivity, seeds | CPU/GPU resource and several replicate seeds | Training traces | PARTIAL | CVaR-level sensitivity sweep and across-scenario hyperparameter study. |
| Phase 09 E18 physical quantum processor | No physical processor evaluation | Synthetic-only evidence | OPTIONAL | Access and authorization needed. |
| Phase 10 fidelity, TVD, structure, risk, attribution and resource metrics | Simulator returns fidelity/probability/TVD; many saved metrics | Tests and reports | PARTIAL | Full archived TVD and process fidelity evaluation, detailed utilization controls. |
| Phase 11 A00–A08 matched module ablations | Credit, allocation, pairing and several model ablations | V2 and V3 development records | PARTIAL | Full spatial/time/physical-clock and action-credit taxonomy under matched budget. |
| Phase 12 predeclared endpoints, paired intervals, multiplicity | V2 and V3 locked intervals, meaningful effects | Frozen configs and raw recalculation | PARTIAL | Formal Holm-adjusted secondary tests for future declarations; past secondary results descriptive. |
| Phase 13 measured figures in PDF/SVG/PNG | V2 atlas and expanded V3 atlas | Fifteen expanded panels in three formats and the earlier Bell-pair and policy-gradient analyses | COMPLETE | Diagrams and replay panels are labeled by provenance. |
| Phase 14 interactive research interface | Deferred | Core results available via code | OPTIONAL | Implement only if useful after core validation. |
| Phase 15 manuscript, source, reproducibility | Hybrid manuscript, supplement and reproducibility instructions | PDF and Overleaf packages, archived evidence and software checks | PARTIAL | Current venue submission readiness remains blocked. |
| VIT current submission/template | Historical QUICK'26 guidance archived | Official past conference brochure and event record | BLOCKED | Current applicable call/template unavailable in verified sources. |
| SHA-256, environment, test integration, resumption, history | Manifests, verification scripts and phase commits | Clean baselines and public release checks | COMPLETE | No rewriting of historic releases. |

## Expanded hybrid requirements

| Requirement | Implementation | Evidence | Status | Remaining work |
|---|---|---|---|---|
| CUDA RTX 4050 and PyG | Isolated PyTorch CUDA interpreter | Prior CUDA smoke and new PyG backward execution | COMPLETE | Final training expenditure measured separately. |
| New paired labels, circuit/noise graphs and history | `generate_full_qsgt.py`, typed graph and temporal streams | 9,144 paired-data labels across 44 disjoint roots, with QASM, seeds and manifest | COMPLETE | External and hardware data remain separate scope. |
| Full QSGT four heads and SAGE/GAT/GRU/LSTM/Transformer/hybrids | `src/qcascade/full_qsgt.py` | Unit tests and CUDA fixed-step and wall-time runs | COMPLETE | 37,766-parameter full model. Wider models have no established accuracy benefit. |
| Equal wall, steps and exposure, recovery, monitoring | `scripts/train_full_qsgt.py` | 38 equal-update/exposure and 19 separate wall-time records, with checkpoint recovery and telemetry | COMPLETE | Early fixed-step runtimes used a different feature pipeline. Use uniform wall-time runs for the wall-matched comparison. |
| CNN and compression autoencoder | Exploratory covariance and compression models | Six GPU runs across both model conditions | COMPLETE | Exploratory scope. |
| GAN | Excluded by scientific scope | No evidence of need | OPTIONAL | No implementation planned. |
| A01–A05 constrained noise, adverse retraining and alternating search | Valid projected parameter set and two alternating refinements | 96 CUDA updates, 392 reference calls, run traces and independent compiler arms | COMPLETE | Finite synthetic scenario bank. Some compiler arms change both the training data and selection scenarios. |
| L0–L3 risk correction, calibration, adaptive allocation, MSE and interval coverage | Fixed-threshold correction, cost allocator and trajectory approximation | Two independent-reference probes with 24 replications each and 72 dense/trajectory comparisons | PARTIAL | L2 was compared against dense references but not combined as a third level in the locked estimator. Interval coverage is descriptive. |
| L4 physical quantum hardware | None | No access established | OPTIONAL | No synthetic result represented as hardware output. |
| B00–B14 and separate starts under matched compute | Full QSGT and controls on raw/Qiskit starts | Eight locked roots, 20 arms per start, 350 ms common scoring deadline | COMPLETE | Qiskit and archived policies use native workflows. Deadline checks discard overrun scores and retain wall time and calls. |
| Graph attention/GRU/Transformer/cross attention/heads/multitask/robust/multifidelity/pairing/adverse ablations | Independently trained model variants and locked compiler arms | CUDA benchmark and ablation tables and raw compiler outcomes | COMPLETE | Compiler secondary contrasts are descriptive. Full-model component benefits are not established. |
| 6–8 optimization; 10–16 trajectories | Density and stochastic pathways | Locked 6–8-qubit outcomes and 4,384 large-width trajectory draws | PARTIAL | Wider experiments profile conditional means on a local rewrite. Precise trajectory-based CVaR and end-to-end wider search remain open. |
| Independent expanded confirmatory study | Precommitted protocol, checkpoint and cost calibration | Eight fresh roots and raw paired analysis, with both success criteria unmet | COMPLETE | Root-disjoint evaluation shares some construction families. Whole-family transfer remains unverified. |
| Publication atlas, supplementary, results, manifests, hybrid research archive | Compiled main and supplementary papers, 15-panel atlas and audited outputs | Dedicated hybrid archive on `research-v3` | COMPLETE | Overall master acceptance and promotion to `main` depend on the remaining research gates. |
