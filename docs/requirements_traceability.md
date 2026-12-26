# Requirements traceability matrix

**Statuses describe acceptance evidence.** COMPLETE means the named scope
has verified evidence. PARTIAL means a narrower version exists. Historic
V2 and V3-validation results remain separate from the expanded hybrid study.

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
| Phase 13 measured figures in PDF/SVG/PNG | V2 figure atlas and V3 figure | Published research assets | PARTIAL | All proposed plots and consistent export formats beyond existing figures. |
| Phase 14 interactive research interface | Deferred | Core results available via code | OPTIONAL | Implement only if useful after core validation. |
| Phase 15 manuscript, source, reproducibility | Published V2 and V3-validation research manuscripts | PDF and Overleaf packages | PARTIAL | Final hybrid manuscript and current venue readiness are distinct gates. |
| VIT current submission/template | Historical QUICK'26 guidance archived | Official past conference brochure and event record | BLOCKED | Current applicable call/template unavailable in verified sources. |
| SHA-256, environment, test integration, resumption, history | Manifests, verification scripts and phase commits | Clean baselines and public release checks | COMPLETE | No rewriting of historic releases. |

## Expanded hybrid requirements

| Requirement | Implementation | Evidence | Status | Remaining work |
|---|---|---|---|---|
| CUDA RTX 4050 and PyG | Isolated PyTorch CUDA interpreter | Prior CUDA smoke and new PyG backward execution | COMPLETE | Final training expenditure measured separately. |
| New paired labels, circuit/noise graphs and history | `generate_full_qsgt.py`, typed graph and temporal streams | Frozen expanded dataset configuration | PARTIAL | Audit expanded artifact after the run. |
| Full QSGT four heads and SAGE/GAT/GRU/LSTM/Transformer/hybrids | `src/qcascade/full_qsgt.py` | Forward/backward unit tests | PARTIAL | Attach actual GPU benchmark evidence and assess. |
| Equal wall, steps and exposure, recovery, monitoring | `scripts/train_full_qsgt.py` | Config and recoverable optimizer-state writer | PARTIAL | Verify GPU runs and checkpoints. |
| CNN and compression autoencoder | Explicit exploratory branches | GPU runner configuration | OPTIONAL | Report separately from main neural comparisons. |
| GAN | Excluded by scientific scope | No evidence of need | OPTIONAL | No implementation planned. |
| A01–A05 constrained noise, adverse retraining and alternating search | Valid projected parameter set, nominal/random/adverse training strata | V3 stress evidence and expanded data generation | PARTIAL | Alternating refine/relabel and independent comparisons. |
| L0–L3 risk correction, calibration, adaptive allocation, MSE and interval coverage | Existing fixed-threshold estimate and stochastic simulator | V3 pilot + formal proof | PARTIAL | Hybrid multi-level replication and cost-based allocation. |
| L4 physical quantum hardware | None | No access established | OPTIONAL | No synthetic result represented as hardware output. |
| B00–B14 and separate starts under matched compute | Existing V3 compiler with Qiskit starts | Nine locked cases | PARTIAL | New QSGT compiler on fresh test circuits and review complete matrix. |
| Graph attention/GRU/Transformer/cross attention/heads/multitask/robust/multifidelity/pairing/adverse ablations | Neural flags plus prior controls | Tests and protocols | PARTIAL | New measured training and compiler ablations. |
| 6–8 optimization; 10–16 trajectories | Density and stochastic pathways | V3 MQT and trajectory measurements | PARTIAL | Computationally practical large-width rewrite ranking with bounded uncertainty. |
| Independent expanded confirmatory study | Historical V3 locked results preserved | Prior nine cases | NOT STARTED | Freeze new parameters, roots, checkpoint and endpoints before access. |
| Publication atlas, supplementary, results, manifests, final release | Prior releases only | Preserved tags | PARTIAL | Publish verified new artifacts; final integration contingent on remaining acceptance gates. |
