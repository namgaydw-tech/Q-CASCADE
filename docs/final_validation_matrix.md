# Final advanced validation acceptance matrix

The [historical matrix](advanced_completion_matrix.md) gives the full A–Q
crosswalk and retained research dependencies. The table below records the
new validation and distinguishes experimental completion from scientific
acceptance on the full master specification.

| Priority | Evidence added | Status and remaining gate |
|---|---|---|
| 1 · External generalization | Pinned MQT Bench and QASMBench families, source license hashes, parameter-erased duplicate screen and exact relabeling checks through five qubits. The independent directed cohorts are evaluated with the full compiler. | COMPLETE for the frozen finite cohort. PARTIAL for broad parameter-family and external distribution coverage. |
| 2 · Hardware noise | Per-operand timing, joint native-gate channels, readout and independent Aer checks with historical Manila data. Synthetic topology and drift experiments remain separately labeled. | COMPLETE for the named reference channels and calibration fixture. PARTIAL for broader devices, native mechanisms and real calibration time series. |
| 3 · Routing and compilation | Directed CNOT synthesis, persistent movement and output restoration, SWAP sequence reduction, timing by physical operands, Qiskit and PyZX controls. Teleportation exercised the bounded dynamic semantics. | PARTIAL. General dynamic scheduling and routing, arbitrary hardware timing constraints and configurable native bases remain open. |
| 4 · Total compute and conditioning | Common wall ceiling and measured realized latency for the required arms, prior model training cost ledger and amortization, frozen compact models on unseen graph/family pairs. | PARTIAL. Matched lifetime compute and a retrained topology-conditioned QSGT baseline remain open. Mixed CPU and GPU expenditure is reported by source. |
| 5 · Wide lower-tail risk | Bounded local optimization through 16 qubits with fresh histories, fixed inner draws, stopping budgets and explicit interval/inner-split gates. | PARTIAL where precision gates are unmet. The paired conditional mean is still reported. |
| 6 · Statistics and quantum metrics | Four CVaR levels, prior spatial and physical-clock ablations, gradual/abrupt drift references, credit PG comparisons, trace distance, readout TVD, process/Choi evidence and Holm-adjusted secondary tests. | PARTIAL. The remaining factorial noise × timing × credit taxonomy and cross-device process statistics lack complete validation. |
| 7 · Independent compiler test | Frozen external circuit/family/device partitions, accepted native roots, selected checkpoint hashes, common deadline, primary effect and secondary corrections. | COMPLETE for the bounded sealed test. Wider family/device and hardware transfer remain separate scope. The earlier failed three-level criterion is retained. |
| 8 · Publication and verification | Compiled manuscript, supplement, atlas, model/results verification and versioned research archive on `research-v3`. | Research archive COMPLETE after remote verification. Main promotion PARTIAL. Applicable current VIT submission BLOCKED. |

Physical execution and a research interface remain OPTIONAL. The public IBM
snapshot supplies historical parameters only. The independently checked VIT
material was the [historical QUICK’26 brochure](https://chennai.vit.ac.in/files/quick26/Conference-Brochure.pdf).

## Follow-up acceptance scope

See the [bounded continuation matrix](continuation_matrix.md) for experiments
and open requirements after the final-validation release.
