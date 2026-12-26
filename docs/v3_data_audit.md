# V3 retained-data inventory

The V2 release audit reconciles 101,722 actual core evolutions. The number
counts simulator execution and is not a supervised-row count. Deduplicated
evaluations can appear in multiple rows. The original 30,000-sample noise
diagnostic contains no fidelity labels.

| Archive | Actual core calls | Supervision decision |
|---|---:|---|
| Quantum pilot | 12,624 | Stored fidelities support summary-level regression. Most policy-selected outputs lack archived per-output circuits and per-path records; exclude from V3 fitting. |
| V1 OOD follow-up | 5,600 | Stored evaluation fidelity arrays, but checkpoint outputs require reconstruction. Preserve as historical evidence. |
| V2 development | 53,578 | Development outcome arrays contain labels, but exact candidate QASM is missing for most rows. Training logs are aggregates. Do not infer per-path training pairs from these aggregates. |
| V2 locked | 28,112 | Entire archive excluded from model development. Read input QASM only for equivalence-based split checks. |
| Final extension | 1,808 | Archived evaluation arrays and base QASM. Preserve entire extension as historical out-of-sample evidence and use QASM only for duplicate checks. |

V3 generates new labeled data with serialized candidate QASM, source-root
hash, scenario identifier, field seeds and exact path-conditioned fidelity.
Split by root before generating descendants. New roots are checked up to
global phase against one another and the archived locked and extension root
operators. Scenario families are shared by design in this pilot. Independent
root and field seeds do not prove transfer to arbitrary hardware noise.
