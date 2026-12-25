# V2 Phase 01 — Root cause and simulator efficiency

The historical verifier reproduced 18,224 prior quantum evolutions and 12
checkpoints. In V1, a 288-call training run consisted of 96 factual and 192
reference rollouts. Its robust control used 288 factual rollouts. Six versus
18 factual samples per scenario update leave 0.6 versus 1.8 samples of nominal
10% tail mass. Coupled fidelity differences measure an outcome contrast and
do not weight by policy score or apply the tail utility.

The archived Bell-pair replay recovered exactly the no-op/cancellation
decisions. Robust seeds 17 and 29 removed both redundant CNOT pairs. Paired
seeds 29 and 43 commuted twice. A surviving eight-gate circuit had worst CVaR
0.014587 versus 0.087336 for the four-gate result. Qiskit level 3 matched the
four-gate, five-tick structure. Across all five historical OOD cases, level 3
scored 0.055593 using the original paired fields and constraints. Cases were
retained. This was a retrospective 2,400-evolution comparison.

V2's steady-update median count of factual samples below the lagged threshold
was five for zero attribution, four for adaptive attribution, and two for
the all-step V1 allocation. Their mean action entropies were 1.781, 1.773 and
1.772 nats. These snapshots support sparse tail supervision. They do not
identify an entropy collapse or establish convergence after six updates.

Batching, cached field prefixes and exact circuit/scenario/seed deduplication
apply to every arm. On 96 five-qubit histories, the archived scalar and batch
medians were 0.726 s and 0.399 s, agreeing within 1.67e-15. A second profile
tested MIT-licensed MQT Bench GHZ circuits from 3 through 8 qubits. Maximum
scalar/batch disagreement was 2.23e-16. Eight batched histories at 8 qubits
took 1.37 s. The two-worker pass used 2.75 s versus 3.32 s summed serial kernel
times in that profile, including some different overhead. These are host-local
timings. The training and evaluation used CPU. Large-width policy training
remains untested.

Acceptance: PASS for root-cause replay and CPU simulator agreement. Gradient
and convergence diagnoses apply to the recorded small-scale designs.
