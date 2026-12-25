# V2 Phase 02 — Budget allocation and baseline development

Executed 51 three-seed runs across 17 conditions. Total study cost was 141,116
requested and 53,578 actual evolutions, including calibration, search, shared
held-out evaluation and abrupt coherent drift. The process peaked at 351.78
MiB and took 97.04 s after feature-schedule optimization.

| Reference allocation | Worst CVaR, equal requested total | Drift CVaR |
|---|---:|---:|
| 0% | 0.178814 | 0.154364 |
| 5% | 0.179201 | 0.154528 |
| 10% | 0.186402 | 0.161204 |
| 20% | 0.186402 | 0.161204 |
| 30% | 0.186321 | 0.161262 |
| 50% | 0.178767 | 0.154589 |
| Adaptive 10% / 30% | 0.186321 | 0.161262 |
| 20% independent reference | 0.186402 | 0.161204 |
| V1 all-step | 0.186514 | 0.161375 |

The raw adaptive arm spent 576 factual and 144 reference requests per seed,
versus 720 factual for the control. Mean actual calls were 693.67 and 720.
Under equal factual counts (576), adaptive scored 0.194984 and zero
attribution scored 0.186402. Adaptive used 156 extra reference requests. Fixed
20% used 144 extra calls and scored 0.186402. The equal-factual comparison
therefore measures an additional-compute intervention.

Under Qiskit level-3 initialization, zero attribution, adaptive and V1 scored
0.183646, 0.183693 and 0.183638. Qiskit level 3 alone scored 0.183684.
Level 1 scored 0.193702, level 2 matched level 3, greedy scored 0.194515, and
robust greedy scored 0.192298. Development covers all B00–B12 roles. Search
baselines used a separate online budget and shared a proposal set. The
conventional RL baseline is mean-reward REINFORCE. No DQN/PPO reproduction
is implied.

The higher-noise calibration yielded first-action gradient trace variances
0.073967 without credit, 0.001277 paired and 0.140213 independent. The lower
scenario had zero gradients at the calibration threshold, an example of
degenerate tail feedback. The pre-action slot proof and numerical checks
support fixed-threshold unbiasedness, conditional on the named assumptions.
Development goals passed. Scope remains small, with seven generated circuit
families and two shifted scenarios. The locked study controls actual budget.
