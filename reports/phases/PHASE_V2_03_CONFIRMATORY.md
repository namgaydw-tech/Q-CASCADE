# V2 Phase 03 — Locked confirmatory comparison

Protocol and algorithm were frozen at commit
44ff13c0d92bf4600e3589d015006ed6140c382a before generating the 12 held-out
circuits. The frozen 10%/30% allocation was used in the three-seed V2 arm.
Control, V1 and V2 each received 720 actual training evolutions per seed.
The study took 80.93 s and peaked at 416.27 MiB. It consumed 53,712 requested
and 28,112 actual evolutions including matched-history evaluation and online
robust-greedy search.

| Method | Worst-scenario lower-10% CVaR |
|---|---:|
| Original | 0.104095 |
| Robust greedy | 0.104978 |
| Robust RL without attribution | 0.106202 |
| V1 all-step | 0.110831 |
| V2 adaptive | 0.106654 |
| Qiskit level 3 | 0.128331 |

The primary contrast was +0.000452, with a family-stratified paired 95%
bootstrap interval of [−0.000007, +0.001230]. Its upper bound fell below the
predeclared +0.01 meaningful gain. Eight of twelve circuits tied exactly.
The allocation hypothesis is unsupported at the practical threshold in this
design. Secondary results are descriptive. The interval conditions on the
three circuit families, tested scenarios and training seeds.

Acceptance: PASS for one locked execution and artifact verification. Scientific
hypothesis: meaningful V2 benefit unsupported. The study establishes neither
device-level performance nor population-wide equivalence.
