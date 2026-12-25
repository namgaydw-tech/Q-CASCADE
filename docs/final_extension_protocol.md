# Frozen external validity extension

This descriptive evaluation uses existing locked checkpoints for robust RL,
V1 and V2, including all three recorded training seeds. The locked protocol,
data and estimates remain unchanged. The extension uses eight new instances
with widths 5–8. Its configuration fixes the template, width, instance
seed stream, two new synthetic scenarios and an independent noise seed
range. Apply seeded terminal rotations to each template, including two
circuits generated locally with MQT Bench 2.4.0. The tested MQT circuits
are dressed GHZ instances. This neither reproduces the unmodified external
suite nor represents calibrated device behavior.

Use original, Qiskit level 3, robust greedy and all three frozen policy
families. Give robust greedy an explicit three-candidate online search, with
three fields per scenario per candidate. The policy checkpoint methods spend
no online optimization evolutions. Archive QASM and compare all outputs to
the input by full operator equivalence up to phase. Compare scalar and batch
simulation on the first retained field of each case and scenario. Record
requested and actual counts, latency and process peak memory.

Summarize worst-scenario lower-10% CVaR per output, averaging over fixed
training seeds within each circuit. All inputs use the same scenario fields
across methods within case. The eight cases are a convenience set and 16–24
noise histories provide sparse tail estimates. Treat the comparisons as
descriptive. Do not tune or select policy checkpoints using extension data.
