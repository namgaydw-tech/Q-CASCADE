# Expanded QSGT protocol and acceptance rules

## Dataset and architectures

The pre-generation eight-field GHZ CPU probe measured 0.014, 0.037, 0.245
and 1.498 seconds at 5, 6, 7 and 8 qubits. Use shallow GHZ/Bell templates
at the higher widths with deeper 4–6 qubit templates elsewhere. Records
store parent and candidate OpenQASM, verified action class and positions,
node/gate metadata, physical line topology, scenario parameters and field
seeds. Regenerate exact OU histories and covariance from these metadata.
The delta and rank target compare candidate and parent under the same fields.
Roots are hashed and checked up to global phase against archived holdouts.

A learned gate token, gate adjacency-masked attention, a separate physical
qubit message encoder, a GRU over tickwise field/activity summaries, a
gate Transformer with chronology in the node inputs, and gate-to-noise/time
cross attention form the full hybrid. The four heads predict fidelity,
ordered conditional quantiles, action rank and same-field improvement.
Optimize MSE + 0.2 pinball + 0.1 paired logistic + 0.4 Huber-delta loss.
The optional autoencoder adds a reconstruction penalty. Graph attention
is dense on the small graphs and uses local predecessors. The gate
Transformer permits global context; dependency remains explicit in the
preceding gate representation. Dense attention and padded storage are
quadratic in gate count. This is not a sparse large-circuit GPU implementation.

## GPU and adversarial development

Run two seeds for matching 240 optimizer updates and 7,680 exposed rows
per run, and one seed for the separate six-second training-loop allowance.
Include feature preparation, CUDA transfers and synchronization in training
time. Exclude validation and recovery writes from that allowance.
Report all parameter, exposure, latency, VRAM and wall measurements.
The timing optimization preserves the early runs. Compare their fixed
step/data results and use the later wall-time regime for uniform preprocessing.

Standard training samples two fixed scenarios. Robust training spends a
third of batches on the bounded adverse stratum. Adversarial training uses
60% adverse examples, with the train-only scenarios selected by exact pilot
tail estimates. In the alternating phase, start from the independently
chosen adverse checkpoint, propose verified rewrites on two training
roots, then search bounded parameter directions against the chosen rewrite.
Simulate exact parent/candidate pairs on independent fields and fine-tune
48 updates per iteration with replay. Repeat twice. Development model
selection uses only the disjoint labeled development roots.

## Risk and independent compiler evaluation

Freeze the selected GPU checkpoints, bounded fine-tuned checkpoint and
calibration evidence before generating independent test circuits. Optimize
the fixed-threshold score using an independent calibration coefficient.
Choose high and low sample counts by minimizing estimated variance within
the calibrated scoring budget. Fall back to exact when there is no
estimated efficiency gain. The L2 trajectory probe averages independent
Pauli draws within each coherent field before computing the tail statistic.
Coverage estimates use a finite independent reference and are descriptive.

For the final independent evaluation use the configurations in
\`configs/full_qsgt_compiler.json\`. All scoring methods have a 350 ms
deadline after common verified pool preparation. Count actual in-flight
work and exclude the candidate score if it misses its deadline. Qiskit and
learned policies retain their normal deterministic workflows. The primary
contrast is B13-minus-B14 worst-scenario lower-10% CVaR on raw starts.
Require a paired 95% interval above +0.01 for meaningful superiority, or a
lower bound above −0.01 together with an upper bound on online cost ratio
below 0.8 for efficiency with noninferiority. Bootstrap circuits within
width with fixed seeds. Report offline resources separately. Preoptimized
arms and all other comparisons are descriptive. Exact evaluation fields
are shared across methods within case. Tail estimates are sparse at
7–8 qubits and do not justify unrestricted device generalization.
