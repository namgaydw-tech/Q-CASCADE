# Q-CASCADE

## V4 computational validation on `research-v4`

Prewarming the preserved QSGT checkpoint reduced median online CPU request
latency from **0.8431 s** cold to **0.0309 s**. Batching with feature
caching reached **0.0108 s** on repeated inputs. In the sealed eight-root
comparison both guided and structural search returned every shared
Qiskit Level 3 initializer. Worst-scenario lower-10% CVaR was **0.213898**
in both arms, and the registered practical-superiority criterion failed.
A separate development budget grid exercised 0.25–5 s and a common
call cap. All wide-circuit tail precision gates remained unmet.

[V4 results](reports/phases/v4/V4_COMPUTATIONAL_VALIDATION.md) ·
[Acceptance matrix](docs/V4_ACCEPTANCE_MATRIX.md) ·
[Reproduce](docs/v4/reproduce.md) ·
[Research draft](manuscript/v4/main.pdf) ·
[Figure atlas](artifacts/v4/figures/v4_atlas.pdf)

## Bounded deadline-aware continuation

On six fresh synthetic circuits, both searches started from the same
Qiskit Level 3 initializer and shared verified rewrite proposals. Structural
search changed two outputs and attained **0.211112** worst-scenario CVaR at
10%. The topology-conditioned QSGT arm retained all six initializers and
attained **0.200014**. Its paired difference was **−0.011098** with a
95% family-bootstrap interval of **[−0.039779, 0]**. The registered
superiority criterion was unmet. The 8–16-qubit trajectory study withheld
all CVaR estimates after the precision gates failed.

[Phase report](reports/phases/V3_BOUNDED_CONTINUATION_REPORT.md) ·
[Requirements](docs/continuation_matrix.md) ·
[Reproduction](docs/continuation_reproduction.md) ·
[Manuscript](manuscript/continuation/main.pdf) ·
[Supplement](manuscript/continuation/supplement.pdf) ·
[Overleaf source](manuscript/continuation/overleaf_continuation.zip) ·
[Figure atlas](artifacts/figures/continuation/continuation_atlas.pdf)

## Final advanced validation on `research-v3`

The sealed external study compared twelve compiler arms on seven circuits
from five unseen benchmark families across two directed synthetic topology
profiles. Full Q-CASCADE scored **0.121738** in family-weighted worst-scenario
lower-10% CVaR, versus **0.282915** for Qiskit Level 3. The paired difference
was **−0.161177** with a 95% interval of **[−0.473645, +0.000395]**. The
preregistered superiority criterion was unmet. Full correction selected
the original routed circuit on all seven cases. The archive retains case
outputs, deadline overruns, offline cost accounting and independent fields.

[Final evidence report](reports/phases/V3_FINAL_VALIDATION_REPORT.md) ·
[Acceptance matrix](docs/final_validation_matrix.md) ·
[Reproduction](docs/final_validation_reproduction.md) ·
[Manuscript](manuscript/final_validation/main.pdf) ·
[Overleaf source](manuscript/final_validation/overleaf_final_validation.zip) ·
[Figure atlas](artifacts/figures/final_validation/final_atlas.pdf)

## Advanced V3 continuation

The advanced archive adds outcome-conditioned verification for small dynamic
circuits, a device noise reference checked against Aer, a PyZX comparison,
matched-call DQN and PPO runs, and trajectory-guided search through 16 qubits.
The sealed six-circuit estimator study measured an optimized three-level
MSE × wall-time ratio of **7.62** relative to exact sampling (95% interval
**[2.37, 25.16]**). The upper bound needed to be below **0.80**. The
criterion was unmet. Wide results report conditional means and uncertainty
under their preregistered sampling limits.

[Advanced evidence report](reports/phases/V3_ADVANCED_REPORT.md) ·
[Acceptance matrix](docs/advanced_completion_matrix.md) ·
[Method and reproduction](docs/advanced_method.md) ·
[Manuscript](manuscript/advanced/main.pdf) ·
[Overleaf source](manuscript/advanced/overleaf_advanced.zip) ·
[Figure atlas](artifacts/figures/advanced/advanced_atlas.pdf)

![Advanced simulator and verification architecture](artifacts/figures/advanced/06_architecture.png)

On the `research-v3` branch, the V3 compiler comparison and QSGT development
experiments extend the published V2 archive. See the
[locked V3 report](reports/phases/V3_RESUMPTION_AND_LOCKED_REPORT.md),
[QSGT and trajectory report](reports/phases/V3_QSGT_DEVELOPMENT_REPORT.md), and
[V3 reproduction instructions](docs/v3_reproduction.md). The released
`research-v2` commit, original V2 evidence and checkpoints are preserved.

The expanded hybrid study adds a four-task QSGT, GPU benchmark and ablation
suite, paired synthetic dataset and bounded adversarial refinement. Its
[governing protocol](docs/full_qsgt_protocol.md) and
[requirements traceability matrix](docs/requirements_traceability.md) track
the new validation against the original master specification. The separate
`research-v3-validation` tag preserves the earlier negative findings.

The hybrid combines a gate dependency encoder, a physical-qubit covariance
encoder, a temporal GRU, a circuit Transformer, and cross-attention. Four
heads learn fidelity, conditional quantiles, paired action rank, and paired
fidelity change. A fixed-threshold control variate estimates lower-tail
fidelity using inexpensive predictions and exact simulator corrections.
Constrained noise search changes bounded channel and correlation parameters.
Exact operator checks enforce unitary equivalence on the locked cases.

On eight locked 6–8-qubit roots, full V3 reached worst-scenario lower-10%
CVaR **0.080749**, compared with **0.082233** for exact beam and **0.132194**
for Qiskit level 3. The paired full-minus-exact effect was **−0.001484**
(95% interval **[−0.004197, 0.000000]**) and the geometric online cost ratio
was **1.0375** (95% interval **[1.0039, 1.0721]**). Both preregistered success
criteria were unmet. At equal training exposure, full QSGT development MAE
was 0.09112, versus 0.10609 for MLP and 0.07798 after removing the circuit
Transformer. These are synthetic-noise experiments.

![Locked effect and predefined margins](artifacts/figures/full_qsgt/09_effect.png)

[Hybrid phase report](reports/phases/V3_FULL_HYBRID_REPORT.md) ·
[Reproduction](docs/full_qsgt_reproduction.md) ·
[Research manuscript](manuscript/full_qsgt/main.pdf) ·
[Supplement](manuscript/full_qsgt/supplement.pdf) ·
[Overleaf package](manuscript/full_qsgt/overleaf_full_qsgt.zip) ·
[Measured figure atlas](artifacts/figures/full_qsgt/figure_atlas.pdf)

Final research archive. Five completed core studies account for **101,722
actual noisy evolutions**. The separate 5–8-qubit extension evaluated eight
new circuits with frozen policies. V2 averaged 0.07218 worst-scenario CVaR
versus 0.07240 for robust RL. The locked study's practically meaningful
superiority hypothesis remains unsupported.

[Final report](reports/FINAL_TECHNICAL_REPORT.md) ·
[Manuscript](manuscript/main.pdf) ·
[Overleaf source](manuscript/overleaf_final.zip) ·
[Figure atlas](manuscript/final_figure_atlas.pdf)

Q-CASCADE studies equivalence-preserving quantum circuit rewriting under
spatially and temporally correlated synthetic noise. It pairs evaluations on
the same noise histories and optimizes lower-tail fidelity across a finite
scenario set. The archive includes held-out experiments with predeclared
decision criteria. The studies test an application of these methods to
circuit rewriting and make no priority claim.

## Current scope

The locked V2 study found a worst-scenario lower-10% CVaR of 0.106654 versus
0.106202 for the matched robust RL control. The paired 95% interval for the
difference was [−0.000007, +0.001230], below the predeclared meaningful gain
of 0.01. Qiskit level 3 scored 0.128331. See the [technical report](reports/FINAL_TECHNICAL_REPORT.md)
and the [manuscript](manuscript/main.pdf).

![V2 budget sweep and locked circuit contrasts](artifacts/figures/budget_v2.png)

The CPU research pipeline evolves noisy density matrices on a physical-time
grid and trains an MLP to choose verified rewrites. The exploratory experiments
used 18,224 noisy evolutions. On five out-of-family pilot circuits and two noise
scenarios, average worst-scenario lower 10% CVaR was 0.02369 for Q-CASCADE,
0.02848 for robust RL without attribution, and 0.01892 for the original circuits.
The pilot evidence does not support a Q-CASCADE advantage over the robust
control. See [the research progress record](reports/RESEARCH_PROGRESS.md).

![Pilot fidelity and attribution variance](artifacts/figures/quantum_pilot.png)

## Development installation

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -r configs/environment-windows-py313.txt
.venv\Scripts\python -m pip install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -e ".[test,pilot]"
.venv\Scripts\python -m pytest
.venv\Scripts\python scripts/verify_quantum_pilot.py
.venv\Scripts\python scripts/verify_budget_v2.py
.venv\Scripts\python scripts/audit_final_evidence.py
```

Reproduce the initial quantum pilot at the source commit named in its
`results.json` with `python scripts/run_quantum_pilot.py`. Use a separate
checkout to preserve the archived run. Run the OOD pilot from the archived
checkpoint commit with `python scripts/run_ood_pilot.py`. Both runners write
results into their experiment directories. Regenerate the figure with
`python scripts/plot_quantum_pilot.py` in an environment with Matplotlib.
The noise scenarios use synthetic parameters.

Run the development study at its recorded source commit with
`python scripts/run_budget_v2.py`. The locked study uses the committed
development artifact and dedicated configuration. Its runner refuses to
overwrite a completed study. For a reproduction, use a separate checkout at
the locked source commit and run `python scripts/run_budget_confirmatory.py`.
Use `OPENBLAS_NUM_THREADS=1` for the profiled CPU configuration. The optional
MQT benchmark profile uses `mqt.bench==2.4.0` and
`python scripts/profile_mqt.py`. Compile the manuscript with
`tectonic --outdir manuscript manuscript/main.tex`.

The independent width extension was frozen at `b25568c`. To reproduce it,
use a separate checkout of that commit, install `mqt.bench==2.4.0`, set
`OPENBLAS_NUM_THREADS=1`, and run `python scripts/run_final_extension.py`.
The runner refuses to overwrite a completed archive. Install
`matplotlib==3.10.9` and run `python scripts/plot_final_evidence.py` to
regenerate its nine data or schematic views plus the architecture panel.
The default GitHub archive is a research release. It does not certify
readiness for a current VIT venue.

## Reproducibility

All stochastic APIs accept explicit seeds. Experiment configurations belong in
`configs/`; immutable result manifests should record the Git commit, seed,
configuration hash, simulator budget, and SHA-256 hashes of material artifacts.

## License and citation

Code is released under Apache-2.0. Use [citation metadata](CITATION.cff) and
record the commit and study tag for a reproducible reference.

