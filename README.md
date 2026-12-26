# Q-CASCADE

On the `research-v3` branch, the V3 compiler comparison and QSGT development
experiments extend the published V2 archive. See the
[locked V3 report](reports/phases/V3_RESUMPTION_AND_LOCKED_REPORT.md),
[QSGT and trajectory report](reports/phases/V3_QSGT_DEVELOPMENT_REPORT.md), and
[V3 reproduction instructions](docs/v3_reproduction.md). The released
`research-v2` commit, original V2 evidence and checkpoints are preserved.

Final research archive. Five completed core studies account for **101,722
actual noisy evolutions**. The separate 5–8-qubit extension evaluated eight
new circuits with frozen policies. V2 averaged 0.07218 worst-scenario CVaR
versus 0.07240 for robust RL. The locked study's practically meaningful
superiority hypothesis remains unsupported.

[Final report](reports/FINAL_TECHNICAL_REPORT.md) ·
[Manuscript](manuscript/main.pdf) ·
[Overleaf source](manuscript/overleaf_final.zip) ·
[Figure atlas](manuscript/final_figure_atlas.pdf)

Q-CASCADE is a research framework for studying equivalence-preserving quantum
circuit rewriting under spatially and temporally correlated synthetic noise.
The intended method combines paired counterfactual evaluation with a
distributionally robust lower-tail objective. This repository is under active
research development; it does **not** yet contain confirmatory evidence or a
validated novelty claim.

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

Code is released under Apache-2.0. Citation metadata will be added after the
research contribution and manuscript metadata are frozen.

