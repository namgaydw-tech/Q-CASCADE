# Q-CASCADE

Q-CASCADE is a research framework for studying equivalence-preserving quantum
circuit rewriting under spatially and temporally correlated synthetic noise.
The intended method combines paired counterfactual evaluation with a
distributionally robust lower-tail objective. This repository is under active
research development; it does **not** yet contain confirmatory evidence or a
validated novelty claim.

## Current scope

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
```

Reproduce the initial quantum pilot at the source commit named in its
`results.json` with `python scripts/run_quantum_pilot.py`. Use a separate
checkout to preserve the archived run. Run the OOD pilot from the archived
checkpoint commit with `python scripts/run_ood_pilot.py`. Both runners write
results into their experiment directories. Regenerate the figure with
`python scripts/plot_quantum_pilot.py` in an environment with Matplotlib.
The noise scenarios use synthetic parameters.

## Reproducibility

All stochastic APIs accept explicit seeds. Experiment configurations belong in
`configs/`; immutable result manifests should record the Git commit, seed,
configuration hash, simulator budget, and SHA-256 hashes of material artifacts.

## License and citation

Code is released under Apache-2.0. Citation metadata will be added after the
research contribution and manuscript metadata are frozen.

