# Q-CASCADE

Q-CASCADE is a research framework for studying equivalence-preserving quantum
circuit rewriting under spatially and temporally correlated synthetic noise.
The intended method combines paired counterfactual evaluation with a
distributionally robust lower-tail objective. This repository is under active
research development; it does **not** yet contain confirmatory evidence or a
validated novelty claim.

## Current scope

The initial scaffold contains a reproducible synthetic noise engine, an explicit
physical-time scheduler, a small circuit representation, local rewrite rules,
and numerical unitary equivalence checks. See
[`reports/RESEARCH_PROGRESS.md`](reports/RESEARCH_PROGRESS.md) for phase gates.

## Development installation

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -e ".[test]"
.venv\Scripts\python -m pytest
```

Qiskit and Aer are optional until wheel compatibility is confirmed for the
selected Python version. No hardware-derived calibration data is included.

## Reproducibility

All stochastic APIs accept explicit seeds. Experiment configurations belong in
`configs/`; immutable result manifests should record the Git commit, seed,
configuration hash, simulator budget, and SHA-256 hashes of material artifacts.

## License and citation

Code is released under Apache-2.0. Citation metadata will be added after the
research contribution and manuscript metadata are frozen.

