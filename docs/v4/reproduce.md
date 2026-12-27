# Reproduce and audit V4

Use the V4 branch or verified release. Keep the V3 release as an immutable
reference. Python 3.13.11, CPU PyTorch 2.16.0, Qiskit 2.6.3, Aer 0.18.4,
NumPy 2.5.5, SciPy 1.18.1 and psutil 7.2.2 were used on Windows. See the
serving receipt for the interpreter's exact package and memory inventory.

~~~powershell
$env:PYTHONPATH='src;scripts'
$env:OPENBLAS_NUM_THREADS='1'
.venv/Scripts/python -m pytest -q
.venv/Scripts/python scripts/audit_v4.py
.venv/Scripts/python scripts/report_v4.py
~~~

Each recorded study has a manifest, a source revision, and the SHA-256 of
its registered configuration. Compiler, wide, and device replays save
per-case evidence. Resume at the recorded source revision to retain partial
files. Completed output directories are protected by the runners.

For fresh measurement use a disposable checkout. Retain both published
checkpoints in the compiler seal. Never regenerate the seal for a
reproduction of the same comparison. The registered sources are in
`artifacts/v4/<study>/results.json`. Run the corresponding script there:

| Study | Script |
|---|---|
| Serving and throughput development | `scripts/run_v4_serving.py` |
| Lightweight ranker and held-family development | `scripts/run_v4_rankers.py` |
| Topology transfer | `scripts/run_v4_topology.py` |
| Sealed compiler | `scripts/run_v4_compiler.py` |
| Separate development budget sensitivity | `scripts/run_v4_budget_development.py` |
| Historical devices, dynamics and factorial planning | `scripts/run_v4_calibration.py` |
| Wide trajectories and simulator references | `scripts/run_v4_wide.py` |

The sealed compiler used logical CPUs 8–15 on the 16-logical-CPU host. The
single-thread ranker development job used CPUs 0–7 during its overlap.
Physical memory and OS scheduling are shared. Use the same clock window
and record resource configuration and load if remeasuring.

In the Overleaf bundle choose `main.tex` or `supplement.tex`. The
figures and LaTeX tables are generated from the audited evidence.
