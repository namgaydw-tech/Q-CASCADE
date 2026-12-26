# Expanded hybrid reproduction

Keep the prior CPU Python environment and install the GPU stack in a separate
Python 3.13 environment. The Windows GPU experiment used PyTorch 2.9.1+cu128,
CUDA 12.8, Qiskit 2.6.3, Aer 0.18.4, NumPy 2.5.5, SciPy 1.18.1 and psutil 7.2.2.
PyG 2.8.1 was verified by a CUDA GAT forward/backward smoke test. The research
models use native Torch operations so PyG compiled extensions are unnecessary.
The measured host had an AMD Ryzen 7 7840HS, an RTX 4050 Laptop GPU with
6,141 MiB reported device memory, and NVIDIA driver 617.48.

```powershell
py -3.13 -m venv .venv-gpu
.venv-gpu\Scripts\python -m pip install "torch==2.9.1+cu128" --index-url https://download.pytorch.org/whl/cu128
.venv-gpu\Scripts\python -m pip install "qiskit==2.6.3" "qiskit-aer==0.18.4" "numpy==2.5.5" "scipy==1.18.1" "psutil==7.2.2"
$env:PYTHONPATH = 'src'
$env:OPENBLAS_NUM_THREADS = '1'
.venv-gpu\Scripts\python scripts/train_full_qsgt.py
```

Use a new checkout at each artifact's recorded source commit. Start data
generation at the commit that introduced `configs/full_qsgt.json`, using
`scripts/generate_full_qsgt.py`. The GPU training commit already contains
the expanded dataset. The later checkpoint-freeze commit contains training
results. Run `scripts/freeze_full_qsgt_compiler.py` there. Stage and commit
the freeze artifacts before running `scripts/run_full_qsgt_locked.py`.
The locked runner refuses to replace a completed result. Reproduction is a
fresh experiment and wall-clock admissions can differ by device and load.
Existing archived outcomes must be used to verify the published statistics.
The partitions exclude equivalent roots and share some circuit construction
families. Whole-family transfer needs a separate holdout.

For audits, use `python scripts/audit_full_qsgt.py` with either full Python
environment. It checks archived manifests, four-head weights, paired labels,
equivalence and locked bootstrap summaries. To regenerate figures, install
Matplotlib 3.10.9 and use `scripts/plot_full_qsgt.py`. Run
`scripts/evaluate_full_qsgt_analytical.py` to evaluate the old no-fit baseline
on the new development rows. Run
`scripts/report_full_qsgt.py` to regenerate manuscript tables and reports.
Compile the main and supplementary sources with Tectonic. Neural and risk
comparisons are simulator-based. They use no physical quantum device.
