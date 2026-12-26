# Reproduce the V3 validation

The research-v3 branch extends the original release. Use the existing Windows
CPU installation instructions in the root README. The empirical studies used
CPU PyTorch 2.16.0 and one configured Torch/BLAS thread. The CUDA smoke check
used a separate environment. The V2 release tag is unchanged.

From the branch root:

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
.venv\Scripts\python -m pytest -q
.venv\Scripts\python scripts/verify_v3.py
.venv\Scripts\python scripts/plot_qsgt_development.py
```

Reproduce the original V3 pilot from its recorded source commit
`45517f08015abfbefb87ea6f6893e36433960531` in a fresh checkout. Run
`scripts/run_v3_pilot.py` from that checkout. The archived locked runner uses
`f6eaea59abf1d8c65819088ae5f3da0bd843996f`, which already contains the pilot
data. Run `scripts/run_v3_locked.py` at that commit. Its admitted scores
depend on elapsed time and hardware. The verifier recomputes statistics from
the published scores rather than selecting winners again.

For QSGT, use the source commit in `artifacts/qsgt_development/results.json`
in a separate checkout. Run `scripts/run_qsgt_development.py`, then
`scripts/validate_v3_trajectories.py`. Fixed training seconds can produce
different update counts on another host. Prediction identities, seed
partitions and archived checkpoint SHA-256 are checked independently.

For a CUDA-only hardware check, leave the CPU experiment environment intact:

```powershell
$qcCudaEnv = Join-Path $env:TEMP 'qcascade-cuda-cu128'
py -3.13 -m venv $qcCudaEnv
$qcCudaPython = Join-Path $qcCudaEnv 'Scripts/python.exe'
& $qcCudaPython -m pip install 'torch==2.9.1+cu128' --index-url https://download.pytorch.org/whl/cu128
& $qcCudaPython scripts/probe_v3_cuda.py
```

The smoke test verifies CUDA dispatch and finite forward/backward updates.
It does not benchmark QSGT CUDA throughput or simulate quantum circuits on
the GPU. See the [PyTorch wheel instructions](https://pytorch.org/get-started/previous-versions/).
