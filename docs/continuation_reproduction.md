# Reproduce the bounded continuation

Use the `research-v3-bounded-continuation` tag. Checkpoint and raw-artifact
hashes are in the five `artifacts/continuation_*/SHA256SUMS` manifests. The
historical datasets and their existing checksums remain in the repository.
See the [sealed protocol](continuation_protocol.md) and
[acceptance scope](continuation_matrix.md).

## Read-only evidence validation

Install the [base dependencies](../requirements.txt) and the versions below,
or use the repository's existing environment. The measurements used Windows
on an AMD Ryzen 7 7840HS with Python 3.13.11, Qiskit 2.6.3, Aer 0.18.4,
PyTorch 2.16.0+cpu, NumPy 2.5.5, psutil 7.2.2, Matplotlib 3.10.9 and
pytest 9.2.0. An RTX 4050 Laptop GPU was installed. The new studies used CPU.
In PowerShell from the repository root:

~~~powershell
$env:PYTHONPATH = 'src;scripts'
$env:OPENBLAS_NUM_THREADS = '1'
.venv/Scripts/python -m pytest -q
.venv/Scripts/python scripts/report_continuation.py
~~~

The report command checks manifests, configuration and checkpoint binding,
semantics and statistical summaries, then regenerates the report, figures,
and manuscript macros. Raw experiment files are read-only inputs.

## Fresh execution

Use a disposable checkout. The runners protect finished output files. The
compiler must use the published checkpoints and frozen protocol bytes.
Retain any archived outputs before creating empty result directories in the
disposable checkout.

| Study | Source revision | Command under the environment above |
|---|---|---|
| Fine-tune reproduction | `ce27cb223ef5d159fe3598124d2b6fc9b6d92b9f` | `.venv/Scripts/python scripts/train_continuation_qsgt.py` |
| Sealed compiler | `bdc04e4f205d59afe2427bf17cb2f3c5372d97e2` | `.venv/Scripts/python scripts/run_continuation_compiler.py` |
| Trajectory limits | `8201f9f6cb4d743fe36b1201cedb3581a9326709` | `.venv/Scripts/python scripts/run_continuation_wide.py` |
| Factorial, dynamic and warm-up diagnostics | `8201f9f6cb4d743fe36b1201cedb3581a9326709` | `.venv/Scripts/python scripts/run_continuation_controls.py` |
| Independent replay | `8201f9f6cb4d743fe36b1201cedb3581a9326709` | `.venv/Scripts/python scripts/run_continuation_calibration.py` |

Treat timing-dependent reproductions as new observations. Changing the
hardware, process startup behavior, or numerical environment can change
which candidates or histories finish within the fixed budget. Compare that
new evidence with the original sealed run.

The calibration runner retrieves public IBM fake-backend snapshots at
`284843de7c0edd6b45b7d5a2b8ee4ccee85db246`. Per-file URLs and hashes are
recorded in each device JSON. Consult the pinned upstream
[Apache-2.0 license](https://github.com/Qiskit/qiskit-ibm-runtime/blob/284843de7c0edd6b45b7d5a2b8ee4ccee85db246/LICENSE.txt).
This reproduction uses simulator execution.

The [Overleaf bundle](../manuscript/continuation/overleaf_continuation.zip)
contains both document roots. Select `main.tex` or `supplement.tex`. The
release SHA-256 manifest covers both PDFs, the bundle, the evidence JSON
and the figure atlas.
