# Reproducing final advanced validation

Use the Windows CPU environment documented in the README. The external
library versions are `mqt.bench==2.4.0`, Qiskit `2.6.3`, Aer `0.18.4`, and
PyZX `0.9.0`. The optional PyZX environment instructions are in the
[advanced methods](advanced_method.md). The corpus intake source hashes,
redistribution notices and exact accepted QASM are in the frozen partition.
The read-only audit uses the archived values and needs no network access.

Use a fresh checkout at each study's declared source commit if rerunning a
study. The same wall-clock deadline can admit a different number of candidates
on a different machine. Retain the raw records from any completed replay.

```powershell
$qcascadeZx = Join-Path $env:TEMP 'qcascade-pyzx-090'
$env:PYTHONPATH="src;scripts;$qcascadeZx"
$env:OPENBLAS_NUM_THREADS='1'
.venv\Scripts\python scripts/run_final_compiler.py
.venv\Scripts\python scripts/run_final_calibration.py
.venv\Scripts\python scripts/evaluate_final_conditioning.py
.venv\Scripts\python scripts/run_final_width_precision.py
.venv\Scripts\python scripts/run_final_noise_controls.py
.venv\Scripts\python scripts/report_final_validation.py
.venv\Scripts\python -m pytest -q
```

The compiler reads the committed input bytes rather than regenerating
them during scoring. Two pre-scoring attempts were interrupted or rejected
while establishing a reproducible inventory. Neither created a scored
holdout case. Evaluation conditions and primary statistics remained fixed.

The wide evaluation checks wall time between complete history bundles. A
bundle begun inside the time allowance can finish after it. At 16 qubits this
gave 97.00 seconds for three histories per scenario under the nominal
58-second stopping budget. The measured cost and the incomplete tail result
are retained. The 8- and 10-qubit cohorts reached the minimum history count
with interval widths above the acceptance limit.

The MQT output is MIT licensed. QASMBench redistribution follows its
Battelle license. Both notices are archived with the source manifest.
The IBM fixture uses the pinned public [Apache-2.0 runtime repository](https://github.com/Qiskit/qiskit-ibm-runtime/tree/284843de7c0edd6b45b7d5a2b8ee4ccee85db246/qiskit_ibm_runtime/fake_provider/backends/manila).
It reads a snapshot for simulation and submits no jobs. Gate-error residuals
are computed after scheduled relaxation and clipped if the two measurements
cannot be represented exactly by that model. The replay records the count
and values of clipped terms in the calibration artifact.
