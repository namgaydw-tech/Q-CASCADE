# Advanced methods and reproduction

## Instrument semantics

Each branch maps an arbitrary quantum input to a subnormalized output. A
measurement appends the map (P_b ho P_b), overwrites the specified
classical bit, and sums CP maps when branches now have the same classical
key. A reset has Kraus operators (|0anglelangle 0|) and
(|0anglelangle 1|). A classical equality dispatches each branch to one
of two compiled gate sequences. Classical bits initialize to zero. The
comparison uses every outcome-conditioned Choi matrix, with a maximum
entrywise tolerance of (10^{-9}). Dense verification is bounded to four
quantum and eight classical bits. The implemented subset uses bound gates,
Kraus channels, projective measurement, reset and typed or legacy bit/register
equality. Other dynamic instructions fail before branch execution. The
dynamic rewrite pass checks the resulting instrument after removing local
operations erased by reset or diagonal operations immediately before a
projective measurement on the same wire.

## Device reference

Thermal relaxation applies to all wires on every tick. Generalized amplitude
damping tends to the specified excited population. An additional phase
damping channel gives the desired off-diagonal decay with
`1/Tphi = 1/T2 - 1/(2*T1)`. The physical restriction `0 < T2 <= 2*T1`
keeps this rate nonnegative. For a rate multiplier (r>0), a gate channel with
depolarization (p) becomes (1-(1-p)^r). The coherent field contributes Z
and edge ZZ phases. The covariance is a convex combination of the identity and
a Gram matrix of normalized endpoint factors. Its diagonal is one and its
spectrum is nonnegative up to floating-point error. Independent classical
readout flips are applied after evolution, so readout probabilities and
quantum state fidelity answer different questions. Device edges are undirected
in this implementation. The independent reference composes a Qiskit Aer
superoperator on a two-qubit scheduled fixture.

## Risk estimator

Fix the threshold (eta) using independent high-level fields. Define
(Z_1=Y_eta(F_1)), (Z_2=Y_eta(ar F_{2,K})), and
(Z_3=Y_eta(F_3)). Draw three independent blocks A, B and C. Within B,
L1 and L2 share each coherent field. Within C, L2 and L3 share each field.
Use the same fixed conditional trajectory law and draws per field (K) in
both blocks. Then

\[
 \widehat J = b_1\bar Z_{1,A}+(b_2\bar Z_{2,B}-b_1\bar Z_{1,B})
             +(\bar Z_{3,C}-b_2\bar Z_{2,C}).
\]

With independent calibration and constant coefficients, the control means
cancel conditional on calibration. The result estimates the high-level
fixed-threshold expectation. Setting both coefficients to one gives the
ordinary telescoping estimator. Block independence adds the three block
variances divided by their respective sample counts. Differentiating that
quadratic in (b_1,b_2) yields the two normal equations implemented in
`qcascade.multilevel.coefficients`. The cost allocator enumerates middle
and high counts and maximizes the affordable independent low count for each
pair. All cost estimates include model and trajectory preparation as executed
on CPU. Actual observed wall time is reported separately.

For a fixed coherent field, conditional trajectory fidelity is estimated
by an average of (K) shots of simulated Pauli channels. The nonlinear tail
hinge of that average is generally biased for the tail score of the exact
conditional mean. The L2 control cancels because it has the same marginal
law in both pairings. Threshold estimation targets a variational lower bound
to empirical CVaR. Scenario and candidate extrema introduce separate selection
issues. The independent reference uses finite Monte Carlo uncertainty, so
coverage comparisons are descriptive.

## Reproduce and verify

Use the existing Windows environment from the README and install
`mqt.bench==2.4.0` for the external replay and `matplotlib==3.10.9` for
the figure atlas. The new experiments ran with
one OpenBLAS thread and CPU-only inference or training. Preserve existing
results and use a fresh checkout for a replay. Run each experiment from
the Git commit named by its `source_commit` field, with the same pinned inputs.

```powershell
$env:PYTHONPATH='src'
$env:OPENBLAS_NUM_THREADS='1'
.venv\Scripts\python -m pytest -q
.venv\Scripts\python scripts/run_advanced_multilevel.py
.venv\Scripts\python scripts/run_advanced_device.py
.venv\Scripts\python scripts/run_advanced_width.py
.venv\Scripts\python scripts/run_advanced_rl.py
.venv\Scripts\python scripts/run_advanced_external.py
.venv\Scripts\python scripts/run_advanced_conditioning.py
.venv\Scripts\python scripts/run_advanced_risk_locked.py
.venv\Scripts\python scripts/report_advanced.py
```

For the separate ZX replay, install the Apache-2.0 PyZX baseline in an
isolated module directory and run the pinned comparison from its source commit.

```powershell
$qcascadeZx = Join-Path $env:TEMP 'qcascade-pyzx-090'
.venv\Scripts\python -m pip install --no-deps --target $qcascadeZx pyzx==0.9.0 lark==1.3.1 pyperclip==1.11.0 tqdm==4.70.2 colorama==0.4.6
$env:PYTHONPATH="src;$qcascadeZx"
.venv\Scripts\python scripts/run_advanced_zx.py
```

The external runner retrieves specific source files from pinned public
revisions, records their SHA-256 and retains only generated metrics and
provenance for third-party inputs. It downloads no IBM hardware jobs. The
multilevel allocations depend on timing, so replaying on another host can
select different counts. The archived paired score rows support recalculation
of the published results without resimulation.

One preflight attempt at the sealed study failed while parsing a previously
archived SWAP circuit. A later attempt failed during construction of the
recorded allocation cost, after its first threshold and calibration blocks
had run. The fix retained the frozen algorithms, counts, coefficients and
field seeds. No held-out replicate was computed in either attempt. The
194 preliminary exact evaluations and 2,112 preliminary trajectory draws
from the second attempt are outside the completed-run manifest counts.
