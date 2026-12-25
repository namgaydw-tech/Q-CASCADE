# Phase 02 — Spatiotemporal quantum noise engine

## Objective and implementation

Implement reproducible synthetic spatial/temporal processes with valid
covariance and basic CPTP channels. The current engine provides stationary
multivariate OU and AR(1) processes, explicit physical time grids, PSD rejection,
amplitude damping, depolarization, and common-random-number replay.

## Experiments and results

`PILOT-VALIDATION-001` generated 30,000 three-dimensional AR(1) samples (1,000
burn-in) with coefficient 0.8. The measured lag-one correlation was 0.8017839;
maximum absolute stationary covariance error was 0.0196101. Generation took
3.84995 s and process RSS at recording was 83.07 MiB on CPU. Channel completeness,
PSD rejection, temporal statistics, physical-time handling, and reproducibility
tests passed.

## Baselines, limitations, and gate

There is no hardware or Aer fidelity baseline. Readout noise, gate-specific
errors, correlated stochastic Hamiltonians, idle injection, crosstalk channels,
abrupt drift, and independent trajectory validation remain absent. The measured
statistics are a single synthetic pilot seed, not hardware evidence.

**Tests: 5 noise-focused tests passed, 0 failed. Acceptance: PARTIAL. Next:
connect trajectories to scheduled quantum evolution and validate channel-level
statistics across seeds.**

## Continuation

Density-matrix evolution now applies correlated Z and ZZ fields on a 20 ns
physical grid and independent depolarization at scheduled gate ends. Tests
cover Bell, GHZ, QFT and random-unitary circuits, including an Aer density
matrix cross-check, analytic Bell phase, trace, positivity and reproducibility.
Acceptance remains PARTIAL for the full phase. Explicit abrupt drift, readout
and calibrated hardware noise are pending.

