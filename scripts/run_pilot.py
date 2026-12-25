"""Run a small, deterministic validation pilot and write provenance artifacts."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import psutil
import qiskit
import qiskit_aer
from qiskit import QuantumCircuit, transpile

from qcascade.circuits import Circuit, Operation
from qcascade.noise import SpatiotemporalNoiseGenerator
from qcascade.rewriting import cancel_inverse_pair, fuse_adjacent_rotations


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "pilot_noise.json"
OUTPUT = ROOT / "artifacts" / "pilot" / "pilot_metrics.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_commit() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True,
        capture_output=True, text=True,
    ).stdout.strip()


def qiskit_pilot() -> list[dict[str, object]]:
    circuits: list[tuple[str, QuantumCircuit]] = []
    bell = QuantumCircuit(2)
    bell.h(0); bell.cx(0, 1); bell.cx(0, 1); bell.cx(0, 1)
    circuits.append(("bell_redundant", bell))
    ghz = QuantumCircuit(3)
    ghz.h(0); ghz.cx(0, 1); ghz.cx(1, 2); ghz.x(2); ghz.x(2)
    circuits.append(("ghz_redundant", ghz))
    rotations = QuantumCircuit(1)
    rotations.rz(0.2, 0); rotations.rz(-0.7, 0); rotations.rx(0.3, 0); rotations.rx(-0.3, 0)
    circuits.append(("rotation_chain", rotations))
    rows = []
    for name, circuit in circuits:
        optimized = transpile(circuit, basis_gates=["rz", "sx", "x", "cx"], optimization_level=3, seed_transpiler=481)
        rows.append({
            "circuit": name,
            "input_depth": circuit.depth(),
            "input_gates": circuit.size(),
            "optimized_depth": optimized.depth(),
            "optimized_gates": optimized.size(),
        })
    return rows


def main() -> None:
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    covariance = np.asarray(config["spatial_covariance"], dtype=float)
    start = time.perf_counter()
    trajectory = SpatiotemporalNoiseGenerator(covariance, config["seed"]).autoregressive(30000, 0.8)
    noise_seconds = time.perf_counter() - start
    values = trajectory.values[1000:]
    empirical = np.cov(values.T)
    lag = float(np.corrcoef(values[:-1, 0], values[1:, 0])[0, 1])

    rewrites = [
        cancel_inverse_pair(Circuit(1, (Operation("X", (0,)), Operation("X", (0,)))), 0),
        fuse_adjacent_rotations(Circuit(1, (Operation("RZ", (0,), 0.2), Operation("RZ", (0,), -0.7))), 0),
    ]
    process = psutil.Process()
    metrics = {
        "schema_version": 1,
        "synthetic_noise": True,
        "git_commit": git_commit(),
        "config_sha256": sha256(CONFIG),
        "software": {
            "python": platform.python_version(),
            "qiskit": qiskit.__version__,
            "qiskit_aer": qiskit_aer.__version__,
            "numpy": np.__version__,
        },
        "noise_validation": {
            "samples": 30000,
            "burn_in": 1000,
            "target_ar1": 0.8,
            "empirical_ar1": lag,
            "max_abs_covariance_error": float(np.max(np.abs(empirical - covariance))),
            "generation_seconds": noise_seconds,
        },
        "rewrite_validation": {
            "attempted": len(rewrites),
            "accepted": sum(item is not None and item.equivalent for item in rewrites),
        },
        "qiskit_transpilation": qiskit_pilot(),
        "process_rss_mib": process.memory_info().rss / (1024**2),
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    OUTPUT.with_suffix(".json.sha256").write_text(f"{sha256(OUTPUT)}  {OUTPUT.name}\n", encoding="ascii")
    print(json.dumps(metrics, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

