"""Check conditional trajectory means and profile sparse gate evolution."""

import json
from pathlib import Path
import time

import numpy as np
import psutil
from qiskit import QuantumCircuit

from qcascade.attribution import prepare
from qcascade.benchmarks import benchmark
from qcascade.noise.evolution import Scenario, history
from qcascade.rewriting.actions import from_qiskit
from qcascade.trajectories import trajectory_fidelities
from run_v3_pilot import duration


def main():
    rows = []
    scenario = Scenario(.039, .032, .025, 7, .47)
    for i, (width, family, count) in enumerate([
        (5, "ghz", 2048), (5, "random", 2048), (8, "ghz", 2048),
        (10, "ghz", 96), (12, "ghz", 96), (16, "ghz", 16),
    ]):
        if family == "random":
            c = benchmark(family, width, 89129)
        else:
            qc = QuantumCircuit(width)
            qc.h(0)
            for q in range(width-1):
                qc.cx(q, q+1)
            c = from_qiskit(qc)
        noise_seed, pauli_seed = 74100000+i, 74101000+i
        path = history(width, duration(c), scenario, noise_seed)
        start = time.perf_counter()
        samples = trajectory_fidelities(c, scenario, path, count, pauli_seed)
        elapsed = time.perf_counter()-start
        assert np.all((samples >= -1e-12) & (samples <= 1+1e-12))
        expected = prepare(c).metrics(scenario, path)[0] if width <= 8 else None
        bound = float(np.sqrt(np.log(2*3/.01)/(2*count))) if expected is not None else None
        error = abs(float(samples.mean())-expected) if expected is not None else None
        if expected is not None and error > bound:
            raise RuntimeError("trajectory mean outside simultaneous 99% Hoeffding radius")
        rows.append(dict(width=width, family=family, draws=count, reference=expected,
                         mean=float(samples.mean()), absolute_error=error, hoeffding_radius=bound,
                         standard_error=float(samples.std(ddof=1)/np.sqrt(count)),
                         seconds=elapsed, noise_seed=noise_seed, pauli_seed=pauli_seed, samples=samples.tolist()))
        print(width, family, error, elapsed, flush=True)
    out = Path(__file__).resolve().parents[1] / "artifacts/v3_hardware"
    out.mkdir(parents=True, exist_ok=True)
    data = dict(rows=rows, exact_calls=3, draws=sum(x["draws"] for x in rows),
                peak_working_set_mib=psutil.Process().memory_info().peak_wset/2**20,
                backend="cpu")
    (out / "trajectory_validation.json").write_bytes((json.dumps(data, indent=2) + "\n").encode())


if __name__ == "__main__":
    main()
