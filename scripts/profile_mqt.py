"""Small external-benchmark and six-to-eight-qubit CPU profile."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time

from mqt.bench import BenchmarkLevel, get_benchmark
import numpy as np
from qiskit import qasm2, transpile

from qcascade.benchmarks import BASIS
from qcascade.attribution import prepare
from qcascade.budget import BatchEvaluator, field
from qcascade.noise.evolution import Scenario
from qcascade.rewriting.actions import from_qiskit

ROOT = Path(__file__).resolve().parents[1]


def main():
    scenario = Scenario(0.012, 0.045, 0.02, 5, 0.45)
    inputs = []
    for width in (3, 4, 5, 6, 7, 8):
        qc = get_benchmark("ghz", BenchmarkLevel.ALG, width)
        if qc.num_clbits:
            qc = qc.remove_final_measurements(inplace=False)
        qc = transpile(qc, basis_gates=BASIS, optimization_level=0, seed_transpiler=99)
        circuit = from_qiskit(qc)
        inputs.append((circuit, hashlib.sha256(qasm2.dumps(qc).encode()).hexdigest()))

    def measure(item):
        circuit, digest = item
        prepared = prepare(circuit)
        paths = [field(circuit.qubit_count, prepared.duration, scenario, seed) for seed in range(8)]
        start = time.perf_counter()
        scalar = [prepared.metrics(scenario, path)[0] for path in paths]
        scalar_seconds = time.perf_counter() - start
        timer = time.perf_counter()
        batch = BatchEvaluator().evaluate([(circuit, scenario, seed) for seed in range(8)])
        batch_seconds = time.perf_counter() - timer
        np.testing.assert_allclose(scalar, batch, rtol=0, atol=1e-12)
        return dict(width=circuit.qubit_count, input_qasm_sha256=digest,
                    scalar_seconds=scalar_seconds, batch_seconds=batch_seconds,
                    max_error=float(np.max(np.abs(np.asarray(scalar) - batch))),
                    mean_fidelity=float(np.mean(batch)), samples=batch)

    serial = [measure(item) for item in inputs]
    timer = time.perf_counter()
    with ThreadPoolExecutor(max_workers=2) as pool:
        parallel = list(pool.map(measure, inputs))
    data = dict(source="https://github.com/munich-quantum-toolkit/bench",
                license="MIT", mqt_bench=importlib.metadata.version("mqt.bench"),
                requested=192, actual=192,
                serial=serial, parallel=parallel, parallel_wall_seconds=time.perf_counter() - timer)
    target = ROOT / "artifacts/budget_v2_diagnostics/mqt_profile.json"
    target.write_bytes((json.dumps(data, indent=2) + "\n").encode())
    print([(r["width"], r["max_error"], r["batch_seconds"]) for r in serial])


if __name__ == "__main__":
    main()
