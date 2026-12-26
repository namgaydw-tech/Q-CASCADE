"""Profile synthetic topology, timing, and channel controls with exact references."""

import json
import subprocess
import time

import numpy as np
import psutil
from qiskit import QuantumCircuit, qasm2, transpile
from qiskit.quantum_info import Choi, DensityMatrix, Operator, Statevector, SuperOp, average_gate_fidelity, process_fidelity
from qiskit_aer import AerSimulator
from qiskit_aer.noise import depolarizing_error, thermal_relaxation_error

from generate_full_qsgt import ROOT, sha
from qcascade.noise.device import DeviceCircuit, Drift, coupling_edges, device_history, readout, spatial_covariance
from qcascade.policy import lower_cvar
from qcascade.rewriting.routing import route_restore
from qcascade.scheduling import schedule_asap


CONFIG = ROOT/"configs/advanced_device.json"
OUT = ROOT/"artifacts/advanced_device"


def aer_reference(circuit, device, path, profile, thermal):
    """Compose independently implemented Aer channels on the declared ticks."""
    width = device.width
    program = QuantumCircuit(width)
    events = [[] for _ in range(device.ticks)]
    plan = schedule_asap([(i.operation.name, tuple(circuit.find_bit(q).index for q in i.qubits))
                          for i in circuit.data], profile["durations"])
    for item, gate in zip(circuit.data, plan, strict=True):
        events[int(gate.end)-1].append((item.operation, gate.qubits))
    indices = np.arange(2**width)
    for tick, gates in enumerate(events):
        phi = np.zeros(len(indices))
        for q in range(width):
            phi += profile["noise"]["z"]*path[tick,q]*(-1)**((indices >> q) & 1)
        for j,(a,b) in enumerate(device.edges, width):
            phi += profile["noise"]["zz"]*path[tick,j]*(-1)**(((indices >> a) ^ (indices >> b)) & 1)
        program.unitary(np.diag(np.exp(-.5j*phi)), range(width))
        for q,(t1,t2,population) in enumerate(thermal):
            program.append(thermal_relaxation_error(t1,t2,profile["tick_ns"],population), [q])
        for gate, qubits in gates:
            program.append(gate, qubits)
            for q in qubits:
                program.append(depolarizing_error(profile["gate_error"][gate.name],1), [q])
    program.save_superop()
    engine = AerSimulator(method="superop", max_parallel_threads=1)
    return SuperOp(engine.run(program).result().data(0)["superop"])


def dense_channel(device, path, evolve):
    dimension = 2**device.width
    column = np.eye(dimension**2, dtype=complex)
    return SuperOp(np.stack([evolve(device, DensityMatrix(x.reshape(dimension, dimension, order="F")), path).data.ravel(order="F")
                            for x in column], axis=1))


def run():
    config_raw = CONFIG.read_bytes()
    if config_raw != subprocess.check_output(["git", "show", "HEAD:configs/advanced_device.json"], cwd=ROOT):
        raise RuntimeError("commit the development configuration before evaluation")
    if (OUT/"results.json").exists():
        raise RuntimeError("use a separate checkout to rerun")
    cfg = json.loads(config_raw)
    begin = time.perf_counter()
    width = cfg["width"]
    noise = cfg["noise"]
    thermal = cfg["thermal_ns"]

    def evolve(device, state, path, amp=1., drift=None, thermal=thermal):
        return device.evolve(state, path, thermal=thermal, gate_error=cfg["gate_error"],
                             z=amp*noise["z"], zz=amp*noise["zz"], drift=drift, tick_ns=cfg["tick_ns"])

    fixture = QuantumCircuit(2)
    fixture.h(0)
    fixture.cx(0, 1)
    fixture.rx(.4, 1)
    prepared = DeviceCircuit(fixture, [(0,1)], cfg["durations"])
    path = device_history(2, prepared.edges, prepared.ticks, noise["spatial"], noise["correlation_ticks"], 381)
    reference = aer_reference(fixture, prepared, path, cfg, thermal[:2])
    actual = dense_channel(prepared, path, lambda p,s,h:evolve(p,s,h,thermal=thermal[:2]))
    ideal_channel = Operator(fixture)
    choi = Choi(actual).data
    error = float(np.max(np.abs(Choi(reference).data-choi)))
    if not actual.is_cptp() or error >= 1e-9:
        raise RuntimeError("device channel failed the independent Aer check")
    metrics = dict(max_choi_error=error, min_choi_eigenvalue=float(np.linalg.eigvalsh(choi).min()),
                   process_fidelity=float(process_fidelity(actual, ideal_channel)),
                   average_gate_fidelity=float(average_gate_fidelity(actual, ideal_channel)), basis_evolutions=16)

    logical = QuantumCircuit(width)
    logical.h(0)
    logical.cx(0, width-1)
    logical.rz(.56, width-1)
    logical.cx(width-1, 1)
    logical.rx(.31, 1)
    logical.rx(-.31, 1)
    logical.h(2)
    expected = Statevector.from_instruction(logical).data
    expected_density = np.outer(expected, expected.conj())
    initial = DensityMatrix.from_int(0, 2**width)
    rows = []
    for topology in cfg["topologies"]:
        edges = coupling_edges(topology, width)
        root_clock = time.perf_counter()
        routed = route_restore(logical, edges)
        timing = time.perf_counter()-root_clock
        compiler_clock = time.perf_counter()
        simplified = transpile(logical, basis_gates=["rx", "rz", "sx", "x", "cx"], optimization_level=3, seed_transpiler=718)
        qiskit_routed = route_restore(simplified, edges)
        compiler_time = time.perf_counter()-compiler_clock
        assert Operator(logical).equiv(Operator(qiskit_routed))
        for method, circuit, compile_time in (("route_restore",routed,timing),("qiskit_l3_then_route",qiskit_routed,compiler_time)):
            for condition in cfg["conditions"]:
                device = DeviceCircuit(circuit, edges, cfg["durations"], gate_index_clock=condition == "gate_index_clock")
                drift = {"gradual_drift":Drift(2,5,1.8), "abrupt_drift":Drift(5,0,1.8)}.get(condition)
                spatial = 0. if condition == "independent_space" else noise["spatial"]
                amp = .5 if condition == "half_amplitude" else 1.
                samples = []
                row_start = time.perf_counter()
                for seed in range(cfg["field_seed"],cfg["field_seed"]+cfg["fields"]):
                    field = device_history(width, edges, device.ticks, spatial, noise["correlation_ticks"], seed)
                    final = evolve(device, initial, field, amp, drift).data
                    physical = final.diagonal().real
                    measured = readout(physical, cfg["readout"])
                    ideal_p = abs(expected)**2
                    minimum = float(np.linalg.eigvalsh(final).min())
                    trace_error = float(abs(np.trace(final)-1))
                    if minimum < -1e-9 or trace_error > 1e-9:
                        raise RuntimeError("invalid density matrix")
                    samples.append(dict(seed=seed, fidelity=float(np.vdot(expected, final @ expected).real),
                                        tvd=float(.5*sum(abs(measured-ideal_p))), probabilities=measured.tolist(),
                                        trace_distance=float(.5*sum(abs(np.linalg.eigvalsh(final-expected_density)))),
                                        trace_error=trace_error, min_eigenvalue=minimum))
                cvar = {str(a):lower_cvar([x["fidelity"] for x in samples], a) for a in cfg["cvar_levels"]}
                rows.append(dict(topology=topology, method=method, condition=condition,
                                 depth=circuit.depth(), size=circuit.size(), two_qubit=sum(len(x.qubits)==2 for x in circuit.data),
                                 qasm=qasm2.dumps(circuit), ideal_probabilities=(abs(expected)**2).tolist(),
                                 compile_seconds=compile_time, seconds=time.perf_counter()-row_start, ticks=device.ticks,
                                 covariance_min_eigenvalue=float(np.linalg.eigvalsh(spatial_covariance(width, edges, spatial)).min()),
                                 cvar=cvar, samples=samples))
        print(topology, 'completed', flush=True)
    elapsed = time.perf_counter()-begin
    memory = psutil.Process().memory_info()
    result = dict(source_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                  config_sha256=sha(config_raw), scope=cfg["scope"], width=width, wall_seconds=elapsed,
                  working_set_peak_mib=getattr(memory,"peak_wset",memory.rss)/2**20,
                  heavy_hex_19_edges=coupling_edges("heavy_hex",19), independent_channel=metrics, rows=rows,
                  exact_calls=sum(len(row["samples"]) for row in rows))
    OUT.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(result,indent=2)+"\n").encode()
    (OUT/"results.json").write_bytes(payload)
    (OUT/"SHA256SUMS").write_bytes(f"{sha(payload)}  results.json\n".encode())


if __name__ == "__main__":
    run()
