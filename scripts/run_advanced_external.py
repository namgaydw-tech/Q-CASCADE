"""Licensed external benchmark intake and calibration-informed CPU pilot."""

from importlib.metadata import version
import json
import subprocess
import time
from urllib.request import urlopen

from mqt.bench import BenchmarkLevel, get_benchmark
import numpy as np
import torch
from qiskit import QuantumCircuit, qasm2, transpile
from qiskit.quantum_info import DensityMatrix, Operator, Statevector
from qiskit.transpiler.passes import RemoveBarriers

from generate_full_qsgt import ROOT, sha
from full_qsgt_select import features
from qcascade.benchmarks import BASIS
from qcascade.budget import BatchEvaluator
from qcascade.full_qsgt import FullQSGT
from qcascade.noise.device import DeviceCircuit
from qcascade.noise.evolution import Scenario
from qcascade.policy import lower_cvar
from qcascade.rewriting.actions import from_qiskit
from qcascade.rewriting.dynamic import simplify_dynamic
from qcascade.rewriting.routing import restore_virtual_output, route_restore
from qcascade.verification.instruments import compare_instruments, instrument
from qcascade.verification.partitions import permutation_fingerprint


CONFIG=ROOT/"configs/advanced_external.json"
OUT=ROOT/"artifacts/advanced_external"


def fetch(url):
    with urlopen(url,timeout=25) as response:
        return response.read()


def calibration_pilot(revision):
    base = f"https://raw.githubusercontent.com/Qiskit/qiskit-ibm-runtime/{revision}/qiskit_ibm_runtime/fake_provider/backends/manila/"
    raw, configuration = fetch(base+"props_manila.json"), fetch(base+"conf_manila.json")
    props, conf = json.loads(raw), json.loads(configuration)
    width = conf["n_qubits"]
    edges = tuple(sorted({tuple(sorted(e)) for e in conf["coupling_map"]}))
    unit_ns = {"ns":1,"us":1000,"ms":1000000,"s":1000000000}
    thermal = []
    clipped = []
    for index, entries in enumerate(props["qubits"]):
        params = {p["name"]:p for p in entries}
        t1,t2 = (params[key]["value"]*unit_ns[params[key]["unit"]] for key in ("T1","T2"))
        if t2 > 2*t1:
            clipped.append(index)
        thermal.append((t1,min(t2,2*t1)))
    # Use published gate times for a native X/CX population transfer. Backend
    # average gate errors include decoherence and are not added a second time.
    durations = {}
    for name, qubits in (("x",[0]),("cx",[0,1])):
        entry = next(g for g in props["gates"] if g["gate"]==name and g["qubits"]==qubits)
        parameter = next(p for p in entry["parameters"] if p["name"]=="gate_length")
        durations[name] = max(1,round(parameter["value"]*unit_ns[parameter["unit"]]))
    circuit = QuantumCircuit(width)
    circuit.x(0)
    circuit.cx(0,1)
    plan = DeviceCircuit(circuit, edges, durations)
    initial = DensityMatrix.from_int(0,2**width)
    state = plan.evolve(initial,np.zeros((plan.ticks,len(plan.signs))),thermal=thermal,gate_error={},tick_ns=1)
    ideal = Statevector.from_instruction(circuit).data
    return dict(snapshot_urls=[base+"props_manila.json",base+"conf_manila.json"],
                sha256=[sha(raw),sha(configuration)], snapshot_date=props["last_update_date"], thermal_ns=thermal,
                clipped_t2_wires=clipped, scheduled_ns=plan.ticks, gate_duration_ns=durations,
                fidelity=float(np.vdot(ideal,state.data@ideal).real), trace_error=float(abs(np.trace(state.data)-1)),
                scope="historic calibration-informed thermal-only simulation; no hardware jobs")


def load_surrogates(names):
    folder=ROOT/"artifacts/full_qsgt_training"
    runs=json.loads((folder/"results.json").read_bytes())["runs"]
    selected={}
    for name in names:
        row=min((r for r in runs if r["name"]==name and r["regime"]=="steps_exposure"),
                key=lambda r:(r["metrics"]["mae"],r["seed"]))
        path=folder/row["checkpoint"]
        assert sha(path.read_bytes())==row["checkpoint_sha256"]
        model=FullQSGT(row["kind"],32,row["ablation"]).eval()
        model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        selected[name]=(model,row)
    return selected


@torch.no_grad()
def evaluate_surrogates(models, prepared, scenario, first, labels):
    root,candidate=map(from_qiskit,prepared)
    ids=list(range(first,first+len(labels[0])))
    feature_sets=[features(root,c,scenario,ids) for c in (root,candidate)]
    entries=[]
    truth=np.asarray(labels)
    for name,(model,row) in models.items():
        start=time.perf_counter()
        result=[model(*xs, rewrite) for xs,rewrite in feature_sets]
        elapsed=time.perf_counter()-start
        fidelity=np.stack([choice[0].numpy() for choice in result])
        rank=np.stack([choice[2].numpy() for choice in result])
        delta=truth[1]-truth[0]
        good=abs(delta)>1e-10
        errors=fidelity-truth
        entries.append(dict(name=name,training_seed=row["seed"],checkpoint_sha256=row["checkpoint_sha256"],
                            parameters=row["parameters"],seconds=elapsed,mae=float(abs(errors).mean()),
                            rmse=float(np.sqrt(np.mean(errors**2))),rank_pairs=int(good.sum()),
                            rank_accuracy=float(np.mean(np.sign(rank[1]-rank[0])[good]==np.sign(delta[good]))) if good.any() else None,
                            tail_mae=float(np.mean([abs(lower_cvar(a,.1)-lower_cvar(b,.1)) for a,b in zip(fidelity,truth,strict=True)])),
                            predictions=fidelity.tolist()))
    return entries


def run():
    raw = CONFIG.read_bytes()
    if raw != subprocess.check_output(["git","show","HEAD:configs/advanced_external.json"],cwd=ROOT) or (OUT/"results.json").exists():
        raise RuntimeError("use committed configuration and a fresh output directory")
    cfg = json.loads(raw)
    if version("mqt.bench") != cfg["mqt_version"]:
        raise RuntimeError("use the configured MQT Bench version")
    start = time.perf_counter()
    torch.set_num_threads(1)
    models=load_surrogates(cfg["neural_conditions"])
    scenario = Scenario(**cfg["synthetic_scenario"])
    evaluator = BatchEvaluator()
    prior = {}
    for folder in ("budget_v2_confirmatory","final_extension","v3_locked","full_qsgt_locked"):
        for qasm in (ROOT/"artifacts"/folder).glob("*.qasm"):
            circ = qasm2.load(str(qasm))
            if circ.num_qubits <= 5:
                prior[permutation_fingerprint(circ)] = str(qasm.relative_to(ROOT))
    for split in ("train","development"):
        data = json.loads((ROOT/"artifacts/full_qsgt_data"/f"{split}.json").read_bytes())
        for row in data:
            if row["width"] <= 5:
                prior[permutation_fingerprint(qasm2.loads(row["original"]))] = f"paired/{split}/{row['root_sha256']}"
    base = f"https://raw.githubusercontent.com/pnnl/QASMBench/{cfg['qasmbench_revision']}/"
    cases = []
    for name, width in cfg["mqt_cases"]:
        cases.append((name, "MQT Bench", get_benchmark(name,BenchmarkLevel.ALG,width), None, "MIT"))
    license_sha = sha(fetch(base+"LICENSE"))
    for path in cfg["qasmbench_paths"]:
        source = fetch(base+path)
        circ = qasm2.loads(source.decode('utf-8'), custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS)
        cases.append((path.split('/')[1],base+path,circ,sha(source),"Battelle QASMBench license"))
    rows = []
    for i,(name,source,circuit,input_sha,license_name) in enumerate(cases):
        partition = "family-reserved" if name in {"adder_n4","ghz_dynamic"} else "development"
        row = dict(name=name,source=source,source_sha256=input_sha,license=license_name,partition=partition,
                   width=circuit.num_qubits)
        if name == "ghz_dynamic":
            candidate, removed = simplify_dynamic(circuit)
            ops = instrument(candidate)
            aggregate = sum(list(ops.values())[1:],next(iter(ops.values())))
            row.update(type="instrument",outcomes=len(ops),cptp=bool(aggregate.is_cptp()),removed=removed,
                       exact_comparison=compare_instruments(circuit,candidate))
        else:
            unitary = RemoveBarriers()(circuit.remove_final_measurements(inplace=False))
            native = transpile(unitary,basis_gates=BASIS,optimization_level=0,seed_transpiler=182)
            optimized = transpile(unitary,basis_gates=BASIS,optimization_level=3,seed_transpiler=182)
            edges = [(q,q+1) for q in range(unitary.num_qubits-1)]
            prepared = [route_restore(restore_virtual_output(c),edges) for c in (native,optimized)]
            assert all(Operator(unitary).equiv(Operator(c)) for c in prepared)
            digest = permutation_fingerprint(unitary)
            first = cfg["field_seed"]+1000*i
            results = []
            for c in prepared:
                fidelities = evaluator.evaluate([(from_qiskit(c),scenario,k) for k in range(first,first+cfg["fields"])])
                results.append(dict(size=c.size(),depth=c.depth(),cvar=lower_cvar(fidelities,.1),fidelity=fidelities,
                                    prepared_qasm_sha256=sha(qasm2.dumps(c).encode())))
            row.update(type="unitary",permutation_screen=digest,matched_archive=prior.get(digest),
                       first_field=first,results=results,neural=evaluate_surrogates(models,prepared,scenario,first,
                                                                                [r["fidelity"] for r in results]))
            prior[digest] = name
        rows.append(row)
        print(name,row["type"],row.get("matched_archive"),flush=True)
    result = dict(config_sha256=sha(raw),source_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                  license_url=base+"LICENSE",license_sha256=license_sha,rows=rows,calibration=calibration_pilot(cfg["ibm_snapshot_revision"]),
                  wall_seconds=time.perf_counter()-start,exact_calls=evaluator.actual)
    OUT.mkdir(parents=True,exist_ok=True)
    payload=(json.dumps(result,indent=2)+"\n").encode()
    (OUT/"results.json").write_bytes(payload)
    (OUT/"SHA256SUMS").write_bytes(f"{sha(payload)}  results.json\n".encode())


if __name__ == "__main__":
    run()
