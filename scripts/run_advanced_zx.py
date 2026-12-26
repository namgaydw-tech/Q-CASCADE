"""Run a pinned PyZX baseline with numerical acceptance and physical routing."""

import json
import subprocess
import time

import pyzx
from qiskit import qasm2, transpile
from qiskit.quantum_info import Operator

from generate_full_qsgt import ROOT, inputs, sha
from qcascade.benchmarks import BASIS
from qcascade.budget import BatchEvaluator
from qcascade.noise.evolution import Scenario, edges
from qcascade.policy import lower_cvar
from qcascade.rewriting.actions import from_qiskit, to_qiskit
from qcascade.rewriting.routing import restore_virtual_output, route_restore
from qcascade.verification import equivalent_up_to_global_phase


CONFIG=ROOT/"configs/advanced_zx.json"
OUT=ROOT/"artifacts/advanced_zx"


def run():
    raw=CONFIG.read_bytes()
    if raw!=subprocess.check_output(["git","show","HEAD:configs/advanced_zx.json"],cwd=ROOT) or (OUT/"results.json").exists():
        raise RuntimeError("require a committed ZX experiment and new output archive")
    cfg=json.loads(raw)
    if pyzx.__version__!=cfg["pyzx_version"]:
        raise RuntimeError("use pinned PyZX version")
    simulator=BatchEvaluator()
    scenario=Scenario(**cfg["scenario"])
    rows=[]
    start=time.perf_counter()
    for i,(family,width,seed) in enumerate(cfg["cases"]):
        original=to_qiskit(inputs(family,width,seed))
        ideal=Operator(original).data
        coupling=edges(width)
        before=time.perf_counter()
        adapted=transpile(original,basis_gates=["h","x","z","s","sdg","t","tdg","rx","rz","cx","cz"],
                          optimization_level=0,seed_transpiler=81)
        extracted=None
        reject=None
        try:
            diagram=pyzx.Circuit.from_qasm(qasm2.dumps(adapted)).to_graph()
            pyzx.simplify.full_reduce(diagram)
            extracted=qasm2.loads(pyzx.extract_circuit(diagram).to_qasm(),custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS)
        except (TypeError,ValueError,KeyError,NotImplementedError) as error:
            reject=f"{type(error).__name__}: {error}"
        if extracted is not None and not equivalent_up_to_global_phase(ideal,Operator(extracted).data,cfg["unitary_tolerance"]):
            reject="extraction failed the phase-insensitive numerical check"
        results=[]
        zx_conversion=time.perf_counter()-before
        for name,c in (("original",original),("qiskit_l3",original),("pyzx",extracted)):
            if name=="pyzx" and (c is None or reject is not None):
                continue
            before=time.perf_counter()
            native=transpile(c,basis_gates=BASIS,optimization_level=3 if name=="qiskit_l3" else 0,seed_transpiler=81)
            routed=route_restore(restore_virtual_output(native),coupling)
            elapsed=time.perf_counter()-before+(zx_conversion if name=="pyzx" else 0.)
            assert equivalent_up_to_global_phase(ideal,Operator(routed).data,cfg["unitary_tolerance"])
            first=cfg["field_seed"]+1000*i
            fidelities=simulator.evaluate([(from_qiskit(routed),scenario,k) for k in range(first,first+cfg["fields"])])
            results.append(dict(method=name,seconds=elapsed,gates=routed.size(),depth=routed.depth(),
                                fidelity=fidelities,cvar=lower_cvar(fidelities,.1),qasm=qasm2.dumps(routed)))
        rows.append(dict(family=family,width=width,input=qasm2.dumps(original),rejection=reject,results=results))
        print(family,reject,[(x["method"],x["gates"]) for x in results],flush=True)
    payload=(json.dumps(dict(source_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                             config_sha256=sha(raw),wall_seconds=time.perf_counter()-start,exact_calls=simulator.actual,
                             pyzx_version=pyzx.__version__,rows=rows),indent=2)+"\n").encode()
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"results.json").write_bytes(payload)
    (OUT/"SHA256SUMS").write_bytes(f"{sha(payload)}  results.json\n".encode())


if __name__=="__main__":
    run()
