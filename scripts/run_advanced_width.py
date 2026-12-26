"""Verified wide-circuit search with trajectory selection and fresh evaluation."""

import json
import subprocess
import time

import numpy as np
import psutil
from qiskit import QuantumCircuit, qasm2
from qiskit.quantum_info import Operator
from scipy.stats import t

from generate_full_qsgt import ROOT, sha
from qcascade.budget import BatchEvaluator
from qcascade.noise.evolution import Scenario, history
from qcascade.policy import duration_ticks, lower_cvar
from qcascade.rewriting.actions import from_qiskit, to_qiskit
from qcascade.rewriting.local_proofs import local_successors
from qcascade.trajectories import trajectory_fidelities


CONFIG = ROOT/"configs/advanced_width.json"
OUT = ROOT/"artifacts/advanced_width"


def make_root(width, seed):
    rng = np.random.default_rng([seed,width])
    circuit = QuantumCircuit(width)
    for q in range(width):
        circuit.rx(float(rng.uniform(-1.3,1.3)),q)
    for q in range(0,width-1,2):
        circuit.cx(q,q+1)
    for q in range(1,width-1,2):
        circuit.rz(float(rng.uniform(-1,1)),q)
        circuit.cx(q,q+1)
    # Plant individually certified opportunities in both gate classes.
    circuit.cx(0,1)
    circuit.rz(.37,width-1)
    circuit.cx(0,1)
    circuit.rx(.2,1)
    circuit.rx(.4,1)
    circuit.h(width-1)
    circuit.h(width-1)
    return from_qiskit(circuit)


def shortlist(root, cap, depth):
    beam = [(root, ())]
    seen = {root}
    for _ in range(depth):
        enlarged = list(beam)
        for candidate, trace in beam:
            for successor, step in local_successors(candidate):
                if successor not in seen:
                    seen.add(successor)
                    enlarged.append((successor, trace+(step,)))
        beam = sorted(enlarged, key=lambda node: (duration_ticks(node[0]), len(node[0].operations)))[:cap]
    return list({root: (), **dict(beam)}.items()), len(seen)


def run():
    raw = CONFIG.read_bytes()
    if raw != subprocess.check_output(["git","show","HEAD:configs/advanced_width.json"],cwd=ROOT) or (OUT/"results.json").exists():
        raise RuntimeError("freeze the new width experiment and use an unpopulated archive")
    cfg = json.loads(raw)
    scenarios = [Scenario(**s) for s in cfg["scenarios"]]
    overall = time.perf_counter()
    rows = []
    for i,width in enumerate(cfg["widths"]):
        root = make_root(width,cfg["root_seed"])
        start = time.perf_counter()
        candidates, generated = shortlist(root,cfg["candidates"]-1,cfg["depth"])
        if width <= 8:
            operator = Operator(to_qiskit(root))
            assert all(operator.equiv(Operator(to_qiskit(c))) for c,_ in candidates)
        selection_count, evaluation_count, draws = (cfg[name][i] for name in ("selection_fields","evaluation_fields","inner_draws"))
        base = 521000031+10000*i
        ticks = int(max(duration_ticks(c) for c,_ in candidates))

        def sample(circuit, scenario, first, count, inner_draws):
            return [trajectory_fidelities(circuit,scenario,history(width,ticks,scenario,k),inner_draws,k+37000).tolist()
                    for k in range(first,first+count)]

        options = []
        for c, trace in candidates:
            trial = [sample(c,s,base+j*100,selection_count,draws) for j,s in enumerate(scenarios)]
            options.append(dict(proof_steps=trace, qasm=qasm2.dumps(to_qiskit(c)), ticks=duration_ticks(c),
                                gate_count=len(c.operations), selection_draws=trial,
                                selection_score=min(float(np.mean(v)) for v in trial)))
        choice = int(np.argmax([item["selection_score"] for item in options]))
        select_seconds = time.perf_counter()-start
        chosen = candidates[choice][0]
        outcomes = []
        for j,s in enumerate(scenarios):
            first = base+1000+j*100
            a,b = (sample(c,s,first,evaluation_count,draws) for c in (root,chosen))
            delta = (np.asarray(b)-a).mean(axis=1)
            half_width = float(t.ppf(.975,evaluation_count-1)*np.std(delta,ddof=1)/np.sqrt(len(delta)))
            outcomes.append(dict(first_field=first, reference=a, chosen=b, reference_mean=float(np.mean(a)),
                                 chosen_mean=float(np.mean(b)), mean_delta=float(delta.mean()), half_width=half_width))
        # The configured field counts cannot justify tail inference at these widths.
        assert evaluation_count < cfg["minimum_tail_histories"]
        checks = []
        if width <= 8:
            s = scenarios[0]
            reference_fields = cfg["reference_fields"]
            first = base+2000
            high = BatchEvaluator().evaluate([(chosen,s,k) for k in range(first,first+reference_fields)])
            approx = sample(chosen,s,first,reference_fields,cfg["reference_inner_draws"])
            checks = [dict(first_field=first,exact=high,trajectories=approx,
                           mean_error=float((np.mean(approx,axis=1)-high).mean()),
                           rmse=float(np.sqrt(np.mean((np.mean(approx,axis=1)-high)**2))))]
        rows.append(dict(width=width,generated=generated,selected=choice,candidates=options,holdout=outcomes,
                         selection_calls=len(candidates)*len(scenarios)*selection_count*draws,
                         evaluation_calls=2*len(scenarios)*evaluation_count*draws,select_seconds=select_seconds,
                         reference_checks=checks,reference_exact_calls=cfg["reference_fields"]*len(checks),
                         reference_trajectory_calls=cfg["reference_fields"]*cfg["reference_inner_draws"]*len(checks)))
        print(width, generated, choice, [(x["mean_delta"],x["half_width"]) for x in outcomes],flush=True)
    memory = psutil.Process().memory_info()
    outcome = dict(config_sha256=sha(raw),source_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                   wall_seconds=time.perf_counter()-overall,peak_mib=getattr(memory,"peak_wset",memory.rss)/2**20,rows=rows)
    OUT.mkdir(parents=True,exist_ok=True)
    payload = (json.dumps(outcome,indent=2)+"\n").encode()
    (OUT/"results.json").write_bytes(payload)
    (OUT/"SHA256SUMS").write_bytes(f"{sha(payload)}  results.json\n".encode())


if __name__ == "__main__":
    run()
