"""Local-proof trajectory rewrite pilot at widths beyond dense simulation."""

import json
import time

import numpy as np
from qiskit import QuantumCircuit, qasm2

from generate_full_qsgt import ROOT
from qcascade.noise.evolution import Scenario, history
from qcascade.rewriting.actions import from_qiskit, to_qiskit
from qcascade.trajectories import trajectory_fidelities
from run_budget_v2 import write
from run_v3_pilot import duration


def main():
    scenario = Scenario(.024,.035,.019,6,.45)
    rows = []
    for width, paths, draws in [(10,8,128),(12,8,128),(16,3,48)]:
        a = QuantumCircuit(width)
        a.h(0)
        for q in range(width-1):
            a.cx(q,q+1)
        b = a.copy()
        b.cx(width-2,width-1)
        b.cx(width-2,width-1)
        # A symbolic local proof: identical consecutive CNOTs are inverse.
        # Remaining gates are untouched, so the equality extends by composition.
        c,d = from_qiskit(a),from_qiskit(b)
        assert c.operations == d.operations[:-2] and d.operations[-2] == d.operations[-1]
        before = time.perf_counter()
        variants = []
        for i in range(paths):
            seed = 97500000+1000*width+i
            field = history(width,duration(d),scenario,seed)
            x = trajectory_fidelities(c,scenario,field,draws,seed+100000)
            y = trajectory_fidelities(d,scenario,field,draws,seed+100000)
            variants.append(dict(seed=seed, simplified=x.tolist(), redundant=y.tolist(),
                                 conditional_delta=float((x-y).mean())))
        difference = np.array([r["conditional_delta"] for r in variants])
        rows.append(dict(width=width, draws_per_path=draws, paths=paths, trial_count=2*paths*draws,
                         simplified=qasm2.dumps(to_qiskit(c)), redundant=qasm2.dumps(to_qiskit(d)),
                         seconds=time.perf_counter()-before, paired_mean_delta=float(difference.mean()),
                         circuit_path_standard_error=float(difference.std(ddof=1)/np.sqrt(paths)),
                         fields=variants, scenario=vars(scenario)))
        print(width,rows[-1]["seconds"],flush=True)
    out = ROOT/"artifacts/full_qsgt_scale"
    out.mkdir(parents=True,exist_ok=True)
    write(out/"results.json",dict(rows=rows,evaluation="trajectory mean only; no upper-width CVaR"))


if __name__ == "__main__":
    main()
