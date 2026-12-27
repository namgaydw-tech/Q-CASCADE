"""Pinned calibration-informed channels with an independent Aer replay."""

import json
import subprocess

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import DensityMatrix, SuperOp, Statevector, average_gate_fidelity
from qiskit_aer import AerSimulator
from qiskit_aer.noise import depolarizing_error, thermal_relaxation_error

from generate_full_qsgt import ROOT,sha
from qcascade.noise.channels import thermal_kraus
from qcascade.noise.device import DeviceCircuit, Drift, readout
from qcascade.scheduling import schedule_asap
from run_advanced_external import fetch
from qiskit.quantum_info import Kraus


OUT=ROOT/"artifacts/final_calibration"
REVISION="284843de7c0edd6b45b7d5a2b8ee4ccee85db246"
DT=10
UNIT_NS={"ns":1,"us":1000,"ms":1000000,"s":1000000000}


def replay_snapshot(backend="manila"):
    base=f"https://raw.githubusercontent.com/Qiskit/qiskit-ibm-runtime/{REVISION}/qiskit_ibm_runtime/fake_provider/backends/{backend}/"
    files=(f"props_{backend}.json",f"conf_{backend}.json")
    raw,conf=[fetch(base+x) for x in files]
    props,device=json.loads(raw),json.loads(conf)
    width=device['n_qubits']
    arcs=tuple(map(tuple,device['coupling_map']))
    edges=tuple(sorted({tuple(sorted(e)) for e in arcs}))
    thermal=[]
    flips=[]
    for entries in props['qubits']:
        p={x['name']:x for x in entries}
        t1,t2=(p[k]['value']*UNIT_NS[p[k]['unit']] for k in ('T1','T2'))
        thermal.append((t1,min(t2,2*t1)))
        flips.append(tuple(p[k]['value'] for k in ('prob_meas1_prep0','prob_meas0_prep1')))
    duration, rates, records={},{},[]
    for gate in props['gates']:
        name,sites=gate['gate'],tuple(gate['qubits'])
        if name not in {'x','sx','rz','cx'}: continue
        parameters={p['name']:p for p in gate['parameters']}
        if not {'gate_length','gate_error'} <= parameters.keys(): continue
        length=parameters['gate_length']
        length_ns=length['value']*UNIT_NS[length['unit']]
        ticks=max(1,round(length_ns/DT))
        ops=[SuperOp(Kraus(list(thermal_kraus(*thermal[q],ticks*DT)))) for q in sites]
        local=ops[0] if len(ops)==1 else ops[1].tensor(ops[0])
        thermal_fidelity=float(average_gate_fidelity(local))
        target=1-parameters['gate_error']['value']
        d=2**len(sites)
        fraction=(thermal_fidelity-target)/(thermal_fidelity-1/d)
        key=(name,sites)
        duration[key]=ticks
        rates[key]=float(np.clip(fraction,0,1))
        records.append(dict(gate=name,sites=sites,reported_duration_ns=length_ns,used_ticks=ticks,
                            thermal_fidelity=thermal_fidelity,reported_fidelity=target,joint_depolarization=rates[key],
                            clipped=not 0<=fraction<=1))
    qc=QuantumCircuit(width)
    if backend=="manila":
        qc.sx(0); qc.x(3); qc.rz(.37,0); qc.cx(0,1); qc.cx(3,2); qc.sx(1); qc.cx(1,2)
    else:
        a,b,c=next((a,b,c) for a,b in sorted(arcs) for u,c in sorted(arcs)
                   if u==b and c!=a and ("cx",(a,b)) in duration and ("cx",(b,c)) in duration)
        qc.sx(a); qc.x(c); qc.rz(.37,a); qc.cx(a,b); qc.sx(b); qc.cx(b,c); qc.rz(-.23,c)
    fixture=DeviceCircuit(qc,edges,duration)
    ideal=Statevector.from_instruction(qc).data
    initial=DensityMatrix.from_int(0,2**width)
    plan=schedule_asap([(i.operation.name,tuple(qc.find_bit(q).index for q in i.qubits)) for i in qc.data],duration)
    events=[[] for _ in range(fixture.ticks)]
    for item,slot in zip(qc.data,plan,strict=True): events[int(slot.end)-1].append((item.operation,slot.qubits))
    rows=[]
    for name,drift in (("constant",None),("gradual",Drift(5,17,1.4)),("abrupt",Drift(14,0,1.4))):
        actual=fixture.evolve(initial,np.zeros((fixture.ticks,len(fixture.signs))),thermal=thermal,
                              gate_error={},native_error=rates,drift=drift,tick_ns=DT)
        replay=QuantumCircuit(width)
        for tick,gates in enumerate(events):
            rate=1 if drift is None else drift.rate(tick)
            for q,(t1,t2) in enumerate(thermal): replay.append(thermal_relaxation_error(t1,t2,DT*rate),[q])
            for op,sites in gates:
                replay.append(op,sites)
                p=rates[(op.name,sites)]
                replay.append(depolarizing_error(1-(1-p)**rate,len(sites)),sites)
        replay.save_density_matrix()
        reference=DensityMatrix(AerSimulator(method='density_matrix',max_parallel_threads=1).run(replay).result().data(0)['density_matrix'])
        joint=np.array([[1.]])
        for p01,p10 in reversed(flips): joint=np.kron(joint,[[1-p01,p10],[p01,1-p10]])
        actual_dist=readout(actual.probabilities(),flips)
        max_error=float(abs(actual.data-reference.data).max())
        readout_error=float(abs(actual_dist-joint@reference.probabilities()).max())
        assert max_error<1e-10 and readout_error<1e-10
        rows.append(dict(condition=name,max_density_error=max_error,max_readout_error=readout_error,
                         fidelity=float(np.vdot(ideal,actual.data@ideal).real),readout=actual_dist.tolist(),
                         tvd=float(.5*abs(actual_dist-abs(ideal)**2).sum()),trace_error=float(abs(np.trace(actual.data)-1))))
    return dict(snapshot=props['last_update_date'],revision=REVISION,sources=[base+f for f in files],
                source_sha256=[sha(raw),sha(conf)],source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                rows=rows,thermal=thermal,readout=flips,gate_profiles=records,tick_ns=DT,ticks=fixture.ticks,
                scope="historical calibration-informed simulation with synthetic drift controls")


def run():
    if OUT.exists(): raise RuntimeError("retain the existing calibration evidence")
    result=replay_snapshot()
    OUT.mkdir()
    payload=(json.dumps(result,indent=2)+"\n").encode()
    (OUT/"results.json").write_bytes(payload)
    (OUT/"SHA256SUMS").write_bytes(f"{sha(payload)}  results.json\n".encode())
    print(len(result['gate_profiles']),result['ticks'],[(x['condition'],x['max_density_error'],x['fidelity']) for x in result['rows']],flush=True)


if __name__=="__main__": run()
