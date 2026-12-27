"""Paired spatial, temporal, drift and clock contrasts on a native fixture."""

import json
import subprocess

import numpy as np
from qiskit import QuantumCircuit, qasm2
from qiskit.quantum_info import Choi, DensityMatrix, Operator, Statevector, SuperOp, process_fidelity

from generate_full_qsgt import ROOT,sha
from qcascade.noise.device import DeviceCircuit,Drift,device_history,readout
from qcascade.policy import lower_cvar
from qcascade.statistics import holm_adjust,paired_signflip

OUT=ROOT/'artifacts/final_noise_controls'
SETTINGS={"field_seed":87168421,"histories":16,"alphas":[.05,.10,.20,.25],"bootstrap_seed":93252,
          "z":.038,"zz":.026,"spatial":.57,"correlation_ticks":6.}
CONDITIONS=('stationary','space_independent','time_independent','gradual','abrupt','gate_index')
PAIRS=(('space_independent','stationary'),('time_independent','stationary'),('gradual','abrupt'),('gate_index','stationary'))


def run():
    if OUT.exists(): raise RuntimeError("retain the existing ablation evidence")
    qc=QuantumCircuit(2)
    qc.sx(0); qc.rx(.31,1); qc.cx(0,1); qc.rz(.57,0); qc.cx(0,1); qc.h(1)
    ideal=Statevector.from_instruction(qc).data
    prepared=DeviceCircuit(qc,[(0,1)],{'sx':2,'rx':2,'rz':1,'h':2,'cx':4})
    serial=DeviceCircuit(qc,[(0,1)],{'sx':2,'rx':2,'rz':1,'h':2,'cx':4},gate_index_clock=True)
    thermal=[(4100,5200,.03),(5100,6500,.03)]
    errors={'sx':.004,'rx':.005,'rz':.001,'h':.004,'cx':.035}
    rho=DensityMatrix.from_int(0,4)

    def evaluate(circuit,state,path,drift):
        return circuit.evolve(state,path,thermal=thermal,gate_error={},native_error=errors,
                              z=SETTINGS['z'],zz=SETTINGS['zz'],drift=drift)

    samples={}
    for name in CONDITIONS:
        circuit=serial if name=='gate_index' else prepared
        strength=0. if name=='space_independent' else SETTINGS['spatial']
        timescale=.02 if name=='time_independent' else SETTINGS['correlation_ticks']
        drift={'gradual':Drift(2,5,1.6),'abrupt':Drift(5,0,1.6)}.get(name)
        rows=[]
        for seed in range(SETTINGS['field_seed'],SETTINGS['field_seed']+SETTINGS['histories']):
            path=device_history(2,circuit.edges,circuit.ticks,strength,timescale,seed)
            output=evaluate(circuit,rho,path,drift)
            probs=readout(output.probabilities(),[(.012,.025),(.018,.028)])
            rows.append(dict(field_seed=seed,fidelity=float(np.vdot(ideal,output.data@ideal).real),
                             tvd=float(.5*abs(probs-abs(ideal)**2).sum()),
                             trace_distance=float(.5*abs(np.linalg.eigvalsh(output.data-np.outer(ideal,ideal.conj()))).sum())))
        samples[name]=dict(ticks=circuit.ticks,rows=rows,cvar={str(a):lower_cvar([r['fidelity'] for r in rows],a) for a in SETTINGS['alphas']})

    path=device_history(2,prepared.edges,prepared.ticks,SETTINGS['spatial'],SETTINGS['correlation_ticks'],SETTINGS['field_seed']-1)
    noisy=SuperOp(np.stack([evaluate(prepared,DensityMatrix(b.reshape(4,4,order='F')),path,None).data.ravel(order='F') for b in np.eye(16)],axis=1))
    ideal_channel=Operator(qc)
    choi=Choi(noisy).data/4
    ideal_choi=Choi(ideal_channel).data/4
    assert noisy.is_cptp()
    rng=np.random.default_rng(SETTINGS['bootstrap_seed'])
    draws=rng.integers(SETTINGS['histories'],size=(8000,SETTINGS['histories']))
    contrasts=[]
    for a,b in PAIRS:
        delta=np.array([u['fidelity']-v['fidelity'] for u,v in zip(samples[a]['rows'],samples[b]['rows'],strict=True)])
        contrasts.append(dict(a=a,b=b,mean=float(delta.mean()),interval=np.quantile(delta[draws].mean(axis=1),[.025,.975]).tolist(),p=paired_signflip(delta)))
    for row,p in zip(contrasts,holm_adjust([r['p'] for r in contrasts]),strict=True): row['holm']=float(p)
    result=dict(settings=SETTINGS,qasm=qasm2.dumps(qc),samples=samples,contrasts=contrasts,
                process_fidelity=float(process_fidelity(noisy,ideal_channel)),
                normalized_choi_max_error=float(abs(choi-ideal_choi).max()),
                normalized_choi_trace_distance=float(.5*abs(np.linalg.eigvalsh(choi-ideal_choi)).sum()),
                exact_calls=SETTINGS['histories']*len(CONDITIONS),channel_basis_calls=16,
                source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip())
    OUT.mkdir()
    payload=(json.dumps(result,indent=2)+'\n').encode()
    (OUT/'results.json').write_bytes(payload)
    (OUT/'SHA256SUMS').write_bytes(f'{sha(payload)}  results.json\n'.encode())
    print(result['process_fidelity'],contrasts,flush=True)


if __name__=='__main__': run()
