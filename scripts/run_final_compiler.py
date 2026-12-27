"""Frozen external-family compiler transfer on directed synthetic devices."""

from collections import defaultdict
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import psutil
from qiskit import qasm2, transpile
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import DensityMatrix, Operator, Statevector
from qiskit.transpiler.passes import RemoveBarriers
import torch
from mqt.bench import BenchmarkLevel, get_benchmark

from full_qsgt_select import features
from generate_full_qsgt import ROOT, archived_operators, sha
from qcascade.full_qsgt import FullQSGT
from qcascade.multilevel import estimate
from qcascade.noise.device import DeviceCircuit, Drift, device_history, readout
from qcascade.noise.evolution import Scenario, history
from qcascade.policy import RewriteEnvironment, lower_cvar, make_policy, rollout
from qcascade.rewriting.actions import from_qiskit, to_qiskit
from qcascade.rewriting.dynamic import simplify_dynamic
from qcascade.rewriting.local_proofs import local_successors
from qcascade.rewriting.routing import NATIVE_BASIS, restore_virtual_output, route_directed
from qcascade.statistics import holm_adjust, paired_signflip
from qcascade.trajectories import trajectory_fidelities
from qcascade.v3 import tail_score
from qcascade.policy import duration_ticks
from qcascade.verification.partitions import exact_permutation_match, permutation_fingerprint
from qcascade.verification.instruments import compare_instruments
from run_advanced_external import fetch


CONFIG=ROOT/"configs/final_compiler.json"
PARTITION=ROOT/"configs/final_compiler_partitions.json"
OUT=ROOT/"artifacts/final_compiler"
METHODS=("original","qiskit_l3","pyzx","dqn","ppo","robust_pg","counterfactual_pg","exact_greedy","exact_beam",
         "surrogate_qsgt","adversarial_qsgt","full_advanced")


def qasm(text):
    return qasm2.loads(text,custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS)


def historical_operators():
    prior=archived_operators()
    paths=(ROOT/"artifacts/full_qsgt_locked").glob("case-*.qasm")
    prior.extend(Operator(qasm(p.read_text())) for p in paths)
    for partition in ("train","development"):
        rows=json.loads((ROOT/"artifacts/full_qsgt_data"/f"{partition}.json").read_bytes())
        prior.extend(Operator(qasm(r["original"])) for r in rows if r["width"]<=5)
    for name in ("advanced_multilevel","advanced_risk_locked","advanced_conditioning","advanced_rl","advanced_width","advanced_zx"):
        data=json.loads((ROOT/"artifacts"/name/"results.json").read_bytes())
        if "cases" in data:
            records=[c["qasm"] for c in data["cases"] if c["width"]<=5]
        elif name=="advanced_conditioning":
            records=[r["records"][0]["qasm"] for k in ("train","development") for r in data[k] if r["width"]<=5]
        elif name=="advanced_rl":
            records=[q for group in data["qasm_partitions"].values() for q in group]
        elif name=="advanced_zx":
            records=[r["input"] for r in data["rows"]]
        else:
            records=[r["candidates"][0]["qasm"] for r in data["rows"] if r["width"]<=5]
        prior.extend(Operator(qasm(s)) for s in records)
    return prior


def arcs_for(name,width):
    if name=="outward_star":
        return [(0,q) for q in range(1,width)]
    if name=="alternating_chord":
        return [(q,q+1) if q%2==0 else (q+1,q) for q in range(width-1)]+([(width-1,0)] if width>2 else [])
    raise ValueError(name)


def inventory(cfg):
    if version("mqt.bench")!=cfg["mqt_version"]:
        raise RuntimeError("install the registered MQT Bench version")
    revision=cfg["qasmbench_revision"]
    base=f"https://raw.githubusercontent.com/pnnl/QASMBench/{revision}/"
    cases=[]
    for name,width in cfg["mqt"]:
        cases.append((name,"mqt.bench",get_benchmark(name,BenchmarkLevel.ALG,width),None))
    for name,path in cfg["qasmbench"]:
        raw=fetch(base+path)
        cases.append((name,base+path,qasm(raw.decode()),sha(raw)))
    license_data=fetch(base+"LICENSE")
    # Persist notices with redistributed compiled derivatives.
    from importlib.metadata import distribution
    package=distribution("mqt.bench")
    license_path=next(p for p in package.files if p.name=="LICENSE" and ".dist-info" in str(p))
    mqt_license=Path(package.locate_file(license_path)).read_bytes()
    prior=historical_operators()
    accepted=[]
    excluded=[]
    structures=set()
    rng=np.random.default_rng(cfg["partition_seed"])
    order_by_family={name:i for i,name in enumerate(dict.fromkeys(row[0] for row in cases))}
    initial=int(rng.integers(2))
    for index,(name,source,circuit,source_hash) in enumerate(cases):
        unitary=RemoveBarriers()(circuit.remove_final_measurements(inplace=False))
        topology=cfg["topologies"][(order_by_family[name]+initial+sum(r["family"]==name for r in accepted))%2]
        meta=dict(index=index,family=name,source=source,source_sha256=source_hash,topology=topology,width=unitary.num_qubits)
        root_operator=Operator(unitary) if not unitary.num_clbits else None
        if root_operator is None:
            excluded.append(dict(meta,reason="nonterminal classical data")); continue
        native=transpile(unitary,basis_gates=list(NATIVE_BASIS),optimization_level=0,seed_transpiler=31)
        structural=tuple((item.operation.name,tuple(native.find_bit(q).index for q in item.qubits)) for item in native.data)
        signature=(unitary.num_qubits,structural)
        if signature in structures:
            excluded.append(dict(meta,reason="parameter-erased structural duplicate")); continue
        if any(exact_permutation_match(root_operator, old) is not None for old in prior if old.num_qubits==unitary.num_qubits):
            excluded.append(dict(meta,reason="exact equivalent under a simultaneous wire permutation")); continue
        arcs=arcs_for(topology,unitary.num_qubits)
        standard=route_directed(unitary,arcs)
        if standard.size()>cfg["maximum_native_gates"]:
            excluded.append(dict(meta,reason="native size above registered cap",native_gates=standard.size())); continue
        structures.add(signature)
        prior.append(root_operator)
        accepted.append(dict(meta,raw=unitary,root=standard,arcs=arcs,
                             fingerprint=permutation_fingerprint(unitary),structure_sha256=sha(repr(signature).encode())))
    return accepted,excluded,{"LICENSE-MQT.txt":mqt_license,"LICENSE-QASMBench.txt":license_data}


def partition_record(cases, exclusions, licenses, offline):
    return dict(cases=[{**{k:v for k,v in case.items() if k not in ("raw","root")},
                        "raw_sha256":sha(qasm2.dumps(case["raw"]).encode()),
                        "root_sha256":sha(qasm2.dumps(case["root"]).encode())} for case in cases],
                exclusions=exclusions,licenses={k:sha(v) for k,v in licenses.items()},checkpoints=offline)


def freeze_inputs():
    cfg=json.loads(CONFIG.read_bytes())
    cases,excluded,licenses=inventory(cfg)
    record=partition_record(cases,excluded,licenses,models(cfg)[1])
    for metadata,case in zip(record['cases'],cases,strict=True):
        metadata.update(raw_qasm=qasm2.dumps(case['raw']),root_qasm=qasm2.dumps(case['root']))
    folder=CONFIG.parent/'final_compiler_notices'
    folder.mkdir(exist_ok=True)
    for name,contents in licenses.items(): (folder/name).write_bytes(contents)
    PARTITION.write_bytes((json.dumps(record,indent=2)+'\n').encode())
    print(len(cases),len(excluded),flush=True)


def models(cfg):
    art=ROOT/"artifacts"
    frozen=json.loads((art/"full_qsgt_freeze/results.json").read_bytes())
    rl=json.loads((art/"advanced_rl/results.json").read_bytes())
    gpu=json.loads((art/"full_qsgt_training/results.json").read_bytes())
    weights={}
    info={}

    def install(name,path,digest,model,seconds,backend):
        assert sha(path.read_bytes())==digest
        model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        weights[name]=model.eval()
        info[name]=dict(checkpoint=path.relative_to(ROOT).as_posix(),sha256=digest,
                        offline_seconds=seconds,offline_backend=backend)

    for name in ("dqn","ppo","robust_pg","counterfactual_pg"):
        row=next(r for r in rl["training"] if r["method"]==name and r["seed"]==cfg["rl_seed"])
        install(name,art/"advanced_rl"/row["checkpoint"],row["sha256"],make_policy(row["seed"]),row["seconds"],"CPU fit")
    for name,training_name in (("surrogate_qsgt","qsgt"),("adversarial_qsgt","qsgt_adversarial")):
        row=frozen["selected"][training_name]
        install(name,art/"full_qsgt_training"/row["checkpoint"],row["checkpoint_sha256"],FullQSGT(),
                row["gpu_training_wall"],"RTX 4050 training loop")
    install("full_advanced",art/"full_qsgt_freeze"/frozen["alternating_checkpoint"],frozen["alternating_sha256"],
            FullQSGT(),info["adversarial_qsgt"]["offline_seconds"]+frozen["wall_seconds"],
            "RTX training loop and combined refinement/calibration host wall")
    return weights,info


class DeviceScorer:
    def __init__(self,root,arcs):
        self.arcs=arcs
        self.edges=tuple(sorted({tuple(sorted(x)) for x in arcs}))
        self.width=root.num_qubits
        self.initial=DensityMatrix.from_int(0,2**self.width)
        self.ideal=Statevector.from_instruction(root).data
        self.thermal=[(7500+700*q,9300+430*q,.03) for q in range(self.width)]
        self.flips=[(.018+.001*q,.028+.002*q) for q in range(self.width)]
        self.durations=dict.fromkeys(NATIVE_BASIS,1)
        self.durations.update({("cx",a):3+(a[0]+2*a[1])%3 for a in arcs})
        self.prepared={}
        self.exact_calls=0
        self.trajectory_draws=0

    def exact(self,candidate,scenario,keys,rich=False):
        if candidate not in self.prepared:
            self.prepared[candidate]=DeviceCircuit(to_qiskit(candidate),self.edges,self.durations)
        target=self.prepared[candidate]
        errors={"h":.002,"x":.002,"sx":.002,"rx":.003,"rz":.0003}
        errors.update({("cx",a): scenario.gate_error*(.80+.10*((a[0]+a[1])%4)) for a in self.arcs})
        result=[]
        for seed in keys:
            path=device_history(self.width,self.edges,target.ticks,scenario.spatial,scenario.correlation_ticks,seed)
            state=target.evolve(self.initial,path,thermal=self.thermal,gate_error={},native_error=errors,
                                z=scenario.z,zz=scenario.zz,drift=Drift(4,10,1.3))
            self.exact_calls+=1
            fidelity=float(np.vdot(self.ideal,state.data@self.ideal).real)
            if rich:
                probs=readout(state.probabilities(), self.flips)
                tvd=float(.5*abs(probs-abs(self.ideal)**2).sum())
                delta=state.data-np.outer(self.ideal,self.ideal.conj())
                result.append([fidelity,tvd,float(.5*abs(np.linalg.eigvalsh(delta)).sum())])
            else:
                result.append(fidelity)
        return np.asarray(result)

    def trajectories(self,circuit,scenario,keys):
        ticks=int(duration_ticks(circuit))
        self.trajectory_draws+=8*len(keys)
        return np.array([trajectory_fidelities(circuit,scenario,history(self.width,ticks,scenario,k),8,k+3287).mean() for k in keys])


@torch.no_grad()
def infer(model,root,candidate,scenario,keys):
    block,rewrite=features(root,candidate,scenario,list(keys))
    return model(*block,rewrite)[0].numpy()


def option_pool(root,depth,limit):
    seen={root}
    beam=[root]
    for _ in range(depth):
        candidates=[n for c in beam for n,_ in local_successors(c) if n not in seen]
        seen.update(candidates)
        beam=sorted(set(candidates),key=lambda c:(duration_ticks(c),len(c.operations),repr(c)))[:limit]
    return [root,*sorted(seen-{root},key=lambda c:(duration_ticks(c),len(c.operations),repr(c)))[:limit]]


def choose(method,case,backend,weights,scenarios,key,cfg):
    started=time.perf_counter()
    due=started+cfg["deadline_seconds"]
    root=from_qiskit(case["root"])
    chosen=root
    admitted=0
    rejection=None
    exact_before=backend.exact_calls
    traj_before=backend.trajectory_draws
    if method=="qiskit_l3":
        source=restore_virtual_output(transpile(case["raw"],basis_gates=list(NATIVE_BASIS),optimization_level=3,seed_transpiler=81))
        chosen=from_qiskit(route_directed(source,case["arcs"]))
    elif method=="pyzx":
        import pyzx
        native=transpile(case["raw"],basis_gates=["h","x","z","s","sdg","t","tdg","rx","rz","cx","cz"],optimization_level=0)
        try:
            diagram=pyzx.Circuit.from_qasm(qasm2.dumps(native)).to_graph()
            pyzx.simplify.full_reduce(diagram)
            chosen=from_qiskit(route_directed(qasm(pyzx.extract_circuit(diagram).to_qasm()),case["arcs"]))
        except (ValueError,KeyError,TypeError,NotImplementedError,QiskitError,RuntimeError) as error:
            rejection=type(error).__name__
    elif method in ("dqn","ppo","robust_pg","counterfactual_pg"):
        env=RewriteEnvironment(frozenset(case["arcs"]),frozenset(g.upper() for g in NATIVE_BASIS),2)
        with torch.no_grad():
            chosen,_=rollout(env,weights[method],root,2,None,deterministic=True)
    elif method!="original":
        options=option_pool(root,1 if method=="exact_greedy" else 3,5)
        if method=="full_advanced":
            # Keep the unchanged root as a defined fallback and order proposed
            # rewrites using the frozen model under the adverse scenario.
            ranked=[]
            for c in options[1:]:
                if time.perf_counter()>=due: break
                rank=float(infer(weights[method],root,c,scenarios[-1],range(key+800,key+802)).mean())
                ranked.append((rank,c))
            options=[root,*[c for _,c in sorted(ranked,key=lambda x:x[0],reverse=True)]]
        best=-np.inf
        for c in options:
            values=[]
            for j,s in enumerate(scenarios):
                if time.perf_counter()>=due: break
                base=key+j*100
                ids=range(base,base+cfg["selection_fields"])
                if method in ("exact_greedy","exact_beam"):
                    value=lower_cvar(backend.exact(c,s,ids),cfg["alpha"])
                elif method=="full_advanced":
                    # Anchoring the hinge near the observed low tail uses an
                    # independent field block. Each correction block has the
                    # same marginal estimators on independent histories.
                    eta=float(np.quantile(infer(weights[method],root,c,s,range(base+30,base+34)),cfg["alpha"]))
                    a,b=range(base+10,base+14),range(base+20,base+24)
                    low=infer(weights[method],root,c,s,a)
                    middle=np.c_[infer(weights[method],root,c,s,b),backend.trajectories(c,s,b)]
                    high=np.c_[backend.trajectories(c,s,ids),backend.exact(c,s,ids)]
                    value,_=estimate(*(tail_score(x,eta,cfg["alpha"]) for x in (low,middle,high)),coefficients=(0.36,0.69))
                else:
                    value=lower_cvar(infer(weights[method],root,c,s,ids),cfg["alpha"])
                values.append(value)
            if len(values)==len(scenarios) and time.perf_counter()<=due:
                admitted+=1
                if min(values)>best:
                    chosen,best=c,min(values)
    if not Operator(case["raw"]).equiv(Operator(to_qiskit(chosen)),atol=1e-8,rtol=0):
        chosen,rejection=root,"semantic rejection"
    if any(o.name=="CX" and o.qubits not in case["arcs"] for o in chosen.operations):
        raise RuntimeError("native compiler output violated directed connectivity")
    elapsed=time.perf_counter()-started
    late=elapsed>cfg["deadline_seconds"]
    if late and not admitted:
        chosen=root
    return chosen,dict(seconds=elapsed,deadline_overrun=late,admitted_scores=admitted,rejection=rejection,
                       selection_exact=backend.exact_calls-exact_before,selection_draws=backend.trajectory_draws-traj_before)


def summarize(rows,cfg):
    groups=defaultdict(list)
    for row in rows:
        groups[row['family']].append(row)
    family=list(groups.values())
    def contrast(method):
        return [np.array([r["methods"]["full_advanced"]["cvar"]["0.1"]-r["methods"][method]["cvar"]["0.1"] for r in group]) for group in family]
    primary=contrast("qiskit_l3")
    rng=np.random.default_rng(cfg["bootstrap_seed"])
    n=cfg["bootstrap_draws"]
    indices=rng.integers(len(primary),size=(n,len(primary)))
    resamples=np.stack([x[rng.integers(len(x),size=(n,len(primary),len(x)))].mean(axis=2) for x in primary])
    boot=resamples[indices,np.arange(n)[:,None],np.arange(len(primary))[None,:]].mean(axis=1)
    endpoints=np.quantile(boot,[.025,.975]).tolist()
    secondary_methods=("exact_beam","adversarial_qsgt")
    p=[paired_signflip([float(x.mean()) for x in contrast(method)]) for method in secondary_methods]
    return dict(delta=float(np.mean([x.mean() for x in primary])),interval=endpoints,
                superiority=endpoints[0]>cfg["meaningful_effect"],
                secondary=dict(zip(secondary_methods,holm_adjust(p).tolist())),
                family_count=len(family),mean_cvar={name:float(np.mean([np.mean([r['methods'][name]['cvar']['0.1'] for r in g]) for g in family])) for name in METHODS})


def run():
    raw=CONFIG.read_bytes()
    source=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    if raw!=subprocess.check_output(["git","show",f"{source}:configs/final_compiler.json"],cwd=ROOT) or OUT.exists():
        raise RuntimeError("use committed protocol and empty output location")
    cfg=json.loads(raw)
    torch.set_num_threads(1)
    models_,offline=models(cfg)
    if PARTITION.read_bytes()!=subprocess.check_output(["git","show",f"{source}:configs/{PARTITION.name}"],cwd=ROOT):
        raise RuntimeError("partition freeze is uncommitted")
    record=json.loads(PARTITION.read_bytes())
    if offline!=record['checkpoints']:
        raise RuntimeError("checkpoint evidence differs from the frozen inventory")
    exclusions=record['exclusions']
    licenses={k:(CONFIG.parent/'final_compiler_notices'/k).read_bytes() for k in record['licenses']}
    assert {k:sha(v) for k,v in licenses.items()}==record['licenses']
    cases=[]
    for item in record['cases']:
        raw_qasm,root_qasm=item.pop('raw_qasm'),item.pop('root_qasm')
        assert sha(raw_qasm.encode())==item['raw_sha256'] and sha(root_qasm.encode())==item['root_sha256']
        raw_circuit,root=qasm(raw_qasm),qasm(root_qasm)
        assert Operator(raw_circuit).equiv(Operator(root),atol=1e-8,rtol=0)
        assert permutation_fingerprint(raw_circuit)==item['fingerprint']
        item.update(raw=raw_circuit,root=root,arcs=list(map(tuple,item['arcs'])))
        cases.append(item)
    if len({c['family'] for c in cases})<4 or len({c['topology'] for c in cases})!=2:
        raise RuntimeError(f"insufficient independent cases: {exclusions}")
    teleport=get_benchmark("teleportation",BenchmarkLevel.ALG,3)
    simpler,removed=simplify_dynamic(teleport)
    dynamic=dict(family="teleportation",removed=removed,check=compare_instruments(teleport,simpler))
    OUT.mkdir()
    for name,contents in licenses.items(): (OUT/name).write_bytes(contents)
    scenes=[Scenario(**s) for s in cfg["scenario"]]
    rows=[]
    started=time.perf_counter()
    for case in cases:
        scorer=DeviceScorer(case["root"],case["arcs"])
        key=cfg["field_seed"]+10000*case["index"]
        rng=np.random.default_rng(key)
        selected={}
        for method in rng.permutation(METHODS):
            selected[method]=choose(method,case,scorer,models_,scenes,key,cfg)
        calls_before=scorer.exact_calls
        cache={}
        methods={}
        for name,(c,timing) in selected.items():
            if c not in cache:
                cache[c]=[scorer.exact(c,s,range(key+1000+200*j,key+1000+200*j+cfg["evaluation_fields"]),rich=True) for j,s in enumerate(scenes)]
            measured=cache[c]
            methods[name]=dict(timing,qasm=qasm2.dumps(to_qiskit(c)),gates=len(c.operations),
                               fidelity_tvd_trace=[x.tolist() for x in measured],
                               cvar={str(a):min(lower_cvar(x[:,0],a) for x in measured) for a in cfg["alphas"]})
        row={k:v for k,v in case.items() if k not in ("raw","root")}
        row.update(input_qasm=qasm2.dumps(case["raw"]),methods=methods,eval_exact=scorer.exact_calls-calls_before,
                   selection_exact=calls_before,selection_draws=scorer.trajectory_draws)
        rows.append(row)
        (OUT/f"case-{case['index']:02}.json").write_bytes((json.dumps(row,indent=2)+"\n").encode())
        print(case["family"],case["width"],case["topology"],[(k,round(v["cvar"]["0.1"],4)) for k,v in methods.items()],flush=True)
    memory=psutil.Process().memory_info()
    result=dict(rows=rows,exclusions=exclusions,dynamic=dynamic,statistics=summarize(rows,cfg),offline=offline,
                config_sha256=sha(raw),source_commit=source,wall_seconds=time.perf_counter()-started,
                peak_working_set_mib=getattr(memory,"peak_wset",memory.rss)/2**20)
    (OUT/"results.json").write_bytes((json.dumps(result,indent=2)+"\n").encode())
    (OUT/"SHA256SUMS").write_bytes(''.join(f"{sha(p.read_bytes())}  {p.name}\n" for p in sorted(OUT.iterdir()) if p.name!='SHA256SUMS').encode())
    print(result["statistics"],flush=True)


if __name__=="__main__":
    freeze_inputs() if sys.argv[1:]==['--freeze'] else run()
