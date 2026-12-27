"""Fit compact ranking baselines on whole-family-disjoint archived data."""

from collections import defaultdict
import json
from time import perf_counter, process_time

import numpy as np
from scipy.stats import kendalltau, spearmanr
import torch
from torch.nn import functional as F

from generate_full_qsgt import ROOT, sha
from qiskit.quantum_info import Operator
from qcascade.noise.evolution import DURATIONS, Scenario
from qcascade.policy import lower_cvar
from qcascade.rewriting.actions import from_qiskit
from qcascade.v4_ranking import CompactRanker, boost_fit, boost_predict, collate_graphs, features
from run_continuation_compiler import qasm
from run_v4_serving import record, registered


CONFIG = ROOT/'configs/v4/rankers.json'
OUT = ROOT/'artifacts/v4/rankers'


def dataset(path, split, families, alpha):
    raw = json.loads((path/f'{split}.json').read_bytes())
    graphs, rows = [], []
    for root in raw:
        if root['family'] not in families:
            continue
        original = qasm(root['original'])
        reference = Operator(original)
        assert sha(root['original'].encode()) == root['root_sha256']
        arcs = tuple((a,b) for u,v in root['coupling'] for a,b in ((u,v),(v,u)))
        verified = set()
        for row in root['records']:
            native = qasm(row['qasm'])
            if row['qasm'] not in verified:
                assert reference.equiv(Operator(native))
                verified.add(row['qasm'])
            fidelity = np.asarray(row['fidelity'])
            assert np.isfinite(fidelity).all() and ((fidelity >= -1e-9)&(fidelity <= 1+1e-9)).all()
            np.testing.assert_allclose(fidelity-np.asarray(row['original_fidelity']),row['delta'],atol=1e-12)
            scenario = Scenario(**row['scenario'])
            graph = features(from_qiskit(native),scenario,arcs,DURATIONS)
            graphs.append(graph)
            rows.append(dict(root=root['root_sha256'],family=root['family'],
                             scenario=vars(scenario), rule=row['rule'],
                             target=lower_cvar(fidelity,alpha), labels=len(fidelity),
                             qasm_sha256=sha(row['qasm'].encode()), first_field=row['field_seeds'][0]))
    return collate_graphs(graphs), rows


def groups(rows):
    indexes = defaultdict(list)
    for i,row in enumerate(rows):
        indexes[(row['root'],row['first_field'])].append(i)
    return list(indexes.values())


def measure(prediction, rows, *, calibrated=True):
    true = np.asarray([r['target'] for r in rows])
    indices = groups(rows)
    regret = [float(np.max(true[g])-true[g[np.argmax(prediction[g])]]) for g in indices]
    both = [g for g in indices if np.ptp(true[g])>1e-10 and np.ptp(prediction[g])>1e-10]
    scale = prediction-true
    return dict(mae=float(abs(scale).mean()) if calibrated else None,
                rmse=float(np.sqrt((scale**2).mean())) if calibrated else None,
                mean_calibration_error=float(scale.mean()) if calibrated else None,
                top1_recall=float(np.mean(np.asarray(regret)<1e-10)),
                regret=float(np.mean(regret)),
                spearman=float(np.mean([spearmanr(true[g],prediction[g]).statistic for g in both])) if both else None,
                kendall=float(np.mean([kendalltau(true[g],prediction[g]).statistic for g in both])) if both else None)


def training(variant,seed,data,rows,cfg):
    family, objective = variant.split('_')
    torch.manual_seed(seed)
    model = CompactRanker(family,cfg['width'])
    y = torch.tensor([r['target'] for r in rows],dtype=torch.float32)
    pairs = [(g[0],j) for g in groups(rows) for j in g[1:] if y[j]!=y[g[0]]]
    left,right = (torch.tensor(index) for index in zip(*pairs,strict=True))
    opt = torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'])
    then,cpu = perf_counter(),process_time()
    loss_trace = []
    for _ in range(cfg['steps']):
        prediction = model(*data)
        loss = F.mse_loss(prediction,y)
        if objective=='paired':
            sign = (y[right]-y[left]).sign()
            loss += cfg['rank_weight']*F.softplus(-sign*(prediction[right]-prediction[left])).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        loss_trace.append(float(loss.detach()))
    return model.eval(),dict(loss=loss_trace,wall=perf_counter()-then,cpu=process_time()-cpu,
                             parameters=sum(p.numel() for p in model.parameters()))


def run():
    source, config_hash, cfg = registered(CONFIG)
    if OUT.exists():
        raise FileExistsError(OUT)
    assert not set(cfg['train_families'])&set(cfg['heldout_families'])
    torch.set_num_threads(1)
    path = ROOT/cfg['dataset']
    hashes = {name:digest for digest,name in
              (line.split() for line in (path/'SHA256SUMS').read_text().splitlines())}
    assert all(sha((path/name).read_bytes())==digest for name,digest in hashes.items())
    started,cpu = perf_counter(),process_time()
    fit, train = dataset(path,'train',cfg['train_families'],cfg['alpha'])
    held, dev = dataset(path,'development',cfg['heldout_families'],cfg['alpha'])
    prep = dict(wall=perf_counter()-started,cpu=process_time()-cpu)
    assert not {r['root'] for r in train}&{r['root'] for r in dev}
    OUT.mkdir(parents=True)
    runs = {}
    for variant in cfg['variants']:
        for seed in cfg['seeds']:
            model,run = training(variant,seed,fit,train,cfg)
            name = f'{variant}-{seed}'
            before = perf_counter()
            with torch.inference_mode():
                pred = model(*held).numpy()
            run.update(inference_seconds=perf_counter()-before,predictions=pred.tolist(),metrics=measure(pred,dev))
            checkpoint = OUT/f'{name}.pt'
            torch.save(model.state_dict(), checkpoint)
            run.update(checkpoint=checkpoint.name,sha256=sha(checkpoint.read_bytes()))
            runs[name] = run
            print(name,run['metrics']['mae'],run['metrics']['regret'],flush=True)
    structural = -(held[-1][:,2]+held[-1][:,3]).numpy()
    started,cpu = perf_counter(),process_time()
    boost = boost_fit(fit[-1].numpy(),np.asarray([r['target'] for r in train]))
    boost_cost = dict(wall=perf_counter()-started,cpu=process_time()-cpu)
    boosted = boost_predict(held[-1].numpy(),boost)
    with torch.inference_mode():
        primary = np.asarray(runs[f"{cfg['fixed_compiler_ranker']}-{cfg['fixed_compiler_seed']}"]['predictions'])
    controls = {}
    for name,v in (('structural',structural),('boosted',boosted),('hybrid',primary+.1*structural)):
        controls[name] = dict(metrics=measure(v,dev,calibrated=name=='boosted'),predictions=v.tolist())
    record(OUT,dict(source_commit=source,config_sha256=config_hash,hashes=hashes,
                    train=train,heldout=dev,preparation=prep,runs=runs,controls=controls,
                    boosted_fit=boost,boosted_cost=boost_cost,new_labels=0))


if __name__ == '__main__':
    run()
