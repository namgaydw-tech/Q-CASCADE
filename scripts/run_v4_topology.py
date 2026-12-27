"""Paired compact-model conditioning study on frozen synthetic device profiles."""

import json
from time import perf_counter, process_time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from qiskit.quantum_info import Operator

from generate_full_qsgt import ROOT, sha
from qcascade.noise.evolution import DURATIONS, Scenario
from qcascade.policy import lower_cvar
from qcascade.rewriting.actions import from_qiskit
from qcascade.v4_ranking import CompactRanker, collate_graphs, features
from run_continuation_compiler import qasm
from run_v4_rankers import measure
from run_v4_serving import record, registered


CONFIG = ROOT/'configs/v4/topology.json'
OUT = ROOT/'artifacts/v4/topology'


class ConditioningModel(nn.Module):
    def __init__(self, variant, width):
        super().__init__()
        self.rank = CompactRanker('sage',width)
        self.adapter = (nn.Sequential(nn.Linear(2,4),nn.SiLU(),nn.Linear(4,2))
                        if variant=='learned' else None)

    def forward(self,nodes,arcs,mask,summary):
        if self.adapter is not None:
            summary = torch.cat((summary[:,:-2],self.adapter(summary[:,-2:])),dim=-1)
        return self.rank(nodes,arcs,mask,summary)


def encode(partition,variant,alpha):
    graphs,rows = [],[]
    for row in partition:
        first,second = row['records']
        original = qasm(first['qasm'])
        assert Operator(original).equiv(Operator(qasm(second['qasm'])))
        arcs = tuple((a,b) for u,v in row['edges'] for a,b in ((u,v),(v,u)))
        shifted = row['topology']=='grid'
        scenario = Scenario(.034,.042,.025,8,.67) if shifted else Scenario(.024,.032,.014,5,.38)
        for block in (first,second):
            circuit = from_qiskit(qasm(block['qasm']))
            use_topology = variant not in {'masked','profile'}
            nodes,relations,summary = features(circuit,scenario,arcs,DURATIONS,topology=use_topology)
            if variant in {'edge_conditioned','combined'}:
                relations *= 1+nodes[None,:,-2]
            if variant in {'profile','combined'}:
                summary[-2:] += np.asarray(row['thermal']).mean(axis=0)[:2]/5000
            samples = np.asarray(block['fidelity'])
            assert len(samples)==len(row['fields']) and np.isfinite(samples).all()
            assert ((samples>=-1e-9)&(samples<=1.+1e-9)).all()
            graphs.append((nodes,relations,summary))
            rows.append(dict(root=sha(first['qasm'].encode()),family=row['family'],topology=row['topology'],
                             source_seed=row['source_seed'],first_field=row['fields'][0],
                             target=lower_cvar(samples,alpha),labels=len(samples)))
    return collate_graphs(graphs),rows


def run():
    source,digest,cfg = registered(CONFIG)
    if OUT.exists():
        raise FileExistsError(OUT)
    raw = (ROOT/cfg['dataset']).read_bytes()
    data = json.loads(raw)
    train,dev = data['train'],data['development']
    for key in ('family','topology','source_seed'):
        assert not {r[key] for r in train}&{r[key] for r in dev}
    OUT.mkdir(parents=True)
    torch.set_num_threads(1)
    records = {}
    for variant in cfg['variants']:
        started = perf_counter()
        training,training_rows = encode(train,variant,cfg['alpha'])
        heldout,heldout_rows = encode(dev,variant,cfg['alpha'])
        feature_wall = perf_counter()-started
        y = torch.tensor([r['target'] for r in training_rows],dtype=torch.float32)
        for seed in cfg['seeds']:
            torch.manual_seed(seed)
            model = ConditioningModel(variant,cfg['hidden'])
            optimizer = torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'])
            before,cpu = perf_counter(),process_time()
            losses = []
            for _ in range(cfg['steps']):
                estimated = model(*training)
                target = (y[1::2]-y[::2]).sign()
                difference = estimated[1::2]-estimated[::2]
                loss = F.mse_loss(estimated,y)+.3*F.softplus(-target*difference).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses.append(float(loss.detach()))
            execution = dict(wall=perf_counter()-before,cpu=process_time()-cpu)
            with torch.inference_mode():
                predictions = model.eval()(*heldout).numpy()
            path = OUT/f'{variant}-{seed}.pt'
            torch.save(model.state_dict(),path)
            records[path.stem] = dict(checkpoint=path.name,sha256=sha(path.read_bytes()),
                parameters=sum(p.numel() for p in model.parameters()),execution=execution,
                feature_wall=feature_wall,losses=losses,predictions=predictions.tolist(),
                metrics=measure(predictions,heldout_rows))
            print(path.stem,records[path.stem]['metrics']['mae'],flush=True)
    record(OUT,dict(source_commit=source,config_sha256=digest,dataset_sha256=sha(raw),
                    train=training_rows,heldout=heldout_rows,
                    scope='simulated line/ring to grid transfer with disjoint fixture families',
                    runs=records,new_labels=0))


if __name__=='__main__':
    run()
