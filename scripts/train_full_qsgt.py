"""CUDA baselines and full-model ablations using archived paired labels."""

from collections import defaultdict
from functools import lru_cache
import json
import subprocess
import threading
import time

import numpy as np
from qiskit import qasm2
from scipy.stats import spearmanr
import torch

from generate_full_qsgt import CONFIG, ROOT, sha
from qcascade.budget import field
from qcascade.full_qsgt import FullQSGT, training_loss
from qcascade.fast_qsgt import paired_features
from qcascade.noise.evolution import Scenario
from qcascade.policy import lower_cvar
from qcascade.rewriting.actions import from_qiskit
from run_budget_v2 import write
from run_v3_pilot import duration

DATA = ROOT / "artifacts/full_qsgt_data"
OUT = ROOT / "artifacts/full_qsgt_training"
MODELS = {kind: (kind, None, "standard") for kind in
          ("mlp", "gnn", "gat", "gru", "lstm", "transformer", "gnn_gru", "gnn_transformer", "cnn", "autoencoder")}
MODELS.update({"qsgt": ("full", None, "standard"), "qsgt_robust": ("full", None, "robust"),
               "qsgt_adversarial": ("full", None, "adversarial")})
MODELS.update({a: ("full", a, "standard") for a in
               ("no_graph_attention", "no_gru", "no_transformer", "no_cross", "no_cf", "single_task")})


class PairedData:
    def __init__(self, partition, batch_size):
        self.pairs = []
        for root_index, root in enumerate(json.loads((DATA / f"{partition}.json").read_bytes())):
            original = from_qiskit(qasm2.loads(root["original"]))
            for row in root["records"]:
                if row["rule"] == "noop":
                    continue
                item = root_index, row, original, from_qiskit(qasm2.loads(row["qasm"]))
                n = len(row["field_seeds"])
                half = batch_size//2
                for start in range(0, n, half):
                    end = start + half if partition == "train" else min(start + half, n)
                    self.pairs.append((*item, range(start, end)))

    @lru_cache(maxsize=256)
    def get(self, index):
        _, row, original, circuit, positions = self.pairs[index]
        scenario = Scenario(**row["scenario"])
        paths, rewrite, target, delta = [], [], [], []
        ticks = max(duration(original), duration(circuit))
        features = [1., (len(circuit.operations)-len(original.operations))/8,
                    (duration(circuit)-duration(original))/16]
        for j in positions:
            j %= len(row["field_seeds"])
            path = field(circuit.qubit_count, ticks, scenario, row["field_seeds"][j])
            paths.append(path)
            rewrite.extend([[0, 0, 0], features])
            target.extend([row["original_fidelity"][j], row["fidelity"][j]])
            delta.extend([0, row["delta"][j]])
        return (*paired_features(original, circuit, scenario, np.asarray(paths)), torch.tensor(rewrite, dtype=torch.float32),
                torch.tensor(target, dtype=torch.float32), torch.tensor(delta, dtype=torch.float32))


def device_batch(data):
    return tuple(t if i == 5 else t.to("cuda") for i, t in enumerate(data))


def chunks(data):
    """Keep complete pairs together and bound activation memory on long grids."""
    size = len(data[-2])
    time_width = data[4].shape[1]
    if time_width <= 192:
        return (data,)
    return tuple(tuple(t[i:i+4] for t in data) for i in range(0, size, 4))


@torch.no_grad()
def inspect(model, data, indices):
    model.eval()
    fidelity, quantiles, truth, ranks, deltas = [], [], [], [], []
    groups = defaultdict(list)
    forward = 0.0
    for i in indices:
        parts = []
        for block in chunks(data.get(i)):
            batch_data = device_batch(block)
            before = time.perf_counter()
            result = model(*batch_data[:-2])
            torch.cuda.synchronize()
            forward += time.perf_counter()-before
            parts.append([batch_data[-2].cpu().numpy(), *(x.cpu().numpy() for x in result[:4])])
        y, pred, prob, rank, change = [np.concatenate(v) for v in zip(*parts,strict=True)]
        fidelity.extend(pred[1::2])
        quantiles.extend(prob[1::2])
        truth.extend(y[1::2])
        difference = y[1::2] - y[::2]
        mask = np.abs(difference) > 1e-12
        ranks.extend((np.sign(rank[1::2]-rank[::2])[mask] == np.sign(difference)[mask]).tolist())
        deltas.extend(np.abs(change[1::2]-difference))
        root, row, *_ = data.pairs[i]
        key = (root, row["rule"], tuple(row["scenario"].values()))
        groups[key].extend(zip(pred[1::2], y[1::2], strict=True))
    y, pred, q = np.asarray(truth), np.asarray(fidelity), np.asarray(quantiles)
    residual = y - pred
    tau = np.array([.1, .5, .9])
    u = y[:, None]-q
    return dict(mae=float(np.abs(residual).mean()), rmse=float(np.sqrt(np.square(residual).mean())),
                r2=float(1-np.square(residual).sum()/np.square(y-y.mean()).sum()),
                spearman=float(spearmanr(y, pred).statistic),
                rank_accuracy=float(np.mean(ranks)) if ranks else None, rank_pairs=len(ranks),
                delta_mae=float(np.mean(deltas)), tail_mae=float(np.mean([
                    abs(lower_cvar(p, .1)-lower_cvar(t, .1)) for p, t in
                    (np.asarray(v).T for v in groups.values())])),
                coverage=(u < 0).mean(0).tolist(), pinball=float(np.maximum(tau*u,(tau-1)*u).mean()),
                candidate_labels=len(y), forward_seconds=forward)


def fit(name, seed, regime, train, dev, config):
    kind, ablation, mode = MODELS[name]
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = FullQSGT(kind, config["hidden"], ablation).cuda()
    optim = torch.optim.AdamW(model.parameters(), lr=.003)
    rng = np.random.default_rng(seed)
    nominal = [i for i, (_, row, *_) in enumerate(train.pairs) if not row["adverse"]]
    adverse = [i for i, (_, row, *_) in enumerate(train.pairs) if row["adverse"]]
    prefix = f"{name}-{seed}-{regime}"
    recovery = OUT / f"{prefix}.recovery.pt"
    step = examples = stale = adverse_count = 0
    elapsed, best, trace, best_state = 0., float("inf"), [], None
    if recovery.exists():
        state = torch.load(recovery, map_location="cpu", weights_only=True)
        model.load_state_dict(state["latest"])
        optim.load_state_dict(state["optimizer"])
        step, examples, elapsed = state["step"], state["examples"], state["elapsed"]
        trace, best_state, best = state["trace"], state["best_state"], state["best"]
        stale, adverse_count = state["stale"], state["adverse_count"]
        rng.bit_generator.state = json.loads(state["rng"])
    subset = list(range(0, len(dev.pairs), max(1, len(dev.pairs)//9)))[:9]
    torch.cuda.reset_peak_memory_stats()
    run_start = time.perf_counter()
    fit_start, fit_base = run_start, elapsed
    while ((regime != "wall" and step < config["optimizer_steps"])
           or (regime == "wall" and fit_base + time.perf_counter()-fit_start < config["wall_seconds"])):
        model.train()
        use_adverse = mode != "standard" and rng.random() < (.6 if mode == "adversarial" else 1/3)
        adverse_count += int(use_adverse)
        pick = int(rng.choice(adverse if use_adverse else nominal))
        data = train.get(pick)
        optim.zero_grad(set_to_none=True)
        total = len(data[-2])
        ties = int((data[-2][::2] != data[-2][1::2]).sum())
        loss_readback, terms_readback = 0., defaultdict(float)
        for block in chunks(data):
            item = device_batch(block)
            fraction = len(block[-2])/total
            r = int((block[-2][::2]!=block[-2][1::2]).sum())/max(ties,1)
            weights = {"fidelity":fraction,"quantile":.2*fraction,"ranking":.1*r,
                       "counterfactual":.4*fraction,"compression":.05*fraction}
            value, losses = training_loss(model(*item[:-2]), *item[-2:], ablation,weights)
            value.backward()
            loss_readback += float(value.detach())
            for k, term in losses.items():
                terms_readback[k] += (r if k=="ranking" else fraction)*float(term.detach())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3)
        optim.step()
        step += 1
        examples += len(data[-2])
        torch.cuda.synchronize()
        elapsed = fit_base + time.perf_counter()-fit_start
        if step % 60 == 0 or best_state is None:
            clock = time.perf_counter()
            val = inspect(model, dev, subset)["mae"]
            trace.append(dict(step=step, train=loss_readback, validation=val, terms=dict(terms_readback)))
            if val < best and stale < config["patience_checks"]:
                best, stale = val, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
            temp = recovery.with_suffix(".tmp")
            torch.save(dict(latest=model.state_dict(), optimizer=optim.state_dict(), step=step, examples=examples,
                            elapsed=elapsed, trace=trace, best_state=best_state, best=best, stale=stale,
                            adverse_count=adverse_count, rng=json.dumps(rng.bit_generator.state)), temp)
            temp.replace(recovery)
            fit_start += time.perf_counter()-clock
    val = inspect(model, dev, subset)["mae"]
    if best_state is None or (val < best and stale < config["patience_checks"]):
        best = val
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    checkpoint = OUT / f"{prefix}.weights.pt"
    torch.save(best_state, checkpoint)
    metrics = inspect(model, dev, range(len(dev.pairs)))
    record = dict(name=name, kind=kind, ablation=ablation, training_distribution=mode,
                  seed=seed, regime=regime, steps=step, exposure=examples, gpu_training_wall=elapsed,
                  process_wall=time.perf_counter()-run_start, trace=trace, development_mae=best,
                  adverse_batches=adverse_count, peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                  peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                  parameters=sum(p.numel() for p in model.parameters()),
                  trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                  checkpoint=checkpoint.name, checkpoint_sha256=sha(checkpoint.read_bytes()), metrics=metrics)
    write(OUT / f"{prefix}.json", record)
    return record


def monitor(stop, readings):
    while not stop.is_set():
        try:
            value = subprocess.check_output(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                                             "--format=csv,noheader,nounits"], text=True, timeout=4)
            readings.append([int(x) for x in value.splitlines()[0].split(",")])
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
        stop.wait(.6)


def run():
    if not torch.cuda.is_available():
        raise RuntimeError("use the isolated CUDA-enabled interpreter")
    torch.set_num_threads(1)
    raw = CONFIG.read_bytes()
    cfg = json.loads(raw)
    OUT.mkdir(parents=True, exist_ok=True)
    before = time.perf_counter()
    train, dev = PairedData("train", cfg["batch_size"]), PairedData("development", cfg["batch_size"])
    records, measurements = [], []
    stop = threading.Event()
    watcher = threading.Thread(target=monitor, args=(stop, measurements), daemon=True)
    watcher.start()
    try:
        for regime in ("steps_exposure", "wall"):
            for name in MODELS:
                for seed in cfg["seeds"] if regime == "steps_exposure" else cfg["seeds"][:1]:
                    file = OUT / f"{name}-{seed}-{regime}.json"
                    record = json.loads(file.read_bytes()) if file.exists() else fit(name, seed, regime, train, dev, cfg)
                    records.append(record)
                    torch.cuda.empty_cache()
                    print(regime, name, seed, record["steps"], round(record["metrics"]["mae"], 5), flush=True)
    finally:
        stop.set()
        watcher.join()
    summary = dict(config_sha256=sha(raw), data_sha256=sha((DATA/"results.json").read_bytes()),
                   source_commit=subprocess.check_output(["git","rev-parse","HEAD"], cwd=ROOT, text=True).strip(),
                   hardware=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
                   process_wall=time.perf_counter()-before, measurements=measurements, runs=records)
    write(OUT / "results.json", summary)
    (OUT / "SHA256SUMS").write_bytes("".join(f"{sha(p.read_bytes())}  {p.name}\n"
                                            for p in sorted(OUT.iterdir()) if p.name != "SHA256SUMS").encode())


if __name__ == "__main__":
    run()
