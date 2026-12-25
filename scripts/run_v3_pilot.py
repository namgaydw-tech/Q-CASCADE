"""Circuit-disjoint V3 pilot with exact fidelity labels and paired risk experiments."""

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import psutil
from scipy.stats import spearmanr
import torch
from qiskit.quantum_info import Operator
from qiskit import qasm2, QuantumCircuit

from qcascade.attribution import prepare
from qcascade.benchmarks import BASIS, benchmark
from qcascade.budget import BatchEvaluator, field
from qcascade.noise.evolution import Scenario, edges, history
from qcascade.policy import lower_cvar
from qcascade.rewriting.actions import from_qiskit, to_qiskit, valid_actions
from qcascade.trajectories import trajectory_fidelities
from qcascade.v3 import GraphNet, analytical, collate, control_weight, graph, multifidelity, schedule, tail_score
from run_budget_v2 import transpiler, write

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/v3_pilot"
CONFIG = ROOT / "configs/v3_pilot.json"


def fingerprint(circuit):
    return hashlib.sha256(qasm2.dumps(to_qiskit(circuit)).encode()).hexdigest()


def duration(circuit):
    return int(max((x.end for x in schedule(circuit)), default=0))


def roots(widths, seed):
    rng = np.random.default_rng(seed)
    for j, width in enumerate(widths):
        families = ("ghz", "qaoa", "random") if width <= 6 else ("ghz",)
        for family in families:
            qc = to_qiskit(benchmark(family, width, int(rng.integers(2**31))))
            # Ensure the ideal output and unitary have instance-specific angles.
            qc.rz(float(rng.uniform(-1, 1)), j % width)
            yield family, from_qiskit(qc)


def candidates(circuit, depth=1, branching=4):
    coupling = frozenset(pair for a, b in edges(circuit.qubit_count) for pair in ((a, b), (b, a)))
    basis = frozenset(g.upper() for g in BASIS)
    result = {circuit: 0}
    frontier = [circuit]
    for level in range(1, depth + 1):
        upcoming = []
        for state in frontier:
            actions = valid_actions(state, coupling, basis)
            useful = sorted(actions[1:], key=lambda a: (duration(a.rewritten), len(a.rewritten.operations)))
            for action in useful[:branching]:
                if action.rewritten not in result:
                    result[action.rewritten] = level
                    upcoming.append(action.rewritten)
        frontier = upcoming
    return result


def graphs_for(c, s, seeds, base):
    return [graph(c, s, field(c.qubit_count, duration(c), s, seed), base) for seed in seeds]


def inference(model, graphs):
    with torch.no_grad():
        return np.concatenate([model(*collate(graphs[i:i+64])).numpy() for i in range(0, len(graphs), 64)])


def learn(kind, examples, dev, epochs):
    torch.manual_seed(1291)
    model = GraphNet(kind)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
    rng = np.random.default_rng(1821)
    trace = []
    train_graphs, train_values = examples
    dev_graphs, dev_values = dev
    for _ in range(epochs):
        order = rng.permutation(len(train_graphs))
        for i in range(0, len(order), 64):
            idx = order[i:i+64]
            y = torch.tensor(train_values[idx], dtype=torch.float32)
            pred = model(*collate([train_graphs[j] for j in idx]))
            error = y - pred[:, 1]
            loss = (pred[:, 0] - y).square().mean() + .2 * torch.maximum(.1 * error, -.9 * error).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        trace.append(float(np.abs(inference(model, dev_graphs)[:, 0] - dev_values).mean()))
    return model.eval(), trace


def make_data(partition, circuits, scenarios, config, evaluator):
    graphs, values, records = [], [], []
    count = config["training_paths"] if partition != "pilot_test" else 24
    for i, (family, root) in enumerate(circuits):
        chosen = list(candidates(root, branching=2))
        for variant, circuit in enumerate(chosen):
            for j, scenario in enumerate(scenarios):
                first = config["base_noise_seed"][partition] + i * 1000 + j * 100
                seeds = list(range(first, first + count))
                truth = evaluator.evaluate([(circuit, scenario, seed) for seed in seeds])
                records.append(dict(root=i, family=family, root_sha256=fingerprint(root),
                                    variant=variant, circuit_sha256=fingerprint(circuit),
                                    circuit_qasm=qasm2.dumps(to_qiskit(circuit)), scenario=j,
                                    seeds=seeds, truth=truth, width=circuit.qubit_count,
                                    analytical=analytical(circuit, scenario)))
                graphs.extend(graphs_for(circuit, scenario, seeds, root))
                values.extend(truth)
        print(partition, i, root.qubit_count, flush=True)
    return (graphs, np.array(values)), records


def metrics(rows, estimates, truth):
    offset = 0
    tails, groups = [], defaultdict(list)
    for row in rows:
        n = len(row["truth"])
        predicted = estimates[offset:offset+n]
        measured = truth[offset:offset+n]
        p, y = lower_cvar(predicted, .1), lower_cvar(measured, .1)
        tails.append(abs(p - y))
        groups[row["root"], row["scenario"]].append((p, y))
        offset += n
    ranks = [spearmanr(*np.asarray(v).T).statistic for v in groups.values()
             if len(v) > 1 and np.ptp(np.asarray(v)[:, 0]) > 1e-12 and np.ptp(np.asarray(v)[:, 1]) > 1e-12]
    return dict(mae=float(np.abs(estimates-truth).mean()),
                rmse=float(np.sqrt(np.square(estimates-truth).mean())),
                spearman=float(spearmanr(estimates, truth).statistic),
                within_root_tail_rank=float(np.mean(ranks)) if ranks else None,
                rankable_groups=len(ranks), tail_mae=float(np.mean(tails)))


def risk_experiment(root, scenario, model, evaluator):
    calibration = list(range(50100000, 50100096))
    low_cal = inference(model, graphs_for(root, scenario, calibration, root))[:, 0]
    high_cal = evaluator.evaluate([(root, scenario, s) for s in calibration])
    eta = float(np.quantile(high_cal, .1))
    beta = control_weight(tail_score(high_cal, eta), tail_score(low_cal, eta), 8, 32)
    reference = list(range(50110000, 50110512))
    truth = evaluator.evaluate([(root, scenario, s) for s in reference])
    target = float(tail_score(truth, eta).mean())
    target_se = float(tail_score(truth, eta).std(ddof=1) / np.sqrt(len(truth)))
    output = []
    for i in range(24):
        ids = list(range(50200000 + i*100, 50200040 + i*100))
        start = time.perf_counter()
        exact = evaluator.evaluate([(root, scenario, s) for s in ids[:8]])
        exact_seconds = time.perf_counter() - start
        start = time.perf_counter()
        low = inference(model, graphs_for(root, scenario, ids, root))[:, 0]
        low_seconds = time.perf_counter() - start
        output.append(dict(exact=float(tail_score(exact, eta).mean()),
                           surrogate=float(tail_score(low, eta).mean()),
                           unit_weight=multifidelity(exact, low[:8], low[8:], eta, 1.0),
                           fitted=multifidelity(exact, low[:8], low[8:], eta, beta),
                           exact_seconds=exact_seconds, low_seconds=low_seconds))
    return dict(target=target, target_se=target_se, eta=eta, beta=beta, replicates=output,
                summary={k: dict(mean=float(np.mean([r[k] for r in output])),
                                 variance=float(np.var([r[k] for r in output], ddof=1)),
                                 mse_to_reference=float(np.mean([(r[k]-target)**2 for r in output])))
                         for k in ("exact", "surrogate", "unit_weight", "fitted")})


def compiler(root, scenarios, model, evaluator):
    """Same verified pool for exact beam, surrogate and multifidelity selection."""
    start_pool = time.perf_counter()
    pool = candidates(root, depth=2, branching=2)
    pool_seconds = time.perf_counter() - start_pool
    results = []
    for method in ("original", "qiskit_3", "exact_greedy", "exact_beam", "graphnet", "multifidelity"):
        before = time.perf_counter()
        offset = evaluator.actual
        if method == "original":
            chosen = root
        elif method == "qiskit_3":
            chosen = transpiler(root, 3)
        else:
            scores = {}
            for c, depth in pool.items():
                if method == "exact_greedy" and depth > 1:
                    continue
                scenario_scores = []
                for j, s in enumerate(scenarios):
                    first = 51000000 + j * 100
                    exact_ids = list(range(first, first + 8))
                    cheap_ids = list(range(first, first + 40))
                    if method in ("exact_greedy", "exact_beam"):
                        measured = evaluator.evaluate([(c, s, seed) for seed in exact_ids])
                        score = lower_cvar(measured, .1)
                    else:
                        cheap = inference(model, graphs_for(c, s, cheap_ids, root))[:, 0]
                        eta = float(np.quantile(cheap[8:24], .1))
                        if method == "graphnet":
                            score = lower_cvar(cheap, .1)
                        else:
                            exact = evaluator.evaluate([(c, s, seed) for seed in exact_ids])
                            # Frozen unit coefficient here. Reserve threshold inputs
                            # separately from the independent low-mean inputs.
                            score = multifidelity(exact, cheap[:8], cheap[24:], eta, 1.0)
                    scenario_scores.append(score)
                scores[c] = min(scenario_scores)
            chosen = max(scores, key=scores.get)
        optimization_seconds = time.perf_counter() - before
        if method not in ("original", "qiskit_3"):
            optimization_seconds += pool_seconds
        optimization_calls = evaluator.actual - offset
        assert Operator(to_qiskit(root)).equiv(Operator(to_qiskit(chosen)))
        raw = [evaluator.evaluate([(chosen, s, seed) for seed in range(52000000+j*100, 52000064+j*100)])
               for j, s in enumerate(scenarios)]
        results.append(dict(method=method, selection_calls=optimization_calls, seconds=optimization_seconds,
                            score=min(lower_cvar(v, .1) for v in raw), raw=raw,
                            gates=len(chosen.operations), width=chosen.qubit_count,
                            circuit_sha256=fingerprint(chosen)))
    return results


def scale():
    rows = []
    scenario = Scenario(.015, .035, .02, 5, .5)
    for w in (5, 8, 10, 12):
        qc = QuantumCircuit(w)
        qc.h(0)
        for i in range(w-1):
            qc.cx(i, i+1)
        c = from_qiskit(qc)
        path = history(w, duration(c), scenario, 54000119)
        before = time.perf_counter()
        values = trajectory_fidelities(c, scenario, path, 96, 54000188)
        sigma = float(values.std(ddof=1) / np.sqrt(len(values)))
        exact = prepare(c).metrics(scenario, path)[0] if w <= 8 else None
        rows.append(dict(width=w, mean=float(values.mean()), standard_error=sigma,
                         draws=len(values), exact=exact, seconds=time.perf_counter()-before))
    return rows


def run():
    torch.set_num_threads(1)
    if (OUT / "results.json").exists():
        raise RuntimeError("pilot archive already exists")
    raw = CONFIG.read_bytes()
    config = json.loads(raw)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=ROOT).strip()
    frozen = subprocess.check_output(["git", "show", "HEAD:configs/v3_pilot.json"], cwd=ROOT)
    if raw != frozen:
        raise RuntimeError("freeze pilot configuration before generation")
    OUT.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    scenarios = [Scenario(**s) for s in config["scenarios"]]
    circuits = {part: list(roots(config[widths], config["seed_streams"][part])) for part, widths in
                (("train", "train_widths"), ("development", "development_widths"), ("pilot_test", "test_widths"))}
    prior = ROOT / "artifacts/budget_v2_confirmatory"
    protected = [Operator(qasm2.load(str(f))) for f in prior.glob("*.qasm")]
    protected += [Operator(qasm2.load(str(f))) for f in (ROOT / "artifacts/final_extension").glob("*.qasm")]
    for cases in circuits.values():
        for _, circuit in cases:
            op = Operator(to_qiskit(circuit))
            if any(x.num_qubits == op.num_qubits and x.equiv(op) for x in protected):
                raise RuntimeError("equivalent root across archived holdouts or new partitions")
            protected.append(op)
    counter = BatchEvaluator()
    partitions = {}
    for part, cases in circuits.items():
        partitions[part], rows = make_data(part, cases, scenarios, config, counter)
        write(OUT / f"{part}.json", rows)
    data_end = counter.actual
    test_graphs, y = partitions["pilot_test"]
    test_rows = json.loads((OUT / "pilot_test.json").read_bytes())
    analytical_values = np.repeat([r["analytical"] for r in test_rows], 24)
    models = {"analytical": metrics(test_rows, analytical_values, y)}
    predictions = {"analytical": analytical_values.tolist()}
    for kind in ("mlp", "graph", "spatiotemporal"):
        before = time.perf_counter()
        model, dev_trace = learn(kind, partitions["train"], partitions["development"], config["epochs"])
        elapsed = time.perf_counter() - before
        before = time.perf_counter()
        pred = inference(model, test_graphs)
        inference_seconds = time.perf_counter() - before
        predictions[kind] = pred.tolist()
        err = y-pred[:, 1]
        models[kind] = dict(**metrics(test_rows, pred[:, 0], y), training_seconds=elapsed,
                            inference_seconds=inference_seconds, dev_trace=dev_trace,
                            parameters=sum(p.numel() for p in model.parameters()),
                            quantile_pinball=float(np.maximum(.1*err, -.9*err).mean()),
                            quantile_coverage=float(np.mean(y < pred[:, 1])))
        write(OUT / f"{kind}.weights.json", {k: v.tolist() for k, v in model.state_dict().items()})
    write(OUT / "predictions.json", predictions)
    root = circuits["pilot_test"][0][1]
    estimator = risk_experiment(root, scenarios[-1], model, counter)
    risk_end = counter.actual
    search = compiler(root, scenarios, model, counter)
    preoptimized = compiler(transpiler(root, 3), scenarios, model, counter)
    scale_results = scale()
    write(OUT / "results.json", dict(source_commit=commit, config_sha256=hashlib.sha256(raw).hexdigest(),
                                     splits={k: len(v) for k, v in circuits.items()}, models=models,
                                     risk=estimator, search=search, preoptimized=preoptimized, scaling=scale_results,
                                     actual=counter.actual, requested=counter.requested, labels=data_end,
                                     risk_calls=risk_end-data_end, search_calls=counter.actual-risk_end,
                                     scalar_scaling_calls=sum(r["exact"] is not None for r in scale_results),
                                     seconds=time.perf_counter()-start,
                                     peak_working_set_mib=psutil.Process().memory_info().peak_wset/2**20,
                                     device="cpu"))
    (OUT / "SHA256SUMS").write_bytes("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n"
                                            for p in sorted(OUT.glob("*.json"))).encode())
    print("completed", counter.actual, models, flush=True)


if __name__ == "__main__":
    run()
