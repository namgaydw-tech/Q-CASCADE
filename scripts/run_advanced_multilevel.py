"""Development comparison of independent-block risk estimators on fresh fields."""

from dataclasses import asdict
import json
import os
import subprocess
import time

import numpy as np
import torch

from full_qsgt_select import features
from generate_full_qsgt import ROOT, archived_operators, inputs, sha
from qcascade.budget import BatchEvaluator, field
from qcascade.full_qsgt import FullQSGT
from qcascade.multilevel import Design, allocate, estimate
from qcascade.noise.evolution import Scenario
from qcascade.policy import lower_cvar
from qcascade.rewriting.actions import to_qiskit
from qcascade.risk_allocation import Allocation, allocate as allocate_pair, estimate as estimate_pair
from qcascade.trajectories import trajectory_fidelities
from qcascade.v3 import analytical, tail_score
from qiskit import qasm2
from qiskit.quantum_info import Operator
from run_v3_pilot import duration


CONFIG = ROOT/"configs/advanced_multilevel.json"
OUT = ROOT/"artifacts/advanced_multilevel"


def measure(operation):
    before = time.perf_counter()
    value = operation()
    return value, time.perf_counter()-before


def evaluate(case, cfg, model, rng, prior):
    name, width, seed = case
    circuit = inputs(name, width, seed)
    operator = Operator(to_qiskit(circuit))
    if any(x.num_qubits == width and x.equiv(operator) for x in prior):
        raise ValueError("advanced development root overlaps existing evidence")
    prior.append(operator)
    scenario = Scenario(**cfg["scenario"])
    backend = BatchEvaluator()
    ticks = duration(circuit)
    draw_count = cfg["inner_draws"]
    alpha = cfg["alpha"]
    issued = set()
    trajectory_calls = 0

    def ids(n):
        keys = rng.integers(1 << 40, 1 << 62, size=n).tolist()
        if len(set(keys)) != n or issued.intersection(keys):
            raise RuntimeError("independent sampling blocks overlap")
        issued.update(keys)
        return keys

    def l1(keys):
        with torch.no_grad():
            inputs_, rewrite = features(circuit, circuit, scenario, keys)
            return model(*inputs_, rewrite)[0].numpy()

    def l2(keys):
        nonlocal trajectory_calls
        trajectory_calls += len(keys)*draw_count
        return np.array([trajectory_fidelities(circuit, scenario, field(width, ticks, scenario, key),
                                              draw_count, key ^ 421194) for key in keys])

    def l3(keys):
        return np.array(backend.evaluate([(circuit, scenario, key) for key in keys]))

    threshold_keys = ids(cfg["threshold_fields"])
    threshold = l3(threshold_keys)
    eta = float(np.quantile(threshold, alpha))

    def risk(values):
        return tail_score(values, eta, alpha)

    warm = ids(2)
    l1(warm), l2(warm), l3(warm)
    cal_keys = ids(cfg["calibration_fields"])
    timings, values = [], []
    for evaluator in (l1, l2, l3):
        field.cache_clear()
        value, elapsed = measure(lambda: evaluator(cal_keys))
        values.append(value)
        timings.append(elapsed/len(cal_keys))
    cheap, inner, exact = values
    calibrated = np.c_[risk(cheap), risk(inner.mean(axis=1)), risk(exact)]
    c1, c2, c3 = timings
    costs = [c1, c1+c2, c2+c3]
    minimum = cfg["minimum_block"]
    budget = max(cfg["nominal_seconds"], 2*minimum*sum(costs))
    controls = dict(unit=allocate(calibrated, costs, budget, max_counts=cfg["maximum_block"], minimum=minimum, unit=True),
                    optimized=allocate(calibrated, costs, budget, max_counts=cfg["maximum_block"], minimum=minimum))
    paired = allocate_pair(calibrated[:, 2], calibrated[:, 0], c3, c1, budget, minimum_high=minimum)
    n_exact = int(budget/c3)
    if cfg.get("fixed_templates"):
        design = cfg["fixed_templates"][str(width)]
        controls = {name_:Design(tuple(d["counts"]),tuple(d["coefficients"]),0.,float(np.dot(costs,d["counts"])))
                    for name_,d in design["controls"].items()}
        n_exact = design["exact_count"]
        paired = Allocation(n_exact,0,0.,float(np.var(calibrated[:,2],ddof=1)/n_exact),n_exact*c3)
        budget = None
    reference_keys = ids(cfg["reference_fields"])
    reference = l3(reference_keys)
    target = risk(reference)
    center, ref_se = float(target.mean()), float(target.std(ddof=1)/np.sqrt(len(target)))
    reps = []
    for _ in range(cfg["replications"]):
        record = {}
        traces = {}
        exact_keys = ids(n_exact)

        def exact_control():
            result = risk(l3(exact_keys))
            traces["exact"] = dict(fields=exact_keys, scores=result.tolist())
            return [float(result.mean()), float(result.std(ddof=1)/np.sqrt(len(result)))]

        def two_level():
            matched = exact_keys[:paired.high]
            high = risk(l3(matched))
            if not paired.cheap:
                traces["paired_l1"] = dict(fields=matched, exact=high.tolist())
                return estimate_pair(high, None, None, 0.)
            free = ids(paired.cheap)
            low, free_scores = risk(l1(matched)), risk(l1(free))
            traces["paired_l1"] = dict(fields=matched, exact=high.tolist(), low=low.tolist(),
                                       low_fields=free, low_independent=free_scores.tolist())
            return estimate_pair(high, low, free_scores, paired.coefficient)

        def multi(name):
            rule = controls[name]
            n1, n2, n3 = rule.counts
            a, b, c = ids(n1), ids(n2), exact_keys[:n3]
            low = risk(l1(a))
            middle = np.c_[risk(l1(b)), risk(l2(b).mean(axis=1))]
            high = np.c_[risk(l2(c).mean(axis=1)), risk(l3(c))]
            traces[name] = dict(fields=[a,b,c], low=low.tolist(), middle=middle.tolist(), high=high.tolist())
            return estimate(low, middle, high, rule.coefficients)

        methods = {"exact": exact_control, "paired_l1": two_level, "unit": lambda: multi("unit"),
                   "optimized": lambda: multi("optimized")}
        if cfg.get("fixed_templates") and paired.cheap==0:
            del methods["paired_l1"]  # The frozen two-level rule is exactly the primary comparator.
        for method in rng.permutation(list(methods)):
            field.cache_clear()
            estimate_, elapsed = measure(methods[method])
            record[str(method)] = dict(estimate=estimate_[0], se=estimate_[1], seconds=elapsed,
                                       trace=traces[method])
        reps.append(record)

    statistics = {}
    for name_ in reps[0]:
        observed = [r[name_] for r in reps]
        error = np.array([r["estimate"]-center for r in observed])
        bound = 1.96*np.hypot([r["se"] for r in observed], ref_se)
        statistics[name_] = dict(mse=float(np.mean(error**2)), variance=float(np.var(error, ddof=1)),
                                 mean_error=float(np.mean(error)), coverage=float(np.mean(abs(error) <= bound)),
                                 seconds=float(np.mean([r["seconds"] for r in observed])))
    return dict(family=name, width=width, root_seed=seed, qasm=qasm2.dumps(to_qiskit(circuit)), eta=eta,
                threshold=threshold.tolist(), threshold_keys=threshold_keys,
                reference=reference.tolist(), reference_se=ref_se, reference_keys=reference_keys, risk_target=center,
                cvar_sensitivity={str(a):lower_cvar(reference, a) for a in cfg["sensitivity_alphas"]},
                analytical_score=float(risk(analytical(circuit, scenario))), calibration_seeds=cal_keys,
                fidelity_l1=cheap.tolist(), fidelity_l2_inner=inner.tolist(), fidelity_l3=exact.tolist(),
                costs=timings, budget=budget, exact_count=n_exact,
                design={**{k:asdict(v) for k,v in controls.items()}, "paired_l1":asdict(paired)},
                runs=reps, statistics=statistics, exact_calls=backend.actual, trajectory_draws=trajectory_calls)


def run():
    raw = CONFIG.read_bytes()
    committed = subprocess.check_output(["git", "show", "HEAD:configs/advanced_multilevel.json"], cwd=ROOT)
    if raw != committed or (OUT/"results.json").exists():
        raise RuntimeError("use the committed development configuration and a new output directory")
    cfg = json.loads(raw)
    checkpoint_record = ROOT/cfg["checkpoint"]
    checkpoint_info = json.loads(checkpoint_record.read_bytes())
    checkpoint = checkpoint_record.parent/checkpoint_info["alternating_checkpoint"]
    if sha(checkpoint.read_bytes()) != checkpoint_info["alternating_sha256"]:
        raise RuntimeError("checkpoint checksum mismatch")
    torch.set_num_threads(1)
    model = FullQSGT().eval()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    prior = archived_operators()
    prior.extend(Operator(qasm2.load(str(p))) for p in (ROOT/"artifacts/full_qsgt_locked").glob("case-*.qasm"))
    for split in ("train", "development"):
        rows = json.loads((ROOT/"artifacts/full_qsgt_data"/f"{split}.json").read_bytes())
        prior.extend(Operator(qasm2.loads(row["original"])) for row in rows)
    start = time.perf_counter()
    cases = []
    for index, case in enumerate(cfg["cases"]):
        result = evaluate(case, cfg, model, np.random.default_rng([cfg["seed"], index]), prior)
        cases.append(result)
        print(result["family"], result["statistics"], flush=True)
    result = dict(config_sha256=sha(raw), checkpoint_sha256=checkpoint_info["alternating_sha256"],
                  source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                  backend="CPU", blas_threads=os.environ.get("OPENBLAS_NUM_THREADS"),
                  elapsed_seconds=time.perf_counter()-start, cases=cases)
    OUT.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(result, indent=2)+"\n").encode()
    (OUT/"results.json").write_bytes(payload)
    (OUT/"SHA256SUMS").write_bytes(f"{sha(payload)}  results.json\n".encode())


if __name__ == "__main__":
    run()
