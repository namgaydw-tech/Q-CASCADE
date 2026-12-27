"""Profile the frozen V3 checkpoint with cold and resident V4 execution."""

from dataclasses import asdict
import importlib.metadata
import json
import platform
import subprocess
from time import perf_counter

import numpy as np
import psutil
import torch

from generate_full_qsgt import ROOT, sha
from qcascade.deadline import DeadlineWorker
from qcascade.noise.evolution import Scenario
from qcascade.rewriting.actions import from_qiskit
from qcascade.v4_serving import Ranker, Request
from run_continuation_compiler import DeviceScorer, qasm


CONFIG = ROOT/'configs/v4/serving.json'
OUT = ROOT/'artifacts/v4/serving'


def registered(path):
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    raw = path.read_bytes()
    name = path.relative_to(ROOT).as_posix()
    if raw != subprocess.check_output(['git', 'show', f'{head}:{name}'], cwd=ROOT):
        raise RuntimeError(f'Commit the configuration before execution: {name}')
    return head, sha(raw), json.loads(raw)


def record(out, result):
    out.mkdir(parents=True, exist_ok=True)
    output = out/'results.json'
    if output.exists():
        raise FileExistsError(output)
    output.write_bytes((json.dumps(result, indent=2, allow_nan=False)+'\n').encode())
    (out/'SHA256SUMS').write_bytes(''.join(f'{sha(p.read_bytes())}  {p.name}\n'
                                         for p in sorted(out.iterdir()) if p.name != 'SHA256SUMS').encode())


def requests(cfg):
    scenario = Scenario(**cfg['scenario'])
    for index in cfg['case_ids']:
        case = json.loads((ROOT/'artifacts/continuation_compiler'/f'case-{index:02}.json').read_bytes())
        native = tuple(qasm(text) for text in case['qasm'])
        root, *candidates = map(from_qiskit, native)
        arcs = tuple(map(tuple, case['arcs']))
        durations = tuple(DeviceScorer(native[0], arcs).durations.items())
        yield Request(root, tuple(candidates), scenario, arcs, durations, cfg['history_base']+index)


def setup(checkpoint, digest, mode, request, capacity):
    torch.set_num_threads(1)
    ranker = Ranker(checkpoint, digest, device=mode['device'],
                    cache_entries=capacity if mode['cache'] else 0)
    warm = None
    if mode['warm']:
        warm = ranker.rank(request, batch=mode['batch'], inference=mode['inference'])
        ranker.cache.clear()  # A warm model does not imply a feature-cache hit.
    return ranker, mode, warm


def execute(resource, request, due, emit):
    ranker, mode, warm = resource
    stats = ranker.rank(request, batch=mode['batch'], inference=mode['inference'])
    memory = psutil.Process().memory_info()
    stats.update(load_seconds=ranker.load_seconds, warmup=warm, rss=memory.rss,
                 peak_rss=getattr(memory, 'peak_wset', None), posted_at=perf_counter())
    if ranker.device.type == 'cuda':
        stats['gpu_peak_allocated_bytes'] = torch.cuda.max_memory_allocated(ranker.device)
    emit(('rank', stats))


def profile(checkpoint, digest, mode, cases, cfg):
    started = perf_counter()
    worker = DeadlineWorker(setup, execute, checkpoint, digest, mode, cases[0], cfg['cache_entries'])
    try:
        worker.start()
        request_rows = []
        for case in cases:
            mark = perf_counter()
            receipt = worker.search(case, cfg['request_timeout_seconds'])
            event = next((event for event in receipt.events if event['event'] == 'rank'), None)
            row = dict(receipt=asdict(receipt), outer_seconds=perf_counter()-mark)
            if event is not None:
                row['ipc_and_dispatch_seconds'] = max(0., receipt.elapsed-event['value']['worker_seconds'])
            request_rows.append(row)
    finally:
        worker.close()
    return dict(requests=request_rows, setup=worker.setup_seconds, shutdown=worker.cleanup_seconds,
                total=perf_counter()-started)


def hardware():
    packages = ('torch','numpy','qiskit','qiskit-aer','scipy','psutil')
    memory = psutil.virtual_memory()
    return dict(platform=platform.platform(), cpu=platform.processor(), python=platform.python_version(),
                memory_total=memory.total, memory_available=memory.available,
                cpu_physical=psutil.cpu_count(logical=False), cpu_logical=psutil.cpu_count(),
                cuda_available=torch.cuda.is_available(),
                packages={p:importlib.metadata.version(p) for p in packages})


def throughput(cases):
    rows = []
    for i in (0, 1):
        case = cases[i]
        initial = json.loads((ROOT/'artifacts/continuation_compiler'/f'case-{i:02}.json').read_bytes())
        scorer = DeviceScorer(qasm(initial['qasm'][0]), case.arcs)
        started = perf_counter()
        outcomes = scorer.exact(case.root, case.scenario, list(range(case.history_seed+100,case.history_seed+112)))
        rows.append(dict(width=case.root.qubit_count, exact_calls=scorer.exact_calls,
                         elapsed=perf_counter()-started, fidelity=outcomes.tolist()))
    return rows


def run():
    source, config_hash, cfg = registered(CONFIG)
    if OUT.exists():
        raise FileExistsError(OUT)
    path = ROOT/cfg['checkpoint']
    digest = sha(path.read_bytes())
    cases = tuple(requests(cfg))
    available = hardware()
    exact = throughput(cases)
    result = {}
    modes = {
        'cold_cpu': (False, False, False, False),
        'persistent_cpu': (False, False, False, False),
        'prewarm_cpu': (True, False, False, False),
        'batch_cpu': (True, True, False, True),
        'batch_cache_cpu': (True, True, True, True),
    }
    if available['cuda_available']:
        modes['batch_cache_cuda'] = (True, True, True, True)
    for name, (warm,batch,cache,inference) in modes.items():
        mode = dict(device='cuda' if name.endswith('cuda') else 'cpu',
                    warm=warm,batch=batch,cache=cache,inference=inference)
        repeated = [cases[i%len(cases)] for i in range(cfg['requests_per_persistent_mode'])]
        groups = [(case,) for case in cases] if name=='cold_cpu' else [repeated]
        result[name] = [profile(str(path),digest,mode,group,cfg) for group in groups]
        print(name,[round(g['setup'],3) for g in result[name]],flush=True)
    record(OUT,dict(source_commit=source,config_sha256=config_hash,checkpoint_sha256=digest,
                    hardware=available,throughput=exact,modes=result))


if __name__ == '__main__':
    run()
