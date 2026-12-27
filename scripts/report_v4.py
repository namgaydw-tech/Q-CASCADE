"""Build V4 tables and figures from a freshly audited archive."""

from collections import defaultdict
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from audit_v4 import ROOT, audit


FIG = ROOT/'artifacts/v4/figures'
PAPER = ROOT/'manuscript/v4'
REPORT = ROOT/'reports/phases/v4'


def serving_summary(serving):
    results = {}
    for mode,groups in serving['modes'].items():
        subs = [r for group in groups for r in group['requests']]
        out = [next(e['value'] for e in r['receipt']['events'] if e['event']=='rank') for r in subs]
        totals = ([g['total'] for g in groups] if mode=='cold_cpu' else [r['outer_seconds'] for r in subs])
        results[mode] = dict(online_quantiles=np.quantile([r['outer_seconds'] for r in subs],[.50,.90,.95,.99]).tolist(),
             end_quantiles=np.quantile(totals,[.50,.90,.95,.99]).tolist(),
             startup=float(np.mean([g['setup'] for g in groups])),
             shutdown=float(np.mean([g['shutdown'] for g in groups])),
             load=float(np.mean([g['requests'][0]['receipt']['events'][0]['value']['load_seconds'] for g in groups])),
             forward_first=float(np.median([g['requests'][0]['receipt']['events'][0]['value']['forward_seconds'] for g in groups])),
             warmup=float(np.mean([g['requests'][0]['receipt']['events'][0]['value']['warmup']['worker_seconds']
                                  for g in groups])) if out[0]['warmup'] else None,
             features=float(np.median([r['feature_seconds'] for r in out])),
             batch=float(np.median([r['batch_seconds'] for r in out])),
             transfer=float(np.median([r['transfer_seconds'] for r in out])),
             worker_forward=float(np.median([r['forward_seconds'] for r in out])),
             sorting=float(np.median([r['rank_seconds'] for r in out])),
             ipc=float(np.median([r['ipc_and_dispatch_seconds'] for r in subs])),
             request_cpu=float(np.mean([r['receipt']['cpu_seconds'] for r in subs])),
             rss_peak=max((r['peak_rss'] or r['rss']) for r in out),
             cache_hits=sum(r['cache_hits'] for r in out),
             predictions=sum(len(r['values']) for r in out),
             throughput=sum(len(r['values']) for r in out)/sum(r['outer_seconds'] for r in subs),
             requests=len(subs),online_mean=float(np.mean([r['outer_seconds'] for r in subs])))
    return results


def compiler_summary(data,cfg):
    result = {}
    rows = data['rows']
    limit = cfg['online_seconds']
    for arm in rows[0]['outcomes']:
        trace = [r['traces'][arm] for r in rows if arm in r['traces']]
        outcomes = [r['outcomes'][arm] for r in rows]
        latency = ([r['elapsed'] for r in trace] if trace else [r['baselines_time'][arm][0] for r in rows])
        cpu = ([r['cpu_seconds'] for r in trace] if trace else [r['baselines_time'][arm][1] for r in rows])
        counts = defaultdict(int)
        for run in trace:
            for event in run['events']:
                counts[event['event']] += 1
        result[arm] = dict(**{key:float(np.mean([r[key] for r in outcomes]))
                                    for key in ('cvar','mean','median','worst_mean','gates','depth','two_qubit','ticks')},
                           wall=float(np.mean(latency)),cpu=float(np.mean(cpu)),
                           interrupted=sum(t['killed'] for t in trace),
                           overruns=sum(t['elapsed']>limit for t in trace),
                           mean_overrun=float(np.mean([max(0,t['elapsed']-limit) for t in trace])) if trace else 0,
                           changed=sum(t['selected']!=0 for t in trace),fallback=sum(t['selected']==0 for t in trace),
                           events=dict(counts),peak_rss=max((e['value'] for t in trace for e in t['events']
                                                           if e['event']=='worker_rss'),default=None),
                           rank_ready=float(np.median([e['elapsed'] for t in trace for e in t['events']
                                                       if e['event']=='order'])) if any(
                                 e['event']=='order' for t in trace for e in t['events']) else None)
    return result


def ranking_summary(data):
    results = defaultdict(list)
    for name,record in data['runs'].items():
        results[name.rsplit('-',1)[0]].append(record['metrics'])
    for name,record in data.get('controls',{}).items():
        results[name].append(record['metrics'])
    return {name:{k:float(np.mean([r[k] for r in rows if r[k] is not None])) if any(
                r[k] is not None for r in rows) else None for k in rows[0]} for name,rows in results.items()}


def collect(data,configs):
    serving = serving_summary(data['serving'])
    compiled = compiler_summary(data['compiler'],configs['compiler'])
    widths = [{k:r[k] for k in ('width','cap','draws','histories','conditional','tail')} |
              dict(elapsed=r['receipt']['elapsed'],started=sum(v['event']=='started_history' for v in r['receipt']['events']))
              for r in data['wide']['rows']]
    inherited = json.loads((ROOT/'artifacts/continuation_compiler/results.json').read_bytes())['lifetime']
    uses = configs['compiler']['lifetime_uses']
    projections = {}
    for arm,s in serving.items():
        projections[arm] = [
            dict(requests=n,wall_seconds=(n*(s['startup']+s['shutdown']+s['online_mean']) if arm=='cold_cpu'
                                         else s['startup']+s['shutdown']+n*s['online_mean']),
                 observed_request_cpu_projection=n*s['request_cpu']) for n in uses]
    ranks = {name:ranking_summary(data[name]) for name in ('rankers','topology')}
    cases = data['compiler']['rows']
    return dict(serving=serving,compiler=compiled,compiler_statistics=data['compiler']['statistics'],
                roots=len(cases),families=len({r['family'] for r in cases}),
                compiler_heldout_exact=sum(r['eval_exact'] for r in cases),
                compiler_online_exact=sum(r['events'].get('atom',0) for r in compiled.values()),
                compiler_started_exact=sum(r['events'].get('started_atom',0) for r in compiled.values()),
                compiler_setup=data['compiler']['setup_times'],projections=projections,inherited=inherited,
                wide=widths,admitted_draws=sum(r['histories']*r['draws']*3 for r in widths),
                checks=data['wide']['simulator_checks'],ranks=ranks,
                samples={name:{split:dict(roots=len({r['root'] for r in data[name][split]}),
                                               labels=sum(r['labels'] for r in data[name][split]))
                               for split in ('train','heldout')} for name in ranks},
                calibration={k:max(r['max_density_error'] for r in d['rows']) for k,d in data['calibration']['devices'].items()},
                dynamic=max(r['proof']['max_choi_error'] for r in data['calibration']['dynamic']['cases']),
                power=data['calibration']['factorial_planning'],
                throughput=[r|dict(calls_per_second=r['exact_calls']/r['elapsed']) for r in data['serving']['throughput']])


def art(summary):
    FIG.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,
                         'figure.dpi':120,'svg.fonttype':'none','svg.hashsalt':'qcascade-v4'})
    with PdfPages(FIG/'v4_atlas.pdf') as atlas:
        def save(fig,name):
            fig.tight_layout()
            fig.savefig(FIG/f'{name}.pdf',bbox_inches='tight')
            fig.savefig(FIG/f'{name}.svg',bbox_inches='tight',metadata={'Date':None})
            atlas.savefig(fig,bbox_inches='tight')
            plt.close(fig)

        s = summary['serving']
        labels = [key.replace('_',' ') for key in s]
        fig,ax = plt.subplots(figsize=(6.4,3.1))
        for i,stats in enumerate(s.values()):
            p50,_,p95,_ = stats['online_quantiles']
            ax.plot([p50,p95],[i,i],c='#245b71')
            ax.scatter(p50,i,c='#245b71',s=18)
        ax.set(yticks=range(len(s)),yticklabels=labels,xscale='log',xlabel='Online latency, median to p95 (s)')
        save(fig,'serving')

        fig,ax = plt.subplots(figsize=(6.4,3))
        ax.barh(labels,[row['throughput'] for row in s.values()],color='#246582')
        ax.set(xlabel='Candidate scores per second including request overhead')
        save(fig,'throughput')

        fig,ax = plt.subplots(figsize=(6.4,3.2))
        for name,rows in summary['projections'].items():
            ax.plot([r['requests'] for r in rows],[r['wall_seconds'] for r in rows],marker='o',ms=3,label=name.replace('_',' '))
        ax.set(xscale='log',yscale='log',xlabel='Deployment requests',ylabel='Projected serving wall time (s)')
        ax.legend(fontsize=7)
        save(fig,'amortization')

        c = summary['compiler']
        fig,ax = plt.subplots(figsize=(6.4,3.9))
        ax.barh([n.replace('_',' ') for n in c],[r['cvar'] for r in c.values()],color='#246582')
        ax.set(xlabel='Mean worst-scenario lower-10% CVaR')
        save(fig,'compiler')

        fig,ax = plt.subplots(figsize=(6.4,3.5))
        colors = ['#246582' if name.startswith('qiskit') or name=='original' else '#bc5934' for name in c]
        ax.scatter([r['wall'] for r in c.values()],[r['cvar'] for r in c.values()],c=colors,s=20)
        frontier = []
        for name,r in sorted(c.items(),key=lambda item:item[1]['wall']):
            if not frontier or r['cvar']>frontier[-1][1]['cvar']+1e-12:
                frontier.append((name,r))
        ax.step([r['wall'] for _,r in frontier],[r['cvar'] for _,r in frontier],where='post',c='#48565e')
        for name,r in frontier:
            ax.annotate(name.replace('_',' '),(r['wall'],r['cvar']),xytext=(2,6),textcoords='offset points',fontsize=7)
        ax.set(xscale='log',xlabel='Mean method wall time (s)',ylabel='Worst-scenario lower-10% CVaR')
        save(fig,'pareto')

        fig,ax = plt.subplots(figsize=(6.4,2.1))
        delta = summary['compiler_statistics']['effect']
        lo,hi = summary['compiler_statistics']['interval']
        ax.hlines(0,lo,hi,colors='#246582',lw=2)
        ax.scatter(delta,0,c='#246582',zorder=3)
        ax.axvline(0,c='#777777',lw=.8)
        ax.axvline(.01,c='#bc5934',linestyle='--',lw=1)
        ax.set(yticks=[],xlabel='Warm QSGT minus structural CVaR (95% paired family interval)')
        save(fig,'effect')

        fig,axs = plt.subplots(1,2,figsize=(7.2,3.1))
        widths = summary['wide']
        x = [r['width'] for r in widths]
        axs[0].bar(x,[r['histories'] for r in widths],color='#246582')
        axs[0].axhline(200,c='#bc5934',ls='--',lw=1)
        axs[0].set(xlabel='Qubits',ylabel='Completed outer histories',xticks=x)
        axs[1].plot(x,[r['elapsed'] for r in widths],marker='o',c='#246582',label='Measured')
        axs[1].plot(x,[r['cap'] for r in widths],ls='--',c='#bc5934',label='Cap')
        axs[1].set(xlabel='Qubits',ylabel='Elapsed trajectory wall time (s)',xticks=x)
        axs[1].legend(fontsize=7)
        save(fig,'wide')

        fig,ax = plt.subplots(figsize=(6.4,3))
        topology = summary['ranks']['topology']
        ax.barh([n.replace('_',' ') for n in topology],[r['mae'] for r in topology.values()],color='#246582')
        ax.set(xlabel='Held-family and held-topology CVaR MAE (mean over seeds)')
        save(fig,'topology')


def safe(name):
    return name.replace('_','\\_')


def papers(summary):
    PAPER.mkdir(parents=True,exist_ok=True)
    (PAPER/'evidence.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n',encoding='utf-8',newline='\n')
    s = summary['compiler_statistics']
    w = summary['wide']
    passed = [(r['width'],a) for r in w for a,x in r['tail'].items() if x['effect'] is not None]
    serving = summary['serving']
    macros = dict(RootCount=summary['roots'],FamilyCount=summary['families'],
                  PrimaryDelta=f"{s['effect']:+.6f}",PrimaryInterval=f"[{s['interval'][0]:+.6f}, {s['interval'][1]:+.6f}]",
                  Criterion='met' if s['passes'] else 'unmet',
                  ColdLatency=f"{serving['cold_cpu']['online_quantiles'][0]:.4f}",
                  WarmLatency=f"{serving['prewarm_cpu']['online_quantiles'][0]:.4f}",
                  CacheLatency=f"{serving['batch_cache_cpu']['online_quantiles'][0]:.4f}",
                  HeldExact=summary['compiler_heldout_exact'],OnlineExact=summary['compiler_online_exact'],
                  DrawCount=f"{summary['admitted_draws']:,}",TailPass=len(passed),TailTotal=sum(len(r['tail']) for r in w),
                  DensityDiscrepancy=f"{max(summary['calibration'].values()):.3g}",
                  DynamicDiscrepancy=f"{summary['dynamic']:.3g}")
    lines = [f'\\newcommand{{\\{k}}}{{{v}}}' for k,v in macros.items()]
    (PAPER/'measured.tex').write_text('\n'.join(lines)+'\n',encoding='ascii',newline='\n')
    row_end = r' \\'
    tables = {
        'compiler_rows': [f"{safe(name)} & {r['cvar']:.5f} & {r['wall']:.3f} & {r['changed']} & {r['interrupted']}"
                          for name,r in summary['compiler'].items()],
        'serving_rows': [f"{safe(name)} & {r['startup']:.3f} & " + ' & '.join(f'{p:.4f}' for p in r['online_quantiles'])
                         for name,r in serving.items()],
        'width_rows': [f"{r['width']} & {r['histories']} & {r['elapsed']:.3f} & "+
                       str(sum(x['effect'] is not None for x in r['tail'].values())) for r in w],
        'topology_rows': [f"{safe(name)} & {r['mae']:.4f} & {r['regret']:.4f}"
                          for name,r in summary['ranks']['topology'].items()],
    }
    for name,entries in tables.items():
        (PAPER/f'{name}.tex').write_text('\n'.join(row+row_end for row in entries)+'\n',encoding='ascii',newline='\n')


def report(summary):
    REPORT.mkdir(parents=True,exist_ok=True)
    stats = summary['compiler_statistics']
    q = summary['serving']
    lines = ['# V4 computational validation', '',
             f"Sealed warm QSGT minus structural CVaR was **{stats['effect']:+.6f}** "
             f"with 95% paired interval **[{stats['interval'][0]:+.6f}, {stats['interval'][1]:+.6f}]** "
             f"across {summary['roots']} roots in {summary['families']} families. "
             f"The superiority criterion was **{'met' if stats['passes'] else 'unmet'}**.",'',
             '## Serving and workload', '',
             '| Mode | Requests | Startup s | First online forward s | p50 s | p90 s | p95 s | p99 s | Peak MiB |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name,s in q.items():
        quantiles = ' | '.join(f'{v:.5f}' for v in s['online_quantiles'])
        lines.append(f"| {name} | {s['requests']} | {s['startup']:.3f} | {s['forward_first']:.5f} | {quantiles} | {s['rss_peak']/2**20:.1f} |")
    lines += ['', 'Persistent quantiles exclude startup and teardown. Cold deployment total includes both.',
              'Amortized projections and per-stage CPU, wall and checkpoint timing are in the audited evidence JSON.',
              'Serving inputs are repeated archived requests. Unique requests in the sealed compiler receive no feature-cache credit.',
              '', '## Sealed compiler','',
              '| Arm | CVaR | Mean | Median | Worst mean | Gates | Depth | Two-qubit | Ticks | Wall s | CPU s | Changed | Expired |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name,r in summary['compiler'].items():
        lines.append(f"| {name} | "+" | ".join(f'{r[k]:.5f}' for k in ('cvar','mean','median','worst_mean'))+
                     ' | '+' | '.join(f'{r[k]:.3f}' for k in ('gates','depth','two_qubit','ticks','wall','cpu'))+
                     f" | {r['changed']} | {r['interrupted']} |")
    lines += ['',f"Held-out exact evolutions: {summary['compiler_heldout_exact']}. Completed online atoms: "
              f"{summary['compiler_online_exact']} out of {summary['compiler_started_exact']} received start events.",
              '', 'Prespecified secondary Holm p-values: '+', '.join(f"{k} = {p:.4f}" for k,p in stats['secondary_holm'].items())+'.',
              '', '## Lightweight rankers and topology', '',
              '| Study | Model | CVaR MAE | CVaR RMSE | Spearman | Kendall | Top-1 recall | Regret |',
              '|---|---|---:|---:|---:|---:|---:|---:|']
    for study,models in summary['ranks'].items():
        for name,r in models.items():
            columns = ['—' if r[k] is None else f'{r[k]:.5f}' for k in ('mae','rmse','spearman','kendall','top1_recall','regret')]
            lines.append(f'| {study} | {name} | '+' | '.join(columns)+' |')
    lines += ['', 'Dataset counts: '+', '.join(f"{name} {split} = {count['roots']} roots / {count['labels']} labels"
               for name,parts in summary['samples'].items() for split,count in parts.items())+'.',
              '', '## Wide simulations', '',
              '| Width | Histories | Inner draws per arm/history | Cap s | Measured s | Accepted levels |',
              '|---:|---:|---:|---:|---:|---|']
    for row in summary['wide']:
        levels = ', '.join(a for a,x in row['tail'].items() if x['effect'] is not None) or 'none'
        lines.append(f"| {row['width']} | {row['histories']} | {row['draws']} | {row['cap']} | {row['elapsed']:.3f} | {levels} |")
    lines += ['',f"Admitted independent and common-random-number inner draws across full triplets: {summary['admitted_draws']:,}.",
              'Effective sample size for tail inference follows the independent outer histories. The exact-reference checks retain finite Monte Carlo error.',
              '', '## Calibration and dynamics', '',
              *[f"- {k.title()} historical profile max Aer density difference {v:.3g}."
                for k,v in summary['calibration'].items()],
              f"- Maximum Choi difference from dynamic native translation {summary['dynamic']:.3g}.",
              f"- The selective factorial power analysis requires at least {summary['power']['minimum_signflip_roots']} roots "
              f"for this sign-flip resolution. The paired normal approximation uses a variable requirement "
              f"from {min(summary['power']['normal_approximation_roots'])} to {max(summary['power']['normal_approximation_roots'])} roots.",
              '', '[Acceptance matrix](../../../docs/V4_ACCEPTANCE_MATRIX.md) · [Audit and reproduction](../../../docs/v4/reproduce.md)']
    (REPORT/'V4_COMPUTATIONAL_VALIDATION.md').write_text('\n'.join(lines)+'\n',encoding='utf-8',newline='\n')


if __name__=='__main__':
    data,configs = audit()
    summary = collect(data,configs)
    art(summary)
    papers(summary)
    report(summary)
    print(json.dumps({k:summary[k] for k in ('roots','compiler_statistics','compiler_heldout_exact','compiler_online_exact','admitted_draws')},indent=2))
