"""Recalculate bounded continuation evidence and render the publication figures."""

import json
import subprocess

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
from qiskit.quantum_info import Operator
import torch

from generate_full_qsgt import ROOT,sha
from qcascade.full_qsgt import FullQSGT
from qcascade.policy import lower_cvar
from qcascade.rewriting.actions import from_qiskit
from qcascade.rewriting.local_proofs import local_successors
from qcascade.statistics import holm_adjust,paired_signflip
from run_continuation_compiler import METHODS,qasm,statistics
from run_continuation_controls import dynamic_checks
from run_continuation_wide import precision


def manifest(name):
    path=ROOT/'artifacts'/f'continuation_{name}'
    files=dict(line.split('  ',1)[::-1] for line in (path/'SHA256SUMS').read_text().splitlines())
    assert set(files)=={p.name for p in path.iterdir() if p.name!='SHA256SUMS'}
    assert all(sha((path/k).read_bytes())==v for k,v in files.items())
    return json.loads((path/'results.json').read_bytes())


def config(name,record):
    filepath=f'configs/continuation_{name}.json'
    committed=subprocess.check_output(['git','show',f"{record['source_commit']}:{filepath}"],cwd=ROOT)
    if 'config_sha256' in record: assert sha(committed)==record['config_sha256']
    return json.loads(committed)


def audit(compiler,models,controls,calibration,wide):
    old='cd84f9d7c709842da96b881c8fb0bfd496b979de'
    modified=subprocess.check_output(['git','diff','--name-only',old,'--','artifacts'],cwd=ROOT,text=True).splitlines()
    assert all(path.startswith(('artifacts/continuation_','artifacts/figures/continuation/')) for path in modified)
    cfg=config('compiler',compiler)
    sealed=subprocess.check_output(['git','show',f"{compiler['source_commit']}:configs/continuation_frozen.json"],cwd=ROOT)
    assert sha(sealed)==compiler['freeze_sha256']
    cfg_train=config('training',models)
    assert sha((ROOT/cfg_train['training_artifact']).read_bytes())==models['training_artifact_sha256']
    assert sha((ROOT/models['parent_artifact']).read_bytes())==models['parent_sha256']
    for name,entry in models['runs'].items():
        path=ROOT/'artifacts/continuation_qsgt'/entry['checkpoint']
        assert sha(path.read_bytes())==entry['sha256']==json.loads(sealed)['checkpoints'][name]
        installed=FullQSGT(ablation='no_transformer')
        installed.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        assert all(torch.isfinite(p).all() for p in installed.parameters())
    assert len(compiler['rows'])==len(cfg['families'])*len(cfg['widths'])
    for row in compiler['rows']:
        expected=Operator(qasm(row['source_qasm']))
        arcs={tuple(a) for a in row['arcs']}
        for q in row['qasm']:
            parsed=qasm(q)
            assert expected.equiv(Operator(parsed),atol=1e-8,rtol=0)
            assert all(tuple(parsed.find_bit(c).index for c in inst.qubits) in arcs for inst in parsed.data if len(inst.qubits)==2)
        original=0
        for name,arm in row['arms'].items():
            assert arm['selected']<len(row['qasm'])
            received=[e['value'] for e in arm['events'] if e['event']=='selected']
            assert arm['selected']==(received[-1] if received else original)
            if name!='initializer': assert all(e['elapsed']<=arm['allowance'] for e in arm['events'])
            np.testing.assert_allclose(arm['cvar'],min(lower_cvar(x,cfg['outer_alpha']) for x in arm['samples']))
        for predictions in row['device_transfer'].values():
            for p in predictions:
                observed=next(a['samples'][p['scenario']] for a in row['arms'].values() if a['selected']==p['candidate'])
                np.testing.assert_allclose(p['mae'],np.mean(abs(np.asarray(p['estimated'])-observed)))
    assert statistics(compiler['rows'],cfg)==compiler['statistics']
    cfg_ctl=config('controls',controls)
    assert controls['exact_calls']==len(controls['rows'])*cfg_ctl['histories']
    assert all(x['proof']['equivalent'] for x in controls['dynamic'])
    reconstructed=dynamic_checks()
    assert [(x['case'],tuple(x['basis'])) for x in reconstructed]==[(x['case'],tuple(x['basis'])) for x in controls['dynamic']]
    assert all(x['proof']['equivalent'] for x in reconstructed)
    for row in controls['rows']:
        for a in cfg_ctl['alpha_levels']:
            np.testing.assert_allclose(row['cvar'][str(a)],lower_cvar(row['fidelity'],a))
    np.testing.assert_allclose([r['holm'] for r in controls['effects']],holm_adjust([paired_signflip(r['root_contrasts']) for r in controls['effects']]))
    assert len(calibration)==2 and all(row['max_density_error']<1e-10 and row['max_readout_error']<1e-10 for k in calibration.values() for row in k['rows'])
    cfg_wide=config('wide',wide)
    for row in wide['rows']:
        source=from_qiskit(qasm(row['original']))
        for proof in row['proof']:
            source=next(c for c,p in local_successors(source) if list(p)==proof)
        assert source==from_qiskit(qasm(row['candidate']))
        values=[e['value'][1:] for e in row['events'] if e['event']=='history']
        assert len(values)==row['histories'] and all(e['elapsed']<=row['seconds'] for e in row['events'])
        if len(values)>1:
            a=np.asarray(values).mean(axis=-1)
            for name,t in (('paired',1),('independent',2)):
                np.testing.assert_allclose(row['conditional'][name]['variance'],(a[:,t]-a[:,0]).var(ddof=1))
        histories=[e['value'] for e in row['events'] if e['event']=='history']
        assert row['tail']==precision(histories,cfg_wide,row['width'])


def report(compiler,models,controls,calibration,wide):
    old=json.loads((ROOT/'artifacts/final_compiler/results.json').read_bytes())
    full=[r['methods']['full_advanced'] for r in old['rows']]
    s=compiler['statistics']
    rows=compiler['rows']
    cold=compiler['lifetime']
    cal_error={name:max(r['max_density_error'] for r in v['rows']) for name,v in calibration.items()}
    transferred={k:float(np.mean([p['mae'] for row in rows for p in row['device_transfer'][k]])) for k in ('conditioned','masked')}
    wide_samples=sum(r['histories']*r['draws']*3 for r in wide['rows'])
    exact_eval=sum(r['eval_exact'] for r in rows)
    exact_complete=sum(e['event']=='atom' for r in rows for a in r['arms'].values() for e in a['events'])
    exact_started=sum(e['event']=='started_atom' for r in rows for a in r['arms'].values() for e in a['events'])
    effects=s['interval']
    lines=['# Bounded continuation evidence','',
           '## Archived deadline diagnosis','',
           f"The previous full compiler overran in {sum(x['deadline_overrun'] for x in full)} of {len(full)} cases. "
           f"It launched {sum(x['selection_exact'] for x in full)} exact field evolutions and {sum(x['selection_draws'] for x in full)} trajectory draws, "
           f"and admitted {sum(x['admitted_scores'] for x in full)} scores. The original routed circuit was evaluated first. "
           'The old archive provides method-level elapsed time and counts. It cannot resolve individual candidate stages or recover discarded candidate timings.','',
           '## Sealed matched-initializer comparison','',
           f"Guided minus structural was **{s['effect']:+.6f}** (95% paired family-bootstrap interval **[{effects[0]:+.6f}, {effects[1]:+.6f}]**). "
           f"The frozen practical-superiority criterion was {'met' if s['criterion'] else 'unmet'}. "
           f"The experiment used {exact_eval} held-out exact fields, {exact_complete} completed online atoms, and {exact_started} posted online atom starts. "
           'A started atom can be interrupted before a fidelity is returned.','',
           '| Arm | Worst-scenario CVaR .10 | Changed outputs | Worker interruptions | Search wall s / root | Worker CPU s / root | Setup + cleanup s / root |',
           '|---|---:|---:|---:|---:|---:|---:|']
    means={}
    for method in METHODS:
        runs=[r['arms'][method] for r in rows]
        means[method]=float(np.mean([x['elapsed'] for x in runs]))
        lines.append(f"| {method} | {s['mean_cvar'][method]:.6f} | {sum(x['selected']!=0 for x in runs)} | {sum(x['killed'] for x in runs)} | "
                     f"{means[method]:.4f} | {np.mean([x['cpu_seconds'] for x in runs]):.4f} | "
                     f"{np.mean([x['setup_seconds']+x['cleanup_seconds'] for x in runs]):.3f} |")
    ranks=[e['elapsed'] for row in rows for e in row['arms']['guided']['events'] if e['event']=='ranks']
    lines.extend(['',f"Rank readiness took {min(ranks):.3f}–{max(ranks):.3f} s in the guided workers. "
                  'This includes per-case graph construction and the first forward pass. The process cutoff preserved a valid initializer on interruption. '
                  'The cutoff has measured OS/IPC overhead and is not a hard-real-time guarantee.','',
                  f"Holm-adjusted secondary p-values were {s['secondary']['initializer']:.4f} versus the initializer and "
                  f"{s['secondary']['structural_lifetime']:.4f} versus the structural lifetime arm.",'',
                  '## Compute ownership and topology transfer','',
                  f"The shared initializer used mean {np.mean([r['init_seconds'] for r in rows]):.4f} s wall per root. "
                  f"The shared proposal pool added {np.mean([r['pool_seconds'] for r in rows]):.4f} s per search root. "
                  f"The registered incremental lifetime design gave the structural arm {cold['cpu_incremental_offline_wall_seconds']/cold['registered_uses']:.5f} s additional CPU wall allowance per use across "
                  f"{cold['registered_uses']} uses. Actual consumption is reported separately. The comparison did not equalize physical CPU/GPU usage.",'',
                  f"Device data generation and earlier compact-model fit together used {cold['archived_device_dataset_and_fit_wall_seconds']:.2f} s of archived host wall. "
                  f"The inherited QSGT dataset generation used {cold['archived_qsgt_dataset_wall_seconds']:.2f} s host wall, and the selected parent used "
                  f"{cold['archived_gpu_training_loop_seconds']:.2f} s of GPU training-loop wall. The new run generated no labels and used no GPU. "
                  f"Its conditioned feature/training work used {cold['cpu_incremental_offline_wall_seconds']:.3f} s host wall and {cold['incremental_process_cpu_seconds']:.3f} s process CPU.",'',
                  f"On independent scored candidates, the fine-tuned topology model reached MAE **{transferred['conditioned']:.5f}** versus **{transferred['masked']:.5f}** for the topology-masked control. "
                  'The result is descriptive and does not change the frozen checkpoint choice.','',
                  '## Calibration, dynamics and factorial controls',''])
    for name,v in calibration.items():
        lines.append(f"- {name.capitalize()} · {len(v['gate_profiles'])} calibrated native profiles and Aer max density error {cal_error[name]:.3g} across three drift conditions.")
    lines.append(f"- Dynamic translation · {len(controls['dynamic'])} native translations passed complete outcome-map equivalence checks. The scheduler accounts for measurement completion, classical feedback, branches, delays and reset.")
    lines.append(f"- Factorial controls · {len(controls['rows'])} root-by-cell combinations, {controls['exact_calls']} exact field evolutions, four CVaR levels and ten prespecified main or two-way contrasts. Exact Holm tests used four root clusters.")
    warm=controls['warmup']
    lines.extend(['',f"A separate development warm-up fixture took {warm[0]['model']:.4f} s for its first model forward and median "
                  f"{np.median([r['model'] for r in warm[1:]]):.4f} s subsequently. The cold/warm probe does not replace any sealed outcome.",'',
                  '| Factorial effect | Mean contrast | Root sign-flip p | Holm p |','|---|---:|---:|---:|'])
    for x in controls['effects']:
        lines.append(f"| {x['effect']} | {x['difference']:+.6f} | {x['p']:.4f} | {x['holm']:.4f} |")
    lines.extend(['','## Hard-capped wide trajectory precision','',
                  f"The study admitted {wide_samples:,} trajectory draws across complete history triplets. Interrupted histories were withheld. "
                  'Independent and common inner random-number policies use the same outer histories.','',
                  '| Width | Complete histories | Configured / observed s | Paired variance | Independent variance | Tail gate |',
                  '|---:|---:|---|---:|---:|---|'])
    for row in wide['rows']:
        p,i=(row['conditional'].get(k,{}).get('variance') for k in ('paired','independent'))
        var=' | '.join(f'{x:.6g}' if x is not None else '—' for x in (p,i))
        lines.append(f"| {row['width']} | {row['histories']} | {row['seconds']:.2f} / {row['elapsed']:.3f} | {var} | {'passed' if row['tail'] else 'unmet'} |")
    lines.extend(['','The reported raw evidence retains complete conditional mean diagnostics. Unreliable CVaR effects are withheld when the gate is unmet.', '',
                  '[Protocol](../../docs/continuation_protocol.md) · [Acceptance scope](../../docs/continuation_matrix.md) · '
                  '[Manuscript](../../manuscript/continuation/main.pdf)',''])
    (ROOT/'reports/phases/V3_BOUNDED_CONTINUATION_REPORT.md').write_text('\n'.join(lines),encoding='utf-8',newline='\n')
    folder=ROOT/'artifacts/figures/continuation'; folder.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    with PdfPages(folder/'continuation_atlas.pdf') as atlas:
        def panel(name,title,draw):
            fig,ax=plt.subplots(figsize=(7,3.4),layout='constrained'); ax.set_title(title,loc='left',fontweight='bold'); draw(ax)
            atlas.savefig(fig)
            for kind in ('pdf','svg','png'):
                p=folder/f'{name}.{kind}'; fig.savefig(p,dpi=240)
                if kind=='svg':p.write_bytes(b'\n'.join(x.rstrip() for x in p.read_bytes().splitlines())+b'\n')
            plt.close(fig)
        def effect(ax):
            ax.hlines(0,*effects,color='#196071'); ax.scatter([s['effect']],[0],color='#196071'); ax.axvline(0,color='#777'); ax.axvline(.01,linestyle='--',color='#a25235'); ax.set(yticks=[],xlabel='Guided minus structural CVaR')
        def latency(ax):
            for name in ('structural','guided','structural_lifetime'):
                ax.plot(range(1,len(rows)+1),[r['arms'][name]['elapsed'] for r in rows],'o-',label=name.replace('_',' '))
            ax.axhline(.72,color='#a25235',linestyle='--'); ax.legend(frameon=False); ax.set(xlabel='Circuit ID',ylabel='Search wall seconds')
        def capacity(ax):
            widths=[r['width'] for r in wide['rows']]; ax.bar([str(w) for w in widths],[r['histories'] for r in wide['rows']],color='#196071'); ax.axhline(120,color='#a25235',linestyle='--'); ax.set(xlabel='Qubits',ylabel='Admitted histories')
        panel('01_effect','Sealed comparison from the shared initializer',effect)
        panel('02_latency','Measured search wall and admission window',latency)
        panel('03_width','Hard-capped trajectory capacity',capacity)
    paper=ROOT/'manuscript/continuation'; paper.mkdir(parents=True,exist_ok=True)
    macros=dict(DeltaEffect=f"{s['effect']:+.6f}",EffectInterval=f'[{effects[0]:+.6f}, {effects[1]:+.6f}]',
                GuidedValue=f"{s['mean_cvar']['guided']:.6f}",StructuralValue=f"{s['mean_cvar']['structural']:.6f}",
                NumberRoots=len(rows),CalibrationError=f'{max(cal_error.values()):.3g}',
                ComparatorDecision='met' if s['criterion'] else 'unmet')
    (paper/'measured.tex').write_text(''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k,v in macros.items()),encoding='ascii',newline='\n')
    summary=dict(comparison=s,roots=len(rows),heldout_exact=exact_eval,complete_online_exact=exact_complete,started_online_exact=exact_started,
                 factorial_exact=controls['exact_calls'],admitted_trajectory_draws=wide_samples,device_transfer_mae=transferred,calibration_error=cal_error,
                 widths=[{k:r[k] for k in ('width','histories','elapsed','tail','conditional','killed')} for r in wide['rows']],
                 cold_forward=warm[0]['model'],warm_median=float(np.median([v['model'] for v in warm[1:]])))
    (paper/'evidence.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    records=[manifest(n) for n in ('compiler','qsgt','controls','calibration','wide')]
    audit(*records)
    report(*records)
