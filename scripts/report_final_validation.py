"""Audit and render final-validation evidence without rescoring the holdout."""

import json
import subprocess

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
from qiskit.quantum_info import Operator

from generate_full_qsgt import ROOT,sha
from qcascade.policy import lower_cvar
from qcascade.rewriting.actions import from_qiskit
from qcascade.rewriting.local_proofs import local_successors
from run_final_compiler import METHODS,qasm,summarize


def audited(name):
    directory=ROOT/'artifacts'/name
    hashes=dict(line.split('  ',1)[::-1] for line in (directory/'SHA256SUMS').read_text().splitlines())
    assert hashes.keys()=={p.name for p in directory.iterdir() if p.name!='SHA256SUMS'}
    assert all(sha((directory/k).read_bytes())==v for k,v in hashes.items())
    return json.loads((directory/'results.json').read_bytes())


def audit(compiler,wide,calibration,conditioning,noise,cfg):
    old='7a54843247b6072c393d17b3ce769fee901d3a4e'
    release='cd84f9d7c709842da96b881c8fb0bfd496b979de'
    paths=('artifacts/final_compiler','artifacts/final_width_precision','artifacts/final_calibration',
           'artifacts/final_conditioning','artifacts/final_noise_controls','artifacts/figures/final_validation')
    names=subprocess.check_output(['git','diff','--name-only',old,release,'--','artifacts'],cwd=ROOT,text=True).splitlines()
    assert all(p.startswith(tuple(path+'/' for path in paths)) for p in names)
    assert not subprocess.check_output(['git','diff','--name-only',release,'--',*paths],cwd=ROOT)
    for name,record in (('final_compiler',compiler),('final_width_precision',wide)):
        source=record['source_commit']
        assert sha(subprocess.check_output(['git','show',f'{source}:configs/{name}.json'],cwd=ROOT))==record['config_sha256']
    seal=json.loads(subprocess.check_output(['git','show',f'{compiler["source_commit"]}:configs/final_compiler_partitions.json'],cwd=ROOT))
    assert set(r['index'] for r in seal['cases'])==set(r['index'] for r in compiler['rows'])
    for name in compiler['offline']:
        p=compiler['offline'][name]
        assert sha((ROOT/p['checkpoint']).read_bytes())==p['sha256']
    assert compiler['dynamic']['check']['equivalent']
    for row in compiler['rows']:
        archived=json.loads((ROOT/'artifacts/final_compiler'/f"case-{row['index']:02}.json").read_bytes())
        assert row==archived
        sealed=next(x for x in seal['cases'] if x['index']==row['index'])
        assert sha(sealed['raw_qasm'].encode())==sealed['raw_sha256']
        assert Operator(qasm(row['input_qasm'])).equiv(Operator(qasm(sealed['raw_qasm'])),atol=1e-8,rtol=0)
        root=Operator(qasm(row['input_qasm']))
        arcs={tuple(p) for p in row['arcs']}
        assert row['methods'].keys()==set(METHODS)
        assert row['selection_exact']==sum(r['selection_exact'] for r in row['methods'].values())
        assert row['selection_draws']==sum(r['selection_draws'] for r in row['methods'].values())
        for method in row['methods'].values():
            c=qasm(method['qasm'])
            assert root.equiv(Operator(c),atol=1e-8,rtol=0)
            assert all(tuple(c.find_bit(q).index for q in inst.qubits) in arcs for inst in c.data if len(inst.qubits)==2)
            values=np.asarray(method['fidelity_tvd_trace'])
            assert values.shape==(len(cfg['scenario']),cfg['evaluation_fields'],3)
            assert float(values.min())>=-1e-8 and float(values.max())<=1+1e-8
            for alpha in cfg['alphas']:
                np.testing.assert_allclose(method['cvar'][str(alpha)], min(lower_cvar(x[:,0],alpha) for x in values))
    assert summarize(compiler['rows'],cfg)==compiler['statistics']
    for row in wide['rows']:
        q=from_qiskit(qasm(row['options'][0]['qasm']))
        for option in row['options']:
            replay=q
            for step in option['proof_steps']:
                replay=next(c for c,proof in local_successors(replay) if list(proof)==step)
            target=from_qiskit(qasm(option['qasm']))
            assert [(o.name,o.qubits) for o in replay.operations]==[(o.name,o.qubits) for o in target.operations]
            np.testing.assert_allclose([o.parameter or 0. for o in replay.operations],[o.parameter or 0. for o in target.operations],atol=1e-12)
        items=np.asarray(row['measurements'])
        np.testing.assert_allclose((items[:,:,1]-items[:,:,0]).mean(axis=(0,2)),[x['delta'] for x in row['conditional_means']])
    assert max(row['max_density_error'] for row in calibration['rows'])<1e-10
    assert max(row['max_readout_error'] for row in calibration['rows'])<1e-10
    assert conditioning['source_sha256']==sha((ROOT/'artifacts/final_compiler/results.json').read_bytes())
    for row in conditioning['rows']:
        case=next(x for x in compiler['rows'] if x['index']==row['case'])
        truth=np.array([np.asarray(case['methods'][name]['fidelity_tvd_trace'])[row['scenario'],:,0] for name in ('original','qiskit_l3')])
        np.testing.assert_allclose(row['mae'],abs(np.asarray(row['predictions'])-truth).mean())
    for row in noise['samples'].values():
        for a in noise['settings']['alphas']:
            np.testing.assert_allclose(row['cvar'][str(a)],lower_cvar([x['fidelity'] for x in row['rows']],a))


def render(compiler,wide,cal,condition,noise,cfg):
    rows=compiler['rows']
    stats=compiler['statistics']
    lo,hi=stats['interval']
    exact=sum(r['selection_exact']+r['eval_exact'] for r in rows)
    trajectories=sum(r['selection_draws'] for r in rows)+sum(r['trajectory_draws'] for r in wide['rows'])
    changes={name:sum(r['methods'][name]['qasm']!=r['methods']['original']['qasm'] for r in rows) for name in METHODS}
    out=['# Final advanced validation evidence','',
         f"The sealed external compiler study evaluated {len(rows)} circuits in {stats['family_count']} held-out families across two directed topology profiles. "
         f"It used {exact:,} exact field evolutions. The compiler selection and wide studies used {trajectories:,} trajectory draws in total.", '',
         f"Full advanced minus Qiskit Level 3 was **{stats['delta']:+.6f}** in worst-scenario lower-10% CVaR "
         f"(95% interval [{lo:+.6f}, {hi:+.6f}]). The +0.01 superiority criterion was {'met' if stats['superiority'] else 'unmet'}. "
         "The interval resamples paired roots and families. It reflects the evaluated finite scenario bank and circuit cohort.", '',
         '## External benchmarks and semantics','',
         '| Family | Width | Held-out topology | Full CVaR | Qiskit CVaR |', '|---|---:|---|---:|---:|']
    for row in rows:
        out.append(f"| {row['family']} | {row['width']} | {row['topology']} | {row['methods']['full_advanced']['cvar']['0.1']:.5f} | {row['methods']['qiskit_l3']['cvar']['0.1']:.5f} |")
    out.extend(['',f"Excluded benchmark rows: {len(compiler['exclusions'])}. The independent MQT teleportation instrument check passed. "
                'Dataset partition and source/notice hashes are recorded in the pinned protocol. Directed graph profiles are synthetic.','',
                '## Compiler comparisons and compute','',
                '| Method | Family-weighted CVaR .10 | Mean online s | Deadline overruns | Changed outputs | Exact selection calls | Mean TVD | Mean trace distance | Offline s | Amortized s/use at 1 / 100 / 10,000 uses |',
                '|---|---:|---:|---:|---:|---:|---:|---:|---:|---|'])
    means={}
    for name in METHODS:
        samples=[r['methods'][name] for r in rows]
        payload=np.asarray([x['fidelity_tvd_trace'] for x in samples])
        online=float(np.mean([s['seconds'] for s in samples]))
        means[name]=online
        offline=compiler['offline'].get(name,{}).get('offline_seconds',0)
        amort=' / '.join(f'{online+offline/n:.3f}' for n in cfg['amortization_sizes'])
        out.append(f"| {name} | {stats['mean_cvar'][name]:.6f} | {online:.5f} | {sum(s['deadline_overrun'] for s in samples)} | "
                   f"{changes[name]} | {sum(s['selection_exact'] for s in samples)} | {payload[...,1].mean():.5f} | {payload[...,2].mean():.5f} | {offline:.3f} | {amort} |")
    out.extend(['','The online ceiling was common. Actual wall times and offline costs differ by method. Amortization uses historical fitted model seconds '
                'and excludes shared dataset generation and architecture sweeps. GPU training-loop and CPU host seconds remain separately identified in the raw metadata. '
                'Amortization is an accounting comparison, with equal lifetime resource use still open.', '',
                f"The full compiler changed {changes['full_advanced']} of {len(rows)} outputs and Qiskit changed {changes['qiskit_l3']}. "
                "Full correction completed few candidate scores within the deadline. Timed units are nonpreemptable, so completed late work appears in cost and cannot improve the chosen output.",'',
                f"Holm-adjusted secondary sign-flip p-values: full minus exact beam {stats['secondary']['exact_beam']:.4f}, "
                f"full minus adversarial QSGT {stats['secondary']['adversarial_qsgt']:.4f}.", '',
                '| Method | Root mean CVaR .05 | .10 | .20 | .25 |', '|---|---:|---:|---:|---:|'])
    for name in METHODS:
        line=' | '.join(f"{np.mean([r['methods'][name]['cvar'][str(a)] for r in rows]):.5f}" for a in cfg['alphas'])
        out.append(f'| {name} | {line} |')
    err=max(r['max_density_error'] for r in cal['rows'])
    out.extend(['','## Physical simulation and device transfer','',
                f"The pinned Manila data supplied {len(cal['gate_profiles'])} per-operand profiles at {cal['tick_ns']} ns resolution. "
                f"Maximum independent Aer state-matrix error across the three drift fixtures was {err:.3g}. "
                'The calibrated residual depolarization subtracts the portion attributable to scheduled relaxation in average-fidelity units. '\
                'Clipped residual rates and virtual durations rounded to one tick are archived. Readout probabilities were checked independently. No quantum device was used.','',
                f"The frozen compact model's external MAE was **{condition['mean_mae']['device_conditioned']:.5f}** with device features and "
                f"**{condition['mean_mae']['device_masked']:.5f}** with device features masked. Both historical seeds were evaluated. No model was retrained on these labels.",'',
                f"The paired native-noise fixture used {noise['exact_calls']} exact field evolutions and {noise['channel_basis_calls']} separate channel-basis evolutions. "
                f"Its process fidelity was {noise['process_fidelity']:.6f}, with normalized Choi trace distance {noise['normalized_choi_trace_distance']:.6f} against its ideal channel.",'',
                '| Paired fixture contrast | Mean fidelity difference | 95% interval | Holm-adjusted p |','|---|---:|---:|---:|'])
    for row in noise['contrasts']:
        out.append(f"| {row['a']} minus {row['b']} | {row['mean']:+.6f} | [{row['interval'][0]:+.6f}, {row['interval'][1]:+.6f}] | {row['holm']:.4f} |")
    out.extend(['',
                '## Wide-circuit risk precision','',
                '| Width | Histories per scenario | Inner draws | Selection s | Evaluation s | Mean paired effects by scenario | Tail gate |',
                '|---:|---:|---:|---:|---:|---|---|'])
    for row in wide['rows']:
        effects=' / '.join(f"{a['delta']:+.5f} ± {a['half_width']:.5f}" for a in row['conditional_means'])
        out.append(f"| {row['width']} | {row['fields']} | {row['draws_per_field']} | {row['selection_seconds']:.2f} | {row['evaluation_seconds']:.2f} | {effects} | {'passed' if row['tail'] else 'partial'} |")
    out.extend(['','The wide search uses independently evaluated, equivalent local rewrites. Conditional means and t intervals use coherent histories as units. '
                'Tail effects are suppressed when the prespecified outer-history, interval, or inner-split checks fail.','',
                '## Status and artifacts','',
                '[Protocol](../../docs/final_compiler_protocol.md) · [Acceptance matrix](../../docs/final_validation_matrix.md) · '
                '[Advanced history](V3_ADVANCED_REPORT.md) · [Manuscript](../../manuscript/final_validation/main.pdf)',''])
    (ROOT/'reports/phases/V3_FINAL_VALIDATION_REPORT.md').write_text('\n'.join(out),encoding='utf-8',newline='\n')

    folder=ROOT/'artifacts/figures/final_validation'
    folder.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    with PdfPages(folder/'final_atlas.pdf') as atlas:
        def panel(name,title,draw):
            fig,ax=plt.subplots(figsize=(7.3,3.55),layout='constrained')
            ax.set_title(title,loc='left',fontweight='bold')
            draw(ax)
            atlas.savefig(fig)
            for suffix in ('png','svg','pdf'):
                path=folder/f'{name}.{suffix}'
                fig.savefig(path,dpi=300)
                if suffix=='svg': path.write_bytes(b'\n'.join(line.rstrip() for line in path.read_bytes().splitlines())+b'\n')
            plt.close(fig)
        def effect(ax):
            ax.hlines(0,lo,hi,color='#17626c')
            ax.scatter([stats['delta']],[0],color='#17626c')
            ax.axvline(0,color='#555'); ax.axvline(cfg['meaningful_effect'],color='#a45b34',linestyle='--')
            ax.set(xlabel='Full V3 minus Qiskit L3 CVaR',yticks=[])
        def cost(ax):
            keys=('qiskit_l3','exact_beam','surrogate_qsgt','adversarial_qsgt','full_advanced')
            for name in keys:
                ax.scatter(means[name],stats['mean_cvar'][name],label=name.replace('_',' '))
            ax.set(xlabel='Mean online wall time (s)',ylabel='Family-weighted CVaR .10'); ax.legend(frameon=False)
        def scale(ax):
            for j in range(2):
                ax.errorbar([r['width']+(j-.5)*.14 for r in wide['rows']],[r['conditional_means'][j]['delta'] for r in wide['rows']],
                            yerr=[r['conditional_means'][j]['half_width'] for r in wide['rows']],fmt='o-',capsize=3,label=f'Scenario {j+1}')
            ax.set(xlabel='Qubits',ylabel='Conditional mean fidelity effect'); ax.legend(frameon=False)
        def transfer(ax):
            values=condition['mean_mae']
            ax.bar(['Device-conditioned','Device-masked'],[values['device_conditioned'],values['device_masked']],color=['#17626c','#a45b34'])
            ax.set(ylabel='Held-out MAE')
        panel('01_effect','Sealed family-transfer effect and practical threshold',effect)
        panel('02_compute','Online cost and lower-tail fidelity on held-out inputs',cost)
        panel('03_width','Wide-circuit conditional-mean evidence',scale)
        panel('04_transfer','Frozen compact models on unseen directed devices',transfer)
    paper=ROOT/'manuscript/final_validation'
    paper.mkdir(exist_ok=True)
    macros=dict(ExternalRoots=len(rows),FamilyCount=stats['family_count'],PrimaryDelta=f"{stats['delta']:+.6f}",
                Interval=f"[{lo:+.6f},{hi:+.6f}]",ExactCalls=f'{exact:,}',Draws=f'{trajectories:,}',
                Full=f"{stats['mean_cvar']['full_advanced']:.6f}",Qiskit=f"{stats['mean_cvar']['qiskit_l3']:.6f}",
                Decision='met' if stats['superiority'] else 'unmet',DensityError=f'{err:.3g}',
                FullChanges=changes['full_advanced'],QiskitChanges=changes['qiskit_l3'],FullTime=f"{means['full_advanced']:.3f}",
                QiskitTime=f"{means['qiskit_l3']:.3f}")
    (paper/'measured.tex').write_text(''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k,v in macros.items()),encoding='ascii',newline='\n')
    summary=dict(statistics=stats,exact_calls=exact,noise_exact_calls=noise['exact_calls'],channel_basis_calls=noise['channel_basis_calls'],trajectory_draws=trajectories,roots=len(rows),
                 calibration_error=err,device_transfer_mae=condition['mean_mae'],
                 wide=[{k:r[k] for k in ('width','fields','draws_per_field','conditional_means','tail','selection_seconds','evaluation_seconds','peak_mib')} for r in wide['rows']],
                 runtime_seconds=compiler['wall_seconds'],peak_mib=compiler['peak_working_set_mib'])
    (paper/'evidence.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    records=[audited(name) for name in ('final_compiler','final_width_precision','final_calibration','final_conditioning','final_noise_controls')]
    config=json.loads((ROOT/'configs/final_compiler.json').read_bytes())
    audit(*records,config)
    render(*records,config)
