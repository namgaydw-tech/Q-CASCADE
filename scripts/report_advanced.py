"""Audit and present the advanced continuation from measured evidence."""

from collections import defaultdict
import json
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
from qiskit import qasm2
import torch

from generate_full_qsgt import ROOT, sha
from qcascade.multilevel import estimate
from qcascade.policy import lower_cvar, make_policy
from qcascade.rewriting.actions import from_qiskit
from qcascade.rewriting.local_proofs import local_successors
from qcascade.risk_allocation import estimate as estimate_pair
from qcascade.v3 import tail_score
from run_advanced_risk_locked import summarize


STUDIES=("multilevel","device","width","rl","external","conditioning","risk_locked","zx")


def manifest(name):
    path=ROOT/"artifacts"/f"advanced_{name}"
    entries=dict(line.strip().split("  ",1)[::-1] for line in (path/"SHA256SUMS").read_text().splitlines())
    assert set(entries)=={p.name for p in path.iterdir() if p.name!="SHA256SUMS"}
    assert all(sha((path/key).read_bytes())==value for key,value in entries.items()),name
    result=json.loads((path/"results.json").read_bytes())
    config_name=f"configs/advanced_{name}.json"
    raw=subprocess.check_output(["git","show",f"{result['source_commit']}:{config_name}"],cwd=ROOT)
    assert sha(raw)==result["config_sha256"]
    return result,json.loads(raw)


def audit_risk(data,cfg):
    seen=set()
    checkpoint=json.loads((ROOT/"artifacts/full_qsgt_freeze/results.json").read_bytes())["alternating_sha256"]
    assert data["checkpoint_sha256"]==checkpoint
    for case in data["cases"]:
        np.testing.assert_allclose(case["eta"],np.quantile(case["threshold"],cfg["alpha"]))
        ref=tail_score(case["reference"],case["eta"],cfg["alpha"])
        np.testing.assert_allclose([ref.mean(),ref.std(ddof=1)/np.sqrt(len(ref))],[case["risk_target"],case["reference_se"]])
        independent=set(case["reference_keys"])|set(case["threshold_keys"])|set(case["calibration_seeds"])
        assert len(independent)==cfg["reference_fields"]+cfg["threshold_fields"]+cfg["calibration_fields"]
        assert not independent & seen
        seen.update(independent)
        recompute=defaultdict(list)
        for rep in case["runs"]:
            exact=rep["exact"]["trace"]
            high=np.asarray(exact["scores"])
            assert len(high)==case["exact_count"] and not set(exact["fields"]) & seen
            seen.update(exact["fields"])
            for name,row in rep.items():
                trace=row["trace"]
                if name=="exact":
                    expected=(high.mean(),high.std(ddof=1)/np.sqrt(len(high)))
                elif name=="paired_l1":
                    expected=estimate_pair(trace["exact"],trace.get("low"),trace.get("low_independent"),case["design"][name]["coefficient"])
                    extra=set(trace.get("low_fields",[]))
                    assert not extra & seen
                    seen.update(extra)
                else:
                    a,b,c=(set(k) for k in trace["fields"])
                    assert not a & b and not (a | b) & seen and c.issubset(exact["fields"])
                    seen.update(a|b)
                    expected=estimate(trace["low"],trace["middle"],trace["high"],case["design"][name]["coefficients"])
                np.testing.assert_allclose(expected,[row["estimate"],row["se"]])
                recompute[name].append((row["estimate"]-ref.mean(),row["se"],row["seconds"]))
        for name,records in recompute.items():
            errors,se,seconds=np.asarray(records).T
            expected=(np.mean(errors**2),errors.var(ddof=1),errors.mean(),
                      np.mean(abs(errors)<=1.96*np.hypot(se,case["reference_se"])),seconds.mean())
            np.testing.assert_allclose(expected,[case["statistics"][name][k] for k in ("mse","variance","mean_error","coverage","seconds")])
    if cfg.get("fixed_templates"):
        expected=summarize(data["cases"],cfg)
        for name,row in expected.items():
            for key,v in row.items():
                np.testing.assert_allclose(data["statistics"][name][key],v)
        assert data["criterion_met"]==(expected["optimized"]["interval"][1]<cfg["meaningful_cost_error_ratio"])


def audit(studies):
    baseline="df83190f40fc77b31e3c43fbf419a76736cc394a"
    advanced="7a54843247b6072c393d17b3ce769fee901d3a4e"
    files=subprocess.check_output(["git","diff","--name-only",baseline,advanced,"--","artifacts"],cwd=ROOT,text=True).splitlines()
    assert all(p.startswith(("artifacts/advanced_","artifacts/figures/advanced/")) for p in files)
    historic=["artifacts/"+f"advanced_{name}" for name in STUDIES]+["artifacts/figures/advanced"]
    assert not subprocess.check_output(["git","diff",advanced,"--",*historic],cwd=ROOT)
    for name in ("multilevel","risk_locked"):
        audit_risk(*studies[name])
    device,cfg=studies["device"]
    assert device["independent_channel"]["max_choi_error"]<1e-9
    for row in device["rows"]:
        assert all(abs(sum(x["probabilities"])-1)<1e-9 and x["min_eigenvalue"]>=-1e-9
                   and x["trace_error"]<1e-9 for x in row["samples"])
        for alpha in cfg["cvar_levels"]:
            np.testing.assert_allclose(row["cvar"][str(alpha)],lower_cvar([x["fidelity"] for x in row["samples"]],alpha))
    wide,cfg=studies["width"]
    for row in wide["rows"]:
        root=from_qiskit(qasm2.loads(row["candidates"][0]["qasm"]))
        for item in row["candidates"]:
            source=root
            for step in item["proof_steps"]:
                source=next(c for c,proof in local_successors(source) if proof==tuple(step))
            target=from_qiskit(qasm2.loads(item["qasm"]))
            assert [(x.name,x.qubits) for x in source.operations]==[(x.name,x.qubits) for x in target.operations]
            np.testing.assert_allclose([x.parameter or 0 for x in source.operations],[x.parameter or 0 for x in target.operations],atol=1e-12)
        for entry in row["holdout"]:
            diff=(np.asarray(entry["chosen"])-entry["reference"]).mean(axis=1)
            np.testing.assert_allclose(diff.mean(),entry["mean_delta"])
    rl,_=studies["rl"]
    for row in rl["training"]:
        model=make_policy(row["seed"])
        path=ROOT/"artifacts/advanced_rl"/row["checkpoint"]
        assert sha(path.read_bytes())==row["sha256"]
        model.load_state_dict(torch.load(path,weights_only=True))
        assert all(torch.isfinite(p).all() for p in model.parameters())
    for name,mean in rl["statistics"].items():
        values=[min(lower_cvar(sample,studies["rl"][1]["alpha"]) for sample in r["samples"])
                for r in rl["rows"] if r["method"]==name]
        np.testing.assert_allclose(mean,np.mean(values))
    external,_=studies["external"]
    for row in external["rows"]:
        if row["type"]=="instrument":
            assert row["cptp"] and row["exact_comparison"]["equivalent"]
        else:
            reference=np.asarray([x["fidelity"] for x in row["results"]])
            for r in row["neural"]:
                np.testing.assert_allclose(r["mae"],abs(np.asarray(r["predictions"])-reference).mean())
    models,_=studies["conditioning"]
    assert not {r["family"] for r in models["train"]}&{r["family"] for r in models["development"]}
    for row in models["runs"]:
        path=ROOT/"artifacts/advanced_conditioning"/row["checkpoint"]
        assert sha(path.read_bytes())==row["sha256"]
        state=torch.load(path, weights_only=True)
        assert sum(p.numel() for p in state.values())==row["parameters"]
        assert all(torch.isfinite(p).all() for p in state.values())
    zx,_=studies["zx"]
    from qiskit.quantum_info import Operator
    for row in zx["rows"]:
        expected=Operator(qasm2.loads(row["input"],custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS))
        for item in row["results"]:
            candidate=Operator(qasm2.loads(item["qasm"],custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS))
            assert expected.equiv(candidate)
            np.testing.assert_allclose(item["cvar"],lower_cvar(item["fidelity"],.1))


def present(studies):
    development,device,wide,rl,external,condition,locked,zx=(studies[name][0] for name in STUDIES)
    stat=locked["statistics"]["optimized"]
    lo,hi=stat["interval"]
    calls=sum(studies[name][0]["exact_calls"] for name in ("device","rl","external","conditioning","zx"))
    calls+=sum(c["exact_calls"] for s in (development,locked) for c in s["cases"])
    calls+=sum(r["reference_exact_calls"] for r in wide["rows"])
    trajectories=sum(c["trajectory_draws"] for s in (development,locked) for c in s["cases"])
    trajectories+=sum(sum(r[k] for k in ("selection_calls","evaluation_calls","reference_trajectory_calls")) for r in wide["rows"])
    report=["# Advanced Q-CASCADE evidence report","",
            f"The eight archived studies used {calls:,} exact fidelity evaluations and {trajectories:,} statevector trajectory draws. "
            "The 16 channel-construction basis evolutions, independent Aer superoperator execution, and one calibration-informed density evolution are counted separately.","",
            "## A–E and L · Semantics, literature, noise and metrics","",
            f"The scheduled device channel matched the independent Aer Choi reference to maximum entrywise error {device['independent_channel']['max_choi_error']:.3g}. "
            f"Process fidelity was {device['independent_channel']['process_fidelity']:.6f} and average gate fidelity was {device['independent_channel']['average_gate_fidelity']:.6f}.","",
            "| Topology | Compiler | Condition | CVaR .05 | CVaR .10 | CVaR .20 | CVaR .25 | Mean readout TVD | Scheduled ticks |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in device["rows"]:
        scores=" | ".join(f"{r['cvar'][i]:.5f}" for i in ('0.05','0.1','0.2','0.25'))
        report.append(f"| {r['topology']} | {r['method']} | {r['condition']} | {scores} | {np.mean([x['tvd'] for x in r['samples']]):.5f} | {r['ticks']} |")
    cal=external["calibration"]
    report.extend(["",f"The historical IBM snapshot's thermal-only population-transfer simulation recorded fidelity {cal['fidelity']:.6f} "
                   f"over {cal['scheduled_ns']} ns using published pulse durations. Synthetic-device and physical hardware claims are separate. "
                   "Readout, thermal relaxation, gate-rate, topology and drift controls are explicitly recorded.","",
                   "| Root | ZX baseline | Gate count | Depth | CVaR .10 | Online seconds |",
                   "|---|---|---:|---:|---:|---:|"])
    for row in zx["rows"]:
        for item in row["results"]:
            report.append(f"| {row['family']} | {item['method']} | {item['gates']} | {item['depth']} | {item['cvar']:.5f} | {item['seconds']:.4f} |")
        if row["rejection"]:
            report.append(f"| {row['family']} | PyZX rejected: {row['rejection']} | — | — | — | — |")
    report.extend(["", "## F and M · Multifidelity and sealed estimator transfer","",
                   f"The optimized three-level estimator's geometric MSE × seconds ratio versus exact was {stat['geometric_cost_error_ratio']:.3f} "
                   f"(95% interval [{lo:.3f}, {hi:.3f}]). An upper bound below 0.80 was required. "
                   f"The criterion was {'met' if locked['criterion_met'] else 'unmet'}. This sub-study covers fixed-threshold estimation only.","",
                   "| Stage | Family | Width | Estimator | MSE | Mean error | Variance | Coverage | Seconds |",
                   "|---|---|---:|---|---:|---:|---:|---:|---:|"])
    for group,data in (("development",development),("sealed",locked)):
        for case in data["cases"]:
            for name,s in sorted(case["statistics"].items()):
                report.append(f"| {group} | {case['family']} | {case['width']} | {name} | {s['mse']:.6g} | {s['mean_error']:+.5f} | {s['variance']:.6g} | {s['coverage']:.3f} | {s['seconds']:.5f} |")
    report.extend(["", "| Prespecified comparison | Cost-error ratio | 95% interval | Sign-flip p | Holm adjusted |",
                   "|---|---:|---:|---:|---:|"])
    for name,s in locked["statistics"].items():
        report.append(f"| {name} | {s['geometric_cost_error_ratio']:.3f} | [{s['interval'][0]:.3f}, {s['interval'][1]:.3f}] | {s['p_value']:.4f} | {s['holm_adjusted']:.4f} |")
    report.extend(["", "## G and I · External benchmark and device transfer","",
                   "| Collection circuit | Width | Role | Routings CVaR .10 (level 0 / level 3) |",
                   "|---|---:|---|---:|"])
    model_table=defaultdict(list)
    for r in external["rows"]:
        if r["type"]=="unitary":
            report.append(f"| {r['name']} | {r['width']} | {r['partition']} | {r['results'][0]['cvar']:.5f} / {r['results'][1]['cvar']:.5f} |")
            for model in r["neural"]:
                model_table[model["name"]].append(model)
        else:
            report.append(f"| {r['name']} | {r['width']} | {r['partition']} | {r['outcomes']} outcome maps, exact comparison passed |")
    report.extend(["", "The older QSGT checkpoints remained frozen. Native routing preserved the output ordering for Qiskit's virtual QFT permutation.","",
                   "| Frozen model | Parameters | MAE | RMSE | Tail MAE | Weighted rank accuracy | Mean pair forward s |",
                   "|---|---:|---:|---:|---:|---:|---:|"])
    for name,rows in sorted(model_table.items()):
        mean=lambda k:np.mean([r[k] for r in rows])
        count=sum(r["rank_pairs"] for r in rows)
        rank=sum((r["rank_accuracy"] or 0)*r["rank_pairs"] for r in rows)/max(1,count)
        report.append(f"| {name} | {rows[0]['parameters']} | {mean('mae'):.5f} | {mean('rmse'):.5f} | {mean('tail_mae'):.5f} | {rank:.4f} | {mean('seconds'):.4f} |")
    report.extend(["", "| Compact device model | Seed | Parameters | Dense FLOPs/row | MAE | RMSE | Rank | Tail MAE | Train s | Forward s |",
                   "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for r in condition["runs"]:
        report.append(f"| {r['method']} | {r['seed']} | {r['parameters']} | {r['dense_flops_per_row']} | {r['mae']:.5f} | {r['rmse']:.5f} | "
                      f"{r['rank_accuracy']:.4f} | {r['tail_mae']:.5f} | {r['train_seconds']:.3f} | {r['inference_seconds']:.5f} |")
    report.extend(["", "## H · Reinforcement learning development","",
                   "| Method | Worst-scenario CVaR .10 | Mean training seconds |",
                   "|---|---:|---:|"])
    for name,value in rl["statistics"].items():
        durations=[r["seconds"] for r in rl["training"] if r["method"]==name]
        report.append(f"| {name} | {value:.6f} | {f'{np.mean(durations):.4f}' if durations else '—'} |")
    report.extend(["",f"Each learned run used {rl['training'][0]['exact_calls']} actual exact training calls. "
                   "The DQN and PPO implementations use the existing verified action sets, sparse terminal rewards, fixed calibration thresholds, and a lagged worst-scenario selector. "
                   "The older policy-gradient controls update scenario thresholds per training round. Their reward policies and realized runtime differ.","",
                   "## J · Wide circuit optimization","",
                   "| Width | Verified generated candidates | Chosen gates / original | Mean delta scenario 1 ± 95% half-width | Mean delta scenario 2 ± 95% half-width | Selection seconds |",
                   "|---:|---:|---:|---:|---:|---:|"])
    for r in wide["rows"]:
        a,b=r["holdout"]
        report.append(f"| {r['width']} | {r['generated']} | {r['candidates'][r['selected']]['gate_count']} / {r['candidates'][0]['gate_count']} | "
                      f"{a['mean_delta']:+.5f} ± {a['half_width']:.5f} | {b['mean_delta']:+.5f} ± {b['half_width']:.5f} | {r['select_seconds']:.2f} |")
    report.extend(["", "Selection optimized the worst empirical scenario mean on its own fields. The held-out intervals treat coherent histories as sampling units. "
                   "Seeded, shallow circuits intentionally contained rewrite opportunities. The width study fell below its predeclared field count for tail inference and reports conditional means.","",
                   "## K–Q · Acceptance and publication scope","",
                   "Only the multilevel estimator received a new sealed transfer test. Whole-family compiler generalization, topology-conditioned QSGT, "
                   "broader dynamic semantics and external partitions, matched total compute for all learners, wide tail precision, and the remaining original ablation taxonomy stay open. "
                   "No physical hardware jobs were run. Current VIT venue acceptance remains blocked.","",
                   "[Traceability](../../docs/advanced_completion_matrix.md) · [Reproduction](../../docs/advanced_method.md) · "
                   "[Sealed protocol](../../docs/advanced_risk_locked_protocol.md) · [Literature](../../docs/advanced_literature.md)",""])
    filename=ROOT/"reports/phases/V3_ADVANCED_REPORT.md"
    filename.write_text("\n".join(report),encoding="utf-8",newline="\n")

    here=ROOT/"manuscript/advanced"
    here.mkdir(parents=True,exist_ok=True)
    macros=dict(RiskRatio=f"{stat['geometric_cost_error_ratio']:.3f}",RiskInterval=f"[{lo:.3f}, {hi:.3f}]",
                ChoiError=f"{device['independent_channel']['max_choi_error']:.2e}",ExactCalls=f"{calls:,}",
                TrajectoryCalls=f"{trajectories:,}",QiskitValue=f"{rl['statistics']['qiskit']:.5f}",PPOValue=f"{rl['statistics']['ppo']:.5f}",
                RiskDecision="met" if locked["criterion_met"] else "unmet")
    (here/"measured.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k,v in macros.items()),encoding="ascii",newline="\n")

    figs=ROOT/"artifacts/figures/advanced"
    figs.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"font.size":9})
    with PdfPages(figs/"advanced_atlas.pdf") as atlas:
        def render(name,title,draw):
            fig,ax=plt.subplots(figsize=(7.2,3.7),layout="constrained")
            ax.set_title(title,loc="left",fontweight="bold")
            draw(ax)
            atlas.savefig(fig)
            for extension in ("pdf","svg","png"):
                p=figs/f"{name}.{extension}"
                fig.savefig(p,dpi=300)
                if extension=="svg":
                    p.write_bytes(b"\n".join(line.rstrip() for line in p.read_bytes().splitlines())+b"\n")
            plt.close(fig)

        def risk_panel(ax):
            for i,(name,s) in enumerate(locked["statistics"].items()):
                center=s["geometric_cost_error_ratio"]
                l,h=s["interval"]
                ax.errorbar([center],[i],xerr=[[max(0,center-l)],[max(0,h-center)]],fmt="o",color="#17626c",capsize=4)
            ax.axvline(.8,color="#a35c32",linestyle="--")
            ax.axvline(1,color="#888",linestyle=":")
            ax.set(xscale="log",yticks=[0,1],yticklabels=["Optimized","Unit coefficients"],xlabel="Geometric ratio of MSE × seconds to exact sampling")

        def wide_panel(ax):
            for j,label in enumerate(("Scenario 1","Scenario 2")):
                rows=wide["rows"]
                ax.errorbar([r["width"]+(j-.5)*.15 for r in rows],[r["holdout"][j]["mean_delta"] for r in rows],
                            yerr=[r["holdout"][j]["half_width"] for r in rows],fmt="o-",capsize=3,label=label)
            ax.axhline(0,color="#666",linewidth=.8)
            ax.set(xlabel="Qubits",ylabel="Paired mean fidelity delta",xticks=[5,8,10,12,16]); ax.legend(frameon=False)

        def device_panel(ax):
            rows=[r for r in device["rows"] if r["method"]=="qiskit_l3_then_route"]
            conditions=list(dict.fromkeys(r["condition"] for r in rows))
            for topology in ("line","ring","grid"):
                scores=[next(r["cvar"]["0.1"] for r in rows if r["topology"]==topology and r["condition"]==label) for label in conditions]
                ax.plot(range(len(conditions)),scores,"o-",label=topology)
            ax.set(xticks=range(len(conditions)),xticklabels=[x.replace("_","\n") for x in conditions],ylabel="Lower-10% fidelity CVaR")
            ax.legend(frameon=False)

        def rl_panel(ax):
            metrics=rl["statistics"]
            ax.barh([x.replace("_"," ") for x in metrics],list(metrics.values()),color="#17626c")
            ax.set_xlabel("Mean worst-scenario CVaR, development")

        def neural_panel(ax):
            text=[x for x in model_table]
            ax.barh(text,[np.mean([r["mae"] for r in model_table[name]]) for name in text],color="#17626c")
            ax.set_xlabel("External candidate and parent fidelity MAE")

        def architecture(ax):
            ax.set_axis_off()
            nodes=[(.02,.64,"Circuit and device profile"),(.36,.74,"Scheduled channels\nand physical histories"),
                   (.36,.32,"Local rewrite or\ninstrument verification"),(.72,.74,"L1 / L2 / L3\npaired tail scores"),
                   (.72,.32,"Independent evaluation\nwith raw results")]
            for x,y,label in nodes:
                ax.text(x,y,label,transform=ax.transAxes,ha="left",va="center",
                        bbox=dict(boxstyle="round,pad=.45",fc="#eaf2f2",ec="#17626c"))
            for a,b in (((.27,.65),(.35,.74)),((.25,.60),(.35,.32)),((.58,.74),(.71,.74)),
                        ((.60,.32),(.71,.32)),((.80,.65),(.80,.43))):
                ax.annotate("",xy=b,xytext=a,xycoords="axes fraction",arrowprops=dict(arrowstyle="->",color="#17626c"))

        render("01_risk","Sealed three-level risk transfer",risk_panel)
        render("02_width","Wide-circuit conditional mean comparisons",wide_panel)
        render("03_device","Noise and scheduling controls across topologies",device_panel)
        render("04_rl","Reinforcement learning and compiler baselines",rl_panel)
        render("05_neural","Frozen model transfer on external samples",neural_panel)
        render("06_architecture","Simulation, verification and analysis workflow",architecture)
    summary=dict(exact_fidelity_calls=calls,trajectory_draws=trajectories,device_aer_choi=device["independent_channel"],
                 risk=locked["statistics"],risk_criterion_met=locked["criterion_met"],rl=rl["statistics"],
                 new_checkpoints=len(rl["training"])+len(condition["runs"]))
    (here/"evidence.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8",newline="\n")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    torch.set_num_threads(1)
    results={name:manifest(name) for name in STUDIES}
    audit(results)
    present(results)
