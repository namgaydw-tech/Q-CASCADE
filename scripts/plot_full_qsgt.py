"""Publication panels from the expanded hybrid study and its audited inputs."""

from collections import defaultdict
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
from qiskit import qasm2
import torch

from qcascade.budget import field
from qcascade.fast_qsgt import single_features
from qcascade.full_qsgt import FullQSGT
from qcascade.noise.evolution import Scenario
from qcascade.qsgt import spatial_covariance, example
from qcascade.rewriting.actions import from_qiskit
from run_v3_pilot import duration

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT/"artifacts"
OUT = ART/"figures/full_qsgt"
TEAL = "#175466"
ORANGE = "#a04a2d"


def read(path):
    return json.loads((ART/path).read_bytes())


def mean(rows, field):
    return float(np.mean([r["metrics"][field] for r in rows]))


def main():
    torch.set_num_threads(1)
    train = read("full_qsgt_training/results.json")
    freeze = read("full_qsgt_freeze/results.json")
    locked = read("full_qsgt_locked/results.json")
    scaling = read("full_qsgt_scale/results.json")
    group = defaultdict(list)
    for row in train["runs"]:
        if row["regime"]=="steps_exposure":
            group[row["name"]].append(row)
    roots = read("full_qsgt_data/development.json")
    rootrow = next(r for r in roots if r["family"]=="ghz" and r["width"]==6)
    root = from_qiskit(qasm2.loads(rootrow["original"]))
    variant = next(r for r in rootrow["records"] if r["rule"]!="noop")
    candidate = from_qiskit(qasm2.loads(variant["qasm"]))
    scenario = Scenario(**variant["scenario"])
    path = field(root.qubit_count,duration(root),scenario,variant["field_seeds"][0])
    struct = example(root,scenario,path,root)
    primary = [r for r in locked["rows"] if r["initialization"]=="raw"]
    scores = locked["statistics"]
    methods = ["B00_original","B01_qiskit","B10_qsgt","B12_adverse","B13_full","B14_exact_beam"]
    labels = ["Original","Qiskit L3","QSGT","Adverse","Full","Exact beam"]
    OUT.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False})
    with PdfPages(OUT/"figure_atlas.pdf") as atlas:
        def panel(key,title,draw):
            fig,ax=plt.subplots(figsize=(7.3,3.5),layout="constrained")
            ax.set_title(title,loc="left",fontweight="bold")
            draw(ax,fig)
            atlas.savefig(fig)
            for fmt in ("pdf","svg","png"):
                destination = OUT/f"{key}.{fmt}"
                fig.savefig(destination,dpi=300)
                if fmt == "svg":
                    lines = destination.read_bytes().splitlines()
                    destination.write_bytes(b"\n".join(line.rstrip() for line in lines)+b"\n")
            plt.close(fig)

        def arch(ax,_):
            ax.axis("off")
            for y,label in ((.78,"Gate embedding → GAT → dependency Transformer"),
                            (.51,"Physical-qubit covariance → noise graph encoder"),
                            (.24,"Physical ticks → temporal GRU")):
                ax.text(.025,y,label,ha="left",va="center",fontsize=9,
                        bbox=dict(boxstyle="round,pad=.5",fc="#eaf3f5",ec=TEAL),transform=ax.transAxes)
                ax.annotate("",(.65,.51),(.56,y),xycoords="axes fraction",
                            arrowprops=dict(arrowstyle="->",color=TEAL))
            ax.text(.67,.51,"Cross-attention\nand shared heads\n\nFidelity · quantiles\nRank · paired delta",
                    transform=ax.transAxes,ha="left",va="center",
                    bbox=dict(boxstyle="round,pad=.6",fc="#f5ece8",ec=ORANGE))

        panel("01_architecture","Full QSGT computation",arch)

        def dag(ax,_):
            count = len(root.operations)
            y = [min(x.qubits) for x in root.operations]
            for k,l in np.argwhere(struct.relations[0,:count,:count]>0):
                ax.annotate("",(k,y[k]),(l,y[l]),arrowprops=dict(arrowstyle="->",color="#78959d",shrinkA=9,shrinkB=9))
            ax.scatter(range(count),y,s=135,color=TEAL)
            for i,op in enumerate(root.operations):
                ax.text(i,y[i],op.name,ha="center",va="center",color="white",fontsize=6)
            ax.set(xlabel="Gate index",ylabel="First participating wire",xticks=range(count))
        panel("02_dependency","Measured development circuit dependency DAG",dag)

        def covariance(ax,fig):
            matrix=spatial_covariance(root.qubit_count,scenario.spatial)
            im=ax.imshow(matrix,vmin=0,vmax=1,cmap="viridis")
            ax.set(xlabel="Z / ZZ field channel",ylabel="Z / ZZ field channel")
            fig.colorbar(im,ax=ax,label="Stationary covariance")
        panel("03_covariance","Development field covariance",covariance)

        def stress(ax,_):
            columns=np.array([r["selected_scenario"] and list(r["selected_scenario"].values())
                              for r in freeze["refinement"]["records"]])
            scale=np.asarray(list(scenario.__dict__.values()))
            ax.boxplot(columns/scale,tick_labels=["Gate error","Z","ZZ","Correlation time","Spatial"])
            ax.axhline(1,color="#555",linewidth=.8)
            ax.set(ylabel="Selected parameter / development reference")
        panel("04_adverse","Training-only adverse scenario parameters",stress)

        def attention(ax,fig):
            info=freeze["selected"]["qsgt"]
            model=FullQSGT().eval()
            model.load_state_dict(torch.load(ART/"full_qsgt_training"/info["checkpoint"],
                                             map_location="cpu",weights_only=True))
            weights=[]
            def hook(_,args,kwargs):
                with torch.no_grad():
                    _,w=model.cross.forward(*args,key_padding_mask=kwargs["key_padding_mask"],
                                            need_weights=True,average_attn_weights=True)
                weights.append(w[0].numpy())
            handle=model.cross.register_forward_pre_hook(hook,with_kwargs=True)
            stacked=single_features(root,root,scenario,path[None])
            with torch.no_grad():
                model(*stacked,torch.zeros(1,3))
            handle.remove()
            matrix=weights[0][:len(root.operations)]
            valid=np.linalg.norm(matrix,axis=0)>0
            im=ax.imshow(matrix[:,valid],aspect="auto",cmap="magma")
            fig.colorbar(im,ax=ax,label="Mean attention weight")
            ax.axvline(root.qubit_count-.5,color="white",linewidth=.8)
            ax.set(xlabel="Physical-qubit tokens, then noise ticks",ylabel="Circuit gate")
        panel("05_attention","Checkpoint circuit-to-noise attention",attention)

        def learning(ax,_):
            for name in ("mlp","gnn","qsgt","qsgt_adversarial"):
                tr=group[name][0]["trace"]
                ax.plot([p["step"] for p in tr],[p["validation"] for p in tr],"o-",label=name)
            ax.set(xlabel="Optimizer update",ylabel="Validation subset MAE")
            ax.legend(frameon=False)
        panel("06_learning","Fixed-step GPU learning traces, first seed",learning)

        def errors(ax,_):
            names=list(group)
            for i,k in enumerate(names):
                ax.scatter([r["metrics"]["mae"] for r in group[k]],[i]*len(group[k]),color=TEAL,s=13)
            ax.set(yticks=range(len(names)),yticklabels=names,xlabel="Development candidate MAE")
            ax.invert_yaxis()
        panel("07_models","GPU architecture and ablation errors",errors)

        def fidelity(ax,_):
            vals={m:[] for m in methods}
            for row in primary:
                for x in row["outcomes"]:
                    if x["method"] in vals:
                        vals[x["method"]].extend(v for s in x["samples"] for v in s)
            ax.boxplot([vals[m] for m in methods],tick_labels=labels,showfliers=False)
            ax.set_ylabel("State fidelity")
        panel("08_fidelity","Locked distributions pooled for description",fidelity)

        def ci(ax,_):
            delta=scores["delta"]
            l,h=scores["paired_interval"]
            ax.errorbar([delta],[0],xerr=[[delta-l],[h-delta]],fmt="o",capsize=4,color=TEAL)
            ax.axvline(0,color="#555")
            ax.axvline(.01,color=ORANGE,linestyle="--")
            ax.axvline(-.01,color=ORANGE,linestyle=":")
            ax.set(xlabel="Full QSGT minus exact beam CVaR",yticks=[])
        panel("09_effect","Locked paired effect and predefined margins",ci)

        def mse(ax,_):
            rows=freeze["risk"]
            keys=list(rows[0]["statistics"])
            for k,r in enumerate(rows):
                ax.bar(np.arange(len(keys))+.36*k,[r["statistics"][m]["mse"] for m in keys],
                       .34,label=r["family"])
            ax.set(xticks=np.arange(len(keys))+.18,xticklabels=[x.replace("_","\n") for x in keys],
                   ylabel="MSE to independent reference estimate")
            ax.legend(frameon=False)
        panel("10_risk","Fixed-threshold multifidelity risk error",mse)

        def cost(ax,_):
            for name,label in zip(methods,labels,strict=True):
                lat=[m["seconds"]+(r["preparation_seconds"] if name not in methods[:2] else 0)
                     for r in primary for m in r["outcomes"] if m["method"]==name]
                ax.scatter(np.mean(lat),scores["mean_cvar"][name],label=label)
            ax.set(xlabel="Mean online scoring + relevant preparation (s)",ylabel="Worst-scenario CVaR")
            ax.legend(frameon=False,ncols=2)
        panel("11_cost","Cost–quality trade-off on locked inputs",cost)

        def rewrite(ax,_):
            before=primary[0]
            rows={r["method"]:r for r in before["outcomes"]}
            keys=["B00_original","B01_qiskit","B13_full","B14_exact_beam"]
            for j,key in enumerate(keys):
                c=qasm2.loads(rows[key]["qasm"])
                for x,item in enumerate(c.data):
                    for q in item.qubits:
                        wire=c.find_bit(q).index
                        ax.scatter(x,j*7+wire,s=18,color=TEAL if len(item.qubits)==1 else ORANGE)
            ax.set(yticks=[2.5+7*i for i in range(4)],yticklabels=["Original","Qiskit","Full","Exact"],
                   xlabel="Circuit operation index")
            ax.invert_yaxis()
        panel("12_rewrite","Before and after: locked circuit wire events",rewrite)

        def ablation(ax,_):
            keys=["qsgt","no_graph_attention","no_gru","no_transformer","no_cross","no_cf","single_task"]
            ax.barh(keys,[mean(group[x],"tail_mae") for x in keys],color=TEAL)
            ax.invert_yaxis()
            ax.set_xlabel("Mean development tail MAE across training seeds")
        panel("13_ablation","Independent hybrid ablations",ablation)

        def scale(ax,_):
            vals=scaling["rows"]
            ax.errorbar([x["width"] for x in vals],[x["paired_mean_delta"] for x in vals],
                        yerr=[x["circuit_path_standard_error"] for x in vals],fmt="o-",color=TEAL,capsize=4)
            ax.set(xlabel="Qubits",ylabel="Mean fidelity delta ± one standard error",xticks=[10,12,16])
            ax.axhline(0,color="#444",linewidth=.7)
        panel("14_scalability","Statevector rewrite pilot: conditional means only",scale)

        def trace(ax,_):
            for channel, label in ((0,"Z on qubit 0"),(1,"Z on qubit 1"),(root.qubit_count,"ZZ on edge 0–1")):
                ax.plot(np.arange(len(path)),path[:,channel],"o-",markersize=2,label=label)
            ax.set(xlabel="Physical tick",ylabel="Normalized coherent field")
            ax.legend(frameon=False,ncols=3)
        panel("15_noise_history","Archived development field history",trace)


if __name__ == "__main__":
    main()
