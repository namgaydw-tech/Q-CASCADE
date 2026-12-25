"""Render ten publication panels from archived results and fixed model settings."""

from collections import defaultdict
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from qcascade.noise.evolution import Scenario, history

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
COLOR = "#126978"
ACCENT = "#a84f25"


def read(path):
    return json.loads((ART / path).read_bytes())


def architecture(ax):
    ax.axis("off")
    parts = ["Circuit DAG\n+ 20 ns schedule", "Verified action mask\n18 policy features",
             "Masked MLP\n18 → 32 → 1", "Scheduled evolution\nZ, ZZ + gate noise",
             "Worst-scenario CVaR\n+ sampled references"]
    for j, part in enumerate(parts):
        x = 0.10 + j * 0.20
        ax.text(x, 0.54, part, ha="center", va="center", transform=ax.transAxes, fontsize=8,
                bbox=dict(boxstyle="round,pad=.5", facecolor="#e7f2f3", edgecolor=COLOR))
        if j:
            ax.annotate("", xy=(x - .087, .54), xytext=(x - .112, .54),
                        xycoords="axes fraction", arrowprops=dict(arrowstyle="->", color=COLOR))
    ax.text(.5, .18, "641 trainable parameters · two rewrite decisions per rollout",
            transform=ax.transAxes, ha="center", fontsize=9)


def transform(ax):
    for offset, count, label in ((2, 3, "Original"), (0, 1, "Inverse pair removed")):
        for y in (offset, offset + .55):
            ax.hlines(y, 0.4, 5.8, color="#344652")
        ax.text(.65, offset + .55, "H", va="center", ha="center",
                bbox=dict(boxstyle="square,pad=.22", fc="white", ec=COLOR))
        for i in range(count):
            x = 2 + i * 1.02
            ax.vlines(x, offset, offset + .55, color=COLOR)
            ax.scatter([x], [offset + .55], s=23, color=COLOR)
            ax.scatter([x], [offset], s=58, marker="+", color=COLOR)
        ax.text(5.9, offset + .3, label, va="center")
    ax.set(xlim=(0, 8), ylim=(-.35, 2.9))
    ax.axis("off")


def main():
    dev = read("budget_v2/results.json")
    locked = read("budget_v2_confirmatory/results.json")
    replay = read("budget_v2_diagnostics/v1_replay.json")
    scale = read("budget_v2_diagnostics/mqt_profile.json")
    scenario = Scenario(0.016, 0.054, 0.028, 10, 0.72)
    trajectories = np.concatenate([history(5, 2048, scenario, 25000100 + i)
                                   for i in range(8)], axis=0)
    cases = locked["statistics"]
    names = ["original", "robust_greedy", "robust", "v1", "adaptive", "qiskit_3"]
    labels = ["Original", "Robust greedy", "Robust RL", "V1", "V2", "Qiskit L3"]
    fig_dir = ART / "figures/final"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    with PdfPages(ROOT / "manuscript/final_figure_atlas.pdf") as atlas:
        def panel(key, title, draw, wide=False):
            fig, ax = plt.subplots(figsize=(8.6 if wide else 7.3, 3.15), layout="constrained")
            ax.set_title(title, loc="left", color="#132e37", fontweight="bold")
            draw(ax)
            fig.savefig(fig_dir / f"{key}.png", dpi=300)
            atlas.savefig(fig)
            plt.close(fig)

        panel("01_architecture", "Q-CASCADE evaluation and training pipeline", architecture, True)
        panel("02_rewrite", "Verified CNOT cancellation in the Bell-pair replay", transform)

        def correlation(ax):
            # Exclude boundaries between independently generated paths.
            paths = trajectories.reshape(8, 2048, -1)
            lag = np.arange(31)
            for channel, label in ((0, "Z₀ autocorrelation"), (1, "Z₀–Z₁ cross-correlation"),
                                   (5, "Z₀–ZZ₀₁ cross-correlation")):
                y = [np.corrcoef(paths[:, :2048-k, 0].ravel(), paths[:, k:, channel].ravel())[0, 1]
                     for k in lag]
                ax.plot(lag * 20, y, label=label)
            ax.set(xlabel="Physical lag (ns)", ylabel="Sample correlation")
            ax.legend(frameon=False)

        panel("03_noise", "Spatiotemporal correlation of sampled synthetic fields", correlation)

        def fidelity(ax):
            rows = [item for case in locked["cases"] for item in case["outcomes"]
                    if item["seed"] in (None, 137)]
            values = {name: [v for r in rows if r["method"] == name
                             for s in r["scenarios"] for v in s["samples"]] for name in names}
            ax.boxplot(list(values.values()), tick_labels=labels, showfliers=False)
            ax.set(ylabel="State fidelity", ylim=(0, 1))

        panel("04_fidelity", "Locked fidelity distributions (descriptive, pooled)", fidelity)

        def comparisons(ax):
            ax.barh(labels, [cases["methods"][m] for m in names], color=COLOR)
            ax.invert_yaxis()
            ax.set_xlabel("Mean worst-scenario lower-10% CVaR")

        panel("05_cvar", "Locked baseline comparison", comparisons)

        def effects(ax):
            x = np.asarray(cases["differences"])
            ax.scatter(np.arange(1, len(x)+1), x, color=COLOR, label="Circuit")
            ax.axhspan(*cases["paired_interval"], color=COLOR, alpha=.2, label="95% CI of mean")
            ax.axhline(0, color="#777777", linewidth=.7)
            ax.axhline(.01, color=ACCENT, linestyle="--", label="Meaningful gain")
            ax.set(xlabel="Locked circuit", ylabel="V2 minus robust RL CVaR")
            ax.legend(frameon=False)

        panel("06_effect", "Paired effect size and uncertainty", effects)

        def sensitivity(ax):
            grouped = defaultdict(list)
            for r in dev["outcomes"]:
                if r["design"] == "total" and r["init"] == "raw":
                    grouped[r["method"], r["family"], r["seed"]].append(r["cvar"])
            values = lambda method: np.mean([min(v) for k, v in grouped.items() if k[0] == method])
            shares = [0, 5, 10, 20, 30, 50]
            ax.plot(shares, [values(f"fixed_{p}") for p in shares], "o-", color=COLOR, label="Fixed")
            ax.scatter(20, values("adaptive"), color=ACCENT, marker="D", zorder=3, label="Adaptive")
            ax.set(xlabel="Reference share of requested budget (%)", ylabel="Worst-scenario CVaR")
            ax.legend(frameon=False)

        panel("07_budget", "Development attribution budget sensitivity", sensitivity)

        def gradients(ax):
            values = dev["gradient_diagnostics"][1]["gradient_trace_variance"]
            ax.bar(["Factual only", "Paired reference", "Independent reference"],
                   np.asarray(values) * [1, 2, 2], color=[COLOR, "#3b8d70", ACCENT])
            ax.set_ylabel("Gradient trace variance × requested calls")

        panel("08_gradient", "Higher-noise first-action gradient calibration", gradients)

        def bell(ax):
            rows = replay["replay"]
            names = [f"{r['method'].replace('paired', 'V1')} {r['seed']}" for r in rows]
            ax.bar(names, [r["worst_cvar"] for r in rows],
                   color=[COLOR if r["gates"] == 4 else ACCENT for r in rows])
            for i, r in enumerate(rows):
                ax.text(i, r["worst_cvar"] + .003, f"{r['gates']} gates", ha="center", fontsize=9)
            ax.set(ylabel="Worst-scenario CVaR", ylim=(0, .109))

        panel("09_bell", "Archived Bell-pair failure replay", bell)

        def scaling(ax):
            serial = scale["serial"]
            for field, label in (("scalar_seconds", "Scalar"), ("batch_seconds", "Batched")):
                ax.plot([r["width"] for r in serial], [r[field] for r in serial], "o-", label=label)
            ax.set(xlabel="Qubits", ylabel="CPU wall time, 8 histories (s)", yscale="log", xticks=range(3, 9))
            ax.legend(frameon=False)

        panel("10_scaling", "MQT Bench GHZ simulator scaling", scaling)


if __name__ == "__main__":
    main()
