"""Render a four-panel development and locked evidence figure."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads((ROOT / "artifacts" / path).read_bytes())


def main():
    dev = read("qsgt_development/results.json")
    pilot = read("v3_pilot/results.json")
    locked = read("v3_locked/results.json")["statistics"]["raw"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    slate, green = "#195c73", "#407954"
    kinds = list(dict.fromkeys(row["model"] for row in dev["models"]))
    labels = [k.replace("qsgt_", "− ").replace("_", " ").upper() for k in kinds]
    for i, kind in enumerate(kinds):
        values = [row["mae"] for row in dev["models"] if row["model"] == kind]
        axes[0, 0].scatter(values, [i]*len(values), color=slate)
        axes[0, 0].scatter([np.mean(values)], [i], marker="D", facecolor="white", edgecolor=slate)
    axes[0, 0].set(yticks=range(len(labels)), yticklabels=labels, xlabel="MAE (three CPU training seeds)",
                  title="Development surrogate errors")
    axes[0, 0].invert_yaxis()
    summaries = pilot["risk"]["summary"]
    keys = ["exact", "surrogate", "unit_weight", "fitted"]
    axes[0, 1].bar(["Exact only", "Surrogate", "Unit weight", "Fitted"], [summaries[k]["mse_to_reference"] for k in keys],
                   color=[slate, green, slate, green])
    axes[0, 1].set(ylabel="MSE to estimated fixed-threshold reference", title="Pilot risk correction")
    for i, row in enumerate(dev["stress"]):
        before = row["validation"]["nominal"]["cvar"]
        after = row["validation"]["selected"]["cvar"]
        axes[1, 0].plot([0, 1], [before, after], "o-", color=slate if row["design"] == "projected" else green,
                        label=row["design"] if i < 2 else None)
    axes[1, 0].set(xticks=[0, 1], xticklabels=["Nominal", "Selected stress"], ylabel="Independent lower-10% CVaR",
                  title="Development physical stress test")
    axes[1, 0].legend(frameon=False)
    low, high = locked["paired_interval"]
    axes[1, 1].errorbar([locked["delta"]], [0], xerr=[[locked["delta"]-low], [high-locked["delta"]]],
                        fmt="o", capsize=4, color=slate)
    axes[1, 1].axvline(0, linewidth=.9, color="#444")
    axes[1, 1].axvline(.01, linestyle="--", color="#a25235", label="Meaningful gain")
    axes[1, 1].set(xlabel="V3 minus exact beam CVaR (95% interval)", yticks=[], title="Locked compiler comparison")
    axes[1, 1].legend(frameon=False)
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(ROOT / "artifacts/figures/qsgt_development.png", dpi=300)


if __name__ == "__main__":
    main()
