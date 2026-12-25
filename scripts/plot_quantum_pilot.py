"""Render exploratory comparisons directly from the archived pilot."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    data = json.loads((ROOT / "artifacts/quantum_pilot/results.json").read_text())
    methods = {
        "original": "Original", "qiskit_3": "Qiskit level 3",
        "standard": "Mean-reward RL", "robust": "Robust RL",
        "paired": "Q-CASCADE",
    }
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.55), layout="constrained")
    for i, (method, label) in enumerate(methods.items()):
        rows = [x for x in data["evaluation"] if x["method"] == method]
        for field, offset, color, title in (("mean", -0.16, "#167285", "Mean"),
                                            ("cvar", 0.16, "#9e4b23", "Lower 10% CVaR")):
            left.barh(i + offset, np.mean([r[field] for r in rows]), height=0.28,
                      color=color, label=title if i == 0 else None)
    left.set(yticks=range(len(methods)), yticklabels=list(methods.values()),
             xlabel="State fidelity", title="Shifted-noise pilot")
    left.invert_yaxis()
    left.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncols=2, frameon=False)
    for i, row in enumerate(data["attribution"]):
        ratio = row["paired"]["variance"] / row["independent"]["variance"]
        right.scatter(ratio, i, s=37, color="#167285" if ratio < 1 else "#9e4b23", zorder=3)
    right.axvline(1, color="#444444", linestyle="--", linewidth=1)
    right.set(yticks=range(len(data["attribution"])),
              yticklabels=[f"{x['family'].upper()} · {x['horizon']}" for x in data["attribution"]],
              xlabel="Paired / independent variance", title="Attribution sampling")
    right.invert_yaxis()
    for axis in (left, right):
        axis.spines[["right", "top"]].set_visible(False)
        axis.grid(axis="x", alpha=0.2)
        axis.set_axisbelow(True)
    output = ROOT / "artifacts/figures"
    output.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "svg", "pdf"):
        fig.savefig(output / f"quantum_pilot.{suffix}", dpi=300)
    svg = output / "quantum_pilot.svg"
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text(encoding="utf-8").splitlines()) + "\n",
                   encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
