"""Draw the observed development sweep and locked circuit contrasts."""

from collections import defaultdict
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    dev = json.loads((ROOT / "artifacts/budget_v2/results.json").read_bytes())
    locked = json.loads((ROOT / "artifacts/budget_v2_confirmatory/results.json").read_bytes())
    groups = defaultdict(list)
    for row in dev["outcomes"]:
        if row["design"] == "total" and row["init"] == "raw":
            groups[(row["method"], row["family"], row["seed"])].append(row["cvar"])
    pooled = defaultdict(list)
    for (method, _, _), values in groups.items():
        pooled[method].append(min(values))
    fractions = [0, 5, 10, 20, 30, 50]
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    left.plot(fractions, [np.mean(pooled[f"fixed_{x}"]) for x in fractions],
              marker="o", color="#126978", label="Fixed allocation")
    left.scatter(20, np.mean(pooled["adaptive"]), marker="D", color="#b45328",
                 zorder=3, label="Adaptive allocation")
    left.set(xlabel="Counterfactual share of requested calls (%)",
             ylabel="Worst-scenario lower-10% CVaR", title="Development budget sweep")
    left.legend(frameon=False, loc="lower center")
    stats = locked["statistics"]
    delta = np.asarray(stats["differences"])
    idx = np.arange(len(delta))
    right.scatter(idx, delta, color="#126978", s=26, label="Paired circuit difference")
    low, high = stats["paired_interval"]
    right.axhspan(low, high, color="#126978", alpha=0.13, label="95% interval for mean")
    right.axhline(0, color="#333333", linewidth=0.8)
    right.axhline(0.01, color="#b45328", linestyle="--", label="Meaningful effect")
    right.set(xlabel="Locked circuit index", ylabel="V2 minus robust control CVaR",
              title="Locked circuit comparison", xticks=[0, 3, 7, 11])
    right.legend(frameon=False, fontsize=8, loc="upper right", bbox_to_anchor=(1, 0.88))
    fig.savefig(ROOT / "artifacts/figures/budget_v2.png", dpi=300)
    fig.savefig(ROOT / "manuscript/budget_v2.pdf")


if __name__ == "__main__":
    main()
