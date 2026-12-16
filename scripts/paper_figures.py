"""Main figure for the paper: accuracy and detector AUROC (all N) vs model size.

    python scripts/paper_figures.py   ->  paper/figures/main.pdf
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SUMM = ROOT / "results" / "summary"
OUT = ROOT / "paper" / "figures"
DETS = {"neg_mean_logprob": "NLL", "mean_entropy": "Entropy",
        "semantic_entropy": "Semantic entropy", "probe_cv": "Probe (5-fold CV)"}
COLORS = dict(zip(DETS, ["#1f77b4", "#2ca02c", "#d62728", "#9467bd"]))
DS = {"triviaqa": "TriviaQA", "nq_open": "NQ-Open"}
LS = {"fp16": "-", "int8": ":", "nf4": "--"}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    acc = pd.read_csv(SUMM / "accuracy.csv")
    met = pd.read_csv(SUMM / "metrics.csv")
    met = met[met.split == "all"]
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.3), constrained_layout=True)

    ax = axes[0]
    for d, name in DS.items():
        for p, ls in LS.items():
            g = acc[(acc.dataset == d) & (acc.precision == p)].sort_values("size_b")
            ax.plot(g.size_b, 100 * g.accuracy, ls, marker="o", ms=3,
                    color="k" if d == "triviaqa" else "0.55",
                    label=f"{name} {p}" if p == "fp16" else None)
    ax.set(xscale="log", xlabel="Parameters (B)", ylabel="Accuracy (%)", title="(a) Accuracy")
    ax.legend(frameon=False, fontsize=6)

    for ax, (d, name) in zip(axes[1:], DS.items()):
        for det, lab in DETS.items():
            for p in ("fp16", "nf4"):
                g = met[(met.dataset == d) & (met.detector == det) & (met.precision == p)]
                g = g.sort_values("size_b")
                ax.plot(g.size_b, g.auroc, LS[p], marker="o", ms=3, color=COLORS[det],
                        alpha=1.0 if p == "fp16" else 0.6, label=lab if p == "fp16" else None)
                if p == "fp16":
                    ax.fill_between(g.size_b, g.auroc_lo, g.auroc_hi, color=COLORS[det], alpha=0.08)
        ax.set(xscale="log", xlabel="Parameters (B)", ylabel="AUROC", title=f"({'bc'[list(DS).index(d)]}) {name}")
        ax.set_ylim(0.6, 0.92)
    for ax in axes:
        ax.set_xticks([0.5, 1.5, 3, 7], ["0.5", "1.5", "3", "7"])
        ax.minorticks_off()
    axes[1].legend(frameon=False, fontsize=6, loc="lower right")
    fig.savefig(OUT / "main.pdf")
    print(f"wrote {OUT / 'main.pdf'}")


if __name__ == "__main__":
    main()
