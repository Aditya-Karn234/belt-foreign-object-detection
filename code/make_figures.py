"""Report figures drawn from saved results (docs/DECISIONS.md "Example figures", "Embedding figures").
    env311/bin/python code/make_figures.py architecture detector
Outputs results/figures/report/*.png (not tracked: some contain dataset frames). Colours: documented colourblind-checked
palette (blue, orange, aqua); identity is also carried by position, marker shape or direct labels.
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

BASE = Path("/home/jamimamul.10894/coal_gangue_detection_classification")
OUT = BASE / "results/figures/report"
BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "savefig.dpi": 300, "savefig.bbox": "tight"})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / (name + ".png")); plt.close(fig); print("wrote", name)


def architecture():
    fig, ax = plt.subplots(figsize=(7.2, 2.9)); ax.set_xlim(0, 120); ax.set_ylim(0, 46); ax.axis("off")

    def box(x, y, w, h, t, fc="white", ec=INK):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1", fc=fc, ec=ec, lw=0.9, zorder=3))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=6.8, color=INK, zorder=4)

    def arrow(p, q):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, lw=0.9, color=INK, zorder=2, shrinkA=0, shrinkB=0))
    for x, w, fc, ec, t in ((16, 28, "#eef5fd", BLUE, "Stage 1: detection\n(class-agnostic)"), (47, 72, "#fef4ee", ORANGE, "Stage 2: classification of each detection")):
        ax.add_patch(FancyBboxPatch((x, 2), w, 42, boxstyle="round,pad=0,rounding_size=1.5", fc=fc, ec=ec, lw=0.8, ls="--"))
        ax.text(x + w / 2, 42, t, ha="center", va="top", fontsize=7.4, fontweight="bold", color=INK)
    box(0.5, 18, 12, 10, "Belt\nframe")
    box(18.5, 17, 23, 12, "YOLO11s, one class\n(\u201cobject\u201d)\ninput 1280 px")
    box(50, 17, 22, 12, "Crop (10% margin),\nletterbox 224 px,\npretrained backbone")
    box(78, 22, 17, 12, "SVM-A:\nforeign object\nvs rest")
    box(78, 5, 17, 10, "SVM-B:\ncoal vs gangue")
    box(102, 22, 15.5, 12, "Foreign-\nobject\nalarm", "#fde3d5", ORANGE)
    box(102, 5, 15.5, 10, "Coal or\ngangue", "white", MUTED)
    arrow((12.5, 23), (18.5, 23)); arrow((41.5, 23), (50, 23)); arrow((72, 24), (78, 27)); arrow((95, 28), (102, 28))
    arrow((86.5, 22), (86.5, 15)); arrow((95, 10), (102, 10))
    ax.text(85.5, 18.4, "not flagged", fontsize=6.2, color=MUTED, ha="right", va="center")
    ax.text(98.5, 30.2, "flagged", fontsize=5.4, color=MUTED, ha="center", va="center")
    save(fig, "fig_architecture")


def detector():
    """Out-of-fold foreign-object recall of the class-agnostic detector, every fold, rules A and B (conf 0.001)."""
    sites = [("guobei", "Guobei"), ("wangjialing", "Wangjialing")]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5), sharey=True)
    for ax, (s, lab) in zip(axes, sites):
        for k in range(5):
            d = json.loads((BASE / "results/detector_eval" / ("%s_fold%d_yolo11s__fold%d_val.json" % (s, k, k))).read_text())
            r = [x for x in d["rule_b"]["ioa_0.5"] if x["conf"] == 0.001][0]
            a, b = r["A_found"] / r["fo_boxes"], r["B_caught"] / r["fo_boxes"]
            ax.plot([k - 0.13, k + 0.13], [a, b], color="#c9c9c9", lw=1.2, zorder=1)
            ax.plot(k + 0.13, b, marker="s", ms=7, color=AQUA, mec="white", mew=1, zorder=3, ls="", label="Rule B (object-level alarm)" if k == 0 else None)
            ax.plot(k - 0.13, a, marker="o", ms=7, color=BLUE, mec="white", mew=1, zorder=4, ls="", label="Rule A (IoU ≥ 0.5)" if k == 0 else None)
            ax.annotate("n=%d" % r["fo_boxes"], (k, 0.02), ha="center", fontsize=7, color=MUTED)
        ax.set_ylim(0, 1.04); ax.set_xlim(-0.5, 4.5); ax.set_xticks(range(5)); ax.set_xlabel("Held-out fold"); ax.set_title(lab, fontsize=9, color=INK)
        ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True); ax.tick_params(length=0)
    axes[0].set_ylabel("Foreign-object recall")
    axes[0].legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 0.12), fontsize=7.5, handletextpad=0.2)
    save(fig, "fig_detector_recall")


if __name__ == "__main__":
    for n in sys.argv[1:]:
        globals()[n]()
