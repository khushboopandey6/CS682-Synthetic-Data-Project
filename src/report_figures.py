"""Figures 1 and 2 of the final report, rebuilt from files in the repo so they can be regenerated.

- Figure 1: the primary design diagram (no data).
- Figure 2: macro-F1 change of F1 and F2 relative to matched F0, per seed, read from
  results/extended_evaluation/per_seed_consistency.csv (written by notebook 08).
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

SETTINGS = ["low_resource", "imbalanced"]
SETTING_TITLES = {"low_resource": "Low-resource", "imbalanced": "Imbalanced"}
SEEDS = [42, 123, 456]
SEED_MARKERS = {42: "o", 123: "s", 456: "^"}
BAR_COLORS = {"F1 - F0": "#7FA9CF", "F2 - F0": "#E2A07C"}   # same colours as the report version
BAR_LABELS = {"F1 - F0": "F1: duplicate", "F2 - F0": "F2: confidence"}


def _save(fig, out_dir, name):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    return out_dir / f"{name}.png"


def plot_filter_effect_vs_f0(per_seed_csv, out_dir):
    """Figure 2: bars = mean macro-F1 change vs F0, markers = the three seed differences."""
    df = pd.read_csv(per_seed_csv)
    df = df[(df["metric"] == "macro_f1") & df["comparison"].isin(BAR_COLORS)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True, gridspec_kw={"wspace": 0.05})
    for ax, setting in zip(axes, SETTINGS):
        part = df[df["setting"] == setting].set_index("comparison")
        for x, comp in enumerate(BAR_COLORS):
            row = part.loc[comp]
            ax.bar(x, row["mean"], width=0.6, color=BAR_COLORS[comp], zorder=2)
            for dx, seed in zip([-0.2, 0.0, 0.2], SEEDS):
                ax.scatter(x + dx, row[f"seed_{seed}"], marker=SEED_MARKERS[seed], color="#222222", s=28, zorder=3)
            ax.text(x, 1.75, f"Mean {row['mean']:+.2f}", ha="center", fontsize=9)
        ax.axhline(0, color="#444444", lw=0.8)
        ax.set_xticks(range(len(BAR_COLORS)))
        ax.set_xticklabels([BAR_LABELS[c] for c in BAR_COLORS], fontsize=10)
        ax.set_title(SETTING_TITLES[setting], fontsize=12, fontweight="bold")
        ax.set_ylim(-1.7, 2.0)
        ax.grid(axis="y", color="#E6E6E6", lw=0.8, zorder=0)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("Macro-F1 change versus F0 (percentage points)", fontsize=10)
    handles = [Line2D([], [], marker=SEED_MARKERS[s], color="#222222", ls="", label=f"Seed {s}") for s in SEEDS]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.06), fontsize=10)
    return _save(fig, out_dir, "fig_report_filter_effect_vs_f0")


def plot_design_diagram(out_dir):
    """Figure 1: generate -> filter -> match -> train, with B1 as the F2 teacher."""
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.set_xlim(0.1, 9.25)
    ax.set_ylim(0, 3.2)
    ax.axis("off")
    green, blue, beige = "#E3EFE3", "#E7EEF7", "#F4EEE2"

    def box(x, y, w, h, text, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                    fc=color, ec="#7A8A99", lw=0.9))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5)
        return (x, y, w, h)

    def arrow(p, q, dashed=False):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, lw=0.9, color="#55606B",
                                     linestyle="--" if dashed else "-"))

    real = box(0.3, 1.55, 1.25, 0.6, "Real training\nsubset", green)
    qwen = box(1.95, 1.55, 1.3, 0.6, "Fixed Qwen\n3,850 candidates", blue)
    b1 = box(0.3, 0.35, 2.0, 0.6, "B1: trained on real data\nfixed F2 teacher", green)
    f0 = box(3.7, 2.4, 1.4, 0.5, "F0: no selection", beige)
    f1 = box(3.7, 1.6, 1.4, 0.5, "F1: duplicate rule", beige)
    f2 = box(3.7, 0.8, 1.4, 0.5, "F2: teacher rule", beige)
    match = box(5.6, 1.5, 1.45, 0.7, "Match counts\nwithin each intent", blue)
    train = box(7.45, 1.5, 1.6, 0.7, "Three fresh\nDistilBERT classifiers\nreal + synthetic", blue)

    arrow((real[0] + real[2], 1.85), (qwen[0], 1.85))
    arrow((real[0] + 0.62, real[1]), (real[0] + 0.62, b1[1] + b1[3]))
    for f in (f0, f1, f2):
        arrow((qwen[0] + qwen[2], 1.85), (f[0], f[1] + f[3] / 2))
        arrow((f[0] + f[2], f[1] + f[3] / 2), (match[0], 1.85))
    arrow((b1[0] + b1[2], 0.65), (f2[0], f2[1] + 0.15), dashed=True)
    arrow((match[0] + match[2], 1.85), (train[0], 1.85))
    ax.text(5.6, 0.95, "Same real subset and training policy;\nsame 3,080 test queries for reporting.",
            fontsize=8, color="#4A6A8A", va="top")
    return _save(fig, out_dir, "fig_report_design")
