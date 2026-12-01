"""Module E: poster and report figures, drawn only from src.evaluation tables."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.evaluation import CONDITIONS, FILTERS, SETTINGS  # noqa: E402

# One colour per condition, used the same way in every figure.
# Baselines share a grey so the three filters stand out.
COLORS = {"B1": "#6B7178", "B2": "#6B7178", "B3": "#6B7178",
          "F0": "#C77C2E", "F1": "#2F6DB5", "F2": "#840029"}
MARKERS = {"B1": "o", "B2": "s", "B3": "D", "F0": "o", "F1": "s", "F2": "D"}
SETTING_TITLES = {"low_resource": "Low-resource (10 per class)",
                  "imbalanced": "Imbalanced (15 rare classes)"}
TEXT = "#1B1B1F"
GRID = "#E6E3E0"

plt.rcParams.update({
    "font.size": 14, "axes.titlesize": 16, "axes.labelsize": 14,
    "axes.edgecolor": "#9A9A9A", "axes.labelcolor": TEXT, "xtick.color": TEXT,
    "ytick.color": TEXT, "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 300, "savefig.bbox": "tight",
})


def _save(fig, out_dir, name):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}.png")
    fig.savefig(out_dir / f"{name}.svg")
    plt.close(fig)
    return out_dir / f"{name}.png"


def plot_macro_f1(summary, out_dir):
    """Figure A: test macro-F1 per condition, mean with +/-1 std over 3 seeds."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharex=True)
    for ax, setting in zip(axes, SETTINGS):
        part = summary[summary["setting"] == setting].set_index("condition")
        for i, cond in enumerate(CONDITIONS[::-1]):
            m, s = part.loc[cond, "macro_f1_mean"], part.loc[cond, "macro_f1_std"]
            ax.errorbar(m, i, xerr=s, fmt=MARKERS[cond], color=COLORS[cond], ms=11,
                        capsize=5, elinewidth=2.5, markeredgecolor="white", markeredgewidth=1.5)
            ax.text(m + s + 0.15, i, f"{m:.1f}", va="center", fontsize=13, color=TEXT)
        b1 = part.loc["B1", "macro_f1_mean"]
        ax.axvline(b1, color="#6B7178", lw=1.2, ls="--", zorder=0)
        ax.set_yticks(range(len(CONDITIONS)), CONDITIONS[::-1])
        ax.set_title(SETTING_TITLES[setting], loc="left", fontweight="bold")
        ax.set_xlabel("Test macro-F1 (%)")
        ax.grid(axis="x", color=GRID)
        ax.set_xlim(76, 87)
    fig.text(0.01, -0.03, "Dot = mean of 3 seeds, bar = ±1 std. Dashed line = B1 (real data only).",
             fontsize=12, color="#4A4A52")
    fig.tight_layout()
    return _save(fig, out_dir, "fig_macro_f1_by_condition")


def plot_rare_class(summary, out_dir):
    """Figure C: rare-class F1 and recall in the imbalanced setting."""
    part = summary[summary["setting"] == "imbalanced"].set_index("condition")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for ax, (col, title) in zip(axes, [("rare_class_f1", "Rare-class F1"),
                                       ("rare_class_recall", "Rare-class recall")]):
        means = [part.loc[c, f"{col}_mean"] for c in CONDITIONS]
        stds = [part.loc[c, f"{col}_std"] for c in CONDITIONS]
        bars = ax.bar(CONDITIONS, means, yerr=stds, capsize=5, width=0.65,
                      color=[COLORS[c] for c in CONDITIONS], edgecolor="white", linewidth=2,
                      error_kw={"elinewidth": 1.5, "ecolor": "#3A3A40"})
        for b, m in zip(bars, means):
            ax.text(b.get_x() + b.get_width() / 2, 2, f"{m:.1f}", ha="center", va="bottom",
                    color="white", fontsize=13, fontweight="bold")
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_ylim(0, 80)
        ax.grid(axis="y", color=GRID)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("% (mean of 3 seeds, ±1 std)")
    fig.tight_layout()
    return _save(fig, out_dir, "fig_rare_class_f1_recall")


def plot_f2_acceptance_by_intent(f2_intents, out_dir, n=10):
    """Share of generated queries F2 kept, for the n least and n most accepted intents."""
    low = f2_intents.head(n)
    high = f2_intents.tail(n)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharex=True)
    for ax, part, title in [(axes[0], low, f"{n} intents F2 rejected most"),
                            (axes[1], high, f"{n} intents F2 kept most")]:
        y = range(len(part))
        ax.barh(list(y), part["acceptance_rate"] * 100, color=COLORS["F2"], height=0.65,
                edgecolor="white", linewidth=1.5)
        labels = [s.replace("_", " ") + (" *" if r else "") for s, r in zip(part["intent"], part["rare_class"])]
        ax.set_yticks(list(y), labels, fontsize=11)
        for i, v in enumerate(part["acceptance_rate"] * 100):
            ax.text(v + 1, i, f"{v:.0f}%", va="center", fontsize=11, color=TEXT)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlim(0, 110)
        ax.grid(axis="x", color=GRID)
        ax.set_axisbelow(True)
        ax.set_xlabel("Generated queries kept by F2 (%)")
    axes[0].invert_yaxis()
    mean = f2_intents["acceptance_rate"].mean() * 100
    fig.text(0.01, -0.03, f"Mean over 6 pools. Overall F2 kept {mean:.1f}% of queries. * = one of the 15 rare classes.",
             fontsize=12, color="#4A4A52")
    fig.tight_layout()
    return _save(fig, out_dir, "fig_f2_acceptance_by_intent")


def plot_compute_time(breakdown, out_dir):
    """Minutes per stage: generation dominates, filtering is cheap."""
    fig, ax = plt.subplots(figsize=(9, 3.6))
    colors = ["#840029", "#2F6DB5", "#6B7178"]
    y = range(len(breakdown))
    ax.barh(list(y), breakdown["minutes"], color=colors, height=0.6, edgecolor="white", linewidth=2)
    for i, row in breakdown.iterrows():
        ax.text(row["minutes"] + 0.8, i, f"{row['minutes']:.1f} min ({row['device']})",
                va="center", fontsize=13, color=TEXT)
    ax.set_yticks(list(y), breakdown["stage"])
    ax.invert_yaxis()
    ax.set_xlim(0, breakdown["minutes"].max() * 1.45)
    ax.set_xlabel("Wall-clock minutes (mean over runs)")
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return _save(fig, out_dir, "fig_compute_time_breakdown")


def plot_rare_per_class(per_class, out_dir):
    """Figure G: per-class F1 on the 15 rare classes, B1 vs F2 (imbalanced)."""
    rare = per_class[per_class["rare_class"]]
    wide = rare.pivot_table(index="intent", columns="condition", values="f1") * 100
    wide = wide.sort_values("F2")
    fig, ax = plt.subplots(figsize=(9, 7.5))
    y = range(len(wide))
    ax.hlines(y, wide["B1"], wide["F2"], color="#B8B3AD", lw=2.5, zorder=1)
    ax.scatter(wide["B1"], y, color=COLORS["B1"], s=80, zorder=2, label="B1 real only")
    ax.scatter(wide["F2"], y, color=COLORS["F2"], s=80, marker="D", zorder=3, label="F2 classifier filter")
    ax.set_yticks(list(y), [s.replace("_", " ") for s in wide.index], fontsize=12)
    ax.set_xlabel("Test F1 per rare class (%, mean of 3 seeds)")
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower right")
    better = int((wide["F2"] > wide["B1"]).sum())
    ax.set_title(f"F2 beats B1 on {better} of {len(wide)} rare classes", loc="left", fontweight="bold")
    fig.tight_layout()
    return _save(fig, out_dir, "fig_rare_class_per_intent_b1_vs_f2")
