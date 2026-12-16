"""Module E: full cost picture (plan Section 22) and the one-table final summary.

Builds on the cost loaders in src/evaluation.py. Adds what Section 22 asks for and the
first cost table didn't have yet:
- training cost per condition, and the B1 teacher cost reported separately for F2
  under both readings ("B1 was needed anyway" vs "B1 is extra setup for F2")
- total pipeline cost per condition
- cost per 1,000 matched training examples
- macro-F1 / rare-class F1 gain over B1 next to the extra cost (performance vs cost)
- 05_results/final_summary.csv: one row per setting x condition with the main numbers

All dollar values are *equivalent* cost at the documented T4 rental price, not a real bill
(the project spent $0). Filtering ran on CPU, so it is reported as time only and is not
included in the dollar figures. Only READS files.
"""

from pathlib import Path

import pandas as pd

from src import evaluation as ev

CONDITIONS = ev.CONDITIONS
SETTINGS = ev.SETTINGS
FILTERS = ev.FILTERS
RATE = ev.GPU_RATE_USD_PER_HOUR
T4 = "Tesla T4"


def training_cost(train_times, rate=RATE):
    """Mean training time per (setting, condition), and its equivalent cost.

    F0/F1/F2 were trained on Colab T4s, except two low-resource seed-42 runs that ran on a CPU
    machine (over an hour each). Those two are left out so every F number is a T4 number.
    B1/B2/B3 only ran on Apple-silicon laptops, so their time is priced at the T4 rate as an
    approximation and flagged in `priced_hardware`.
    """
    rows = []
    for setting in SETTINGS:
        for cond in CONDITIONS:
            runs = train_times[(train_times.setting == setting) & (train_times.condition == cond)]
            note = ""
            if cond == "B2" and runs.empty:
                # low-resource B2 is the same model as B1 (nothing to oversample), so no extra fit
                runs = train_times[(train_times.setting == setting) & (train_times.condition == "B1")]
                note = "same fits as B1 (B2 = B1 when classes are balanced)"
            t4 = runs[runs.hardware == T4]
            used = t4 if len(t4) else runs
            hardware = T4 if len(t4) else "Apple silicon (priced at T4 rate, approximate)"
            if len(t4) and len(t4) < len(runs):
                note = f"{len(runs) - len(t4)} non-T4 run(s) left out"
            minutes = used.wall_seconds.mean() / 60
            rows.append({"setting": setting, "condition": cond, "n_runs_used": len(used),
                         "priced_hardware": hardware, "train_minutes": minutes,
                         "train_cost_usd": minutes / 60 * rate, "note": note})
    return pd.DataFrame(rows)


def generation_cost(gen_times, rate=RATE):
    complete = gen_times[gen_times.log_complete]
    hours = complete.wall_seconds.mean() / 3600
    return {"pool_gpu_hours": hours, "pool_cost_usd": hours * rate, "n_logs_used": len(complete)}


def pipeline_cost(gen_times, filter_times, train_times, acceptance, rate=RATE):
    """Total equivalent cost of producing one model of each condition (mean over seeds).

    F2 gets two rows of numbers: `total_cost_usd` treats B1 as already paid for (every study
    trains B1 as the baseline anyway), `total_cost_with_b1_setup_usd` adds B1's training as
    extra setup that F2 needs.
    """
    gen = generation_cost(gen_times, rate)
    train = training_cost(train_times, rate).set_index(["setting", "condition"])
    filt = filter_times.groupby("setting")[["F1_seconds", "F2_seconds"]].mean()
    acc = acceptance.groupby(["setting", "filter"])[["accepted_count", "matched_count"]].mean()
    rows = []
    for setting in SETTINGS:
        b1_cost = train.loc[(setting, "B1"), "train_cost_usd"]
        for cond in CONDITIONS:
            t = train.loc[(setting, cond)]
            synthetic = cond in FILTERS
            g = gen["pool_cost_usd"] if synthetic else 0.0
            row = {"setting": setting, "condition": cond,
                   "generation_cost_usd": g,
                   "filtering_cpu_minutes": (filt.loc[setting, f"{cond}_seconds"] / 60) if cond in ("F1", "F2") else 0.0,
                   "training_cost_usd": t.train_cost_usd,
                   "b1_teacher_cost_usd": b1_cost if cond == "F2" else 0.0,
                   "total_cost_usd": g + t.train_cost_usd}
            row["total_cost_with_b1_setup_usd"] = row["total_cost_usd"] + row["b1_teacher_cost_usd"]
            if synthetic:
                a = acc.loc[(setting, cond)]
                row["accepted_count"] = a.accepted_count
                row["matched_count"] = a.matched_count
                # rejected queries still had to be generated, so the whole pool cost is divided
                row["usd_per_1k_accepted"] = g / a.accepted_count * 1000 if a.accepted_count else float("nan")
                row["usd_per_1k_matched"] = g / a.matched_count * 1000 if a.matched_count else float("nan")
                row["usd_per_1k_accepted_with_b1_setup"] = (
                    (g + row["b1_teacher_cost_usd"]) / a.accepted_count * 1000 if a.accepted_count else float("nan"))
            rows.append(row)
    return pd.DataFrame(rows)


def performance_vs_cost(pipeline, results_summary):
    """Gain over B1 next to the extra cost over B1. results_summary = notebook 08's
    results_summary_with_precision_recall.csv (values in %)."""
    res = results_summary.set_index(["setting", "condition"])
    rows = []
    for _, p in pipeline.iterrows():
        s, c = p.setting, p.condition
        b1 = pipeline[(pipeline.setting == s) & (pipeline.condition == "B1")].iloc[0]
        gain_macro = res.loc[(s, c), "macro_f1_mean"] - res.loc[(s, "B1"), "macro_f1_mean"]
        gain_rare = res.loc[(s, c), "rare_class_f1_mean"] - res.loc[(s, "B1"), "rare_class_f1_mean"]
        extra = p.total_cost_usd - b1.total_cost_usd
        extra_setup = p.total_cost_with_b1_setup_usd - b1.total_cost_usd
        rows.append({"setting": s, "condition": c,
                     "macro_f1": res.loc[(s, c), "macro_f1_mean"], "rare_class_f1": res.loc[(s, c), "rare_class_f1_mean"],
                     "macro_f1_gain_vs_b1": gain_macro, "rare_f1_gain_vs_b1": gain_rare,
                     "total_cost_usd": p.total_cost_usd, "total_cost_with_b1_setup_usd": p.total_cost_with_b1_setup_usd,
                     "extra_cost_vs_b1_usd": extra, "extra_cost_vs_b1_with_setup_usd": extra_setup,
                     "usd_per_macro_f1_point": extra / gain_macro if gain_macro > 0 and extra > 0 else float("nan")})
    return pd.DataFrame(rows)


def final_summary(perf, pipeline, results_summary, paired, diversity_summary, acceptance):
    """One row per setting x condition with the headline numbers from every part of Module E.
    Inputs are notebook 08/09 outputs plus the tables above. Scores in %, costs in USD."""
    res = results_summary.set_index(["setting", "condition"])
    pipe = pipeline.set_index(["setting", "condition"])
    pr = paired[paired.comparison.str.endswith("- B1")].copy()
    pr["condition"] = pr.comparison.str.split(" - ").str[0]
    pr = pr.set_index(["setting", "metric", "condition"])
    div = diversity_summary.set_index(["setting", "source"])
    acc = acceptance.groupby(["setting", "filter"]).acceptance_rate.mean()
    thr = acceptance[acceptance["filter"] == "F2"].groupby("setting").f2_threshold.agg(lambda x: ", ".join(str(v) for v in sorted(set(x))))
    rows = []
    for _, p in perf.iterrows():
        s, c = p.setting, p.condition
        r = res.loc[(s, c)]
        row = {"setting": s, "condition": c,
               "macro_f1_mean": r.macro_f1_mean, "macro_f1_std": r.macro_f1_std,
               "accuracy_mean": r.accuracy_mean,
               "macro_precision_mean": r.macro_precision_mean, "macro_recall_mean": r.macro_recall_mean,
               "rare_class_f1_mean": r.rare_class_f1_mean, "rare_class_f1_std": r.rare_class_f1_std,
               "rare_class_recall_mean": r.rare_class_recall_mean,
               "macro_f1_gain_vs_b1": p.macro_f1_gain_vs_b1, "rare_f1_gain_vs_b1": p.rare_f1_gain_vs_b1}
        for m, short in [("macro_f1", "macro"), ("rare_class_f1", "rare")]:
            if (s, m, c) in pr.index:
                q = pr.loc[(s, m, c)]
                row[f"{short}_gain_ci_low"], row[f"{short}_gain_ci_high"] = q.ci_low, q.ci_high
        if c in FILTERS:
            row["acceptance_rate"] = acc.loc[(s, c)] * 100
            row["matched_synthetic_count"] = pipe.loc[(s, c), "matched_count"]
            if c == "F2":
                row["f2_thresholds_chosen"] = thr.loc[s]
            d = div.loc[(s, c)]
            row["distinct_2"] = d.distinct_2_mean
            row["self_bleu"] = d.self_bleu_mean
            if "embedding_spread_mean" in d.index:
                row["embedding_spread"] = d.embedding_spread_mean
        row.update({"generation_cost_usd": pipe.loc[(s, c), "generation_cost_usd"],
                    "training_cost_usd": pipe.loc[(s, c), "training_cost_usd"],
                    "total_cost_usd": p.total_cost_usd,
                    "total_cost_with_b1_setup_usd": p.total_cost_with_b1_setup_usd})
        if c in FILTERS:
            row["usd_per_1k_accepted"] = pipe.loc[(s, c), "usd_per_1k_accepted"]
        rows.append(row)
    return pd.DataFrame(rows)


def plot_performance_vs_cost(perf, out_dir):
    """Score vs total equivalent cost, one panel per setting and metric. F2 is drawn twice,
    joined by a dashed line: without and with B1's training counted as setup."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.visualization import COLORS, GRID, MARKERS, SETTING_TITLES, TEXT

    fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharex="col")
    for col, setting in enumerate(SETTINGS):
        part = perf[perf.setting == setting].set_index("condition")
        for row, (metric, label) in enumerate([("macro_f1", "Macro-F1 (%)"), ("rare_class_f1", "Rare-class F1 (%)")]):
            ax = axes[row, col]
            for cond in CONDITIONS:
                if setting == "low_resource" and cond == "B2":
                    continue  # identical to B1 here
                x, y = part.loc[cond, "total_cost_usd"], part.loc[cond, metric]
                ax.scatter(x, y, s=110, color=COLORS[cond], marker=MARKERS[cond], zorder=3)
                # baselines labelled on the right; the synthetic points sit close together, so
                # label them on the left; of F0 and F1 the higher one gets its label above, the other below
                if cond in ("F0", "F1"):
                    other = part.loc["F1" if cond == "F0" else "F0", metric]
                    dx, dy, ha = -10, (7 if y >= other else -12), "right"
                elif cond == "F2":
                    dx, dy, ha = -10, -3, "right"
                else:
                    dx, dy, ha = 8, 4, "left"
                ax.annotate(cond, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=12,
                            color=TEXT, ha=ha, va="center")
            x2 = part.loc["F2", "total_cost_with_b1_setup_usd"]
            y2 = part.loc["F2", metric]
            ax.plot([part.loc["F2", "total_cost_usd"], x2], [y2, y2], ls="--", color=COLORS["F2"], lw=1.5, zorder=2)
            ax.scatter(x2, y2, s=110, facecolors="white", edgecolors=COLORS["F2"], marker=MARKERS["F2"],
                       linewidths=2, zorder=3)
            ax.annotate("+ B1 setup", (x2, y2), xytext=(0, -16), textcoords="offset points", fontsize=11,
                        color=TEXT, ha="center", va="center")
            ax.grid(color=GRID, lw=1)
            ax.set_axisbelow(True)
            if row == 0:
                ax.set_title(SETTING_TITLES[setting], loc="left")
            if col == 0:
                ax.set_ylabel(label)
            if row == 1:
                ax.set_xlabel("Equivalent cost per model (USD, T4 rate)")
            ax.margins(x=0.22, y=0.22)
    fig.suptitle("Performance vs equivalent compute cost (mean over 3 seeds)", x=0.02, ha="left", fontsize=16)
    fig.tight_layout()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "fig_performance_vs_cost.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / "fig_performance_vs_cost.svg", bbox_inches="tight")
    plt.close(fig)
    return out_dir / "fig_performance_vs_cost.png"
