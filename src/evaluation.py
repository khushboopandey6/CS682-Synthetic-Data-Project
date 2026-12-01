"""Module E: combine everyone's results and logs into summary tables.

Everything here only READS files that other modules already wrote to Drive.
Nothing in 01_data, 03_filtered_data, 05_results/metrics or 06_cost_logs is changed.
"""

import json
from pathlib import Path

import pandas as pd

from src.project_config import PROJECT_ROOT

CONDITIONS = ["B1", "B2", "B3", "F0", "F1", "F2"]
SETTINGS = ["low_resource", "imbalanced"]
SEEDS = [42, 123, 456]
FILTERS = ["F0", "F1", "F2"]

# Price used to turn GPU time into an "equivalent cost". It is an estimate, not a bill.
GPU_RATE_USD_PER_HOUR = 0.35
GPU_RATE_SOURCE = "Google Cloud Compute Engine on-demand NVIDIA T4, 1 GPU, accessed 2026-11-30"


def load_rare_classes():
    data = json.loads((PROJECT_ROOT / "configs" / "rare_classes.json").read_text())
    return {c["id"]: c["name"] for c in data["classes"]}


# ---------- classification results ----------

def load_test_results(base):
    """One row per condition/setting/seed, baselines and F0/F1/F2 together."""
    metrics = Path(base) / "05_results" / "metrics"
    baseline = pd.read_csv(metrics / "baseline_test_results.csv")
    matched = pd.read_csv(metrics / "matched_test_results.csv")
    cols = ["setting", "condition", "seed", "macro_f1", "accuracy",
            "rare_class_f1", "rare_class_recall", "real_count", "synthetic_count"]
    df = pd.concat([baseline[cols], matched[cols]], ignore_index=True)

    # quick sanity check: we expect 36 entries (6 conditions x 2 settings x 3 seeds)
    if len(df) != 36 or df.duplicated(["setting", "condition", "seed"]).any():
        raise ValueError(f"Expected 36 unique result rows, found {len(df)}")
    return df


def summarize_results(df):
    """Mean and sample std over the 3 seeds, in percent."""
    metric_cols = ["macro_f1", "accuracy", "rare_class_f1", "rare_class_recall"]
    g = df.groupby(["setting", "condition"])
    out = g[metric_cols].agg(["mean", "std"]) * 100
    out.columns = [f"{m}_{s}" for m, s in out.columns]
    out["synthetic_count_mean"] = g["synthetic_count"].mean()
    out["n_seeds"] = g.size()
    out = out.reset_index()
    out["setting"] = pd.Categorical(out["setting"], SETTINGS, ordered=True)
    out["condition"] = pd.Categorical(out["condition"], CONDITIONS, ordered=True)
    return out.sort_values(["setting", "condition"]).reset_index(drop=True)


def gain_over_b1(summary):
    """Macro-F1 difference from B1 (percentage points) for every condition."""
    rows = []
    for setting in SETTINGS:
        part = summary[summary["setting"] == setting].set_index("condition")
        b1 = part.loc["B1", "macro_f1_mean"]
        for cond in CONDITIONS:
            rows.append({"setting": setting, "condition": cond,
                         "macro_f1_gain_pts": part.loc[cond, "macro_f1_mean"] - b1})
    return pd.DataFrame(rows)


def load_per_class(base, conditions=("B1", "F2"), setting="imbalanced"):
    """Per-class test F1, averaged over seeds, for the chosen conditions."""
    root = Path(base) / "05_results" / "per_class_metrics" / "test"
    frames = []
    for cond in conditions:
        for seed in SEEDS:
            f = pd.read_csv(root / cond / setting / f"seed_{seed}.csv")
            f["condition"], f["seed"] = cond, seed
            frames.append(f)
    df = pd.concat(frames, ignore_index=True)
    return df.groupby(["condition", "label", "intent", "rare_class"], as_index=False)["f1"].mean()


# ---------- filtering ----------

def load_acceptance(base):
    """Accepted / matched counts for F0, F1, F2 in each of the 6 pools."""
    root = Path(base) / "03_filtered_data" / "acceptance_statistics"
    rows = []
    for setting in SETTINGS:
        for seed in SEEDS:
            stats = json.loads((root / setting / f"seed_{seed}.json").read_text())
            for filt in FILTERS:
                o = stats["conditions"][filt]["overall"]
                rows.append({
                    "setting": setting, "seed": seed, "filter": filt,
                    "raw_count": o["raw_count"], "accepted_count": o["accepted_count"],
                    "acceptance_rate": o["acceptance_rate"], "matched_count": o["matched_count"],
                    "target_count": o["target_count"], "augmentation_ratio": o["augmentation_ratio"],
                    "f2_threshold": stats["f2_threshold"],
                })
    return pd.DataFrame(rows)


def load_f2_per_intent(base):
    """F2 acceptance rate for every intent, averaged over the 6 pools."""
    root = Path(base) / "03_filtered_data" / "acceptance_statistics"
    names = json.loads((PROJECT_ROOT / "configs" / "label_mapping.json").read_text())
    rare = load_rare_classes()
    rows = []
    for setting in SETTINGS:
        for seed in SEEDS:
            stats = json.loads((root / setting / f"seed_{seed}.json").read_text())
            for label, c in stats["conditions"]["F2"]["per_class"].items():
                rows.append({"label": int(label), "setting": setting, "seed": seed,
                             "acceptance_rate": c["acceptance_rate"]})
    df = pd.DataFrame(rows).groupby("label", as_index=False)["acceptance_rate"].mean()
    df["intent"] = df["label"].map(lambda i: names[str(i)])
    df["rare_class"] = df["label"].isin(rare.keys())
    return df.sort_values("acceptance_rate").reset_index(drop=True)


# ---------- cost logs ----------

def load_generation_times(base):
    """Generation wall time per pool. Flags a log that looks incomplete."""
    summary = json.loads((Path(base) / "06_cost_logs" / "generation" / "generation_summary.json").read_text())
    df = pd.DataFrame([{
        "setting": p["setting"], "seed": p["seed"], "gpu": p["gpu_name"],
        "wall_seconds": p["wall_time_seconds"], "input_tokens": p["input_tokens"],
        "output_tokens": p["output_tokens"], "parsed_examples": p["parsed_example_count"],
    } for p in summary["pools"]])
    # a pool that took less than a quarter of the median time probably resumed from a checkpoint
    df["log_complete"] = df["wall_seconds"] > 0.25 * df["wall_seconds"].median()
    return df


def load_filtering_times(base):
    root = Path(base) / "06_cost_logs" / "filtering"
    rows = []
    for setting in SETTINGS:
        for seed in SEEDS:
            log = json.loads((root / setting / f"seed_{seed}.json").read_text())
            row = {"setting": setting, "seed": seed, "device": log["runtime"]["device"],
                   "total_seconds": log["wall_time_seconds"]}
            for filt in FILTERS:
                row[f"{filt}_seconds"] = log["stage_seconds"][filt]
            rows.append(row)
    return pd.DataFrame(rows)


def load_training_times(base):
    """Total training wall time (training + validation epochs) for each fit."""
    root = Path(base) / "06_cost_logs" / "training"
    rows = []
    for f in sorted(root.glob("*/*/seed_*.csv")):
        log = pd.read_csv(f)
        rows.append({"condition": log["condition"].iloc[0], "setting": log["setting"].iloc[0],
                     "seed": int(log["seed"].iloc[0]), "hardware": log["hardware"].iloc[0],
                     "wall_seconds": log["wall_seconds"].sum(),
                     "epochs": int(log.loc[log["stage"] == "training", "epoch"].max())})
    return pd.DataFrame(rows)


def compute_time_breakdown(gen_times, filter_times, train_times):
    """Average minutes for one pool's generation, its filtering and one classifier fit.

    Training is averaged over the F0/F1/F2 fits that ran on a Colab T4, so it is
    measured on the same GPU type as generation.
    """
    gen = gen_times[gen_times["log_complete"]]["wall_seconds"].mean() / 60
    filt = filter_times["total_seconds"].mean() / 60
    t4 = train_times[(train_times["hardware"] == "Tesla T4") & train_times["condition"].isin(FILTERS)]
    train = t4["wall_seconds"].mean() / 60
    return pd.DataFrame([
        {"stage": "Generate one pool (3,850 queries)", "device": "T4 GPU", "minutes": gen},
        {"stage": "Filter one pool (F1 + F2)", "device": "CPU", "minutes": filt},
        {"stage": "Train one DistilBERT", "device": "T4 GPU", "minutes": train},
    ])


def cost_per_1k_accepted(gen_times, acceptance, rate=GPU_RATE_USD_PER_HOUR):
    """Generation cost per 1,000 accepted queries for each filter.

    Uses the mean generation time of the pools with complete logs, because
    every pool has the same size (77 intents x 50 queries). The cost of rejected
    queries is included because we divide the whole pool cost by accepted count.
    Filtering ran on CPU, so its cost is reported as time only, not dollars.
    """
    complete = gen_times[gen_times["log_complete"]]
    pool_hours = complete["wall_seconds"].mean() / 3600
    pool_cost = pool_hours * rate
    acc = acceptance.groupby(["setting", "filter"], as_index=False)["accepted_count"].mean()
    acc["pool_gpu_hours"] = pool_hours
    acc["pool_cost_usd"] = pool_cost
    acc["usd_per_1k_accepted"] = pool_cost / acc["accepted_count"] * 1000
    return acc
