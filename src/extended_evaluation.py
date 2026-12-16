"""Module E: extra checks on the classification results.

Everything is recomputed from the saved prediction files (05_results/predictions and
05_results/validation_predictions), so no model is retrained. The functions here:

- recompute every metric and compare it with the numbers the run owners published
- add macro precision / recall
- build confusion matrices and list the intents that get mixed up most
- check, seed by seed, whether each filter beats B1 and F0
- bootstrap confidence intervals, including paired F2 vs F0 / F2 vs B1 comparisons
- pick the "best filter" on validation, like the plan asks, and only then look at test

Only READS files, nothing in Drive is changed.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.project_config import PROJECT_ROOT

CONDITIONS = ["B1", "B2", "B3", "F0", "F1", "F2"]
FILTERS = ["F0", "F1", "F2"]
SETTINGS = ["low_resource", "imbalanced"]
SEEDS = [42, 123, 456]
NUM_LABELS = 77
BOOTSTRAP_SEED = 682
N_BOOTSTRAP = 2000
TOLERANCE = 1e-6   # how close our recomputed metric has to be to the published one

# comparisons for the paired bootstrap: (condition, reference)
PAIRS = [("F0", "B1"), ("F1", "B1"), ("F2", "B1"), ("F2", "F0"), ("F2", "F1")]


def load_rare_ids():
    data = json.loads((PROJECT_ROOT / "configs" / "rare_classes.json").read_text())
    return sorted(data["rare_class_ids"])


def load_label_names():
    data = json.loads((PROJECT_ROOT / "configs" / "label_mapping.json").read_text())
    return {int(k): v for k, v in data.items()}


def _read_predictions(path):
    rows = [json.loads(line) for line in open(path) if line.strip()]
    df = pd.DataFrame(rows)
    return df[["id", "true_label", "predicted_label"]]


def load_predictions(base, split="test"):
    """{(condition, setting, seed): DataFrame} for all 36 runs, rows in the same id order."""
    folder = "predictions" if split == "test" else "validation_predictions"
    root = Path(base) / "05_results" / folder
    preds, ref_ids = {}, {}
    for cond in CONDITIONS:
        for setting in SETTINGS:
            for seed in SEEDS:
                df = _read_predictions(root / cond / setting / f"seed_{seed}.jsonl")
                df = df.sort_values("id").reset_index(drop=True)
                # every run of a setting has to be scored on exactly the same examples
                key = (setting, split)
                if key not in ref_ids:
                    ref_ids[key] = df["id"].tolist()
                elif df["id"].tolist() != ref_ids[key]:
                    raise ValueError(f"{cond} {setting} seed {seed}: different {split} ids than the other runs")
                if df["id"].duplicated().any():
                    raise ValueError(f"{cond} {setting} seed {seed}: duplicated ids")
                preds[(cond, setting, seed)] = df
    return preds


# ---------- metrics from scratch (same definitions as sklearn with zero_division=0) ----------

def confusion_matrix(y_true, y_pred, n=NUM_LABELS):
    """rows = true intent, columns = predicted intent"""
    return np.bincount(np.asarray(y_true) * n + np.asarray(y_pred), minlength=n * n).reshape(n, n)


def per_class_scores(cm):
    tp = np.diag(cm).astype(float)
    pred_count = cm.sum(axis=0)
    true_count = cm.sum(axis=1)
    precision = np.divide(tp, pred_count, out=np.zeros_like(tp), where=pred_count > 0)
    recall = np.divide(tp, true_count, out=np.zeros_like(tp), where=true_count > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)
    return precision, recall, f1


def scores_from_cm(cm, rare_ids):
    precision, recall, f1 = per_class_scores(cm)
    return {
        "accuracy": np.trace(cm) / cm.sum(),
        "macro_precision": precision.mean(),
        "macro_recall": recall.mean(),
        "macro_f1": f1.mean(),
        "rare_class_f1": f1[rare_ids].mean(),
        "rare_class_recall": recall[rare_ids].mean(),
        "rare_class_precision": precision[rare_ids].mean(),
    }


def recompute_metrics(preds, rare_ids):
    rows = []
    for (cond, setting, seed), df in preds.items():
        cm = confusion_matrix(df["true_label"], df["predicted_label"])
        rows.append({"condition": cond, "setting": setting, "seed": seed, "n": len(df),
                     **scores_from_cm(cm, rare_ids)})
    return pd.DataFrame(rows)


# ---------- A1: compare with the published numbers ----------

def load_published_test(base):
    metrics = Path(base) / "05_results" / "metrics"
    cols = ["setting", "condition", "seed", "macro_f1", "accuracy", "rare_class_f1", "rare_class_recall"]
    baseline = pd.read_csv(metrics / "baseline_test_results.csv")[cols]
    matched = pd.read_csv(metrics / "matched_test_results.csv")[cols]
    return pd.concat([baseline, matched], ignore_index=True)


def load_published_validation(base):
    """Validation scores the run owners saved in metrics/<condition>/<setting>/seed_<seed>.json"""
    rows = []
    for cond in CONDITIONS:
        for setting in SETTINGS:
            for seed in SEEDS:
                path = Path(base) / "05_results" / "metrics" / cond / setting / f"seed_{seed}.json"
                d = json.loads(path.read_text())
                rows.append({"condition": cond, "setting": setting, "seed": seed,
                             "macro_f1": d["macro_f1"], "accuracy": d["accuracy"],
                             "rare_class_f1": d["rare_macro_f1"], "rare_class_recall": d["rare_macro_recall"]})
    return pd.DataFrame(rows)


def compare_with_published(recomputed, published, tol=TOLERANCE):
    """One row per run with the largest difference; raises if anything is off."""
    metrics = ["macro_f1", "accuracy", "rare_class_f1", "rare_class_recall"]
    merged = recomputed.merge(published, on=["condition", "setting", "seed"], suffixes=("", "_published"),
                              how="outer", validate="one_to_one", indicator=True)
    if (merged["_merge"] != "both").any():
        raise ValueError("Recomputed and published runs don't line up")
    for m in metrics:
        merged[f"{m}_diff"] = (merged[m] - merged[f"{m}_published"]).abs()
    merged["max_abs_diff"] = merged[[f"{m}_diff" for m in metrics]].max(axis=1)
    merged["matches"] = merged["max_abs_diff"] <= tol
    if not merged["matches"].all():
        bad = merged.loc[~merged["matches"], ["condition", "setting", "seed", "max_abs_diff"]]
        raise ValueError(f"Recomputed metrics differ from the published ones:\n{bad}")
    return merged[["setting", "condition", "seed", "max_abs_diff", "matches"]]


def summarize(recomputed):
    """mean and std over the 3 seeds, in percent"""
    cols = ["accuracy", "macro_precision", "macro_recall", "macro_f1",
            "rare_class_precision", "rare_class_recall", "rare_class_f1"]
    out = recomputed.groupby(["setting", "condition"])[cols].agg(["mean", "std"]) * 100
    out.columns = [f"{m}_{s}" for m, s in out.columns]
    return _order(out.reset_index())


def _order(df):
    df["setting"] = pd.Categorical(df["setting"], SETTINGS, ordered=True)
    df["condition"] = pd.Categorical(df["condition"], CONDITIONS, ordered=True)
    return df.sort_values(["setting", "condition"]).reset_index(drop=True)


# ---------- A3: confusion matrices ----------

def summed_confusion(preds, condition, setting):
    """confusion matrix added up over the 3 seeds (so each true intent has 3 x 40 rows)"""
    return sum(confusion_matrix(preds[(condition, setting, s)]["true_label"],
                                preds[(condition, setting, s)]["predicted_label"]) for s in SEEDS)


def top_confusions(preds, setting, conditions=("B1", "F0", "F2"), k=15):
    """The intent pairs that get mixed up most, with counts for each condition side by side."""
    names = load_label_names()
    rare = set(load_rare_ids())
    counts = {c: summed_confusion(preds, c, setting) for c in conditions}
    total = sum(counts.values()).copy()
    np.fill_diagonal(total, 0)
    flat = np.argsort(total, axis=None)[::-1][:k]
    rows = []
    for idx in flat:
        t, p = divmod(int(idx), NUM_LABELS)
        row = {"true_intent": names[t], "predicted_as": names[p],
               "true_is_rare": setting == "imbalanced" and t in rare}
        for c in conditions:
            row[c] = int(counts[c][t, p])
        rows.append(row)
    return pd.DataFrame(rows)


def confusion_long(preds, setting, condition):
    """full 77 x 77 summed matrix as a tidy table (true, predicted, count), only non-zero cells"""
    cm = summed_confusion(preds, condition, setting)
    t, p = np.nonzero(cm)
    names = load_label_names()
    return pd.DataFrame({"setting": setting, "condition": condition,
                         "true_label": t, "predicted_label": p,
                         "true_intent": [names[i] for i in t], "predicted_intent": [names[i] for i in p],
                         "count": cm[t, p]})


# ---------- A4: seed by seed ----------

def per_seed_wins(recomputed, metrics=("macro_f1", "rare_class_f1")):
    """For every seed: difference (in points) of each filter vs B1 and vs F0, plus how many seeds it won."""
    wide = recomputed.pivot_table(index=["setting", "seed"], columns="condition", values=list(metrics))
    rows = []
    for setting in SETTINGS:
        for metric in metrics:
            for cond, ref in [("F0", "B1"), ("F1", "B1"), ("F2", "B1"), ("F1", "F0"), ("F2", "F0"), ("F2", "F1")]:
                diffs = [(wide.loc[(setting, s), (metric, cond)] - wide.loc[(setting, s), (metric, ref)]) * 100
                         for s in SEEDS]
                rows.append({"setting": setting, "metric": metric, "comparison": f"{cond} - {ref}",
                             **{f"seed_{s}": round(d, 2) for s, d in zip(SEEDS, diffs)},
                             "mean": round(float(np.mean(diffs)), 2),
                             "seeds_won": int(sum(d > 0 for d in diffs))})
    return pd.DataFrame(rows)


# ---------- B1, B2: bootstrap ----------

def _bootstrap_scores(df, idx, rare_ids):
    """macro-F1 and rare-class F1 for each bootstrap resample (idx: n_boot x n)"""
    t = df["true_label"].to_numpy()[idx]
    p = df["predicted_label"].to_numpy()[idx]
    n_boot = idx.shape[0]
    codes = (t * NUM_LABELS + p) + (np.arange(n_boot)[:, None] * NUM_LABELS * NUM_LABELS)
    cms = np.bincount(codes.ravel(), minlength=n_boot * NUM_LABELS * NUM_LABELS)
    cms = cms.reshape(n_boot, NUM_LABELS, NUM_LABELS)
    tp = np.diagonal(cms, axis1=1, axis2=2).astype(float)
    pc, tc = cms.sum(axis=1), cms.sum(axis=2)
    prec = np.divide(tp, pc, out=np.zeros_like(tp), where=pc > 0)
    rec = np.divide(tp, tc, out=np.zeros_like(tp), where=tc > 0)
    d = prec + rec
    f1 = np.divide(2 * prec * rec, d, out=np.zeros_like(tp), where=d > 0)
    return {"macro_f1": f1.mean(axis=1), "rare_class_f1": f1[:, rare_ids].mean(axis=1)}


def bootstrap(preds, rare_ids, n_boot=N_BOOTSTRAP, seed=BOOTSTRAP_SEED, chunk=250):
    """Resample the test queries with replacement. The same resampled queries are used for every
    condition and seed, so the comparisons are paired. For each resample we average over the 3 seeds,
    which matches how the main results are reported (seed mean)."""
    rng = np.random.default_rng(seed)
    out = {}
    for setting in SETTINGS:
        n = len(preds[("B1", setting, SEEDS[0])])
        idx_all = rng.integers(0, n, size=(n_boot, n))
        for cond in CONDITIONS:
            per_seed = []
            for s in SEEDS:
                parts = [_bootstrap_scores(preds[(cond, setting, s)], idx_all[i:i + chunk], rare_ids)
                         for i in range(0, n_boot, chunk)]
                per_seed.append({m: np.concatenate([p[m] for p in parts]) for m in parts[0]})
            out[(cond, setting)] = {m: np.mean([ps[m] for ps in per_seed], axis=0) for m in per_seed[0]}
    return out


def bootstrap_intervals(boot, recomputed):
    """95% interval for each condition's seed-mean score.

    Macro-F1 on a resample comes out a bit lower than on the real test set (repeated queries
    leave some intents with fewer distinct examples), so the plain percentile interval sits
    below the real score. We shift the interval by that offset so it is centred on the real score.
    """
    point = recomputed.groupby(["setting", "condition"])[["macro_f1", "rare_class_f1"]].mean()
    rows = []
    for (cond, setting), d in boot.items():
        for m, vals in d.items():
            p = point.loc[(setting, cond), m]
            offset = vals.mean() - p
            rows.append({"setting": setting, "condition": cond, "metric": m,
                         "mean": p * 100,
                         "ci_low": (np.percentile(vals, 2.5) - offset) * 100,
                         "ci_high": (np.percentile(vals, 97.5) - offset) * 100,
                         "bootstrap_offset": offset * 100})
    return _order(pd.DataFrame(rows)).sort_values(["metric", "setting", "condition"]).reset_index(drop=True)


def paired_differences(boot, recomputed, pairs=PAIRS):
    """Difference in points with a 95% interval. 'share_positive' is the share of resamples where
    the first condition is ahead; this is only about test-set sampling, not about training randomness."""
    point = recomputed.groupby(["setting", "condition"])[["macro_f1", "rare_class_f1"]].mean()
    rows = []
    for setting in SETTINGS:
        for m in ["macro_f1", "rare_class_f1"]:
            for cond, ref in pairs:
                diff = (boot[(cond, setting)][m] - boot[(ref, setting)][m]) * 100
                rows.append({"setting": setting, "metric": m, "comparison": f"{cond} - {ref}",
                             "difference": (point.loc[(setting, cond), m] - point.loc[(setting, ref), m]) * 100,
                             "ci_low": np.percentile(diff, 2.5), "ci_high": np.percentile(diff, 97.5),
                             "share_positive": float((diff > 0).mean()),
                             "ci_excludes_zero": bool(np.percentile(diff, 2.5) > 0 or np.percentile(diff, 97.5) < 0)})
    return pd.DataFrame(rows)


# ---------- B3: choose the best filter on validation ----------

def validation_selection(val_recomputed, test_recomputed, metric="macro_f1"):
    """Plan: 'Select the best filtering strategy using validation performance, not test performance.'
    For each setting we pick the filter with the highest mean validation score, then report its test score."""
    val = val_recomputed.groupby(["setting", "condition"])[metric].mean() * 100
    test = test_recomputed.groupby(["setting", "condition"])[metric].mean() * 100
    rows = []
    for setting in SETTINGS:
        best_val = max(FILTERS, key=lambda c: val.loc[(setting, c)])
        best_test = max(FILTERS, key=lambda c: test.loc[(setting, c)])
        for c in FILTERS:
            rows.append({"setting": setting, "metric": metric, "filter": c,
                         "validation_mean": val.loc[(setting, c)], "test_mean": test.loc[(setting, c)],
                         "chosen_on_validation": c == best_val, "best_on_test": c == best_test})
    return pd.DataFrame(rows)


# ---------- figure: rare-intent confusion matrix, B1 vs F2 ----------

def rare_confusion_table(preds, condition, setting="imbalanced"):
    """Rows: the 15 rare intents. Columns: the same 15 + 'other' (predicted as any non-rare intent).
    Values are the share (%) of that intent's test queries, over all 3 seeds (3 x 40 = 120 per row)."""
    rare = load_rare_ids()
    cm = summed_confusion(preds, condition, setting)
    sub = cm[np.ix_(rare, rare)].astype(float)
    other = cm[rare].sum(axis=1) - sub.sum(axis=1)
    table = np.column_stack([sub, other])
    return table / cm[rare].sum(axis=1, keepdims=True) * 100


def plot_rare_confusion(preds, out_dir, setting="imbalanced", conditions=("B1", "F2")):
    """Side-by-side heatmaps of where the rare intents' test queries end up."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    names = load_label_names()
    rare = load_rare_ids()
    labels = [names[i].replace("_", " ") for i in rare]
    cols = labels + ["other (non-rare)"]
    cmap = LinearSegmentedColormap.from_list("f2", ["#FFFFFF", "#840029"])

    fig, axes = plt.subplots(1, len(conditions), figsize=(17, 8.2), sharey=True,
                             gridspec_kw={"wspace": 0.06})
    for ax, cond in zip(axes, conditions):
        t = rare_confusion_table(preds, cond, setting)
        im = ax.imshow(t, cmap=cmap, vmin=0, vmax=100, aspect="auto")
        for r in range(t.shape[0]):
            for c in range(t.shape[1]):
                if t[r, c] >= 3:
                    ax.text(c, r, f"{t[r, c]:.0f}", ha="center", va="center", fontsize=7.5,
                            color="white" if t[r, c] > 55 else "#222222")
        diag = np.trace(t[:, :len(rare)]) / len(rare)
        ax.set_title(f"{cond}  (correct on average: {diag:.1f}%)", fontsize=12, loc="left")
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels(cols, rotation=60, ha="right", fontsize=8)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=8.5)
        ax.tick_params(length=0)
        ax.axvline(len(rare) - 0.5, color="#888888", lw=0.8)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xlabel("predicted intent", fontsize=10)
    axes[0].set_ylabel("true intent (rare)", fontsize=10)
    cbar = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.01)
    cbar.set_label("% of that intent's test queries (3 seeds x 40)", fontsize=9)
    cbar.outline.set_visible(False)
    fig.suptitle("Where do the 15 rare intents end up? Imbalanced setting, summed over 3 seeds",
                 x=0.06, ha="left", fontsize=13)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"fig_rare_confusion_{'_vs_'.join(c.lower() for c in conditions)}"
    fig.savefig(out_dir / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)
    return out_dir / f"{name}.png"
