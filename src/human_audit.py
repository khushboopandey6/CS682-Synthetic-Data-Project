"""Module E: human audit of the generated queries.

Two parts:
1. build the blind audit sample (which queries people will label), and
2. analyse the labels once everyone fills in their sheet.

Only READS the filtering decisions and the pilot pool, nothing in Drive is changed.
"""

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

from src.project_config import PROJECT_ROOT

SETTINGS = ["low_resource", "imbalanced"]
SEEDS = [42, 123, 456]
ANNOTATORS = ["Khushboo", "Manikanta", "Danush", "Gnaneswarudu", "Rufina"]
AUDIT_SEED = 682

# How many queries we take from each group, per setting (so x2 for the whole sample).
# F2 is the filter we care most about, so most of the sample is its accepted/rejected queries.
GROUP_SIZES = {
    "f2_accepted": 35,
    "f2_rejected_disagree": 35,      # teacher predicted a different intent
    "f2_rejected_low_conf": 15,      # teacher agreed but was not confident enough
    "f1_rejected_duplicate": 10,     # exact or near duplicate of another query
}
N_PILOT = 10          # extra queries from the generation pilot (its label check was still pending)
N_SHARED = 10         # labelled by all five people so we can check agreement
VALID_ANSWERS = {"yes", "no", "unsure"}


def load_label_names():
    data = json.loads((PROJECT_ROOT / "configs" / "label_mapping.json").read_text())
    return {int(k): v for k, v in data.items()}


def load_rare_ids():
    data = json.loads((PROJECT_ROOT / "configs" / "rare_classes.json").read_text())
    return set(data["rare_class_ids"])


def _read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_audit_pool(base):
    """One row per generated query with both its F1 and F2 decision."""
    decisions = Path(base) / "03_filtered_data" / "filtering_decisions"
    frames = []
    for setting in SETTINGS:
        for seed in SEEDS:
            f1 = pd.DataFrame(_read_jsonl(decisions / "F1" / setting / f"seed_{seed}.jsonl"))
            f2 = pd.DataFrame(_read_jsonl(decisions / "F2" / setting / f"seed_{seed}.jsonl"))
            f1 = f1[["id", "text", "label", "setting", "seed", "accepted", "rejection_reason"]]
            f1 = f1.rename(columns={"accepted": "f1_accepted", "rejection_reason": "f1_reason"})
            f2 = f2[["id", "accepted", "rejection_reason", "predicted_label", "confidence"]]
            f2 = f2.rename(columns={"accepted": "f2_accepted", "rejection_reason": "f2_reason",
                                    "predicted_label": "f2_predicted_label",
                                    "confidence": "f2_confidence"})
            merged = f1.merge(f2, on="id", how="inner", validate="one_to_one")
            if len(merged) != len(f1):
                raise ValueError(f"F1 and F2 ids do not line up for {setting} seed {seed}")
            frames.append(merged)
    pool = pd.concat(frames, ignore_index=True)

    # every query goes in exactly one group. Duplicates are checked first, so a query F1
    # dropped counts as a duplicate even if F2 would have kept it.
    pool["group"] = None
    pool.loc[~pool["f1_accepted"], "group"] = "f1_rejected_duplicate"
    rest = pool["group"].isna()
    pool.loc[rest & pool["f2_accepted"], "group"] = "f2_accepted"
    pool.loc[rest & (pool["f2_reason"] == "label_disagreement"), "group"] = "f2_rejected_disagree"
    pool.loc[rest & (pool["f2_reason"] == "below_confidence_threshold"), "group"] = "f2_rejected_low_conf"
    return pool


def _spread_sample(df, n, rng, max_per_intent=2):
    """Random sample that tries not to take more than 2 queries from the same intent."""
    rows = df.sample(frac=1.0, random_state=rng.randint(0, 10**6))
    picked, per_intent = [], {}
    for idx, label in zip(rows.index, rows["label"]):
        if per_intent.get(label, 0) < max_per_intent:
            picked.append(idx)
            per_intent[label] = per_intent.get(label, 0) + 1
        if len(picked) == n:
            break
    if len(picked) < n:  # small group, just fill up from what is left
        leftover = [i for i in rows.index if i not in set(picked)]
        picked += leftover[: n - len(picked)]
    return df.loc[picked]


def build_audit_sample(base, seed=AUDIT_SEED):
    """Returns (key, sheets).

    key    -> every sampled query with its hidden filter decisions (do NOT share this)
    sheets -> {name: blind sheet} with only the text and the intent it was generated for
    """
    rng = random.Random(seed)
    pool = load_audit_pool(base)
    parts = []
    for setting in SETTINGS:
        for group, n in GROUP_SIZES.items():
            subset = pool[(pool["setting"] == setting) & (pool["group"] == group)]
            parts.append(_spread_sample(subset, n, rng))

    pilot = pd.DataFrame(_read_jsonl(Path(base) / "02_synthetic_raw" / "pilot" / "pilot_pool.jsonl"))
    pilot = pilot.sample(n=N_PILOT, random_state=seed)[["id", "text", "label", "setting", "seed"]]
    pilot["group"] = "pilot"
    parts.append(pilot)

    key = pd.concat(parts, ignore_index=True)
    names = load_label_names()
    rare = load_rare_ids()
    key["intent"] = key["label"].map(names)
    key["is_rare_intent"] = key["label"].isin(rare) & (key["setting"] == "imbalanced")
    key["f2_predicted_intent"] = key["f2_predicted_label"].map(names)

    # shuffle so nobody can guess the group from the order, then give short ids
    key = key.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    key.insert(0, "audit_id", [f"A{i + 1:03d}" for i in range(len(key))])

    # split: 10 shared queries for everyone, the rest dealt out evenly
    shared_ids = key["audit_id"].iloc[:N_SHARED].tolist()
    own = key["audit_id"].iloc[N_SHARED:].tolist()
    key["assigned_to"] = "ALL"
    for i, audit_id in enumerate(own):
        key.loc[key["audit_id"] == audit_id, "assigned_to"] = ANNOTATORS[i % len(ANNOTATORS)]

    sheets = {}
    for person in ANNOTATORS:
        mine = key[(key["assigned_to"] == person) | key["audit_id"].isin(shared_ids)]
        sheet = mine[["audit_id", "text", "intent"]].copy()
        sheet["label_correct"] = ""   # yes / no / unsure
        sheet["better_intent"] = ""   # only if "no" and another intent clearly fits
        sheet["notes"] = ""
        sheets[person] = sheet.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return key, sheets


def save_audit_sample(base, key, sheets):
    out = Path(base) / "05_results" / "human_audit"
    (out / "sheets").mkdir(parents=True, exist_ok=True)
    key.to_csv(out / "audit_key_HIDDEN.csv", index=False)
    for person, sheet in sheets.items():
        sheet.to_csv(out / "sheets" / f"audit_sheet_{person}.csv", index=False)
    return out


# ======================= part 2: analysis of the finished sheets =======================

GROUP_ORDER = ["f2_accepted", "f2_rejected_disagree", "f2_rejected_low_conf", "f1_rejected_duplicate", "pilot"]
GROUP_NAMES = {"f2_accepted": "kept by F2",
               "f2_rejected_disagree": "F2 rejected: teacher predicted another intent",
               "f2_rejected_low_conf": "F2 rejected: teacher not confident",
               "f1_rejected_duplicate": "F1 rejected: duplicate",
               "pilot": "generation pilot"}


def load_completed_sheets(folder, key):
    """Reads the 5 filled-in sheets (CSV downloads of the Google Sheets). File names only need to
    contain the person's name, e.g. 'audit_sheet_Danush - audit_sheet_Danush.csv' is fine.
    Checks that each person labelled exactly their assigned queries with yes / no / unsure."""
    folder = Path(folder)
    shared = set(key.loc[key["assigned_to"] == "ALL", "audit_id"])
    frames = []
    for person in ANNOTATORS:
        matches = sorted(p for p in folder.glob("*.csv") if person.lower() in p.name.lower())
        if len(matches) != 1:
            raise ValueError(f"Expected one CSV for {person} in {folder}, found {len(matches)}")
        df = pd.read_csv(matches[0], dtype=str).fillna("")
        df["label_correct"] = df["label_correct"].str.strip().str.lower()
        expected = set(key.loc[key["assigned_to"] == person, "audit_id"]) | shared
        if set(df["audit_id"]) != expected:
            raise ValueError(f"{person}'s sheet does not have exactly their {len(expected)} audit ids")
        bad = df[~df["label_correct"].isin(VALID_ANSWERS)]
        if len(bad):
            raise ValueError(f"{person}: {len(bad)} rows without yes/no/unsure, e.g. {bad['audit_id'].tolist()[:5]}")
        # the sheet's text/intent columns must not have been edited
        ref = key.set_index("audit_id").loc[df["audit_id"], ["text", "intent"]]
        for col in ["text", "intent"]:
            changed = df[col].str.strip().to_numpy() != ref[col].astype(str).str.strip().to_numpy()
            if changed.any():
                raise ValueError(f"{person}: {col} column was changed in {int(changed.sum())} rows")
        df["annotator"] = person
        frames.append(df[["audit_id", "annotator", "label_correct", "better_intent", "notes"]])
    return pd.concat(frames, ignore_index=True)


def agreement_on_shared(labels):
    """The 10 queries everyone labelled: raw agreement between every pair of people and Fleiss' kappa."""
    counts = labels.groupby("audit_id")["annotator"].nunique()
    shared = labels[labels["audit_id"].isin(counts[counts == len(ANNOTATORS)].index)]
    table = pd.crosstab(shared["audit_id"], shared["label_correct"]).reindex(
        columns=sorted(VALID_ANSWERS), fill_value=0)
    n = len(ANNOTATORS)
    # share of agreeing pairs per query, then averaged (this is also the observed agreement in Fleiss)
    p_i = ((table ** 2).sum(axis=1) - n) / (n * (n - 1))
    p_bar = p_i.mean()
    p_j = table.sum(axis=0) / table.values.sum()
    p_e = (p_j ** 2).sum()
    kappa = (p_bar - p_e) / (1 - p_e) if p_e < 1 else float("nan")
    unanimous = int((table.max(axis=1) == n).sum())
    return {"n_queries": len(table), "pairwise_agreement": p_bar, "fleiss_kappa": kappa,
            "unanimous_queries": unanimous, "per_query": table}


def final_labels(labels, key):
    """One label per query: the person's own label, or the majority vote for the 10 shared ones
    (ties go to 'unsure')."""
    def vote(s):
        c = s.value_counts()
        return c.index[0] if (len(c) == 1 or c.iloc[0] > c.iloc[1]) else "unsure"
    votes = labels.groupby("audit_id")["label_correct"].agg(vote).rename("human_label")
    better = (labels[labels["better_intent"].str.strip() != ""]
              .groupby("audit_id")["better_intent"].agg(lambda s: s.str.strip().mode().iloc[0]))
    out = key.merge(votes, left_on="audit_id", right_index=True, how="left", validate="one_to_one")
    out["better_intent"] = out["audit_id"].map(better).fillna("")
    if out["human_label"].isna().any():
        raise ValueError("Some audit ids have no label")
    return out


def check_better_intents(labels):
    """Lists better_intent entries that are not real Banking77 intent names (typos etc.), so they can be
    reported. They are kept as written; only the teacher comparison ignores case and spaces."""
    valid = {v.lower() for v in load_label_names().values()}
    filled = labels[labels["better_intent"].str.strip() != ""].copy()
    filled["valid_intent_name"] = filled["better_intent"].str.strip().str.lower().isin(valid)
    return filled[["audit_id", "annotator", "better_intent", "valid_intent_name"]]


def wilson(k, n, z=1.96):
    """95% Wilson interval for a proportion (works better than +/- for small n)."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def correctness_by_group(final):
    """% of queries whose label people judged correct, per setting and group.
    'correct_rate' leaves 'unsure' out; 'correct_rate_strict' counts unsure as not correct."""
    rows = []
    for (setting, group), g in final.groupby(["setting", "group"]):
        yes, no, unsure = [(g["human_label"] == v).sum() for v in ("yes", "no", "unsure")]
        lo, hi = wilson(yes, yes + no)
        rows.append({"setting": setting, "group": group, "group_name": GROUP_NAMES[group], "n": len(g),
                     "yes": yes, "no": no, "unsure": unsure,
                     "correct_rate": yes / (yes + no) if yes + no else float("nan"),
                     "ci_low": lo, "ci_high": hi, "correct_rate_strict": yes / len(g)})
    out = pd.DataFrame(rows)
    out["group"] = pd.Categorical(out["group"], GROUP_ORDER, ordered=True)
    out["setting"] = pd.Categorical(out["setting"], SETTINGS, ordered=True)
    return out.sort_values(["setting", "group"]).reset_index(drop=True)


def pool_group_shares(base):
    """How big each group is in the real generated pools (all 3 seeds), so the stratified sample can
    be re-weighted to estimate pool-level numbers."""
    pool = load_audit_pool(base)
    return pool.groupby(["setting", "group"]).size().rename("pool_count").reset_index()


def filter_quality(final, shares):
    """Pool-level estimates, re-weighted by group size:
    - label accuracy of the raw pool (what F0 trains on) vs what F2 keeps
    - F2 precision: share of kept queries that are correct
    - F2 'recall': share of all correct queries that F2 kept
    - share of F2's rejections that were actually fine (good queries thrown away)."""
    acc = correctness_by_group(final)
    acc = acc[acc["group"] != "pilot"].astype({"setting": str, "group": str})
    acc = acc.merge(shares, on=["setting", "group"], how="left", validate="one_to_one")
    rows = []
    for setting in [s for s in SETTINGS if s in set(acc["setting"])]:
        a = acc[acc["setting"] == setting].set_index("group")
        w = a["pool_count"] / a["pool_count"].sum()
        raw = float((w * a["correct_rate"]).sum())
        rej = a.loc[["f2_rejected_disagree", "f2_rejected_low_conf"]]
        rej_w = rej["pool_count"] / rej["pool_count"].sum()
        rej_correct = float((rej_w * rej["correct_rate"]).sum())
        kept = a.loc["f2_accepted"]
        # F2 decides on everything F1 kept; duplicates are not part of F2's decision here
        n_kept, n_rej = kept["pool_count"], rej["pool_count"].sum()
        correct_kept = n_kept * kept["correct_rate"]
        correct_rej = (rej["pool_count"] * rej["correct_rate"]).sum()
        rows.append({"setting": setting,
                     "raw_pool_label_accuracy": raw,
                     "f2_kept_label_accuracy": float(kept["correct_rate"]),
                     "f2_rejected_label_accuracy": rej_correct,
                     "f2_precision": float(kept["correct_rate"]),
                     "f2_recall_of_correct_queries": float(correct_kept / (correct_kept + correct_rej)),
                     "f2_rejections_that_were_correct": rej_correct,
                     "duplicates_label_accuracy": float(a.loc["f1_rejected_duplicate", "correct_rate"])})
    return pd.DataFrame(rows)


def teacher_vs_human(final):
    """For queries F2 rejected because B1 predicted another intent and a person marked 'no' with a
    better intent: how often did the person pick the same intent B1 predicted?"""
    d = final[(final["group"] == "f2_rejected_disagree") & (final["human_label"] == "no") & (final["better_intent"] != "")]
    # compare without case/spaces ("Refund_not_showing_up" is spelled with a capital R in Banking77)
    same = (d["better_intent"].str.strip().str.lower() == d["f2_predicted_intent"].astype(str).str.lower()).sum()
    return {"n_with_better_intent": len(d), "same_as_teacher": int(same),
            "share_same": same / len(d) if len(d) else float("nan")}


def rare_vs_common(final):
    """Imbalanced setting only: label correctness of rare vs non-rare intents, per F2 decision."""
    imb = final[(final["setting"] == "imbalanced") & (final["group"] != "pilot") & (final["human_label"] != "unsure")].copy()
    imb["f2_decision"] = np.where(imb["group"] == "f2_accepted", "kept by F2",
                         np.where(imb["group"].str.startswith("f2_rejected"), "rejected by F2", "F1 duplicate"))
    rows = []
    for (rare, dec), g in imb.groupby(["is_rare_intent", "f2_decision"]):
        k, n = (g["human_label"] == "yes").sum(), len(g)
        lo, hi = wilson(k, n)
        rows.append({"intent_type": "rare" if rare else "non-rare", "f2_decision": dec, "n": n,
                     "correct_rate": k / n, "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


def example_queries(final, per_group=3, seed=AUDIT_SEED):
    """A few labelled examples per group for the report (good and bad ones)."""
    cols = ["setting", "group", "intent", "text", "human_label", "better_intent", "f2_predicted_intent", "f2_confidence"]
    picks = []
    for (group, label), g in final[final["human_label"] != "unsure"].groupby(["group", "human_label"]):
        picks.append(g.sample(n=min(per_group, len(g)), random_state=seed)[cols])
    return pd.concat(picks, ignore_index=True)


def plot_correctness(acc, out_dir):
    """% judged correct per group with 95% Wilson intervals, one panel per setting."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.visualization import COLORS, GRID, SETTING_TITLES, TEXT

    colors = {"f2_accepted": COLORS["F2"], "f2_rejected_disagree": "#C98A9A", "f2_rejected_low_conf": "#E2B8C2",
              "f1_rejected_duplicate": COLORS["F1"], "pilot": "#B5B9BE"}
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharex=True)
    for ax, setting in zip(axes, SETTINGS):
        part = acc[acc["setting"] == setting].reset_index(drop=True)
        ys = np.arange(len(part))[::-1]
        for y, (_, r) in zip(ys, part.iterrows()):
            ax.barh(y, r.correct_rate * 100, color=colors[r.group], height=0.62)
            ax.errorbar(r.correct_rate * 100, y, xerr=[[r.correct_rate * 100 - r.ci_low * 100],
                        [r.ci_high * 100 - r.correct_rate * 100]], fmt="none", ecolor=TEXT, elinewidth=1.2, capsize=3)
            ax.text(2, y, f"{r.correct_rate * 100:.0f}%  (n={r.yes + r.no})", va="center", fontsize=10,
                    color="white" if r.group in ("f2_accepted", "f1_rejected_duplicate") else TEXT)
        ax.set_yticks(ys)
        ax.set_yticklabels([GROUP_NAMES[g] for g in part["group"]], fontsize=10)
        ax.set_xlim(0, 100)
        ax.grid(axis="x", color=GRID)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ax.set_title(SETTING_TITLES[setting], loc="left")
        ax.set_xlabel("queries whose label people judged correct (%)")
    fig.suptitle("Human audit: is the generated query really its intent? (95% intervals, 'unsure' left out)",
                 x=0.01, ha="left", fontsize=13)
    fig.tight_layout()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "fig_human_audit_correctness.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / "fig_human_audit_correctness.svg", bbox_inches="tight")
    plt.close(fig)
    return out_dir / "fig_human_audit_correctness.png"
