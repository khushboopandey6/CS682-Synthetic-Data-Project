"""Module E: human audit of the generated queries.

Two parts:
1. build the blind audit sample (which queries people will label), and
2. analyse the labels once everyone fills in their sheet.

Only READS the filtering decisions and the pilot pool, nothing in Drive is changed.
"""

import json
import random
from pathlib import Path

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
