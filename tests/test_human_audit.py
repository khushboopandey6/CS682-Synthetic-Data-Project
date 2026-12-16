"""Checks for the analysis part of src/human_audit.py on a small made-up audit (no Drive needed)."""

import pandas as pd
import pytest

from src import human_audit as ha


def _key():
    rows = []
    groups = ["f2_accepted"] * 4 + ["f2_rejected_disagree"] * 4 + ["f2_rejected_low_conf"] * 2 + ["f1_rejected_duplicate"] * 2
    for i, g in enumerate(groups):
        rows.append({"audit_id": f"A{i:03d}", "text": f"query {i}", "intent": "card_arrival", "label": 11,
                     "setting": "imbalanced", "group": g, "is_rare_intent": i % 2 == 0,
                     "f2_predicted_intent": "card_delivery_estimate", "assigned_to": "ALL" if i < 2 else ha.ANNOTATORS[i % 5]})
    return pd.DataFrame(rows)


def _labels(key, answer_for):
    rows = []
    for person in ha.ANNOTATORS:
        mine = key[(key.assigned_to == person) | (key.assigned_to == "ALL")]
        for _, r in mine.iterrows():
            rows.append({"audit_id": r.audit_id, "annotator": person, "label_correct": answer_for(r, person),
                         "better_intent": "card_delivery_estimate" if answer_for(r, person) == "no" else "", "notes": ""})
    return pd.DataFrame(rows)


def test_perfect_agreement_gives_kappa_1():
    key = _key()
    labels = _labels(key, lambda r, p: "yes" if r.audit_id == "A000" else "no")
    a = ha.agreement_on_shared(labels)
    assert a["n_queries"] == 2 and a["pairwise_agreement"] == pytest.approx(1.0)
    assert a["fleiss_kappa"] == pytest.approx(1.0)


def test_majority_vote_and_tie_goes_to_unsure():
    key = _key()
    labels = _labels(key, lambda r, p: "yes")
    # A000: 3 yes / 2 no -> yes ; A001: 2 yes / 2 no / 1 unsure -> tie -> unsure
    labels.loc[(labels.audit_id == "A000") & labels.annotator.isin(ha.ANNOTATORS[:2]), "label_correct"] = "no"
    labels.loc[(labels.audit_id == "A001") & labels.annotator.isin(ha.ANNOTATORS[:2]), "label_correct"] = "no"
    labels.loc[(labels.audit_id == "A001") & (labels.annotator == ha.ANNOTATORS[2]), "label_correct"] = "unsure"
    final = ha.final_labels(labels, key).set_index("audit_id")
    assert final.loc["A000", "human_label"] == "yes"
    assert final.loc["A001", "human_label"] == "unsure"


def test_correctness_and_reweighting():
    key = _key()
    labels = _labels(key, lambda r, p: "yes" if r.group in ("f2_accepted", "f1_rejected_duplicate") else "no")
    final = ha.final_labels(labels, key)
    acc = ha.correctness_by_group(final).set_index("group")
    assert acc.loc["f2_accepted", "correct_rate"] == 1.0
    assert acc.loc["f2_rejected_disagree", "correct_rate"] == 0.0
    shares = pd.DataFrame({"setting": "imbalanced",
                           "group": ["f2_accepted", "f2_rejected_disagree", "f2_rejected_low_conf", "f1_rejected_duplicate"],
                           "pool_count": [50, 30, 10, 10]})
    q = ha.filter_quality(final, shares[shares.setting == "imbalanced"].assign()).set_index("setting")
    # raw pool = 50% kept (all correct) + 10% duplicates (correct) = 60% correct
    assert q.loc["imbalanced", "raw_pool_label_accuracy"] == pytest.approx(0.6)
    assert q.loc["imbalanced", "f2_precision"] == 1.0
    assert q.loc["imbalanced", "f2_rejections_that_were_correct"] == 0.0
    t = ha.teacher_vs_human(final)
    assert t["share_same"] == 1.0


def test_wilson_interval():
    lo, hi = ha.wilson(8, 10)
    assert 0.49 < lo < 0.5 and 0.94 < hi < 0.95


def test_sheet_with_missing_label_is_rejected(tmp_path):
    key = _key()
    labels = _labels(key, lambda r, p: "yes")
    for person in ha.ANNOTATORS:
        mine = labels[labels.annotator == person].merge(key[["audit_id", "text", "intent"]], on="audit_id")
        mine[["audit_id", "text", "intent", "label_correct", "better_intent", "notes"]].to_csv(
            tmp_path / f"audit_sheet_{person} - audit_sheet_{person}.csv", index=False)
    assert len(ha.load_completed_sheets(tmp_path, key)) == len(labels)
    f = tmp_path / f"audit_sheet_{ha.ANNOTATORS[0]} - audit_sheet_{ha.ANNOTATORS[0]}.csv"
    df = pd.read_csv(f, dtype=str)
    df.loc[0, "label_correct"] = ""
    df.to_csv(f, index=False)
    with pytest.raises(ValueError):
        ha.load_completed_sheets(tmp_path, key)
