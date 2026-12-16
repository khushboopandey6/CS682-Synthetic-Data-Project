"""Small checks for src/extended_evaluation.py using made-up predictions (no Drive needed)."""

import numpy as np
import pandas as pd
import pytest

from src import extended_evaluation as ee


def test_scores_match_hand_calculation():
    # 3 classes, worked out by hand:
    # class 0: tp=2 fp=1 fn=0 -> p=2/3 r=1   f1=0.8
    # class 1: tp=1 fp=0 fn=1 -> p=1   r=0.5 f1=2/3
    # class 2: tp=1 fp=0 fn=0 -> p=1   r=1   f1=1
    y_true = [0, 0, 1, 1, 2]
    y_pred = [0, 0, 0, 1, 2]
    cm = ee.confusion_matrix(y_true, y_pred, n=3)
    s = ee.scores_from_cm(cm, rare_ids=[1, 2])
    assert s["accuracy"] == pytest.approx(0.8)
    assert s["macro_f1"] == pytest.approx((0.8 + 2 / 3 + 1) / 3)
    assert s["macro_precision"] == pytest.approx((2 / 3 + 1 + 1) / 3)
    assert s["rare_class_f1"] == pytest.approx((2 / 3 + 1) / 2)
    assert s["rare_class_recall"] == pytest.approx(0.75)


def test_class_never_predicted_counts_as_zero():
    cm = ee.confusion_matrix([0, 1], [0, 0], n=2)
    precision, recall, f1 = ee.per_class_scores(cm)
    assert precision[1] == 0 and recall[1] == 0 and f1[1] == 0


def test_mismatch_with_published_is_caught():
    ours = pd.DataFrame([{"condition": "B1", "setting": "imbalanced", "seed": 42,
                          "macro_f1": 0.80, "accuracy": 0.8, "rare_class_f1": 0.7, "rare_class_recall": 0.6}])
    published = ours.copy()
    assert ee.compare_with_published(ours, published)["matches"].all()
    published["macro_f1"] = 0.81
    with pytest.raises(ValueError):
        ee.compare_with_published(ours, published)


def test_bootstrap_on_perfect_predictions():
    df = pd.DataFrame({"true_label": np.arange(10) % 5, "predicted_label": np.arange(10) % 5})
    idx = np.random.default_rng(0).integers(0, 10, size=(20, 10))
    out = ee._bootstrap_scores(df, idx, rare_ids=[0, 1])
    # every class that shows up is predicted right; a class missing from a resample scores 0
    assert out["macro_f1"].shape == (20,)
    assert (out["macro_f1"] <= 1).all() and (out["macro_f1"] >= 0).all()


def test_validation_selection_uses_validation_not_test():
    rows_val, rows_test = [], []
    for setting in ee.SETTINGS:
        for cond, v, t in [("F0", 0.80, 0.90), ("F1", 0.85, 0.70), ("F2", 0.82, 0.80)]:
            for seed in ee.SEEDS:
                rows_val.append({"setting": setting, "condition": cond, "seed": seed, "macro_f1": v})
                rows_test.append({"setting": setting, "condition": cond, "seed": seed, "macro_f1": t})
    sel = ee.validation_selection(pd.DataFrame(rows_val), pd.DataFrame(rows_test))
    chosen = sel[sel.chosen_on_validation]
    assert set(chosen["filter"]) == {"F1"}        # best on validation
    assert set(sel[sel.best_on_test]["filter"]) == {"F0"}  # even though F0 is best on test


def test_rare_confusion_rows_add_up_to_100():
    rare = ee.load_rare_ids()
    labels = np.repeat(np.arange(ee.NUM_LABELS), 2)
    wrong = labels.copy()
    wrong[::2] = 0  # half of every intent's queries predicted as intent 0
    preds = {("F2", "imbalanced", s): pd.DataFrame({"true_label": labels, "predicted_label": wrong})
             for s in ee.SEEDS}
    table = ee.rare_confusion_table(preds, "F2")
    assert table.shape == (len(rare), len(rare) + 1)
    assert np.allclose(table.sum(axis=1), 100)
    # intent 0 is not rare, so the wrong half lands in the "other" column
    assert np.allclose(table[:, -1], 50)
