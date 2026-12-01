"""Small checks for src/evaluation.py using made-up numbers (no Drive needed)."""

import pandas as pd

from src import evaluation as ev


def _fake_results():
    rows = []
    for setting in ev.SETTINGS:
        for cond in ev.CONDITIONS:
            for seed, score in zip(ev.SEEDS, [0.80, 0.82, 0.84]):
                rows.append({"setting": setting, "condition": cond, "seed": seed,
                             "macro_f1": score + (0.01 if cond == "F2" else 0), "accuracy": score,
                             "rare_class_f1": score, "rare_class_recall": score,
                             "real_count": 770, "synthetic_count": 0})
    return pd.DataFrame(rows)


def test_summary_mean_and_std():
    summary = ev.summarize_results(_fake_results())
    b1 = summary[(summary.setting == "low_resource") & (summary.condition == "B1")].iloc[0]
    assert round(b1.macro_f1_mean, 6) == 82.0
    assert round(b1.macro_f1_std, 6) == 2.0  # sample std of 80, 82, 84
    assert (summary.n_seeds == 3).all()


def test_gain_over_b1():
    gains = ev.gain_over_b1(ev.summarize_results(_fake_results()))
    f2 = gains[(gains.setting == "imbalanced") & (gains.condition == "F2")].iloc[0]
    assert round(f2.macro_f1_gain_pts, 6) == 1.0
    assert (gains[gains.condition == "B1"].macro_f1_gain_pts == 0).all()


def test_cost_skips_incomplete_log():
    gen = pd.DataFrame({"wall_seconds": [3600.0, 3600.0, 100.0]})
    gen["log_complete"] = gen.wall_seconds > 0.25 * gen.wall_seconds.median()
    acc = pd.DataFrame({"setting": ["low_resource"], "filter": ["F2"], "accepted_count": [2000]})
    cost = ev.cost_per_1k_accepted(gen, acc, rate=1.0)
    assert round(cost.usd_per_1k_accepted.iloc[0], 6) == 0.5  # 1 hour x $1 / 2000 x 1000
