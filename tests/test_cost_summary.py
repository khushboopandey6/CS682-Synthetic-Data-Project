"""Small checks for src/cost_summary.py using made-up logs (no Drive needed)."""

import math

import pandas as pd

from src import cost_summary as cs


def _train_times():
    rows = []
    for setting in cs.SETTINGS:
        for cond in cs.CONDITIONS:
            if setting == "low_resource" and cond == "B2":
                continue  # reused B1, no own fits (like the real logs)
            hw = "Tesla T4" if cond in cs.FILTERS else "Apple M5"
            for seed in [42, 123, 456]:
                rows.append({"condition": cond, "setting": setting, "seed": seed,
                             "hardware": hw, "wall_seconds": 600.0, "epochs": 10})
    df = pd.DataFrame(rows)
    # one slow CPU run that has to be left out of the F0 average
    df.loc[(df.condition == "F0") & (df.setting == "low_resource") & (df.seed == 42),
           ["hardware", "wall_seconds"]] = ["x86_64", 5000.0]
    return df


def _gen_times():
    return pd.DataFrame({"wall_seconds": [3600.0, 3600.0, 100.0], "log_complete": [True, True, False]})


def _filter_times():
    return pd.DataFrame([{"setting": s, "seed": 42, "F0_seconds": 0.0, "F1_seconds": 30.0, "F2_seconds": 120.0}
                         for s in cs.SETTINGS])


def _acceptance(f2_accepted=2000):
    rows = []
    for s in cs.SETTINGS:
        for f, a in [("F0", 4000), ("F1", 3900), ("F2", f2_accepted)]:
            rows.append({"setting": s, "seed": 42, "filter": f, "accepted_count": a,
                         "matched_count": 1000, "acceptance_rate": a / 4000, "f2_threshold": 0.5})
    return pd.DataFrame(rows)


def test_training_cost_uses_t4_runs_and_b2_falls_back_to_b1():
    t = cs.training_cost(_train_times(), rate=1.0).set_index(["setting", "condition"])
    f0 = t.loc[("low_resource", "F0")]
    assert f0.n_runs_used == 2 and math.isclose(f0.train_minutes, 10.0)   # slow CPU run left out
    assert "same fits as B1" in t.loc[("low_resource", "B2"), "note"]
    assert "approximate" in t.loc[("imbalanced", "B1"), "priced_hardware"]


def test_pipeline_cost_and_b1_setup():
    p = cs.pipeline_cost(_gen_times(), _filter_times(), _train_times(), _acceptance(), rate=1.0)
    f2 = p[(p.setting == "imbalanced") & (p.condition == "F2")].iloc[0]
    # 1 GPU hour of generation ($1) + a 10 minute fit; B1 setup adds another 10 minutes
    assert math.isclose(f2.total_cost_usd, 1 + 10 / 60)
    assert math.isclose(f2.total_cost_with_b1_setup_usd, 1 + 20 / 60)
    # whole pool cost divided by accepted queries (rejected ones still cost money)
    assert math.isclose(f2.usd_per_1k_accepted, 1 / 2000 * 1000)
    b1 = p[(p.setting == "imbalanced") & (p.condition == "B1")].iloc[0]
    assert b1.generation_cost_usd == 0 and b1.b1_teacher_cost_usd == 0


def test_zero_accepted_is_undefined_not_zero():
    p = cs.pipeline_cost(_gen_times(), _filter_times(), _train_times(), _acceptance(f2_accepted=0), rate=1.0)
    assert p[p.condition == "F2"].usd_per_1k_accepted.isna().all()
