"""Checks that the report figures are drawn from the per-seed table (no Drive needed)."""

import pandas as pd

from src import report_figures as rf


def test_filter_effect_figure_from_table(tmp_path):
    rows = []
    for setting in rf.SETTINGS:
        for comp in ["F1 - F0", "F2 - F0", "F0 - B1"]:
            rows.append({"setting": setting, "metric": "macro_f1", "comparison": comp,
                         "seed_42": 0.5, "seed_123": -0.5, "seed_456": 0.1, "mean": 0.03, "seeds_won": 2})
    csv = tmp_path / "per_seed.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    png = rf.plot_filter_effect_vs_f0(csv, tmp_path)
    assert png.exists() and png.with_suffix(".pdf").exists()


def test_design_diagram(tmp_path):
    png = rf.plot_design_diagram(tmp_path)
    assert png.exists() and png.with_suffix(".pdf").exists()
