"""Small checks for src/diversity.py on made-up sentences (no Drive or model download needed)."""

import json

import numpy as np
import pandas as pd
import pytest

from src import diversity as dv


def test_tokenize_lowercases_and_keeps_contractions():
    assert dv.tokenize("Why ISN'T my card working?") == ["why", "isn't", "my", "card", "working"]


def test_distinct_n():
    # words: a b a b -> 2 unique / 4 ; pairs: ab ba ab -> 2 unique / 3
    assert dv.distinct_n(["a b a b"], 1) == pytest.approx(0.5)
    assert dv.distinct_n(["a b a b"], 2) == pytest.approx(2 / 3)


def test_self_bleu_identical_vs_different():
    same = ["how do i activate my new card"] * 3
    different = ["how do i activate my new card", "where is my refund", "atm took my cash"]
    assert dv.self_bleu(same) == pytest.approx(1.0)
    assert dv.self_bleu(different) < 0.2
    assert np.isnan(dv.self_bleu(["only one"]))


def test_embedding_spread():
    assert dv.embedding_spread(np.eye(3)) == pytest.approx(1.0)        # orthogonal -> distance 1
    assert dv.embedding_spread(np.ones((4, 5))) == pytest.approx(0.0)  # identical -> distance 0


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows))


def test_load_corpora_checks_matched_counts(tmp_path, monkeypatch):
    monkeypatch.setattr(dv, "SETTINGS", ["low_resource"])
    monkeypatch.setattr(dv, "SEEDS", [42])
    rows = [{"text": "a b c", "label": 0}, {"text": "d e f", "label": 1}]
    _write(tmp_path / "01_data" / "low_resource" / "seed_42.jsonl", rows)
    for f in dv.FILTERS:
        _write(tmp_path / "03_filtered_data" / "matched" / f / "low_resource" / "seed_42.jsonl", rows)
    assert len(dv.load_corpora(tmp_path)) == 4
    _write(tmp_path / "03_filtered_data" / "matched" / "F2" / "low_resource" / "seed_42.jsonl", rows[:1])
    with pytest.raises(ValueError):
        dv.load_corpora(tmp_path)


def test_filter_effect_direction_for_self_bleu():
    rows = []
    for s in dv.SEEDS:
        for src, sb in [("F0", 0.20), ("F1", 0.18), ("F2", 0.25)]:
            rows.append({"source": src, "setting": "low_resource", "seed": s,
                         "distinct_1": 0.5, "distinct_2": 0.8, "distinct_1_corpus": 0.1,
                         "distinct_2_corpus": 0.4, "self_bleu": sb, "avg_words": 10})
    df = pd.DataFrame(rows)
    df = pd.concat([df, df.assign(setting="imbalanced")])
    eff = dv.filter_effect(df)
    sb = eff[(eff.metric == "self_bleu") & (eff.setting == "low_resource")].set_index("comparison")
    assert sb.loc["F2 - F0", "seeds_more_diverse_than_F0"] == 0   # higher self-BLEU = less diverse
    assert sb.loc["F1 - F0", "seeds_more_diverse_than_F0"] == 3


def test_plot_diversity_writes_png_and_svg(tmp_path):
    rows = []
    for setting in dv.SETTINGS:
        for i, src in enumerate(["real", "F0", "F1", "F2"]):
            rows.append({"setting": setting, "source": src,
                         "distinct_2_mean": 0.8 + i / 100, "distinct_2_std": 0.01,
                         "self_bleu_mean": 0.2 - i / 100, "self_bleu_std": 0.01})
    path = dv.plot_diversity(pd.DataFrame(rows), tmp_path)   # no embedding columns: 2 panels only
    assert path.exists() and path.with_suffix(".svg").exists()
