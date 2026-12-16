"""Module E: how diverse is the synthetic data, and does filtering make it less diverse?

We compare the matched F0 / F1 / F2 training sets (03_filtered_data/matched). They have exactly the
same number of queries per intent, so the comparison is fair. The real training data for the same
setting/seed is added as a reference (it has slightly different counts per intent, so treat it as a
rough guide only).

Metrics (higher = more diverse, except self-BLEU):
- distinct-1 / distinct-2: unique words (or word pairs) divided by all words (or word pairs)
- self-BLEU: how much each query overlaps with the other queries of the same intent (BLEU-4).
  Higher self-BLEU = more repetitive.
- embedding spread: average cosine distance between the MiniLM embeddings of queries of the same
  intent (same model F1 used). Higher = the queries mean more different things.

Lexical metrics are computed inside each intent and then averaged over intents, so intents with
many queries don't dominate. Only READS files.
"""

import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

FILTERS = ["F0", "F1", "F2"]
SETTINGS = ["low_resource", "imbalanced"]
SEEDS = [42, 123, 456]
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

_WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def tokenize(text):
    return _WORD.findall(text.lower())


def _read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_corpora(base):
    """{(source, setting, seed): DataFrame(text, label)} for real + matched F0/F1/F2."""
    base = Path(base)
    corpora = {}
    for setting in SETTINGS:
        for seed in SEEDS:
            real = pd.DataFrame(_read_jsonl(base / "01_data" / setting / f"seed_{seed}.jsonl"))
            corpora[("real", setting, seed)] = real[["text", "label"]]
            counts = None
            for f in FILTERS:
                df = pd.DataFrame(_read_jsonl(base / "03_filtered_data" / "matched" / f / setting / f"seed_{seed}.jsonl"))
                c = df["label"].value_counts().sort_index()
                # the whole point of matching: same number of queries per intent for F0, F1, F2
                if counts is not None and not c.equals(counts):
                    raise ValueError(f"{f} {setting} seed {seed}: per-intent counts differ from F0")
                counts = c
                corpora[(f, setting, seed)] = df[["text", "label"]]
    return corpora


# ---------- lexical ----------

def ngrams(tokens, n):
    return [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


def distinct_n(texts, n):
    grams = [g for t in texts for g in ngrams(tokenize(t), n)]
    return len(set(grams)) / len(grams) if grams else float("nan")


def sentence_bleu(hypothesis, references, max_n=4):
    """BLEU-4 of one tokenized sentence against a list of tokenized references.
    Uniform weights, brevity penalty, and 'add-epsilon' smoothing for n-gram orders with no match
    (same idea as NLTK's SmoothingFunction().method1, epsilon 0.1)."""
    if not hypothesis or not references:
        return 0.0
    log_p = 0.0
    for n in range(1, max_n + 1):
        hyp = Counter(ngrams(hypothesis, n))
        total = max(1, sum(hyp.values()))   # like NLTK, a too-short sentence counts as 0 matches out of 1
        max_ref = Counter()
        for ref in references:
            for g, c in Counter(ngrams(ref, n)).items():
                max_ref[g] = max(max_ref[g], c)
        clipped = sum(min(c, max_ref[g]) for g, c in hyp.items())
        if n == 1 and clipped == 0:
            return 0.0                       # no word in common at all
        log_p += math.log((clipped if clipped > 0 else 0.1) / total) / max_n
    # brevity penalty uses the reference length closest to the hypothesis length
    hl = len(hypothesis)
    rl = min((abs(len(r) - hl), len(r)) for r in references)[1]
    bp = 1.0 if hl > rl else math.exp(1 - rl / hl)
    return bp * math.exp(log_p)


def self_bleu(texts):
    """mean BLEU of each query against all the other queries (needs at least 2)"""
    toks = [tokenize(t) for t in texts]
    if len(toks) < 2:
        return float("nan")
    return float(np.mean([sentence_bleu(toks[i], toks[:i] + toks[i + 1:]) for i in range(len(toks))]))


# ---------- embeddings ----------

def embedding_spread(vectors):
    """mean pairwise cosine distance (1 - cosine similarity) between rows; needs at least 2 rows"""
    if len(vectors) < 2:
        return float("nan")
    v = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    sims = v @ v.T
    iu = np.triu_indices(len(v), k=1)
    return float(np.mean(1 - sims[iu]))


def load_encoder(device=None):
    """MiniLM, the same embedding model F1 used for near-duplicate filtering."""
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(EMBEDDING_MODEL, device=device)
    return lambda texts: model.encode(list(texts), convert_to_numpy=True, show_progress_bar=False,
                                      batch_size=128)


# ---------- putting it together ----------

def diversity_per_corpus(corpora, encode=None):
    """One row per (source, setting, seed). Per-intent metrics only use intents with >= 2 queries."""
    rows = []
    for (source, setting, seed), df in corpora.items():
        groups = [g["text"].tolist() for _, g in df.groupby("label")]
        groups2 = [g for g in groups if len(g) >= 2]
        row = {"source": source, "setting": setting, "seed": seed, "n_queries": len(df),
               "n_intents": len(groups),
               "distinct_1_corpus": distinct_n(df["text"], 1),
               "distinct_2_corpus": distinct_n(df["text"], 2),
               "distinct_1": float(np.mean([distinct_n(g, 1) for g in groups])),
               "distinct_2": float(np.mean([distinct_n(g, 2) for g in groups])),
               "self_bleu": float(np.mean([self_bleu(g) for g in groups2])),
               "avg_words": float(np.mean([len(tokenize(t)) for t in df["text"]]))}
        if encode is not None:
            vectors = np.asarray(encode(df["text"].tolist()), dtype=np.float32)
            labels = df["label"].to_numpy()
            spreads = [embedding_spread(vectors[labels == lab]) for lab in np.unique(labels)
                       if (labels == lab).sum() >= 2]
            row["embedding_spread"] = float(np.mean(spreads))
        rows.append(row)
    out = pd.DataFrame(rows)
    out["source"] = pd.Categorical(out["source"], ["real"] + FILTERS, ordered=True)
    out["setting"] = pd.Categorical(out["setting"], SETTINGS, ordered=True)
    return out.sort_values(["setting", "source", "seed"]).reset_index(drop=True)


def metric_columns(df):
    cols = ["distinct_1", "distinct_2", "distinct_1_corpus", "distinct_2_corpus", "self_bleu", "avg_words"]
    return cols + (["embedding_spread"] if "embedding_spread" in df.columns else [])


def summarize_diversity(per_corpus):
    """mean and std over the 3 seeds"""
    cols = metric_columns(per_corpus)
    out = per_corpus.groupby(["setting", "source"], observed=True)[cols + ["n_queries"]].agg(["mean", "std"])
    out.columns = [f"{m}_{s}" for m, s in out.columns]
    return out.reset_index()


def filter_effect(per_corpus):
    """Does filtering reduce diversity? Difference vs F0 for every seed (F1 - F0, F2 - F0).
    For self-BLEU a positive difference means LESS diverse; for the others it means MORE diverse."""
    cols = [c for c in metric_columns(per_corpus) if c != "avg_words"]
    rows = []
    for setting in SETTINGS:
        for f in ["F1", "F2"]:
            for m in cols:
                diffs = []
                for s in SEEDS:
                    a = per_corpus[(per_corpus.source == f) & (per_corpus.setting == setting) & (per_corpus.seed == s)][m].iloc[0]
                    b = per_corpus[(per_corpus.source == "F0") & (per_corpus.setting == setting) & (per_corpus.seed == s)][m].iloc[0]
                    diffs.append(a - b)
                more_diverse = [(-d if m == "self_bleu" else d) > 0 for d in diffs]
                rows.append({"setting": setting, "comparison": f"{f} - F0", "metric": m,
                             **{f"seed_{s}": d for s, d in zip(SEEDS, diffs)},
                             "mean_diff": float(np.mean(diffs)),
                             "seeds_more_diverse_than_F0": int(sum(more_diverse))})
    return pd.DataFrame(rows)


# ---------- figure ----------

PLOT_METRICS = [("distinct_2", "distinct-2 (higher = more varied)"),
                ("self_bleu", "self-BLEU (lower = more varied)"),
                ("embedding_spread", "embedding spread (higher = more varied)")]


def plot_diversity(summary, out_dir):
    """Dot plot, mean +/- std over 3 seeds: one row per setting, one column per metric.
    Same colours as the other project figures; real data in light grey as a reference."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.visualization import COLORS, GRID, SETTING_TITLES, TEXT

    metrics = [(m, t) for m, t in PLOT_METRICS if f"{m}_mean" in summary.columns]
    sources = ["real", "F0", "F1", "F2"]
    names = {"real": "real (reference)", "F0": "F0 unfiltered", "F1": "F1 dedup", "F2": "F2 classifier"}
    colors = {**COLORS, "real": "#B5B9BE"}

    fig, axes = plt.subplots(len(SETTINGS), len(metrics), figsize=(5.2 * len(metrics), 6.4),
                             sharey=True, squeeze=False)
    for r, setting in enumerate(SETTINGS):
        part = summary[summary["setting"] == setting].set_index("source")
        for c, (m, title) in enumerate(metrics):
            ax = axes[r, c]
            for i, src in enumerate(sources[::-1]):
                mean, std = part.loc[src, f"{m}_mean"], part.loc[src, f"{m}_std"]
                ax.errorbar(mean, i, xerr=std, fmt="o", ms=9, color=colors[src],
                            ecolor=colors[src], elinewidth=2, capsize=4)
                ax.annotate(f"{mean:.3f}", (mean, i), xytext=(0, 9), textcoords="offset points",
                            ha="center", fontsize=10, color=TEXT)
            ax.set_yticks(range(len(sources)))
            ax.set_yticklabels([names[s] for s in sources[::-1]])
            ax.set_ylim(-0.6, len(sources) - 0.3)
            ax.grid(axis="x", color=GRID, lw=1)
            ax.set_axisbelow(True)
            ax.tick_params(axis="y", length=0)
            if r == 0:
                ax.set_title(title, fontsize=13, loc="left")
            if c == 0:
                ax.set_ylabel(SETTING_TITLES[setting], fontsize=12)
            lo = min(part.loc[s, f"{m}_mean"] - part.loc[s, f"{m}_std"] for s in sources)
            hi = max(part.loc[s, f"{m}_mean"] + part.loc[s, f"{m}_std"] for s in sources)
            pad = (hi - lo) * 0.15
            ax.set_xlim(lo - pad, hi + pad)
    fig.suptitle("Diversity of the matched training sets (mean ± std over 3 seeds)",
                 x=0.02, ha="left", fontsize=15)
    fig.tight_layout()

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "fig_diversity_by_filter.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / "fig_diversity_by_filter.svg", bbox_inches="tight")
    plt.close(fig)
    return out_dir / "fig_diversity_by_filter.png"
