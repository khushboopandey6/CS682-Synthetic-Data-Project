"""Module C filtering and matched sampling for one setting and seed."""

import math
import random
import re
import unicodedata
from collections import Counter, defaultdict

from .project_config import require

CONDITIONS = ("F0", "F1", "F2")


def normalize_text(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(re.sub(r"[^\w\s]|_", " ", text).split())


def select_confidence_threshold(predictions, candidates):
    """Treat acceptance as a prediction that the classifier got the label right."""
    require(bool(predictions) and bool(candidates), "Validation predictions and thresholds are required.")
    correct = sum(row["predicted_label"] == row["true_label"] for row in predictions)
    scores = []
    for threshold in sorted(set(candidates)):
        require(0 <= threshold <= 1, "Invalid confidence threshold.")
        accepted = [row for row in predictions if row["confidence"] >= threshold]
        tp = sum(row["predicted_label"] == row["true_label"] for row in accepted)
        scores.append({
            "threshold": threshold,
            "accepted": len(accepted),
            "coverage": len(accepted) / len(predictions),
            "precision": tp / len(accepted) if accepted else 0.0,
            "recall": tp / correct if correct else 0.0,
            "f1": 2 * tp / (len(accepted) + correct) if len(accepted) + correct else 0.0,
        })
    return max(scores, key=lambda score: score["f1"])["threshold"], scores


def _decision(row, condition, reason=None, **evidence):
    return {
        **row, "filter": condition, "accepted": reason is None,
        "predicted_label": None, "confidence": None, "rejection_reason": reason,
        **evidence,
    }


def filter_f0(raw):
    return [_decision(row, "F0") for row in raw]


def filter_duplicates(raw, real, encode, threshold):
    """Compare each candidate with same-label real and previously kept rows."""
    import numpy as np

    require(0 <= threshold <= 1, "Invalid duplicate threshold.")
    if not raw:
        return []
    rows = [*real, *sorted(raw, key=lambda row: row["id"])]
    vectors = np.asarray(encode([row["text"] for row in rows]), dtype=np.float32)
    require(vectors.ndim == 2 and vectors.shape[0] == len(rows) and vectors.shape[1] > 0,
            "Embedding output does not match the input rows.")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    require(np.isfinite(norms).all() and (norms > 0).all(), "Invalid embedding vectors.")
    vectors = vectors / norms

    refs = defaultdict(list)
    exact = defaultdict(dict)
    decisions = []
    for index, row in enumerate(rows):
        label = row["label"]
        normalized = normalize_text(row["text"])
        if index >= len(real):
            if normalized in exact[label]:
                decisions.append(_decision(row, "F1", "exact_duplicate",
                                           reference_id=exact[label][normalized]))
                continue
            if refs[label]:
                similarities = vectors[refs[label]] @ vectors[index]
                closest = int(similarities.argmax())
                similarity = float(similarities[closest])
                if similarity >= threshold:
                    reference = rows[refs[label][closest]]
                    decisions.append(_decision(row, "F1", "near_duplicate",
                                               reference_id=reference["id"], cosine_similarity=similarity))
                    continue
            decisions.append(_decision(row, "F1"))
        refs[label].append(index)
        exact[label].setdefault(normalized, row["id"])
    return decisions


def filter_label_agreement(raw, predictions, threshold, num_classes):
    require(set(predictions) == {row["id"] for row in raw},
            "Teacher prediction IDs must match the raw pool.")
    decisions = []
    for row in raw:
        label, confidence = predictions[row["id"]]
        require(type(label) is int and 0 <= label < num_classes and math.isfinite(confidence)
                and 0 <= confidence <= 1, "Invalid B1 teacher prediction.")
        reason = None
        if label != row["label"]:
            reason = "label_disagreement"
        elif confidence < threshold:
            reason = "below_confidence_threshold"
        decisions.append(_decision(row, "F2", reason, predicted_label=label, confidence=confidence))
    return decisions


def match_class_counts(filtered, target_counts, seed):
    groups = {condition: defaultdict(list) for condition in CONDITIONS}
    for condition in CONDITIONS:
        for row in filtered[condition]:
            require(row["label"] in target_counts, "Accepted sample has an unknown class.")
            groups[condition][row["label"]].append(row)
    matched = {condition: [] for condition in CONDITIONS}
    for label, target in sorted(target_counts.items()):
        count = min(target, *(len(groups[condition][label]) for condition in CONDITIONS))
        for condition in CONDITIONS:
            population = sorted(groups[condition][label], key=lambda row: row["id"])
            rng = random.Random(f"{seed}/{label}/{condition}")
            matched[condition].extend(rng.sample(population, count))
    return matched


def acceptance_statistics(real, raw, accepted, matched, targets):
    real_counts = Counter(row["label"] for row in real)
    raw_counts = Counter(row["label"] for row in raw)

    def summary(real_count, raw_count, kept, selected, target):
        return {
            "real_count": real_count, "raw_count": raw_count, "accepted_count": kept,
            "rejected_count": raw_count - kept, "matched_count": selected, "target_count": target,
            "acceptance_rate": kept / raw_count if raw_count else None,
            "augmentation_ratio": selected / real_count if real_count else None,
        }

    result = {}
    for condition in CONDITIONS:
        kept = Counter(row["label"] for row in accepted[condition])
        selected = Counter(row["label"] for row in matched[condition])
        result[condition] = {
            "overall": summary(len(real), len(raw), sum(kept.values()),
                               sum(selected.values()), sum(targets.values())),
            "per_class": {
                str(label): summary(real_counts[label], raw_counts[label], kept[label],
                                    selected[label], targets[label])
                for label in sorted(targets)
            },
        }
    return result
