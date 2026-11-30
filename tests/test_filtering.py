import unittest

from src.filtering import (
    acceptance_statistics, filter_duplicates, filter_f0, filter_label_agreement,
    match_class_counts, select_confidence_threshold,
)


def row(identifier, text, label=0):
    return {"id": identifier, "text": text, "label": label}


class FilteringTests(unittest.TestCase):
    def test_f0_and_f1_same_label_references(self):
        real = [row("real", "My card is gone!"), row("other-real", "Check balance", 1)]
        raw = [
            row("e", "check balance"),
            row("d", "Need a replacement"),
            row("c", "Replace my card please"),
            row("b", "My debit card is gone"),
            row("a", "  MY card is gone "),
        ]
        vectors = [[1, 0, 0], [0, 0, 1], [0, 0, 1], [0, 1, 0], [0, 1, 0], [1, 0, 0], [1, 0, 0]]
        embeddings = dict(zip([item["text"] for item in real + raw], vectors))
        self.assertTrue(all(item["accepted"] for item in filter_f0(raw)))
        decisions = filter_duplicates(raw, real, lambda texts: [embeddings[text] for text in texts], 0.95)
        self.assertEqual([item["id"] for item in decisions], ["a", "b", "c", "d", "e"])
        self.assertEqual([item["rejection_reason"] for item in decisions],
                         ["exact_duplicate", "near_duplicate", None, "near_duplicate", None])
        self.assertEqual(decisions[3]["reference_id"], "c")

    def test_validation_threshold_and_independent_label_agreement(self):
        validation = [
            {"true_label": 0, "predicted_label": 0, "confidence": 0.7},
            {"true_label": 0, "predicted_label": 1, "confidence": 0.4},
        ]
        threshold, scores = select_confidence_threshold(validation, [0.7, 0.5, 0.3, 0.9])
        self.assertEqual(threshold, 0.5)
        self.assertEqual([score["f1"] for score in scores], [2 / 3, 1, 1, 0])
        raw = [row("a", "duplicate"), row("b", "duplicate"), row("c", "wrong")]
        decisions = filter_label_agreement(raw, {"a": (0, 0.5), "b": (0, 0.49), "c": (1, 0.99)}, threshold, 2)
        self.assertEqual([x["rejection_reason"] for x in decisions],
                         [None, "below_confidence_threshold", "label_disagreement"])

    def test_matching_controls_counts_and_is_stable(self):
        raw = [row("a", "a"), row("b", "b"), row("c", "c", 1)]
        groups = {"F0": raw, "F1": raw[:2], "F2": raw[1:]}
        matched = match_class_counts(groups, {0: 2, 1: 1}, 42)
        self.assertEqual(matched, match_class_counts({key: value[::-1] for key, value in groups.items()},
                                                     {0: 2, 1: 1}, 42))
        self.assertTrue(all([item["label"] for item in subset] == [0] for subset in matched.values()))
        stats = acceptance_statistics(raw, raw, groups, matched, {0: 2, 1: 1})
        self.assertEqual(stats["F1"]["per_class"]["1"]["rejected_count"], 1)
        self.assertEqual(stats["F0"]["overall"]["augmentation_ratio"], 1 / 3)


if __name__ == "__main__":
    unittest.main()
