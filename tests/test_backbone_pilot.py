"""Validation-only selection and input isolation for the supplementary backbone study."""

import tempfile
import unittest
from collections import Counter
from pathlib import Path

from scripts.run_backbone_pilot import prepare_inputs, select_rate
from src.project_config import file_sha256, rows_digest, write_json, write_jsonl


class BackbonePilotTests(unittest.TestCase):
    def setUp(self):
        self.config = {"classifier_pilot": {"development_seed": 42, "conditions": ["B1", "F1"],
                                           "learning_rate_candidates": [1e-5, 2e-5, 5e-5]}}
        self.records = [{"condition": condition, "setting": "low_resource", "seed": 42,
                         "learning_rate": rate, "accuracy": accuracy, "macro_f1": accuracy}
                        for rate, accuracy in ((1e-5, 0.7), (2e-5, 0.8), (5e-5, 0.75))
                        for condition in ("B1", "F1")]

    def test_selects_mean_validation_accuracy_and_lower_rate_on_exact_tie(self):
        winner, headline, _ = select_rate(self.records, self.config)
        self.assertEqual(winner["learning_rate"], 2e-5)
        self.assertEqual(headline, "B1")
        for r in self.records:
            if r["learning_rate"] == 1e-5:
                r["accuracy"] = 0.8
        self.assertEqual(select_rate(self.records, self.config)[0]["learning_rate"], 1e-5)

    def test_rejects_incomplete_repeated_and_wrong_seed_trials(self):
        for records in (self.records[:-1], self.records + [self.records[0]],
                        [{**self.records[0], "seed": 123}, *self.records[1:]]):
            with self.subTest(records=records), self.assertRaises(ValueError):
                select_rate(records, self.config)

    def test_selects_headline_condition_from_validation(self):
        self.records[3]["accuracy"] = 0.82
        self.assertEqual(select_rate(self.records, self.config)[1], "F1")

    def test_preparation_does_not_need_or_copy_test_data_and_checks_synthetic_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, output = root / "source", root / "output"
            real = [{"id": f"real:{i}", "text": f"real question {i}", "label": i} for i in range(2)]
            val = [{"id": f"val:{i}", "text": f"validation question {i}", "label": i} for i in range(2)]
            synthetic = [{"id": f"syn:{i}", "text": f"synthetic question {i}", "label": i,
                          "source": "qwen", "setting": "low_resource", "seed": 42} for i in range(2)]
            datasets = {}
            for relative, rows in (("low_resource/seed_42.jsonl", real), ("validation.jsonl", val)):
                path = source / "01_data" / relative
                write_jsonl(path, rows)
                datasets[relative] = {"file_sha256": file_sha256(path), "rows_sha256": rows_digest(rows),
                                     "rows": len(rows), "ids": [r["id"] for r in rows],
                                     "per_class": {str(k): v for k, v in Counter(r["label"] for r in rows).items()}}
            metadata = {"label_mapping.json": {"0": "card", "1": "transfer"},
                        "rare_classes.json": {"rare_class_ids": [0]}}
            for name, value in metadata.items():
                write_json(source / "01_data" / name, value)
            sampling = {"dataset": {"num_classes": 2}, "settings": {"low_resource": {}}, "seeds": [42]}
            manifest = {"config": sampling, "datasets": datasets,
                        "metadata_files": {name: file_sha256(source / "01_data" / name) for name in metadata}}
            write_json(source / "01_data/manifest.json", manifest)
            synthetic_path = output / "inputs/F1/low_resource/seed_42.jsonl"
            write_jsonl(synthetic_path, synthetic)
            config = {**sampling, "source_data_manifest_sha256": file_sha256(source / "01_data/manifest.json"),
                      "supplementary": {"f1_files_sha256": {42: file_sha256(synthetic_path)}}}
            rows, validation = prepare_inputs(config, source, output)
            self.assertEqual(rows["B1", 42], real)
            self.assertEqual(rows["F1", 42], real + synthetic)
            self.assertEqual(validation, val)
            self.assertFalse((source / "01_data/test.jsonl").exists())
            self.assertFalse((output / "01_data/test.jsonl").exists())
            write_jsonl(synthetic_path, synthetic[:-1])
            with self.assertRaisesRegex(ValueError, "F1 matched input changed"):
                prepare_inputs(config, source, output)
