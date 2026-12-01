"""Scientific invariants for the supplementary F4 notebook, without model downloads."""

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src import f4_experiment as f4
from src.project_config import file_sha256, read_jsonl, rows_digest, write_json, write_jsonl


def describe(path, rows):
    return {"file_sha256": file_sha256(path), "rows_sha256": rows_digest(rows), "rows": len(rows),
            "ids": [r["id"] for r in rows],
            "per_class": {str(k): v for k, v in Counter(r["label"] for r in rows).items()}}


class F4ExperimentTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.base = Path(directory.name)
        self.setting, self.seed = "low_resource", 42
        self.config = {"schema_version": 1, "status": "frozen", "protocol_id": "fixture",
                       "dataset": {"num_classes": 2}, "settings": {"low_resource": {}}, "seeds": [42],
                       "training": {"learning_rate": 1e-4}, "baselines": {}, "filtering": {"duplicate_threshold": 0.95},
                       "augmentation": {"primary_ratio": 1.0}, "classifier_pilot": {"selection": {}}}
        self.real = [{"id": f"real:{i}", "text": f"real request {i}", "label": i // 2} for i in range(4)]
        self.validation = [{"id": f"val:{i}", "text": f"validation {i}", "label": i} for i in range(2)]
        self.raw = [{"id": f"syn:{i}", "text": f"synthetic request {i}", "label": i // 3,
                     "source": "qwen", "setting": self.setting, "seed": self.seed} for i in range(6)]
        self.write_fixture()

    def write_fixture(self, shortfall=True):
        real_path = self.base / "01_data/low_resource/seed_42.jsonl"
        validation_path = self.base / "01_data/validation.jsonl"
        write_jsonl(real_path, self.real)
        write_jsonl(validation_path, self.validation)
        metadata = {"label_mapping.json": {"0": "card", "1": "transfer"}, "rare_classes.json": {"rare_class_ids": [0]}}
        for name, value in metadata.items():
            write_json(self.base / "01_data" / name, value)
        release = {"protocol_id": "fixture", "datasets": {
            "low_resource/seed_42.jsonl": describe(real_path, self.real),
            "validation.jsonl": describe(validation_path, self.validation)},
            "metadata_files": {name: file_sha256(self.base / "01_data" / name) for name in metadata}}
        manifest_path = self.base / "01_data/manifest.json"
        write_json(manifest_path, release)
        self.config["classifier_pilot"]["selection"]["data_manifest_sha256"] = file_sha256(manifest_path)
        raw_path = self.base / "02_synthetic_raw/low_resource/seed_42.jsonl"
        write_jsonl(raw_path, self.raw)
        # Class 0 has two F1 and two F2 survivors but only one shared survivor.
        keep = {"F0": set(range(6)), "F1": {0, 1, 3, 4}, "F2": {1, 2, 3, 4} if shortfall else {0, 1, 3, 4}}
        artifacts = {}
        for condition in ("F0", "F1", "F2"):
            accepted = [row for i, row in enumerate(self.raw) if i in keep[condition]]
            matched = accepted
            if condition == "F0":
                matched = [self.raw[i] for i in (0, 1, 3, 4)]
            for relative, rows in (
                (f"03_filtered_data/{condition}/low_resource/seed_42.jsonl", accepted),
                (f"03_filtered_data/matched/{condition}/low_resource/seed_42.jsonl", matched),
                (f"03_filtered_data/filtering_decisions/{condition}/low_resource/seed_42.jsonl",
                 [{**row, "filter": condition, "accepted": i in keep[condition],
                   "rejection_reason": None if i in keep[condition] else "rejected"} for i, row in enumerate(self.raw)]),
            ):
                write_jsonl(self.base / relative, rows)
                artifacts[relative] = file_sha256(self.base / relative)
        manifest = {"protocol_id": "fixture", "setting": self.setting, "seed": self.seed,
                    "official_data_manifest_sha256": file_sha256(manifest_path),
                    "real_sha256": file_sha256(real_path), "validation_sha256": file_sha256(validation_path),
                    "real_count": len(self.real), "filtering_config": self.config["filtering"], "target_ratio": 1.0,
                    "raw_sha256": file_sha256(raw_path), "matched_counts": {c: 4 for c in keep}, "artifacts": artifacts}
        write_json(self.base / "03_filtered_data/matched/manifests/low_resource/seed_42.json", manifest)

    def snapshot_primary(self):
        return {str(p.relative_to(self.base)): file_sha256(p) for p in self.base.rglob("*") if p.is_file()
                and "supplementary_f4" not in p.parts}

    def test_analysis_is_read_only_and_finds_per_intent_shortfall(self):
        before = self.snapshot_primary()
        with patch("src.inference._official_test", side_effect=AssertionError("Test access forbidden")):
            pools, report = f4.analyze(self.config, self.base)
        self.assertEqual(self.snapshot_primary(), before)
        self.assertEqual(len(list(self.base.rglob("*supplementary_f4*"))), 0)
        first, second = report["per_class"]
        self.assertEqual((first["f1_count"], first["f2_count"], first["f4_count"], first["shortfall"]), (2, 2, 1, 1))
        self.assertEqual((second["f4_count"], second["shortfall"]), (2, 0))
        self.assertTrue(first["rare_class"])
        self.assertEqual(report["pair_additional_fits"], 2)
        self.assertEqual(report["four_way_additional_fits"], 4)
        self.assertEqual(report["recommendation"], "f4_vs_f2")
        self.assertEqual(report["rejection_counts"], {"F2_only": 1, "accepted": 3, "F1_only": 1, "both": 1})
        self.assertEqual([r["id"] for r in pools[0]["accepted"]["F4"]], ["syn:1", "syn:3", "syn:4"])

    def test_decisions_must_be_complete_unique_and_identical_to_raw(self):
        paths = [self.base / f"03_filtered_data/filtering_decisions/{c}/low_resource/seed_42.jsonl" for c in ("F1", "F2")]
        a, b = (read_jsonl(p) for p in paths)
        variants = [a[:-1], a + [a[0]], [{**a[0], "label": 1}, *a[1:]],
                    [{**a[0], "text": "changed"}, *a[1:]], [{**a[0], "seed": 123}, *a[1:]],
                    [{**a[0], "accepted": "yes"}, *a[1:]]]
        for invalid in variants:
            with self.subTest(invalid=invalid[0]), self.assertRaises(ValueError):
                f4.intersect_decisions(self.raw, invalid, b, self.setting, self.seed, 2)

    def test_empty_intersection_and_zero_class_coverage_are_reported(self):
        raw = self.raw[:2]
        a = [{**r, "filter": "F1", "accepted": i == 0, "rejection_reason": None if i == 0 else "duplicate"} for i, r in enumerate(raw)]
        b = [{**r, "filter": "F2", "accepted": i == 1, "rejection_reason": None if i == 1 else "label_disagreement"} for i, r in enumerate(raw)]
        result = f4.intersect_decisions(raw, a, b, self.setting, self.seed, 2)
        self.assertFalse(any(r["accepted"] for r in result))

    def test_matching_is_deterministic_equal_and_preserves_primary_files(self):
        pools, _ = f4.analyze(self.config, self.base)
        before = self.snapshot_primary()
        plans = f4.prepare(self.config, self.base, pools, "four_way")
        expected = Counter({0: 1, 1: 2})
        for plan in plans:
            rows = read_jsonl(plan["dataset_path"])
            self.assertEqual(Counter(r["label"] for r in rows), expected)
            self.assertTrue(all(row in self.raw for row in rows))
            self.assertFalse(plan["reuse_primary"])
        f4.prepare(self.config, self.base, pools, "four_way")
        self.assertEqual(self.snapshot_primary(), before)
        self.assertEqual(f4.sample_rows(self.raw, {0: 1, 1: 2}, 42, "F4"),
                         f4.sample_rows(list(reversed(self.raw)), {0: 1, 1: 2}, 42, "F4"))
        with self.assertRaisesRegex(ValueError, "cannot satisfy"):
            f4.prepare(self.config, self.base, pools, "reuse_quotas")

    def test_unchanged_quotas_preserve_exact_comparator_input_order(self):
        self.write_fixture(shortfall=False)
        pools, report = f4.analyze(self.config, self.base)
        self.assertEqual(report["pair_additional_fits"], 1)
        self.assertEqual(report["four_way_additional_fits"], 1)
        plans = f4.prepare(self.config, self.base, pools, "reuse_quotas")
        self.assertEqual(sum(not p["reuse_primary"] for p in plans), 1)
        for plan in plans:
            if plan["condition"] != "F4":
                self.assertEqual(read_jsonl(plan["dataset_path"]), pools[0]["matched"][plan["condition"]])

    def test_changed_source_and_supplementary_files_are_rejected(self):
        pools, _ = f4.analyze(self.config, self.base)
        plans = f4.prepare(self.config, self.base, pools, "f4_vs_f2")
        plan = plans[0]
        write_jsonl(plan["dataset_path"], [])
        with self.assertRaisesRegex(ValueError, "dataset changed"):
            f4._verify_plan(self.config, self.base, plan)
        raw_path = self.base / "02_synthetic_raw/low_resource/seed_42.jsonl"
        write_jsonl(raw_path, self.raw[:-1])
        with self.assertRaisesRegex(ValueError, "Inputs changed"):
            f4.prepare(self.config, self.base, pools, "f4_vs_f2")

    def test_train_dispatches_shared_trainer_to_separate_folders_and_restores_registry(self):
        pools, _ = f4.analyze(self.config, self.base)
        plans = f4.prepare(self.config, self.base, pools, "f4_vs_f2")
        before = self.snapshot_primary()
        original_conditions = f4.training.CONDITIONS
        calls = []

        def fake_train(rows, validation, condition, setting, seed, config, **kwargs):
            self.assertIn("F4", f4.training.CONDITIONS)
            self.assertEqual(rows[:4], self.real)
            self.assertEqual(validation, self.validation)
            folder = kwargs["output_dir"]
            self.assertIn("supplementary_f4", folder.parts)
            write_jsonl(folder / "validation_predictions.jsonl", [{"id": "val:0"}])
            calls.append(condition)
            return {"condition": condition, "device": "mps", "total_seconds": 1.0}

        with patch("src.training.select_device", return_value=SimpleNamespace(type="mps")), \
             patch("src.training.train_classifier", side_effect=fake_train):
            f4.train(self.config, self.base, plans)
        self.assertEqual(calls, ["F2", "F4"])
        self.assertIs(f4.training.CONDITIONS, original_conditions)
        self.assertEqual(self.snapshot_primary(), before)
        with self.assertRaises(RuntimeError):
            with f4._f4_condition():
                raise RuntimeError("Simulated failure")
        self.assertIs(f4.training.CONDITIONS, original_conditions)

    def test_cpu_training_is_blocked_and_test_access_waits_for_all_checkpoints(self):
        pools, _ = f4.analyze(self.config, self.base)
        plans = f4.prepare(self.config, self.base, pools, "f4_vs_f2")
        with patch("src.training.select_device", return_value=SimpleNamespace(type="cpu")), \
             patch("src.training.train_classifier") as trainer:
            with self.assertRaisesRegex(ValueError, "accelerator"):
                f4.train(self.config, self.base, plans)
            trainer.assert_not_called()
        with patch("src.inference._official_test") as test:
            with self.assertRaises(FileNotFoundError):
                f4.evaluate(self.config, self.base, plans)
            test.assert_not_called()

    def test_evaluation_exports_are_separate_reusable_and_hash_checked(self):
        pools, _ = f4.analyze(self.config, self.base)
        plans = f4.prepare(self.config, self.base, pools, "f4_vs_f2")
        before = self.snapshot_primary()
        for plan in plans:
            spec = {"condition": plan["condition"], "setting": plan["setting"], "seed": plan["seed"],
                    "protocol_id": "fixture", "mode": "main", "training": self.config["training"],
                    "trainer_source_sha256": plan["trainer_sha256"],
                    "training_rows_sha256": rows_digest(self.real + read_jsonl(plan["dataset_path"])),
                    "validation_rows_sha256": rows_digest(self.validation)}
            fingerprint = rows_digest([spec])
            folder = plan["folder"]
            write_json(folder / "run_config.json", {"specification": spec, "fingerprint": fingerprint})
            write_json(folder / "results.json", {"status": "completed", "fingerprint": fingerprint,
                       "real_count": 4, "synthetic_count": 3, "total_seconds": 1.0})
            for name in ("runtime.json", "history.csv", "validation_predictions.jsonl", "validation_probabilities.npz",
                         "per_class_metrics.csv", "stage_log.csv", "best_model/config.json", "best_model/tokenizer_config.json",
                         "best_model/model.safetensors"):
                path = folder / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("fixture")
        metrics = {"macro_f1": 0.8, "accuracy": 0.8, "rare_macro_f1": 0.7, "rare_macro_recall": 0.6}
        per_class = [{"label": i, "rare_class": i == 0, "precision": 0.8, "recall": 0.6, "f1": 0.7, "support": 1}
                     for i in range(2)]
        probabilities = [SimpleNamespace(max=lambda: 0.9), SimpleNamespace(max=lambda: 0.8)]
        measured = (metrics, [0, 1], [0, 1], probabilities, per_class, {"total_seconds": 0.1})
        with patch("src.training.select_device", return_value=SimpleNamespace(type="mps")), \
             patch("src.inference._official_test", return_value=([{"id": "test:0"}, {"id": "test:1"}], "test-hash", "manifest-hash")), \
             patch("src.inference._evaluate_checkpoint", return_value=measured) as predictor, \
             patch("src.inference._save_probabilities", side_effect=lambda p, *args: p.write_bytes(b"fixture")):
            reports = f4.evaluate(self.config, self.base, plans)
            self.assertEqual(len(reports), 2)
            self.assertEqual(predictor.call_count, 2)
            self.assertEqual(f4.evaluate(self.config, self.base, plans), reports)
            self.assertEqual(predictor.call_count, 2)
            self.assertEqual(self.snapshot_primary(), before)
            prediction_path = self.base / "05_results/supplementary_f4" / plans[0]["output_relative"] / "predictions.jsonl"
            prediction_path.write_text("changed")
            with self.assertRaisesRegex(ValueError, "artifacts changed"):
                f4.evaluate(self.config, self.base, plans)

    def test_summary_uses_sample_sd_and_paired_seeds(self):
        records = []
        metrics = ("macro_f1", "accuracy", "macro_precision", "macro_recall", "rare_macro_f1", "rare_macro_recall", "rare_macro_precision")
        for seed, a, b in ((42, 0.7, 0.8), (123, 0.8, 0.85), (456, 0.9, 0.9)):
            for condition, value in (("F2", a), ("F4", b)):
                records.append({"scope": "f4_vs_f2", "setting": "low_resource", "condition": condition,
                                "seed": seed, "synthetic_count": 3, **dict.fromkeys(metrics, value)})
        summary, paired = f4.summarize(records)
        self.assertAlmostEqual(summary[0]["macro_f1_mean"], 0.8)
        self.assertAlmostEqual(summary[0]["macro_f1_sd"], 0.1)
        self.assertEqual(len(paired), 3)
        self.assertAlmostEqual(paired[0]["delta_macro_f1"], 0.1)
        single, _ = f4.summarize(records[:1])
        self.assertIsNone(single[0]["macro_f1_sd"])

    def test_full_matrix_is_not_silently_reduced_and_runtime_is_not_invented(self):
        pools, _ = f4.analyze(self.config, self.base)
        config = {**self.config, "settings": {"low_resource": {}, "imbalanced": {}}, "seeds": [42, 123, 456]}

        def inspected(config, base, setting, seed):
            pool = {**pools[0], "setting": setting, "seed": seed,
                    "per_class": [{**r, "setting": setting, "seed": seed} for r in pools[0]["per_class"]]}
            return pool

        with patch("src.f4_experiment.inspect_pool", side_effect=inspected) as inspect:
            matrix, report = f4.analyze(config, self.base)
        self.assertEqual(inspect.call_count, 6)
        self.assertEqual(len(matrix), 6)
        self.assertEqual(report["pair_additional_fits"], 12)
        self.assertEqual(report["four_way_additional_fits"], 24)
        estimates = f4.estimate_runtime(config, self.base, matrix)
        self.assertEqual(len(estimates), 6)
        self.assertTrue(all(r["estimated_minutes"] is None for r in estimates))


if __name__ == "__main__":
    unittest.main()
