import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src import filtering_run
from src.project_config import file_sha256, read_jsonl, write_json, write_jsonl


class FilteringRunTests(unittest.TestCase):
    def test_verified_fixture_exports_matched_data_and_rejects_changed_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            relative = Path("low_resource/seed_42")
            real = {"id": "real", "text": "Card lost", "label": 0}
            validation = {"id": "val", "text": "Card missing", "label": 0}
            raw = {"id": "synthetic", "text": "I need a replacement card", "label": 0,
                   "setting": "low_resource", "seed": 42, "source": "qwen"}
            data = base / "01_data"
            train_path = data / relative.with_suffix(".jsonl")
            validation_path = data / "validation.jsonl"
            raw_path = base / "02_synthetic_raw" / relative.with_suffix(".jsonl")
            manifest = data / "manifest.json"
            write_jsonl(train_path, [real])
            write_jsonl(validation_path, [validation])
            write_jsonl(raw_path, [raw])
            write_json(manifest, {})
            folder = base / "04_checkpoints/B1" / relative
            best = folder / "best_model"
            model_paths = [best / name for name in ("config.json", "tokenizer_config.json", "model.safetensors")]
            for path in model_paths:
                write_json(path, {})
            prediction_path = folder / "validation_predictions.jsonl"
            write_jsonl(prediction_path, [
                {"id": "val", "true_label": 0, "predicted_label": 0, "confidence": 0.9,
                 "condition": "B1", "setting": "low_resource", "seed": 42, "split": "validation"},
            ])
            training = {"model_revision": "mock-revision"}
            run_config = folder / "run_config.json"
            write_json(run_config, {"specification": {"training": training}})

            def record(path):
                return {"path": path.relative_to(base).as_posix(), "bytes": path.stat().st_size,
                        "sha256": file_sha256(path)}

            write_json(base / "handoff/test_b1_checkpoints.json", {
                "protocol_id": "test", "data_manifest": record(manifest),
                "training_data": [record(train_path)], "validation_data": record(validation_path),
                "checkpoints": [{"condition": "B1", "setting": "low_resource", "seed": 42, "status": "verified",
                                 "run_id": "B1_fixture", "model_directory": best.relative_to(base).as_posix(),
                                 "model_revision": "mock-revision",
                                 "files": [record(path) for path in [*model_paths, prediction_path, run_config]]}],
            })
            config = {"protocol_id": "test", "settings": {"low_resource": {}}, "seeds": [42],
                      "training": training, "dataset": {"num_classes": 1},
                      "classifier_pilot": {"selection": {"data_manifest_sha256": file_sha256(manifest)}},
                      "augmentation": {"primary_ratio": 1.0},
                      "filtering": {"embedding_model": "mock", "duplicate_threshold": 0.95,
                                    "confidence_threshold_candidates": [0.3, 0.5]}}
            fake_model = SimpleNamespace(encode=lambda texts, **kwargs: [[1, 0], [0, 1]])
            fake_module = SimpleNamespace(SentenceTransformer=lambda *args, **kwargs: fake_model)
            trainer = filtering_run.training
            with patch.dict(sys.modules, {"sentence_transformers": fake_module}), \
                 patch.object(trainer, "_libraries", return_value=SimpleNamespace(torch=None)), \
                 patch.object(trainer, "select_device", return_value="cpu"), \
                 patch.object(trainer, "_runtime", return_value={"device": "cpu"}), \
                 patch.object(trainer, "_release"), \
                 patch.object(filtering_run, "_predict", return_value={"synthetic": (0, 0.9)}):
                output = filtering_run.run_filtering(config, base, "low_resource", 42, raw_path)
                self.assertEqual(json.loads(output.read_text())["matched_counts"], {"F0": 1, "F1": 1, "F2": 1})
                for condition in ("F0", "F1", "F2"):
                    self.assertEqual(read_jsonl(base / "03_filtered_data/matched" / condition /
                                               relative.with_suffix(".jsonl")), [raw])
                with self.assertRaisesRegex(ValueError, "already exists"):
                    filtering_run.run_filtering(config, base, "low_resource", 42, raw_path)
                write_jsonl(validation_path, [{**validation, "text": "Changed"}])
                with self.assertRaisesRegex(ValueError, "Missing or changed handoff file"):
                    filtering_run.run_filtering(config, base, "low_resource", 42, raw_path)
