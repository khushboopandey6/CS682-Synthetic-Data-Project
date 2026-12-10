"""Unit tests for Module B Qwen generation pipeline (no GPU or model downloads)."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

from src.generation import (
    parse_generated_queries,
    resume_generation,
    save_generation_checkpoint,
    write_generation_cost_log,
)
from src.project_config import read_jsonl
from src.prompts import build_prompt, select_few_shot
from src.synthetic_runs import NON_GENERATED_SOURCES, REQUIRED_FIELDS


class PromptTests(unittest.TestCase):
    # Check that few-shot selection is repeatable and only picks from the requested class
    def test_select_few_shot_deterministic_and_class_filtered(self):
        rows = [
            {"id": "train:0", "text": "lost card a", "label": 41},
            {"id": "train:1", "text": "lost card b", "label": 41},
            {"id": "train:2", "text": "lost card c", "label": 41},
            {"id": "train:3", "text": "lost card d", "label": 41},
            {"id": "train:4", "text": "wrong label", "label": 10},
        ]
        first = select_few_shot(rows, label_id=41, num_examples=3, seed=42)
        second = select_few_shot(rows, label_id=41, num_examples=3, seed=42)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 3)
        self.assertTrue(all(r["label"] == 41 for r in first))

    def test_select_few_shot_raises_when_missing_label(self):
        with self.assertRaises(ValueError):
            select_few_shot([{"id": "train:0", "text": "x", "label": 1}], label_id=99)

    def test_build_prompt_format(self):
        examples = [{"text": "I lost my debit card."}, {"text": "Someone stole my card."}]
        messages = build_prompt("lost_or_stolen_card", examples, num_queries=10)
        self.assertEqual(len(messages), 2)
        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(messages[1]["role"], "user")
        content = messages[1]["content"]
        self.assertIn("Intent: lost_or_stolen_card", content)
        self.assertIn("1. I lost my debit card.", content)
        self.assertIn("2. Someone stole my card.", content)
        self.assertIn("Generate 10 new and diverse", content)


class ParsingTests(unittest.TestCase):
    # Check that numbering, bullets, quotes, intro text, and 1-word lines are handled properly
    def test_parse_numbered_bulleted_and_quoted_queries(self):
        raw = """
        Here are 5 customer queries:
        1. I misplaced my debit card yesterday.
        2) "How do I report a stolen card?"
        - Someone took my bank card from my wallet.
        * My card is missing, can you freeze it?
        Note: These are examples.
        oops
        """
        parsed = parse_generated_queries(raw)
        self.assertEqual(
            parsed,
            [
                "I misplaced my debit card yesterday.",
                "How do I report a stolen card?",
                "Someone took my bank card from my wallet.",
                "My card is missing, can you freeze it?",
            ],
        )


class CheckpointAndContractTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)
        self.base = Path(self.tmpdir.name)
        self.gen_config = {
            "model": "Qwen/Qwen2.5-1.5B-Instruct",
            "raw_budget_per_class": 2,
        }
        self.label_map = {"0": "activate_my_card", "1": "age_limit"}

    def _sample_result(self, label_id, intent, setting="low_resource", seed=42):
        records = [
            {
                "id": f"syn_{setting}_{seed}_{label_id:03d}_{i:03d}",
                "text": f"Synthetic query {i} for {intent}",
                "label": label_id,
                "source": "qwen",
                "setting": setting,
                "seed": seed,
            }
            for i in range(2)
        ]
        raws = [{"attempt": 0, "attempt_seed": 1, "response": "q1\nq2", "tokens": 10}]
        return {
            "label_id": label_id,
            "intent": intent,
            "setting": setting,
            "seed": seed,
            "records": records,
            "raw_responses": raws,
            "parsed": len(records),
            "budget": 2,
            "shortfall": 0,
            "attempts": 1,
            "prompt_tokens": 50,
            "generated_tokens": 10,
            "elapsed_sec": 1.25,
        }

    # Check that saving/resuming checkpoints works and matches the downstream data format
    def test_save_and_resume_checkpoint_and_contract_compliance(self):
        res0 = self._sample_result(0, "activate_my_card")
        total = save_generation_checkpoint(
            [res0], self.base, "low_resource", 42, self.gen_config
        )
        self.assertEqual(total, 2)

        pool_path = self.base / "02_synthetic_raw/low_resource/seed_42.jsonl"
        self.assertTrue(pool_path.is_file())
        rows = read_jsonl(pool_path)
        self.assertEqual(len(rows), 2)

        # Verify downstream synthetic_runs.py data contract compatibility
        for row in rows:
            self.assertTrue(set(REQUIRED_FIELDS) <= set(row.keys()))
            self.assertNotIn(row["source"], NON_GENERATED_SOURCES)
            self.assertIsInstance(row["label"], int)
            self.assertFalse(isinstance(row["label"], bool))
            self.assertEqual((row["setting"], row["seed"]), ("low_resource", 42))
            self.assertFalse(row["id"].startswith("train:"))
            self.assertFalse(row["id"].startswith("test:"))

        done, resumed = resume_generation(
            self.base, "low_resource", 42, self.label_map, budget=2
        )
        self.assertEqual(done, {0})
        self.assertEqual(len(resumed), 1)
        self.assertEqual(len(resumed[0]["records"]), 2)

    # Check that per-intent CSV and pool-level JSON cost logs are written with the right totals
    def test_write_generation_cost_log(self):
        results = [
            self._sample_result(0, "activate_my_card"),
            self._sample_result(1, "age_limit"),
        ]
        summary = write_generation_cost_log(
            results,
            self.base,
            "low_resource",
            42,
            wall_time_seconds=2.5,
            gen_config=self.gen_config,
            gpu_name="Tesla T4",
            gpu_memory_gb=15.0,
        )
        self.assertEqual(summary["parsed_example_count"], 4)
        self.assertEqual(summary["input_tokens"], 100)
        self.assertEqual(summary["output_tokens"], 20)

        csv_path = self.base / "06_cost_logs/generation/low_resource_seed_42.csv"
        json_path = self.base / "06_cost_logs/generation/low_resource_seed_42.json"
        self.assertTrue(csv_path.is_file())
        self.assertTrue(json_path.is_file())
        with csv_path.open() as f:
            csv_rows = list(csv.DictReader(f))
        self.assertEqual(len(csv_rows), 2)
        self.assertEqual(json.loads(json_path.read_text())["gpu_name"], "Tesla T4")


if __name__ == "__main__":
    unittest.main()
