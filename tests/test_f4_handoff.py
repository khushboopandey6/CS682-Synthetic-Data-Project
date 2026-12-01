"""Transfer checks must detect missing dependencies and damaged upload files."""

import tempfile
import unittest
from pathlib import Path

from scripts.verify_f4_handoff import sha256, verify
from src.project_config import write_json


class F4HandoffTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.base = Path(directory.name)
        self.data = self.base / "05_results/supplementary_f4/result.csv"
        self.data.parent.mkdir(parents=True)
        self.data.write_text("macro_f1\n0.8\n")
        self.manifest = {"files": [{"path": self.data.relative_to(self.base).as_posix(),
                                   "bytes": self.data.stat().st_size, "sha256": sha256(self.data)}],
                         "existing_drive_dependencies": [
                             {"path": "01_data/validation.jsonl", "bytes": 0, "sha256": "missing"}]}
        self.save()

    def save(self):
        write_json(self.base / "handoff/f4_vs_f2_artifacts.json", self.manifest)

    def test_package_checks_succeed_but_missing_primary_data_is_reported(self):
        verify(self.base, package_only=True)
        with self.assertRaisesRegex(ValueError, "01_data/validation.jsonl"):
            verify(self.base)

    def test_changed_content_is_rejected_even_when_file_size_matches(self):
        self.data.write_text("macro_f1\n0.9\n")
        with self.assertRaisesRegex(ValueError, "Missing or changed"):
            verify(self.base, package_only=True)

    def test_paths_outside_the_artifact_root_are_rejected(self):
        self.manifest["files"][0]["path"] = "../outside.csv"
        self.save()
        with self.assertRaisesRegex(ValueError, "Unsafe manifest path"):
            verify(self.base, package_only=True)
