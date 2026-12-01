"""Verify an F4 handoff package or its files in the full shared Drive root."""

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify(base, package_only=False):
    base = Path(base).expanduser().resolve()
    manifest = json.loads((base / "handoff/f4_vs_f2_artifacts.json").read_text())
    records = list(manifest["files"])
    if not package_only:
        records.extend(manifest["existing_drive_dependencies"])
    for row in records:
        path = base / row["path"]
        if not path.resolve().is_relative_to(base):
            raise ValueError(f"Unsafe manifest path: {row['path']}")
        if not path.is_file() or path.stat().st_size != row["bytes"] or sha256(path) != row["sha256"]:
            raise ValueError(f"Missing or changed artifact: {row['path']}")
    print(f"Verified {len(records)} files; {sum(row['bytes'] for row in records) / 1e9:.3f} GB.")
    print("Package verified; primary dependencies not checked." if package_only
          else "F4 artifacts and existing primary dependencies verified.")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-path", type=Path, default=Path.cwd())
    parser.add_argument("--package-only", action="store_true")
    args = parser.parse_args()
    verify(args.base_path, args.package_only)
