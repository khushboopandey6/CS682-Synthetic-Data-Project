"""Validate matched Module C artifacts and train F0, F1 or F2 with the baseline trainer."""

import argparse
import fcntl
import json
import sys
import shutil
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.project_config import (
    file_sha256, load_config, read_jsonl, require, resolve_base_path, rows_digest, write_json,
)
from src.training import train_classifier

CONDITIONS = ("F0", "F1", "F2")


def verified_rows(path, sha256):
    require(file_sha256(path) == sha256, f"File checksum differs: {path}")
    return read_jsonl(path)


def load_inputs(base, config, setting, seed):
    data = base / "01_data"
    manifest_path = data / "manifest.json"
    release_hash = config["classifier_pilot"]["selection"]["data_manifest_sha256"]
    require(file_sha256(manifest_path) == release_hash, "Official release manifest differs.")
    release = json.loads(manifest_path.read_text())
    relative = f"{setting}/seed_{seed}.jsonl"
    validation_name = "validation.jsonl"
    for name in ("label_mapping.json", "rare_classes.json"):
        require(file_sha256(data / name) == release["metadata_files"][name],
                f"Official metadata differs: {name}")
    real_hash = release["datasets"][relative]["file_sha256"]
    validation_hash = release["datasets"][validation_name]["file_sha256"]
    real = verified_rows(data / relative, real_hash)
    validation = verified_rows(data / validation_name, validation_hash)
    matched = "03_filtered_data/matched"
    handoff_path = base / matched / "manifests" / setting / f"seed_{seed}.json"
    handoff = json.loads(handoff_path.read_text())
    require((handoff["setting"], handoff["seed"], handoff["protocol_id"]) ==
            (setting, seed, config["protocol_id"]), "Filtering handoff identity differs.")
    require(handoff["official_data_manifest_sha256"] == release_hash
            and handoff["real_sha256"] == real_hash
            and handoff["validation_sha256"] == validation_hash
            and handoff["real_count"] == len(real), "Filtering used a different data release.")
    require(handoff["filtering_config"] == config["filtering"]
            and handoff["target_ratio"] == config["augmentation"]["primary_ratio"],
            "Filtering policy differs from the shared configuration.")
    pools, counts = {}, {}
    for condition in CONDITIONS:
        path = f"{matched}/{condition}/{relative}"
        rows = verified_rows(base / path, handoff["artifacts"][path])
        require(len(rows) == handoff["matched_counts"][condition] and all(
            (row["source"], row["setting"], row["seed"]) == ("qwen", setting, seed) for row in rows
        ), f"Invalid matched pool: {path}")
        pools[condition] = rows
        counts[condition] = Counter(row["label"] for row in rows)
    require(counts["F0"] == counts["F1"] == counts["F2"], "Matched per-class counts differ.")
    return real, validation, pools, file_sha256(handoff_path)


def run(base, config, setting, seed, condition, execute):
    real, validation, pools, handoff_hash = load_inputs(base, config, setting, seed)
    synthetic = pools[condition]
    relative = Path(condition) / setting / f"seed_{seed}"
    print(f"{relative}: {len(real)} real + {len(synthetic)} synthetic", flush=True)
    if not execute:
        return
    lock_path = base / "04_checkpoints/.matched_locks" / relative.with_suffix(".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = train_classifier(real + synthetic, validation, condition, setting, seed, config,
                                  base_path=base)
        folder = base / "04_checkpoints" / relative
        for source, destination in (
            ("validation_predictions.jsonl", base / "05_results/validation_predictions" / relative.with_suffix(".jsonl")),
            ("stage_log.csv", base / "06_cost_logs/training" / relative.with_suffix(".csv")),
        ):
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists():
                require(file_sha256(destination) == file_sha256(folder / source),
                        f"Existing export differs: {destination}")
            else:
                temp = destination.with_name(destination.name + ".tmp")
                shutil.copyfile(folder / source, temp)
                temp.replace(destination)
        metrics = base / "05_results/metrics" / relative.with_suffix(".json")
        export = {**result, "module_c_manifest_sha256": handoff_hash,
                  "config_provenance_sha256": rows_digest([config])}
        if metrics.exists():
            require(json.loads(metrics.read_text()) == export, f"Existing metrics differ: {metrics}")
        else:
            write_json(metrics, export)
        print(f"Saved validation macro-F1 {result['macro_f1']:.4f} to {metrics}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-path", required=True)
    parser.add_argument("--condition", choices=CONDITIONS, nargs="+", required=True)
    parser.add_argument("--setting", choices=("low_resource", "imbalanced"), nargs="+")
    parser.add_argument("--seed", type=int, nargs="+")
    parser.add_argument("--run", action="store_true", help="Train after checking the matched inputs.")
    args = parser.parse_args()
    config = load_config()
    base = resolve_base_path(config, args.base_path)
    settings = args.setting or config["settings"]
    seeds = args.seed or config["seeds"]
    require(set(seeds) <= set(config["seeds"]), "Unknown seed.")
    for setting in settings:
        for seed in seeds:
            for condition in args.condition:
                run(base, config, setting, seed, condition, args.run)


if __name__ == "__main__":
    main()
