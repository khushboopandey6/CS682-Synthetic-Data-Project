"""Validation-selected supplementary RoBERTa experiment; one final test-reporting stage."""

import argparse
import copy
import fcntl
import json
import os
import shutil
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import inference, training
from src.classifier_pilot import write_csv
from src.project_config import (
    PROJECT_ROOT, file_sha256, load_config, read_jsonl, require, rows_digest, write_json,
)


def select_rate(records, config):
    """Use both declared conditions and only development-seed validation scores."""
    plan = config["classifier_pilot"]
    expected = {(float(rate), condition) for rate in plan["learning_rate_candidates"]
                for condition in plan["conditions"]}
    indexed = {}
    for row in records:
        key = (float(row["learning_rate"]), row["condition"])
        require(key in expected and key not in indexed and row["seed"] == plan["development_seed"]
                and row["setting"] == "low_resource", "Unexpected or repeated pilot trial.")
        require(0 <= row["accuracy"] <= 1, "Invalid validation accuracy.")
        indexed[key] = row
    require(set(indexed) == expected, "Complete every declared validation trial before selection.")
    rates = [{"learning_rate": float(rate), "mean_validation_accuracy": statistics.mean(
        indexed[float(rate), c]["accuracy"] for c in plan["conditions"])}
        for rate in plan["learning_rate_candidates"]]
    winner = min(rates, key=lambda r: (-r["mean_validation_accuracy"], r["learning_rate"]))
    selected = [indexed[winner["learning_rate"], c] for c in plan["conditions"]]
    headline = min(selected, key=lambda r: (-r["accuracy"], -r["macro_f1"], r["condition"]))["condition"]
    return winner, headline, rates


def copy_verified(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        require(file_sha256(source) == file_sha256(destination), f"Existing input differs: {destination}")
    else:
        shutil.copy2(source, destination)
    require(file_sha256(source) == file_sha256(destination), f"Input copy failed: {destination}")


def prepare_inputs(config, source, output):
    """Copy only training/validation inputs; the test file is copied after fitting ends."""
    release_path = source / "01_data/manifest.json"
    require(file_sha256(release_path) == config["source_data_manifest_sha256"], "Official data release differs.")
    release = json.loads(release_path.read_text())
    require(release["config"] == {k: config[k] for k in ("dataset", "settings", "seeds")},
            "Supplementary experiment must retain the official sampling protocol.")
    paths = ["manifest.json", "validation.jsonl", "label_mapping.json", "rare_classes.json"]
    paths.extend(f"low_resource/seed_{seed}.jsonl" for seed in config["seeds"])
    for relative in paths:
        path = source / "01_data" / relative
        if relative in release["datasets"]:
            inference._released_rows(path, release["datasets"][relative])
        elif relative in release["metadata_files"]:
            require(file_sha256(path) == release["metadata_files"][relative], "Official metadata differs.")
        copy_verified(path, output / "01_data" / relative)
    validation = read_jsonl(output / "01_data/validation.jsonl")
    rows = {}
    for seed in config["seeds"]:
        real = read_jsonl(output / f"01_data/low_resource/seed_{seed}.jsonl")
        path = output / f"inputs/F1/low_resource/seed_{seed}.jsonl"
        require(file_sha256(path) == config["supplementary"]["f1_files_sha256"][seed], "F1 matched input changed.")
        synthetic = read_jsonl(path)
        require(all((r["source"], r["setting"], r["seed"]) == ("qwen", "low_resource", seed)
                    for r in synthetic), "Wrong synthetic setting/seed.")
        for condition, data in (("B1", real), ("F1", real + synthetic)):
            training._validate_rows(data, validation, condition, config["dataset"]["num_classes"])
            rows[condition, seed] = data
    return rows, validation


def checkpoint_entry(folder, condition, seed, rows, validation, config, base):
    run = json.loads((folder / "run_config.json").read_text())
    result = json.loads((folder / "results.json").read_text())
    spec = run["specification"]
    require(result["status"] == "completed" and run["fingerprint"] == result["fingerprint"] == rows_digest([spec]),
            f"Invalid checkpoint: {folder}")
    require((spec["condition"], spec["setting"], spec["seed"], spec["protocol_id"])
            == (condition, "low_resource", seed, config["protocol_id"])
            and spec["training"] == config["training"]
            and spec["trainer_source_sha256"] == file_sha256(Path(training.__file__))
            and spec["training_rows_sha256"] == rows_digest(rows)
            and spec["validation_rows_sha256"] == rows_digest(validation), "Checkpoint inputs/policy differ.")
    require(spec["mode"] == ("classifier_pilot" if seed == config["classifier_pilot"]["development_seed"] else "main"),
            "Unexpected checkpoint phase.")
    training._checkpoint_files(folder)
    files = sorted(p for p in (folder / "best_model").rglob("*") if p.is_file())
    files += [folder / "run_config.json", folder / "results.json"]
    return {"condition": condition, "setting": "low_resource", "seed": seed, "folder": folder,
            "reused": False, "validation_result": result,
            "shared_training_policy_sha256": inference._shared_policy(config, base),
            "checkpoint_sha256": {p.relative_to(folder).as_posix(): file_sha256(p) for p in files}}


def run(config_path, source, execute=False):
    config = load_config(config_path)
    output = (PROJECT_ROOT / config["paths"]["base_path"]).resolve()
    plan = config["classifier_pilot"]
    print(f"Plan: {len(plan['learning_rate_candidates']) * len(plan['conditions'])} validation pilots; "
          "4 new final fits; 2 selected pilot reuses; 6 final test reports.", flush=True)
    if not execute:
        return
    device = training.select_device()
    require(device.type == "mps", f"This local experiment requires MPS; selected {device}.")
    root = output / "run"
    root.mkdir(parents=True, exist_ok=True)
    with (root / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = {"status": "running", "phase": "preparing", "pid": os.getpid(), "device": str(device),
                 "pilot_fits_planned": 6, "new_final_fits_planned": 4, "test_opened": False}

        def update(**changes):
            state.update(changes)
            write_json(root / "status.json", state)

        update()
        try:
            copy_verified(config_path, output / "configs/pilot.yaml")
            copy_verified(Path(__file__), output / "configs/execution_source.py")
            data, validation = prepare_inputs(config, source, output)
            trials = []
            for rate in plan["learning_rate_candidates"]:
                for condition in plan["conditions"]:
                    seed = plan["development_seed"]
                    update(phase="validation_pilot", current_condition=condition,
                           current_learning_rate=rate, pilot_fits_completed=len(trials))
                    folder = output / f"04_checkpoints/pilot/lr_{rate:.0e}/{condition}/low_resource/seed_{seed}"
                    result = training.train_classifier(data[condition, seed], validation, condition, "low_resource",
                        seed, config, base_path=output, output_dir=folder, pilot_learning_rate=rate)
                    trials.append({**result, "learning_rate": float(rate), "folder": str(folder)})
                    write_csv(output / "05_results/pilot_trials.csv", [
                        {k: r[k] for k in ("condition", "setting", "seed", "learning_rate", "accuracy",
                                         "macro_f1", "best_epoch", "epochs_run", "total_seconds", "folder")}
                        for r in trials])
            winner, headline, rates = select_rate(trials, config)
            selected = copy.deepcopy(config)
            selected["status"] = "frozen"
            selected["training"]["learning_rate"] = winner["learning_rate"]
            selected["classifier_pilot"]["selection"] = {
                **winner, "headline_condition": headline, "test_used_for_selection": False,
                "data_manifest_sha256": config["source_data_manifest_sha256"],
            }
            write_json(output / "configs/frozen_selection.json",
                       {"selection": winner, "headline_condition": headline,
                        "test_used_for_selection": False, "source_config_sha256": file_sha256(config_path),
                        "config": selected})
            write_csv(output / "05_results/pilot_rates.csv", rates)
            print(f"Frozen LR {winner['learning_rate']}; validation-selected headline condition {headline}.", flush=True)
            entries, completed = [], 0
            for condition in plan["conditions"]:
                for seed in config["seeds"]:
                    update(phase="final_training", current_condition=condition, current_seed=seed,
                           final_entries_completed=completed)
                    if seed == plan["development_seed"]:
                        trial = next(r for r in trials if r["condition"] == condition
                                     and r["learning_rate"] == winner["learning_rate"])
                        folder = Path(trial["folder"])
                    else:
                        folder = output / f"04_checkpoints/main/{condition}/low_resource/seed_{seed}"
                        training.train_classifier(data[condition, seed], validation, condition, "low_resource",
                                                  seed, selected, base_path=output, output_dir=folder)
                    entries.append(checkpoint_entry(folder, condition, seed, data[condition, seed],
                                                    validation, selected, output))
                    completed += 1
            # All choices and fits are fixed before reading any test examples.
            update(phase="test_reporting", test_opened=True, final_entries_completed=completed)
            copy_verified(source / "01_data/test.jsonl", output / "01_data/test.jsonl")
            rows, test_sha, release_sha = inference._official_test(selected, output)
            reports = [inference._report_entry(e, rows, selected, output, test_sha, release_sha, {}) for e in entries]
            summary = []
            for condition in plan["conditions"]:
                part = [r for r in reports if r["condition"] == condition]
                record = {"condition": condition, "model": selected["training"]["model"], "n_seeds": len(part)}
                for metric in ("accuracy", "macro_f1", "rare_class_f1", "rare_class_recall"):
                    values = [r[metric] for r in part]
                    record[metric + "_mean"] = statistics.mean(values)
                    record[metric + "_sd"] = statistics.stdev(values)
                summary.append(record)
            write_csv(output / "05_results/score_summary.csv", summary)
            write_csv(output / "05_results/test_results.csv", [{k: r[k] for k in (
                "condition", "seed", "accuracy", "macro_f1", "best_epoch", "epochs_run", "test_rows",
                "real_count", "synthetic_count", "additional_inference_seconds")} for r in reports])
            score = next(r["accuracy_mean"] for r in summary if r["condition"] == headline)
            reference = config["supplementary"]["benchmark_reference_accuracy"]
            update(status="completed", phase="completed", validation_selected_condition=headline,
                   validation_selected_test_accuracy=score, reference_accuracy=reference,
                   reference_gap_percentage_points=100 * (score - reference), summary=summary)
            print(f"Complete: validation-selected {headline} accuracy={score:.4f}; "
                  f"gap to reference={100 * (score-reference):+.2f} percentage points.", flush=True)
        except Exception as error:
            update(status="failed", error=f"{type(error).__name__}: {error}")
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/roberta_accuracy_pilot.yaml")
    parser.add_argument("--source-base", type=Path, default=PROJECT_ROOT / "artifacts/CS682_Project")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    run(args.config.resolve(), args.source_base.resolve(), args.run)
