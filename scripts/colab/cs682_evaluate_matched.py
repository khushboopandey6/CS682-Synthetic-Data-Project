"""Report held-out test metrics for the complete frozen matched matrix."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from cs682_train_matched import CONDITIONS, load_inputs
from src import inference, training
from src.project_config import file_sha256, load_config, require, resolve_base_path, rows_digest


def evaluate(config, base):
    require(config["status"] == "frozen", "Expected a frozen training protocol.")
    policy = inference._shared_policy(config, base)
    entries = []
    for setting in config["settings"]:
        for seed in config["seeds"]:
            real, validation, pools, handoff = load_inputs(base, config, setting, seed)
            for condition in CONDITIONS:
                relative = Path(condition) / setting / f"seed_{seed}"
                folder = base / "04_checkpoints" / relative
                run = json.loads((folder / "run_config.json").read_text())
                result = json.loads((folder / "results.json").read_text())
                export = json.loads((base / "05_results/metrics" / relative.with_suffix(".json")).read_text())
                expected = {**result, "module_c_manifest_sha256": handoff,
                            "config_provenance_sha256": rows_digest([config])}
                spec = run["specification"]
                require(export == expected and result["status"] == "completed"
                        and run["fingerprint"] == result["fingerprint"] == rows_digest([spec]),
                        f"Incomplete or mismatched training artifacts: {relative}")
                require((spec["condition"], spec["setting"], spec["seed"], spec["mode"], spec["protocol_id"])
                        == (condition, setting, seed, "main", config["protocol_id"])
                        and spec["training"] == config["training"]
                        and spec["trainer_source_sha256"] == file_sha256(Path(training.__file__))
                        and spec["training_rows_sha256"] == rows_digest(real + pools[condition])
                        and spec["validation_rows_sha256"] == rows_digest(validation),
                        f"Training protocol or dataset differs: {relative}")
                training._checkpoint_files(folder)
                paths = sorted(path for path in (folder / "best_model").rglob("*") if path.is_file())
                paths += [folder / "run_config.json", folder / "results.json"]
                entries.append({
                    "condition": condition, "setting": setting, "seed": seed, "folder": folder,
                    "reused": False, "validation_result": result, "shared_training_policy_sha256": policy,
                    "checkpoint_sha256": {path.relative_to(folder).as_posix(): file_sha256(path) for path in paths},
                })

    rows, test_hash, manifest_hash = inference._official_test(config, base)
    reports = [inference._report_entry(entry, rows, config, base, test_hash, manifest_hash, {})
               for entry in entries]
    fields = (
        "setting", "condition", "seed", "test_rows", "macro_f1", "accuracy",
        "rare_class_f1", "rare_class_recall", "real_count", "synthetic_count",
        "best_epoch", "epochs_run", "checkpoint_fingerprint",
    )
    output = base / "05_results/metrics/matched_test_results.csv"
    inference.write_csv(output, [{key: report[key] for key in fields} for report in reports])
    print(f"Saved {len(reports)} held-out test reports to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-path", required=True)
    args = parser.parse_args()
    configuration = load_config()
    evaluate(configuration, resolve_base_path(configuration, args.base_path))
