"""Run Module C against a released training split and B1 handoff."""

import argparse
import fcntl
import json
import math
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from . import filtering, training
from .project_config import (
    file_sha256, load_config, read_jsonl, require, resolve_base_path,
    write_json, write_jsonl,
)


def _verify_file(base, path, record):
    require(path.resolve().is_relative_to(base) and record["path"] == path.relative_to(base).as_posix(),
            f"Unexpected handoff path: {path}")
    require(path.is_file() and path.stat().st_size == record["bytes"]
            and file_sha256(path) == record["sha256"], f"Missing or changed handoff file: {path}")


def _load_inputs(config, base, setting, seed, raw_path):
    protocol = config["protocol_id"]
    index_path = base / "handoff" / f"{protocol}_b1_checkpoints.json"
    index = json.loads(index_path.read_text())
    require(index["protocol_id"] == protocol, "Wrong B1 handoff protocol.")
    manifest = base / "01_data/manifest.json"
    _verify_file(base, manifest, index["data_manifest"])
    require(index["data_manifest"]["sha256"] == config["classifier_pilot"]["selection"]["data_manifest_sha256"],
            "The B1 handoff does not use the configured official data release.")
    relative = Path(setting) / f"seed_{seed}.jsonl"
    train_path = base / "01_data" / relative
    validation_path = base / "01_data/validation.jsonl"
    train_records = [row for row in index["training_data"] if row["path"] == f"01_data/{relative.as_posix()}"]
    require(len(train_records) == 1, "Missing or ambiguous official training split.")
    _verify_file(base, train_path, train_records[0])
    _verify_file(base, validation_path, index["validation_data"])

    entries = [row for row in index["checkpoints"] if
               (row["condition"], row["setting"], row["seed"], row["status"]) == ("B1", setting, seed, "verified")]
    require(len(entries) == 1, "Missing or ambiguous verified B1 handoff for this setting and seed.")
    entry = entries[0]
    folder = base / "04_checkpoints/B1" / setting / f"seed_{seed}"
    best = folder / "best_model"
    require(entry["model_directory"] == best.relative_to(base).as_posix()
            and entry["model_revision"] == config["training"]["model_revision"],
            "Unexpected B1 model directory or pretrained revision.")
    records = {row["path"]: row for row in entry["files"]}
    predictions_path = folder / "validation_predictions.jsonl"
    specification_path = folder / "run_config.json"
    model_files = sorted(path for path in best.rglob("*") if path.is_file())
    require({"config.json", "tokenizer_config.json"} <= {path.name for path in model_files}
            and any(path.name in {"model.safetensors", "pytorch_model.bin"} for path in model_files),
            f"Incomplete B1 checkpoint: {best}")
    for path in [predictions_path, specification_path, *model_files]:
        relative_path = path.relative_to(base).as_posix()
        require(relative_path in records, f"B1 artifact is absent from the handoff index: {path}")
        _verify_file(base, path, records[relative_path])
    specification = json.loads(specification_path.read_text())["specification"]
    require(specification["training"] == config["training"], "B1 training configuration differs.")

    real, validation = read_jsonl(train_path), read_jsonl(validation_path)
    validation_predictions, raw = read_jsonl(predictions_path), read_jsonl(raw_path)
    num_classes = config["dataset"]["num_classes"]
    require(len(validation_predictions) == len(validation), "B1 validation prediction count differs.")
    for row, prediction in zip(validation, validation_predictions):
        confidence = prediction["confidence"]
        require((prediction["id"], prediction["true_label"]) == (row["id"], row["label"])
                and (prediction["condition"], prediction["setting"], prediction["seed"], prediction["split"])
                == ("B1", setting, seed, "validation")
                and type(prediction["predicted_label"]) is int and 0 <= prediction["predicted_label"] < num_classes
                and math.isfinite(confidence) and 0 <= confidence <= 1,
                "B1 validation prediction identity or confidence differs.")
    ids = {row["id"] for row in [*real, *validation]}
    for row in raw:
        require(isinstance(row["id"], str) and row["id"] and row["id"] not in ids
                and isinstance(row["text"], str) and row["text"].strip()
                and type(row["label"]) is int and 0 <= row["label"] < num_classes
                and (row["source"], row["setting"], row["seed"]) == ("qwen", setting, seed),
                f"Invalid or duplicate raw record: {row['id']}")
        ids.add(row["id"])
    provenance = {
        "protocol_id": protocol, "teacher_run_id": entry["run_id"],
        "teacher_model_revision": entry["model_revision"],
        "teacher_artifacts": {path.relative_to(base).as_posix(): records[path.relative_to(base).as_posix()]["sha256"]
                              for path in [predictions_path, specification_path, *model_files]},
        "official_data_manifest_sha256": index["data_manifest"]["sha256"],
        "real_sha256": train_records[0]["sha256"], "validation_sha256": index["validation_data"]["sha256"],
        "raw_sha256": file_sha256(raw_path),
    }
    return real, raw, validation_predictions, best, provenance


def _predict(rows, checkpoint, config, libraries, device):
    torch = libraries.torch
    tokenizer = libraries.AutoTokenizer.from_pretrained(str(checkpoint), local_files_only=True)
    model = libraries.AutoModelForSequenceClassification.from_pretrained(
        str(checkpoint), local_files_only=True, attn_implementation="eager",
    ).float().to(device).eval()
    require(model.config.num_labels == config["dataset"]["num_classes"], "B1 label count differs.")
    policy = config["training"]
    predictions = {}
    with torch.inference_mode():
        for start in range(0, len(rows), policy["eval_batch_size"]):
            batch = rows[start:start + policy["eval_batch_size"]]
            inputs = tokenizer([row["text"] for row in batch], padding=True, truncation=True,
                               max_length=policy["max_length"], return_tensors="pt")
            logits = model(**{key: value.to(device) for key, value in inputs.items()}).logits
            confidence, labels = torch.softmax(logits.float(), dim=-1).max(dim=-1)
            for row, label, score in zip(batch, labels.cpu().tolist(), confidence.cpu().tolist()):
                predictions[row["id"]] = label, score
    return predictions


def run_filtering(config, base, setting, seed, raw_path):
    base = Path(base).resolve()
    require(setting in config["settings"] and seed in config["seeds"], "Unknown setting or seed.")
    lock_path = base / "03_filtered_data" / ".locks" / setting / f"seed_{seed}.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        return _run_filtering(config, base, setting, seed, raw_path)


def _run_filtering(config, base, setting, seed, raw_path):
    real, raw, validation_predictions, checkpoint, provenance = _load_inputs(config, base, setting, seed, raw_path)
    from sentence_transformers import SentenceTransformer

    libraries = training._libraries()
    device = training.select_device(config["training"].get("device", "auto"), libraries.torch)
    runtime = training._runtime(libraries, device)
    settings = config["filtering"]
    ratio = config["augmentation"]["primary_ratio"]
    targets = {label: int(count * ratio) for label, count in Counter(row["label"] for row in real).items()}
    root = base / "03_filtered_data"
    relative = Path(setting) / f"seed_{seed}"
    manifest_path = root / "matched" / "manifests" / relative.with_suffix(".json")
    require(not manifest_path.exists(), f"Completed filtering output already exists: {manifest_path}")

    start_time = datetime.now(timezone.utc).isoformat()
    started = time.perf_counter()
    decisions = {}
    decisions["F0"] = filtering.filter_f0(raw)
    f1_started = time.perf_counter()
    model = SentenceTransformer(settings["embedding_model"], device=str(device),
                                revision=settings.get("embedding_model_revision"))
    decisions["F1"] = filtering.filter_duplicates(
        raw, real, lambda texts: model.encode(texts, convert_to_numpy=True, show_progress_bar=False),
        settings["duplicate_threshold"],
    )
    del model
    training._release(libraries.torch, device)
    f2_started = time.perf_counter()
    threshold, scores = filtering.select_confidence_threshold(
        validation_predictions, settings["confidence_threshold_candidates"],
    )
    predictions = _predict(raw, checkpoint, config, libraries, device) if raw else {}
    decisions["F2"] = filtering.filter_label_agreement(raw, predictions, threshold, config["dataset"]["num_classes"])
    matching_started = time.perf_counter()
    raw_by_id = {row["id"]: row for row in raw}
    accepted = {condition: [raw_by_id[row["id"]] for row in decisions[condition] if row["accepted"]]
                for condition in filtering.CONDITIONS}
    matched = filtering.match_class_counts(accepted, targets, seed)
    stats = filtering.acceptance_statistics(real, raw, accepted, matched, targets)
    elapsed = time.perf_counter() - started
    stage_seconds = {"F0": f1_started - started, "F1": f2_started - f1_started,
                     "F2": matching_started - f2_started, "matching_and_statistics": time.perf_counter() - matching_started}
    identity = {"setting": setting, "seed": seed}
    outputs = []
    for condition in filtering.CONDITIONS:
        for directory, rows in ((condition, accepted[condition]), (f"matched/{condition}", matched[condition]),
                                (f"filtering_decisions/{condition}", decisions[condition])):
            path = root / directory / relative.with_suffix(".jsonl")
            write_jsonl(path, rows)
            outputs.append(path)
    statistics_path = root / "acceptance_statistics" / relative.with_suffix(".json")
    write_json(statistics_path, {**identity, "f2_threshold": threshold, "validation_threshold_scores": scores,
                                 "conditions": stats})
    log_path = base / "06_cost_logs/filtering" / relative.with_suffix(".json")
    write_json(log_path, {
        **identity, "stage": "filtering", "start_time": start_time,
        "end_time": datetime.now(timezone.utc).isoformat(), "wall_time_seconds": elapsed,
        "runtime": runtime, "stage_seconds": stage_seconds, "raw_example_count": len(raw),
        "accepted_example_count": {key: len(value) for key, value in accepted.items()},
        "matched_example_count": {key: len(value) for key, value in matched.items()},
        "filtering_config": settings, "teacher_run_id": provenance["teacher_run_id"],
    })
    outputs.extend([statistics_path, log_path])
    write_json(manifest_path, {
        **identity, **provenance, "filtering_config": settings, "target_ratio": ratio,
        "f2_threshold": threshold, "real_count": len(real),
        "matched_counts": {key: len(value) for key, value in matched.items()},
        "artifacts": {str(path.relative_to(base)): file_sha256(path) for path in outputs},
    })
    return manifest_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--base-path", type=Path)
    parser.add_argument("--setting", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--raw", type=Path, help="Override the raw JSONL path for this setting and seed.")
    args = parser.parse_args()
    config = load_config(args.config)
    base = resolve_base_path(config, args.base_path)
    raw = args.raw or base / "02_synthetic_raw" / args.setting / f"seed_{args.seed}.jsonl"
    print(run_filtering(config, base, args.setting, args.seed, raw))


if __name__ == "__main__":
    main()
