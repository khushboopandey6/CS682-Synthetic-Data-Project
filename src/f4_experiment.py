"""Supplementary F4 intersection, matched comparisons and shared-trainer execution."""

import json
import random
import statistics
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path

from . import inference, synthetic_runs, training
from .classifier_pilot import write_csv
from .project_config import file_sha256, read_jsonl, require, rows_digest, write_json, write_jsonl

SCOPES = ("reuse_quotas", "f4_vs_f2", "four_way")


def _index(rows, name):
    require(all(isinstance(row.get("id"), str) and row["id"] for row in rows), f"Invalid IDs: {name}")
    indexed = {row["id"]: row for row in rows}
    require(len(indexed) == len(rows), f"Duplicate IDs: {name}")
    return indexed


def intersect_decisions(raw, f1, f2, setting, seed, num_classes):
    """Intersect independent pre-matching decisions, retaining each original raw row."""
    original = _index(raw, "raw pool")
    decisions = {"F1": _index(f1, "F1 decisions"), "F2": _index(f2, "F2 decisions")}
    for condition, indexed in decisions.items():
        require(set(indexed) == set(original), f"Missing or extra {condition} decision records.")
        for identifier, row in original.items():
            decision = indexed[identifier]
            require(type(row.get("label")) is int and 0 <= row["label"] < num_classes
                    and isinstance(row.get("text"), str) and row["text"].strip()
                    and (row.get("source"), row.get("setting"), row.get("seed")) == ("qwen", setting, seed),
                    f"Invalid raw row: {identifier}")
            require(all(decision.get(key) == value for key, value in row.items()),
                    f"Decision text, label or provenance differs: {condition}/{identifier}")
            require(decision.get("filter") == condition and type(decision.get("accepted")) is bool,
                    f"Invalid {condition} acceptance decision: {identifier}")
            require((decision.get("rejection_reason") is None) == decision["accepted"],
                    f"Inconsistent rejection reason: {condition}/{identifier}")
    output = []
    for row in raw:
        a, b = (decisions[c][row["id"]]["accepted"] for c in ("F1", "F2"))
        reason = None if a and b else "both" if not a and not b else "F1_only" if not a else "F2_only"
        output.append({**row, "filter": "F4", "accepted": a and b,
                       "f1_accepted": a, "f2_accepted": b, "rejection_reason": reason})
    return output


def inspect_pool(config, base, setting, seed):
    """Read and verify one released pool. No files are written and no test data is opened."""
    base = Path(base)
    real, validation = synthetic_runs._released_real(config, base, setting, seed)
    release = json.loads((base / "01_data/manifest.json").read_text())
    hashes = {}

    def checked(relative, expected=None):
        path = base / relative
        digest = file_sha256(path)
        require(expected is None or digest == expected, f"Artifact checksum differs: {relative}")
        hashes[relative] = digest
        return path

    for name in ("label_mapping.json", "rare_classes.json"):
        checked(f"01_data/{name}", release["metadata_files"][name])
    for relative in ("01_data/manifest.json", "01_data/validation.jsonl", f"01_data/{setting}/seed_{seed}.jsonl"):
        checked(relative)
    relative = f"03_filtered_data/matched/manifests/{setting}/seed_{seed}.json"
    manifest = json.loads(checked(relative).read_text())
    require((manifest["protocol_id"], manifest["setting"], manifest["seed"])
            == (config["protocol_id"], setting, seed), "Wrong filtering manifest identity.")
    require(manifest["official_data_manifest_sha256"] == hashes["01_data/manifest.json"]
            and manifest["real_sha256"] == hashes[f"01_data/{setting}/seed_{seed}.jsonl"]
            and manifest["validation_sha256"] == hashes["01_data/validation.jsonl"]
            and manifest["real_count"] == len(real), "Filtering used a different data release.")
    require(manifest["filtering_config"] == config["filtering"]
            and manifest["target_ratio"] == config["augmentation"]["primary_ratio"], "Filtering policy differs.")
    raw = read_jsonl(checked(f"02_synthetic_raw/{setting}/seed_{seed}.jsonl", manifest["raw_sha256"]))
    original = _index(raw, "raw pool")
    require(not set(original) & {row["id"] for row in real + validation}, "Raw IDs overlap real or validation data.")

    def artifact(relative):
        return read_jsonl(checked(relative, manifest["artifacts"][relative]))

    decisions = {c: artifact(f"03_filtered_data/filtering_decisions/{c}/{setting}/seed_{seed}.jsonl")
                 for c in ("F1", "F2")}
    f4 = intersect_decisions(raw, decisions["F1"], decisions["F2"], setting, seed, config["dataset"]["num_classes"])
    accepted, matched, counts = {}, {}, {}
    for condition in ("F0", "F1", "F2"):
        accepted[condition] = artifact(f"03_filtered_data/{condition}/{setting}/seed_{seed}.jsonl")
        accepted_ids = _index(accepted[condition], f"{condition} accepted")
        expected = set(original) if condition == "F0" else {
            row["id"] for row in decisions[condition] if row["accepted"]}
        require(set(accepted_ids) == expected and all(row == original[row["id"]] for row in accepted_ids.values()),
                f"Accepted {condition} rows differ from original decisions.")
        matched[condition] = artifact(f"03_filtered_data/matched/{condition}/{setting}/seed_{seed}.jsonl")
        indexed = _index(matched[condition], f"{condition} matched")
        require(set(indexed) <= expected and all(row == original[row["id"]] for row in indexed.values()),
                f"Matched {condition} rows are not original accepted rows.")
        require(len(indexed) == manifest["matched_counts"][condition], "Matched manifest count differs.")
        counts[condition] = Counter(row["label"] for row in matched[condition])
    require(counts["F0"] == counts["F1"] == counts["F2"], "Existing per-intent quotas differ.")
    accepted["F4"] = [original[row["id"]] for row in f4 if row["accepted"]]
    rare = set(training._rare_ids(base, config["dataset"]["num_classes"]))
    raw_counts = Counter(row["label"] for row in raw)
    kept = {c: Counter(row["label"] for row in rows) for c, rows in accepted.items()}
    real_counts = Counter(row["label"] for row in real)
    per_class = []
    for label in range(config["dataset"]["num_classes"]):
        quota, available = counts["F0"][label], kept["F4"][label]
        require(quota <= round(real_counts[label] * config["augmentation"]["primary_ratio"]),
                "Existing quota exceeds the augmentation target.")
        per_class.append({"setting": setting, "seed": seed, "label": label, "rare_class": label in rare,
                          "raw_count": raw_counts[label], "f1_count": kept["F1"][label],
                          "f2_count": kept["F2"][label], "f4_count": available,
                          "f4_acceptance_rate": available / raw_counts[label] if raw_counts[label] else None,
                          "existing_quota": quota, "shortfall": max(0, quota - available),
                          "revised_quota": min(quota, available), "zero_f4": available == 0})
    return {"setting": setting, "seed": seed, "real": real, "validation": validation,
            "raw": raw, "accepted": accepted, "matched": matched, "decisions": f4,
            "per_class": per_class, "source_sha256": hashes}


def analyze(config, base):
    """Inspect the entire six-pool matrix before proposing a supplementary scope."""
    started = time.perf_counter()
    pools = [inspect_pool(config, base, setting, seed) for setting in config["settings"] for seed in config["seeds"]]
    per_class = [row for pool in pools for row in pool["per_class"]]
    summaries = []
    for pool in pools:
        rows = pool["per_class"]
        shortage = sum(row["shortfall"] for row in rows)
        for group in ("all", "rare", "common"):
            selected = [r for r in rows if group == "all" or r["rare_class"] == (group == "rare")]
            raw = sum(r["raw_count"] for r in selected)
            totals = {key: sum(r[key] for r in selected) for key in
                      ("raw_count", "f1_count", "f2_count", "f4_count", "existing_quota", "shortfall", "revised_quota")}
            summaries.append({"setting": pool["setting"], "seed": pool["seed"], "group": group, **totals,
                              "f4_acceptance_rate": totals["f4_count"] / raw if raw else None,
                              "f4_retained_from_f2": totals["f4_count"] / totals["f2_count"] if totals["f2_count"] else None,
                              "zero_f4_classes": sum(r["zero_f4"] for r in selected),
                              "comparator_data_unchanged": shortage == 0,
                              "pair_additional_fits": 1 if shortage == 0 else 2,
                              "four_way_additional_fits": 1 if shortage == 0 else 4})
    overall = [r for r in summaries if r["group"] == "all"]
    rejection_counts = Counter(row["rejection_reason"] or "accepted" for pool in pools for row in pool["decisions"])
    report = {"config_sha256": rows_digest([config]), "per_class": per_class, "summary": summaries,
              "rejection_counts": dict(rejection_counts),
              "analysis_seconds": time.perf_counter() - started,
              "pair_additional_fits": sum(r["pair_additional_fits"] for r in overall),
              "four_way_additional_fits": sum(r["four_way_additional_fits"] for r in overall),
              "unchanged_quota_combinations": sum(r["comparator_data_unchanged"] for r in overall),
              "recommendation": "no_go" if any(r["revised_quota"] == 0 for r in overall) else
                                "reuse_quotas" if all(r["comparator_data_unchanged"] for r in overall) else "f4_vs_f2",
              "note": "Fit counts assume existing comparator checkpoints pass provenance verification; test scores were not read."}
    return pools, report


def estimate_runtime(config, base, pools):
    """Coarse estimates from observed same-model, same-policy runs, separated by device."""
    base = Path(base)
    observations = defaultdict(list)
    trainer_sha = file_sha256(Path(training.__file__))
    for path in (base / "04_checkpoints").glob("*/*/seed_*/results.json"):
        result = json.loads(path.read_text())
        run_path = path.parent / "run_config.json"
        if not run_path.is_file():
            continue
        spec = json.loads(run_path.read_text())["specification"]
        if (result.get("status") == "completed" and result.get("training_rows", 0) > 0
                and result.get("trainer_source_sha256") == trainer_sha
                and spec.get("training") == config["training"]):
            observations[result["device"].split(":")[0]].append(result)
    work = {"f4_vs_f2": 0, "four_way": 0}
    for pool in pools:
        rows = pool["per_class"]
        unchanged = all(r["shortfall"] == 0 for r in rows)
        workload = len(pool["real"]) + sum(r["revised_quota"] for r in rows)
        work["f4_vs_f2"] += workload * (1 if unchanged else 2)
        work["four_way"] += workload * (1 if unchanged else 4)
    estimates = []
    for device in ("cuda", "mps", "cpu"):
        observed = observations[device]
        seconds_per_row = statistics.median(r["total_seconds"] / r["training_rows"] for r in observed) if observed else None
        for scope, workload in work.items():
            estimates.append({"device": device, "scope": scope, "observed_fits": len(observed),
                              "estimated_minutes": seconds_per_row * workload / 60 if observed else None,
                              "hardware": "; ".join(sorted({r.get("hardware", "unknown") for r in observed})),
                              "basis": "median observed elapsed seconds per training row; early stopping may change runtime"
                                       if observed else "No observed fit on this device; no runtime estimate available"})
    return estimates


def _write_once(path, value, jsonl=False):
    path = Path(path)
    if path.exists():
        existing = read_jsonl(path) if jsonl else json.loads(path.read_text())
        require(existing == value, f"Existing supplementary output differs: {path}")
    else:
        (write_jsonl if jsonl else write_json)(path, value)


def sample_rows(rows, quotas, seed, condition):
    groups = defaultdict(list)
    for row in rows:
        groups[row["label"]].append(row)
    selected = []
    for label, count in sorted(quotas.items()):
        require(len(groups[label]) >= count, f"Insufficient {condition} examples for class {label}.")
        rng = random.Random(f"f4/{seed}/{label}/{condition}")
        selected.extend(rng.sample(sorted(groups[label], key=lambda row: row["id"]), count))
    return selected


def prepare(config, base, pools, scope):
    """Write only supplementary datasets after the notebook's explicit scope selection."""
    require(scope in SCOPES, f"Select an approved scope from {SCOPES}.")
    base = Path(base)
    plans = []
    conditions = ("F2", "F4") if scope == "f4_vs_f2" else ("F0", "F1", "F2", "F4")
    for pool in pools:
        setting, seed = pool["setting"], pool["seed"]
        require(all(file_sha256(base / p) == digest for p, digest in pool["source_sha256"].items()),
                "Inputs changed after feasibility analysis; rerun analysis.")
        unchanged = all(row["shortfall"] == 0 for row in pool["per_class"])
        require(scope != "reuse_quotas" or unchanged, "F4 cannot satisfy existing quotas; select a supplementary scope.")
        quotas = {r["label"]: r["existing_quota"] if unchanged else r["revised_quota"] for r in pool["per_class"]}
        require(sum(quotas.values()) > 0, f"No F4 augmentation survives for {setting}/{seed}; do not train this comparison.")
        root = base / "03_filtered_data/supplementary_f4"
        _write_once(root / "filtering_decisions" / setting / f"seed_{seed}.jsonl", pool["decisions"], True)
        _write_once(root / "accepted" / setting / f"seed_{seed}.jsonl", pool["accepted"]["F4"], True)
        _write_once(root / "acceptance_statistics" / setting / f"seed_{seed}.json", {
            "per_class": pool["per_class"],
            "rejection_counts": dict(Counter(r["rejection_reason"] or "accepted" for r in pool["decisions"]))})
        for condition in conditions:
            reuse = condition != "F4" and unchanged
            rows = pool["matched"][condition] if reuse else sample_rows(pool["accepted"][condition], quotas, seed, condition)
            relative = Path(scope) / condition / setting / f"seed_{seed}"
            dataset = root / "matched" / relative.with_suffix(".jsonl")
            _write_once(dataset, rows, True)
            manifest = {"scope": scope, "condition": condition, "setting": setting, "seed": seed,
                        "protocol_id": config["protocol_id"], "config_sha256": rows_digest([config]),
                        "adapter_sha256": file_sha256(Path(__file__)),
                        "trainer_sha256": file_sha256(Path(training.__file__)),
                        "source_sha256": pool["source_sha256"], "quotas": {str(k): v for k, v in quotas.items()},
                        "rows_sha256": rows_digest(rows), "dataset_sha256": file_sha256(dataset),
                        "reuse_primary": reuse, "method": "intersection of independent pre-matching F1/F2 decisions"}
            path = root / "manifests" / relative.with_suffix(".json")
            _write_once(path, manifest)
            plans.append({**manifest, "manifest_path": path, "dataset_path": dataset,
                          "folder": base / "04_checkpoints/supplementary_f4" / relative,
                          "output_relative": relative, "real": pool["real"], "validation": pool["validation"]})
    return plans


@contextmanager
def _f4_condition():
    # Register the supplementary name in memory; keep the frozen trainer file/checksums intact.
    original = training.CONDITIONS
    training.CONDITIONS = original | {"F4"}
    try:
        yield
    finally:
        training.CONDITIONS = original


def _verify_plan(config, base, plan):
    manifest = json.loads(plan["manifest_path"].read_text())
    require(manifest["config_sha256"] == rows_digest([config])
            and manifest["adapter_sha256"] == file_sha256(Path(__file__))
            and manifest["trainer_sha256"] == file_sha256(Path(training.__file__)), "Experiment code/config changed.")
    require(all(file_sha256(Path(base) / p) == sha for p, sha in manifest["source_sha256"].items()), "Source artifacts changed.")
    rows = read_jsonl(plan["dataset_path"])
    require(file_sha256(plan["dataset_path"]) == manifest["dataset_sha256"]
            and rows_digest(rows) == manifest["rows_sha256"], "Supplementary dataset changed.")
    require(rows_digest(plan["real"]) == rows_digest(read_jsonl(Path(base) / f"01_data/{plan['setting']}/seed_{plan['seed']}.jsonl"))
            and rows_digest(plan["validation"]) == rows_digest(read_jsonl(Path(base) / "01_data/validation.jsonl")),
            "In-memory real or validation inputs changed.")
    return rows


def checkpoint_entry(config, base, plan):
    """Verify exact training inputs, policy and checkpoint identity before reuse or test access."""
    rows = _verify_plan(config, base, plan)
    if plan["reuse_primary"]:
        entry = synthetic_runs._synthetic_entry(config, Path(base), plan["setting"], plan["seed"], plan["condition"],
                                                inference._shared_policy(config, Path(base)))
        require(rows_digest(plan["real"] + rows) == json.loads((entry["folder"] / "run_config.json").read_text())[
            "specification"]["training_rows_sha256"], "Existing comparator input differs.")
        return entry
    folder = plan["folder"]
    run = json.loads((folder / "run_config.json").read_text())
    result = json.loads((folder / "results.json").read_text())
    spec = run["specification"]
    require(result["status"] == "completed" and run["fingerprint"] == result["fingerprint"] == rows_digest([spec]),
            f"Incomplete or changed run: {folder}")
    require((spec["condition"], spec["setting"], spec["seed"], spec["protocol_id"], spec["mode"])
            == (plan["condition"], plan["setting"], plan["seed"], config["protocol_id"], "main")
            and spec["training"] == config["training"] and spec["trainer_source_sha256"] == plan["trainer_sha256"]
            and spec["training_rows_sha256"] == rows_digest(plan["real"] + rows)
            and spec["validation_rows_sha256"] == rows_digest(plan["validation"]), "Checkpoint policy/input mismatch.")
    training._checkpoint_files(folder)
    files = sorted(p for p in (folder / "best_model").rglob("*") if p.is_file())
    files += [folder / "run_config.json", folder / "results.json"]
    return {"condition": plan["condition"], "setting": plan["setting"], "seed": plan["seed"], "folder": folder,
            "reused": False, "validation_result": result,
            "shared_training_policy_sha256": inference._shared_policy(config, Path(base)),
            "checkpoint_sha256": {p.relative_to(folder).as_posix(): file_sha256(p) for p in files}}


def train(config, base, plans):
    """Run only after explicit notebook approval; completed exact-input fits are reused."""
    device = training.select_device(config["training"].get("device", "auto"))
    require(device.type != "cpu", "No CUDA/MPS accelerator is available. Training was not started.")
    results = []
    for plan in plans:
        rows = _verify_plan(config, base, plan)
        if plan["reuse_primary"]:
            result = checkpoint_entry(config, base, plan)["validation_result"]
        else:
            with _f4_condition():
                result = training.train_classifier(plan["real"] + rows, plan["validation"], plan["condition"],
                                                   plan["setting"], plan["seed"], config,
                                                   base_path=base, output_dir=plan["folder"])
        output = Path(base) / "05_results/supplementary_f4" / plan["output_relative"]
        _write_once(output / "validation_metrics.json", {**result, "supplementary_manifest_sha256": file_sha256(plan["manifest_path"])})
        folder = Path(base) / "04_checkpoints" / plan["condition"] / plan["setting"] / f"seed_{plan['seed']}" if plan["reuse_primary"] else plan["folder"]
        _write_once(output / "validation_predictions.jsonl", read_jsonl(folder / "validation_predictions.jsonl"), True)
        log = Path(base) / "06_cost_logs/supplementary_f4" / plan["output_relative"] / "training.json"
        _write_once(log, {"condition": plan["condition"], "setting": plan["setting"], "seed": plan["seed"],
                          "training_reused_from_primary": plan["reuse_primary"],
                          "additional_training_seconds": 0.0 if plan["reuse_primary"] else result["total_seconds"],
                          "original_training_seconds": result["total_seconds"], "device": result["device"],
                          "checkpoint_folder": str(folder), "epoch_stage_log": str(folder / "stage_log.csv")})
        results.append(result)
    return results


def evaluate(config, base, plans):
    """Reporting only: verify every planned fit before opening the official test split."""
    base = Path(base)
    entries = [checkpoint_entry(config, base, plan) for plan in plans]
    device = training.select_device(config["training"].get("device", "auto"))
    require(device.type != "cpu", "No CUDA/MPS accelerator available; test inference was not started.")
    rows, test_hash, _ = inference._official_test(config, base)
    reports = []
    for plan, entry in zip(plans, entries):
        relative = plan["output_relative"]
        output = base / "05_results/supplementary_f4" / relative
        signature = {"checkpoint_sha256": entry["checkpoint_sha256"], "test_sha256": test_hash,
                     "manifest_sha256": file_sha256(plan["manifest_path"]),
                     "inference_sha256": file_sha256(Path(inference.__file__))}
        fingerprint = rows_digest([signature])
        report_path = output / "metrics.json"
        if report_path.exists():
            report = json.loads(report_path.read_text())
            require(report["fingerprint"] == fingerprint, "Existing supplementary test inputs differ.")
            require(all(file_sha256(base / p) == sha for p, sha in report["artifact_sha256"].items()),
                    "Existing supplementary test artifacts changed.")
        else:
            metrics, labels, predicted, probabilities, per_class, timing = inference._evaluate_checkpoint(entry, rows, config, base)
            output.mkdir(parents=True, exist_ok=True)
            identity = {"condition": plan["condition"], "setting": plan["setting"], "seed": plan["seed"], "split": "test"}
            write_jsonl(output / "predictions.jsonl", [{"id": row["id"], "true_label": int(labels[i]),
                        "predicted_label": int(predicted[i]), "confidence": float(probabilities[i].max()), **identity}
                        for i, row in enumerate(rows)])
            inference._save_probabilities(output / "probabilities.npz", probabilities, labels, [r["id"] for r in rows])
            write_csv(output / "per_class_metrics.csv", per_class)
            cost = base / "06_cost_logs/supplementary_f4" / relative / "test_inference.json"
            write_json(cost, {**identity, **timing, "stage": "test_inference"})
            rare = [r for r in per_class if r["rare_class"]]
            metrics.update({"macro_precision": statistics.mean(r["precision"] for r in per_class),
                            "macro_recall": statistics.mean(r["recall"] for r in per_class),
                            "rare_macro_precision": statistics.mean(r["precision"] for r in rare)})
            source = entry["validation_result"]
            artifacts = [output / name for name in ("predictions.jsonl", "probabilities.npz", "per_class_metrics.csv")] + [cost]
            report = {**identity, **metrics, "status": "completed", "scope": plan["scope"],
                      "fingerprint": fingerprint, "provenance": signature, "test_used_for_selection": False,
                      "real_count": source["real_count"], "synthetic_count": source["synthetic_count"],
                      "training_seconds": source["total_seconds"], "training_reused_from_primary": plan["reuse_primary"],
                      "additional_training_seconds": 0.0 if plan["reuse_primary"] else source["total_seconds"],
                      "test_rows": len(rows), "timing": timing,
                      "artifact_sha256": {p.relative_to(base).as_posix(): file_sha256(p) for p in artifacts}}
            write_json(report_path, report)
        reports.append(report)
    return reports


def summarize(reports):
    """Sample SD and seed-paired differences; never label a single seed as a three-seed result."""
    grouped = defaultdict(list)
    for row in reports:
        grouped[(row["scope"], row["setting"], row["condition"])].append(row)
    summary, paired = [], []
    metrics = ("macro_f1", "accuracy", "macro_precision", "macro_recall", "rare_macro_f1", "rare_macro_recall", "rare_macro_precision")
    for (scope, setting, condition), rows in sorted(grouped.items()):
        require(len({r["seed"] for r in rows}) == len(rows), "Repeated seed in summary.")
        result = {"scope": scope, "setting": setting, "condition": condition, "n_seeds": len(rows)}
        for metric in metrics:
            values = [r[metric] for r in rows]
            result[f"{metric}_mean"] = statistics.mean(values)
            result[f"{metric}_sd"] = statistics.stdev(values) if len(values) > 1 else None
        summary.append(result)
    by_seed = {(r["scope"], r["setting"], r["seed"], r["condition"]): r for r in reports}
    for row in reports:
        if row["condition"] == "F4":
            for comparator in ("F0", "F1", "F2"):
                other = by_seed.get((row["scope"], row["setting"], row["seed"], comparator))
                if other:
                    require(row["synthetic_count"] == other["synthetic_count"], "Comparison budgets differ.")
                    paired.append({"scope": row["scope"], "setting": row["setting"], "seed": row["seed"],
                                   "comparator": comparator, **{f"delta_{m}": row[m] - other[m] for m in metrics}})
    return summary, paired
