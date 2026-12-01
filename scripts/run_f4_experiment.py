"""Run the approved F4-versus-F2 comparison using the notebook's shared helpers."""

import argparse
import fcntl
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import f4_experiment as f4
from src.classifier_pilot import write_csv
from src.project_config import PROJECT_ROOT, file_sha256, load_config, write_json


def run(base, execute=False, required_device=None):
    config = load_config()
    pools, feasibility = f4.analyze(config, base)
    print(f"F4 versus F2: {feasibility['pair_additional_fits']} new fits; one comparison per setting/seed.", flush=True)
    if not execute:
        print("Preview only. Pass --run to prepare data, train, then evaluate.")
        return
    device = f4.training.select_device(config["training"].get("device", "auto"))
    if device.type == "cpu" or (required_device and device.type != required_device):
        raise RuntimeError(f"Required accelerator is unavailable; selected device: {device}")
    f4.training._libraries()
    scope = "f4_vs_f2"
    state_root = PROJECT_ROOT / "artifacts/f4_runs" / scope
    state_root.mkdir(parents=True, exist_ok=True)
    with (state_root / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = {"status": "running", "phase": "preparing", "pid": os.getpid(), "device": str(device),
                 "base_path": str(base), "scope": scope, "new_fits_planned": feasibility["pair_additional_fits"],
                 "completed_entries": 0, "new_fits_completed": 0,
                 "started_at_utc": datetime.now(timezone.utc).isoformat()}

        def update(**changes):
            state.update(changes, updated_at_utc=datetime.now(timezone.utc).isoformat())
            write_json(state_root / "status.json", state)

        update()
        try:
            plans = f4.prepare(config, base, pools, scope)
            for plan in plans:
                f4._verify_plan(config, base, plan)
                if plan["reuse_primary"]:
                    f4.checkpoint_entry(config, base, plan)
            root = base / "05_results/supplementary_f4" / scope
            write_json(root / "feasibility.json", {**feasibility, "runtime_estimates": f4.estimate_runtime(config, base, pools)})
            write_csv(root / "feasibility_per_intent.csv", feasibility["per_class"])
            for index, plan in enumerate(plans, 1):
                name = f"{plan['condition']}/{plan['setting']}/seed_{plan['seed']}"
                update(phase="training", current_entry=name)
                print(f"[{index}/{len(plans)}] {name}; reuse_primary={plan['reuse_primary']}", flush=True)
                f4.train(config, base, [plan])
                update(completed_entries=index,
                       new_fits_completed=state["new_fits_completed"] + int(not plan["reuse_primary"]))
            update(phase="test_evaluation", current_entry=None)
            reports = f4.evaluate(config, base, plans)
            summary, paired = f4.summarize(reports)
            write_csv(root / "test_results.csv", [{k: v for k, v in r.items() if not isinstance(v, dict)} for r in reports])
            write_csv(root / "score_summary.csv", summary)
            write_csv(root / "paired_differences.csv", paired)
            write_json(root / "handover.json", {
                "scope": scope, "base_path": str(base), "code_commit": f4.training._code_commit(),
                "config_sha256": f4.rows_digest([config]), "adapter_sha256": file_sha256(Path(f4.__file__)),
                "feasibility": feasibility, "summary": summary, "paired_differences": paired,
                "paths": [{"condition": p["condition"], "setting": p["setting"], "seed": p["seed"],
                           "manifest": str(p["manifest_path"]), "dataset": str(p["dataset_path"]),
                           "reuse_primary": p["reuse_primary"], "supplementary_checkpoint": str(p["folder"])
                           if not p["reuse_primary"] else None} for p in plans],
                "limitations": ["Exploratory extension motivated by primary test findings.",
                                "Incremental intersection cost excludes upstream generation and filtering."]})
            update(status="completed", phase="completed", test_entries_completed=len(reports), results_path=str(root))
            print(f"Completed. Results: {root}", flush=True)
        except Exception as error:
            update(status="failed", error=f"{type(error).__name__}: {error}")
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-path", type=Path, required=True)
    parser.add_argument("--require-device", choices=("mps", "cuda"))
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    run(args.base_path.expanduser().resolve(), args.run, args.require_device)
