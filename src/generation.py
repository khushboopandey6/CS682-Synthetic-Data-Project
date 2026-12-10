import csv
import json
import re
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from .project_config import read_jsonl, write_json, write_jsonl
from .prompts import build_prompt, select_few_shot

# Common intro/filler phrases that Qwen sometimes adds even when told not to
SKIP_PREFIXES = (
    "intent:",
    "note:",
    "here are",
    "sure,",
    "sure!",
    "below are",
    "of course",
    "certainly",
)


def load_generator(config):
    """Load Qwen2.5-1.5B-Instruct and its tokenizer."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id = config["generation"]["model"]
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)

    # Use faster half-precision (bfloat16/float16) on GPU, or float32 on CPU
    if torch.cuda.is_available():
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        dtype = torch.float32

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True,
    )
    # Put the model in eval mode since we are only generating, not training
    model.eval()
    return model, tokenizer


def parse_generated_queries(response_text):
    """Clean up Qwen's output lines and drop numbering/preamble."""
    queries = []
    for line in response_text.strip().split("\n"):
        line = line.strip()
        if not line:
            continue
        # Remove leading numbers like "1.", "2)", "(3]"
        line = re.sub(r"^\(?\d+[.)\]]\s*", "", line)
        # Remove leading bullet points like "-", "*", "•"
        line = re.sub(r"^[-*•]\s+", "", line)
        # Remove surrounding quotes if the whole query is wrapped in quotes
        line = re.sub(r'^["\'](.+?)["\']$', r"\1", line)
        line = line.strip()
        # Skip empty lines or tiny 1-word fragments
        if not line or len(line.split()) < 2:
            continue
        # Skip chatty intro lines like "Here are 10 queries:" or "Note:"
        if line.lower().startswith(SKIP_PREFIXES):
            continue
        queries.append(line)
    return queries


def generate_for_intent(
    model,
    tokenizer,
    label_id,
    intent_name,
    train_rows,
    setting,
    seed,
    gen_config,
    batch_attempts=1,
):
    """Generate synthetic queries for one intent up to raw_budget_per_class."""
    import torch

    # Read generation settings from config (how many queries to make, max tries, etc.)
    budget = int(gen_config["raw_budget_per_class"])
    max_attempts = int(gen_config["max_attempts_per_class"])
    n_few = int(gen_config["few_shot_examples"])
    n_queries = int(gen_config["queries_per_prompt"])

    # Pick 3 real examples for this intent and build the chat prompt
    few_shot = select_few_shot(train_rows, label_id, num_examples=n_few, seed=seed)
    messages = build_prompt(intent_name, few_shot, num_queries=n_queries)

    # Convert the chat messages into token IDs for Qwen
    prompt_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    input_ids = tokenizer(prompt_text, return_tensors="pt").input_ids.to(model.device)
    prompt_tokens = int(input_ids.shape[1])

    records = []
    raw_responses = []
    gen_tokens_total = 0
    attempts_used = 0
    t0 = time.time()

    # Keep generating until we reach our target count (50) or hit max attempts (10)
    while attempts_used < max_attempts and len(records) < budget:
        n_batch = min(batch_attempts, max_attempts - attempts_used)
        # Set a unique seed per attempt so results are reproducible
        batch_seed = int(seed) * 10000 + int(label_id) * 100 + attempts_used
        torch.manual_seed(batch_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(batch_seed)

        batched_ids = input_ids.repeat(n_batch, 1)
        attn_mask = torch.ones_like(batched_ids)
        with torch.inference_mode():
            outputs = model.generate(
                batched_ids,
                attention_mask=attn_mask,
                max_new_tokens=int(gen_config["max_new_tokens"]),
                temperature=float(gen_config["temperature"]),
                top_p=float(gen_config["top_p"]),
                do_sample=bool(gen_config["do_sample"]),
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id,
            )

        # Slice out only the newly generated tokens (skip the input prompt tokens)
        gen_seqs = outputs[:, prompt_tokens:]
        decoded = tokenizer.batch_decode(gen_seqs, skip_special_tokens=True)

        for i, gen_text in enumerate(decoded):
            att_idx = attempts_used + i
            n_tok = int((gen_seqs[i] != tokenizer.eos_token_id).sum().item())
            gen_tokens_total += n_tok
            raw_responses.append(
                {
                    "attempt": att_idx,
                    "attempt_seed": batch_seed,
                    "response": gen_text,
                    "tokens": n_tok,
                }
            )
            # Clean the generated text into individual queries and save up to the budget
            for query in parse_generated_queries(gen_text):
                if len(records) >= budget:
                    break
                rec_id = f"syn_{setting}_{seed}_{label_id:03d}_{len(records):03d}"
                records.append(
                    {
                        "id": rec_id,
                        "text": query,
                        "label": int(label_id),
                        "source": "qwen",
                        "setting": setting,
                        "seed": int(seed),
                    }
                )
        attempts_used += n_batch

    return {
        "label_id": int(label_id),
        "intent": intent_name,
        "setting": setting,
        "seed": int(seed),
        "records": records,
        "raw_responses": raw_responses,
        "parsed": len(records),
        "budget": budget,
        "shortfall": max(0, budget - len(records)),
        "attempts": attempts_used,
        "prompt_tokens": prompt_tokens,
        "generated_tokens": gen_tokens_total,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def save_generation_checkpoint(intent_results, base_path, setting, seed, gen_config):
    """Save current pool JSONL, raw outputs, and progress file."""
    base = Path(base_path)
    synthetic_dir = base / "02_synthetic_raw"
    pool_dir = synthetic_dir / setting
    raw_dir = synthetic_dir / "raw_responses"

    # Save the cleaned synthetic queries that downstream filtering/training will use
    all_records = [rec for res in intent_results for rec in res["records"]]
    write_jsonl(pool_dir / f"seed_{seed}.jsonl", all_records)

    # Also save the raw unparsed Qwen text so we can inspect it later if needed
    all_raw = []
    for res in intent_results:
        for raw in res["raw_responses"]:
            all_raw.append({"label_id": res["label_id"], "intent": res["intent"], **raw})
    write_jsonl(raw_dir / f"{setting}_seed_{seed}.jsonl", all_raw)

    # Save which labels are already done so Colab can resume if it disconnects
    progress = {
        "setting": setting,
        "seed": int(seed),
        "completed_labels": [res["label_id"] for res in intent_results],
        "total_records": len(all_records),
        "generation_config": gen_config,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    write_json(pool_dir / f"seed_{seed}_progress.json", progress)
    return len(all_records)


def resume_generation(base_path, setting, seed, label_map, budget=50):
    """Load saved progress if this pool was interrupted earlier."""
    base = Path(base_path)
    synthetic_dir = base / "02_synthetic_raw"
    pool_dir = synthetic_dir / setting
    prog_path = pool_dir / f"seed_{seed}_progress.json"
    pool_path = pool_dir / f"seed_{seed}.jsonl"
    raw_path = synthetic_dir / "raw_responses" / f"{setting}_seed_{seed}.jsonl"

    # If no progress file exists yet, start fresh
    if not prog_path.is_file():
        return set(), []

    prog = json.loads(prog_path.read_text())
    done = set(prog.get("completed_labels", []))

    existing_recs = read_jsonl(pool_path) if pool_path.is_file() else []
    existing_raw = read_jsonl(raw_path) if raw_path.is_file() else []

    # Group previously saved records and raw responses back by label ID
    recs_by = defaultdict(list)
    for rec in existing_recs:
        recs_by[rec["label"]].append(rec)

    raws_by = defaultdict(list)
    for raw in existing_raw:
        raws_by[raw["label_id"]].append(raw)

    results = []
    for lid in sorted(done):
        recs = recs_by.get(lid, [])
        results.append(
            {
                "label_id": lid,
                "intent": label_map.get(str(lid), label_map.get(lid, f"label_{lid}")),
                "setting": setting,
                "seed": int(seed),
                "records": recs,
                "raw_responses": raws_by.get(lid, []),
                "parsed": len(recs),
                "budget": budget,
                "shortfall": max(0, budget - len(recs)),
                "attempts": 0,
                "prompt_tokens": 0,
                "generated_tokens": 0,
                "elapsed_sec": 0.0,
            }
        )
    return done, results


def write_generation_cost_log(
    intent_results,
    base_path,
    setting,
    seed,
    wall_time_seconds,
    gen_config,
    gpu_name="N/A",
    gpu_memory_gb=0.0,
    use_official_data=False,
):
    """Write per-intent CSV and summary JSON to 06_cost_logs/generation/."""
    base = Path(base_path)
    log_dir = base / "06_cost_logs" / "generation"
    log_dir.mkdir(parents=True, exist_ok=True)
    run_id = f"{setting}_seed_{seed}_generation"
    model_name = gen_config.get("model", gen_config.get("model_id", "Qwen/Qwen2.5-1.5B-Instruct"))

    # Write one row per intent to the CSV cost log
    csv_path = log_dir / f"{setting}_seed_{seed}.csv"
    fieldnames = [
        "run_id",
        "stage",
        "setting",
        "seed",
        "label_id",
        "intent",
        "model_name",
        "gpu_name",
        "prompt_tokens",
        "output_tokens",
        "parsed_example_count",
        "raw_budget",
        "shortfall",
        "attempts",
        "wall_time_seconds",
    ]
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for r in intent_results:
            writer.writerow(
                {
                    "run_id": run_id,
                    "stage": "generation",
                    "setting": setting,
                    "seed": int(seed),
                    "label_id": r["label_id"],
                    "intent": r["intent"],
                    "model_name": model_name,
                    "gpu_name": gpu_name,
                    "prompt_tokens": r["prompt_tokens"],
                    "output_tokens": r["generated_tokens"],
                    "parsed_example_count": r["parsed"],
                    "raw_budget": r["budget"],
                    "shortfall": r["shortfall"],
                    "attempts": r["attempts"],
                    "wall_time_seconds": r["elapsed_sec"],
                }
            )

    # Also write a pool-level JSON summary with total tokens and total runtime
    total_parsed = sum(r["parsed"] for r in intent_results)
    summary = {
        "run_id": run_id,
        "stage": "generation",
        "condition": None,
        "setting": setting,
        "seed": int(seed),
        "model_name": model_name,
        "model_revision": None,
        "gpu_name": gpu_name,
        "gpu_memory_gb": gpu_memory_gb,
        "wall_time_seconds": round(wall_time_seconds, 2),
        "input_tokens": sum(r["prompt_tokens"] for r in intent_results),
        "output_tokens": sum(r["generated_tokens"] for r in intent_results),
        "raw_example_count": total_parsed,
        "parsed_example_count": total_parsed,
        "classes_attempted": len(intent_results),
        "classes_with_shortfall": sum(1 for r in intent_results if r["shortfall"] > 0),
        "generation_config": gen_config,
        "use_official_data": use_official_data,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    write_json(log_dir / f"{setting}_seed_{seed}.json", summary)
    return summary
