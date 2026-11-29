import random


def select_few_shot(dataset_rows, label_id, num_examples=3, seed=42):
    """Pick num_examples real queries for a given label."""
    pool = [r for r in dataset_rows if r["label"] == label_id]
    if not pool:
        raise ValueError(f"No training examples found for label {label_id}")
    return random.Random(seed).sample(pool, min(num_examples, len(pool)))


def build_prompt(intent_name, few_shot_examples, num_queries=10):
    """Format the few-shot prompt using Qwen's chat message format."""
    examples_str = "\n".join(
        f"{i + 1}. {ex['text']}" for i, ex in enumerate(few_shot_examples)
    )
    user_msg = (
        "You are generating synthetic customer service queries "
        "for a banking intent classification dataset.\n\n"
        f"Intent: {intent_name}\n\n"
        f"Examples:\n{examples_str}\n\n"
        f"Generate {num_queries} new and diverse customer service queries "
        "belonging to the same intent.\n\n"
        "Use natural language and vary sentence structure.\n\n"
        "Return one customer query per line.\n\n"
        "Do not include explanations, headings or intent labels."
    )
    return [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": user_msg},
    ]
