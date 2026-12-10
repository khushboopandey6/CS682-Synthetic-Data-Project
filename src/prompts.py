import random


def select_few_shot(dataset_rows, label_id, num_examples=3, seed=42):
    """Pick a few real customer questions for one banking topic (label)."""
    # Find all real questions in the dataset that belong to this label
    pool = [r for r in dataset_rows if r["label"] == label_id]

    # If there are no questions for this label, stop and show an error
    if not pool:
        raise ValueError(f"No training examples found for label {label_id}")

    # Randomly pick 3 examples (or fewer if the pool is smaller)
    # Using the same seed number makes sure we pick the exact same examples every run
    return random.Random(seed).sample(pool, min(num_examples, len(pool)))


def build_prompt(intent_name, few_shot_examples, num_queries=10):
    """Build the chat message that asks Qwen to write new customer questions."""
    # Make a numbered list of our real examples, like:
    # 1. I lost my card
    # 2. My card is missing
    examples_str = "\n".join(
        f"{i + 1}. {ex['text']}" for i, ex in enumerate(few_shot_examples)
    )

    # Write the main instruction telling Qwen what topic to write about,
    # showing the examples, and asking for 10 new questions (one per line)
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

    # Put the message into the chat format (system + user) that Qwen expects
    return [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": user_msg},
    ]
