# Human audit rubric

We are checking whether the queries Qwen generated actually belong to the intent they were generated for.
You only see the query and its intent. You do **not** see what any filter decided, so please don't try to look it up.

## What to fill in

| Column | What to write |
|---|---|
| `label_correct` | `yes`, `no` or `unsure` (lowercase) |
| `better_intent` | Only if you wrote `no` and a different Banking77 intent clearly fits. Copy the intent name from `configs/label_mapping.json`. Otherwise leave it empty. |
| `notes` | Optional. A few words on why, especially for `no` and `unsure`. |

## How to decide

- **yes**: a bank customer who typed this would reasonably be routed to this intent. Small wording issues or odd grammar are fine.
- **no**: the query is about something else, matches another intent better, or is not a banking question at all.
- **unsure**: it could fit this intent and another one about equally, or it is too vague to tell.

A few things that come up a lot in Banking77:

- Pairs like `card_payment_fee_charged` vs `card_payment_wrong_exchange_rate`, or `pending_transfer` vs `transfer_not_received_by_recipient`, are easy to mix up. Pick `no` only if the query clearly points to the other one.
- Judge the meaning, not the exact words. "My card got swallowed by the machine" is fine for `card_swallowed`.
- Don't mark something `no` just because it sounds generated or very formal.

## Time

About 48 queries each, roughly 15 to 20 minutes. Ten of the queries are the same for everyone, so we can check how much we agree.
Please don't change the `audit_id`, `text` or `intent` columns.
