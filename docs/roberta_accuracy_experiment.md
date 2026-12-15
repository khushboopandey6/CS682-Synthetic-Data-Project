# Completed RoBERTa-base accuracy experiment

This exploratory extension fine-tunes `FacebookAI/roberta-base` on the existing
low-resource B1 and F1 inputs. It followed the primary DistilBERT test findings
and does not constitute a new prospectively untouched benchmark. No new
synthetic data or filtering decisions were generated for this extension.

## Design and selection

- Model revision: `e2da8e2f811d1448a5b465c236feacd80ffbac7b`.
- Seeds: 42, 123 and 456; 770 real training queries, 770 fixed validation queries
  and the same 3,080 official BANKING77 test queries per run.
- F1 adds 711, 710 and 720 saved synthetic queries for the respective seeds.
- Full fine-tuning uses the shared trainer, batch size 16, float32, maximum
  30 epochs and patience 5. Checkpoints use validation macro-F1, retaining the
  earliest checkpoint on an exact tie.
- Six seed-42 development fits cross B1/F1 with learning rates 1e-5, 2e-5 and
  5e-5. Equal-weight mean validation accuracy selects 2e-5, with the lower rate
  winning its exact tie with 5e-5. Validation selects F1 as the headline condition.
- Four further fits cover both conditions at seeds 123/456. The selected
  seed-42 pilot fits are reused: ten independent fits and six final test entries.
- All final fits and selection choices were fixed before this extension's
  test-reporting stage. The recorded backend is MPS on Apple M5.

## Results

Percentages below are means ± sample standard deviations over three seeds.

| Condition | Accuracy | Macro-F1 |
|---|---:|---:|
| B1: real only | 83.27 ± 1.89 | 83.14 ± 1.94 |
| F1: real plus existing duplicate-filtered data | 83.69 ± 1.41 | 83.64 ± 1.47 |

The F1 mean changes by +0.42 accuracy points and +0.50 macro-F1 points.
Accuracy increases for two seeds and decreases for one. There is no RoBERTa
F0 condition, so these differences combine augmentation and selection and
cannot establish the incremental effect of filtering. No significance claim
is made. The primary matched DistilBERT comparisons retain that role.

Small tables and metadata are in
[results/metrics/master_v1/supplementary_roberta/roberta_base](../results/metrics/master_v1/supplementary_roberta/roberta_base/):

| File | Contents |
|---|---|
| `test_results.csv` | All six per-seed test entries, row counts, epochs and inference times |
| `score_summary.csv` | Three-seed accuracy, macro-F1 and fixed rare-intent F1/recall summaries |
| `pilot_trials.csv` | All six validation trials; checkpoint paths are relative to the artifact root |
| `pilot_rates.csv` | Mean validation accuracy at each candidate learning rate |
| `frozen_selection.json` | Actual selected policy, headline choice, model revision and input hashes |
| `verification_audit.json` | Independent metric/probability checks, input identities and artifact hashes |

Rare-intent metrics in this extension refer to the previously fixed 15-intent
group within balanced low-resource training; they are not an imbalanced
RoBERTa experiment.

## Code and artifacts

The experiment definition is
[configs/roberta_accuracy_pilot.yaml](../configs/roberta_accuracy_pilot.yaml).
[scripts/run_backbone_pilot.py](../scripts/run_backbone_pilot.py) orchestrates
the existing shared training and inference modules. Its local execution path
requires MPS; the shared general trainer still supports CUDA, MPS and CPU.

From the repository root, preview the plan without executing a model:

```bash
python scripts/run_backbone_pilot.py
```

Reproduction requires restoring the original released data and saved F1 inputs
from the team's large artifacts. Pass the folder containing the released
`01_data` as `--source-base`. Restore the matching F1 files under
`artifacts/accuracy_improvement/roberta_base/inputs/F1/low_resource/seed_<seed>.jsonl`;
their required hashes are pinned in the experiment configuration.

```bash
python scripts/run_backbone_pilot.py --source-base /path/to/CS682_Neural_Project --run
```

This command can train missing fits and perform final test inference. Completed
fits are reused only after fingerprint checks. The source configuration is the
pilot YAML; `frozen_selection.json` documents the completed choice and is not
a standalone runner configuration.

The artifact root is `artifacts/accuracy_improvement/roberta_base/`, excluded
from Git. It contains `01_data`, `inputs`, `04_checkpoints`, `05_results`,
`06_cost_logs`, `configs` and `run`. Git contains only the code, small reports
and hash metadata; checkpoints, generated datasets, predictions, probabilities
and detailed logs remain in the large-artifact storage workflow.

## Verification

Publication checks recompute all six saved test reports, including ordered
official IDs/labels, prediction and probability hashes, probability shape and
normalization, argmax/confidence consistency, all four reported metrics,
three-seed means/sample SDs, and validation-only selection. They do not execute
a model. Checkpoint metadata also matches the reported epochs, input counts,
model revision and executed source identities.

The focused orchestration tests cover validation selection, exact ties,
incomplete/repeated trial rejection and training/test input separation:

```bash
python -m unittest discover -s tests -p test_backbone_pilot.py -v
```
