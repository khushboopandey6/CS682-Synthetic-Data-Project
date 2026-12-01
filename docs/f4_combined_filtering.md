# Supplementary F4 versus F2 experiment

F4 retains an example only when its original, independent F1 and F2 decisions
both accept it. Decisions are joined by synthetic ID before matched sampling;
this is not sequential filtering or intersection of matched samples.
No new generation, embeddings or teacher inference were needed.

## Completed comparison

Eleven new fits completed on Apple M5 MPS: six F4 and five supplementary F2
classifiers. Low-resource seed-456 F2 reuses the original CUDA-trained checkpoint
because its exact ordered training input is unchanged. All twelve supplementary
test evaluations ran on MPS, on the official 3,080 examples.

Every comparison uses the same official real subset and identical synthetic
counts for each intent. Where F4 cannot meet an original quota, both
supplementary conditions use the smaller quota. Primary outputs are preserved.

| Setting | Seed | Original synthetic total | Supplementary F2/F4 total | Primary F2 reused |
|---|---:|---:|---:|---|
| Low-resource | 42 | 711 | 708 | No |
| Low-resource | 123 | 710 | 708 | No |
| Low-resource | 456 | 720 | 720 | Yes |
| Imbalanced | 42 | 1,141 | 1,139 | No |
| Imbalanced | 123 | 1,215 | 1,211 | No |
| Imbalanced | 456 | 1,167 | 1,165 | No |

The frozen policy is unchanged: full DistilBERT fine-tuning, learning rate
1e-4, batch size 16, float32, maximum 30 epochs, patience 5, validation macro-F1
selection and best-checkpoint restoration. The adapter temporarily registers
the name F4 in memory without editing src/training.py, preserving existing
trainer-source checksums. Supplementary manifests record the adapter hash.

The full execution took approximately 2 hours 38 minutes. Histories and runtime
logs provide per-fit accounting. Reusing F1/F2 decisions is incremental work;
a from-scratch pipeline still incurs original generation and filtering costs.

## Held-out results

Mean ± sample standard deviation across three seeds:

| Setting | Matched F2 macro-F1 | F4 macro-F1 | F4 − F2, percentage points |
|---|---:|---:|---:|
| Low-resource | 0.8109 ± 0.0091 | 0.8146 ± 0.0092 | +0.38 |
| Imbalanced | 0.8317 ± 0.0097 | 0.8322 ± 0.0101 | +0.05 |

F4 wins on two of three seeds in each setting. Imbalanced rare-class F1 changes
from 0.7192 to 0.7203; rare-class recall changes from 0.6356 to 0.6322.
These descriptive differences do not establish statistical significance.
This is an exploratory extension motivated by primary test findings.
Do not replace the original F2 results with this supplementary comparator.

Small tables and the audit are in results/metrics/master_v1/supplementary_f4/f4_vs_f2/.
All prediction counts, artifact hashes, accuracy/macro-F1 values and paired
quotas were independently checked before publication.

## Code and execution

- notebooks/04_f4_combined_filtering.ipynb: feasibility, scope selection,
  training, reporting and handover. Training/evaluation are disabled by default.
- src/f4_experiment.py: intersection, verification, matching and trainer adapter.
- scripts/run_f4_experiment.py: the completed run's CLI; preview is the default.

Set the notebook artifact root to the folder containing 01_data. The local
example is ~/Downloads/CS682_Neural_Project; in Colab use the actual mounted
shared path. The completed scope is f4_vs_f2. Do not edit the scientific
configuration to change storage paths.

Preview:

~~~bash
python scripts/run_f4_experiment.py --base-path /path/to/CS682_Neural_Project
~~~

Only when intentionally executing/reproducing the approved comparison:

~~~bash
python scripts/run_f4_experiment.py --base-path /path/to/CS682_Neural_Project --run
~~~

CUDA is selected before MPS. CPU model execution is blocked. Add
--require-device mps for local MPS-only execution. Completed exact-input fits
and test exports are reused. Interrupted fits restart from their seed.

## Drive paths and upload

Preserve these paths relative to the existing CS682_Neural_Project root:

~~~text
03_filtered_data/supplementary_f4/
  accepted/<setting>/seed_<seed>.jsonl
  filtering_decisions/<setting>/seed_<seed>.jsonl
  acceptance_statistics/<setting>/seed_<seed>.json
  matched/f4_vs_f2/<F2|F4>/<setting>/seed_<seed>.jsonl
  manifests/f4_vs_f2/<F2|F4>/<setting>/seed_<seed>.json
04_checkpoints/supplementary_f4/f4_vs_f2/<F2|F4>/<setting>/seed_<seed>/
05_results/supplementary_f4/f4_vs_f2/
  <F2|F4>/<setting>/seed_<seed>/
  score_summary.csv
  test_results.csv
  paired_differences.csv
  feasibility.json
  feasibility_per_intent.csv
  handover.json
06_cost_logs/supplementary_f4/f4_vs_f2/
handoff/f4_vs_f2_artifacts.json
handoff/F4_UPLOAD_INSTRUCTIONS.md
handoff/verify_f4_upload.py
~~~

Add each new supplementary_f4 folder inside its corresponding existing
numbered Drive folder; add the handoff files to the existing handoff folder.
Do not replace numbered folders or create another nested project root.
The reused primary low-resource seed-456 F2 checkpoint stays at its original path.

Verify the prepared upload folder:

~~~bash
python scripts/verify_f4_handoff.py --base-path /path/to/upload/CS682_Neural_Project --package-only
~~~

After transfer, verify the combined shared Drive root in Colab or a synced/
downloaded copy. This also checks the original artifacts F4 depends on:

~~~bash
python handoff/verify_f4_upload.py --base-path /path/to/CS682_Neural_Project
~~~

Saved training metadata can contain original absolute paths. The handoff
inventory uses relative paths for transfer; preserve original metadata rather
than editing recorded provenance.
