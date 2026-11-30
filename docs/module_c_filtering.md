# Module C filtering and matching

From the repository root in Colab, mount the official shared Drive and set
`CS682_BASE_PATH` to the shared project folder containing `01_data/`. Install
the project requirements and the MiniLM dependency (`pip install sentence-transformers`).
The first run needs access to the configured MiniLM model or a cached copy.

Run the low-resource seed-42 pilot once Module B publishes its raw JSONL:

```sh
python -m src.filtering_run --setting low_resource --seed 42
```

The default raw input is `02_synthetic_raw/low_resource/seed_42.jsonl`. Use
`--raw` if the generator publishes the same setting/seed pool under another path.
The runner checks the official training and validation files and the matching
checkpoint and validation predictions against `handoff/master_v1_b1_checkpoints.json`.
F2 uses only B1 inference and the existing fixed-validation predictions. The
runner does not read the test split or train a classifier.

The three matched files are under
`03_filtered_data/matched/<F0|F1|F2>/<setting>/seed_<seed>.jsonl`.
They contain the original **synthetic rows** selected for each condition. Run
owners combine each with the same official real subset. Check the completion
manifest in `03_filtered_data/matched/manifests/` before using the outputs.
The manifest records input identity and output checksums. A completed setting
and seed is protected from overwrite. For a rerun with changed inputs, use a
separate project output root with the same verified inputs.

Send decision files, per-class acceptance and validation threshold scores from
`03_filtered_data/`, and timings from `06_cost_logs/filtering/` to Module E.
Repeat for both settings and seeds 42, 123 and 456 as their raw pools arrive.

## Scripts used for the completed Colab runs

GitHub's shared classifier entry point is `scripts/run_synthetic.py`.
The completed Drive runs used the Colab launchers below with the same frozen
configuration and shared trainer. These launchers preserve the metadata and
reporting format used by those runs.

```sh
python scripts/colab/cs682_train_matched.py --base-path "$CS682_BASE_PATH" --condition F0 F1 F2
python scripts/colab/cs682_train_matched.py --base-path "$CS682_BASE_PATH" --condition F0 F1 F2 --run
python scripts/colab/cs682_evaluate_matched.py --base-path "$CS682_BASE_PATH"
```

The first command validates the matched inputs. The second reuses completed
runs with matching fingerprints. The third checks the full trained matrix and
reports the held-out results to `05_results/metrics/matched_test_results.csv`.
The final data, checkpoints and logs live in the shared Drive.

The shared runner also recognizes the completed Colab metrics format. It
checks the original filtering manifest and checkpoint provenance and leaves
the saved Colab metrics intact.
