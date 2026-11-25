# Run Selectors

Several LISAI commands need to find an existing training run. A run selector is the user-facing way to point those commands at one run folder.

Run selectors are used by:

- `lisai runs open`
- `lisai runs plot`
- `lisai runs promote`
- `lisai evaluate`
- `lisai apply`
- `lisai continue`

## Start With Runs List

Use `lisai runs list` to inspect available runs:

```powershell
lisai runs list
lisai runs list --dataset Gag
lisai runs list --exp-name upsamp
lisai runs list --run-dir my_model_00
lisai runs list --status running
lisai runs list --kind lisai
lisai runs list --kind external
lisai runs list --promoted
lisai runs list --kept
lisai runs list --recent 10
lisai runs list --full
```

The `run_dir` column is the actual run folder name, for example `my_model_00`. This is the most common selector to copy into other commands.

By default, `runs list` can show both normal LISAI training runs and imported external runs. Use `--kind lisai` or `--kind external` to restrict the table. `--promoted` and `--kept` are LISAI-run filters; `--recent N` limits the result after other filters. `--live` continuously refreshes the table in an interactive terminal.

Imported external runs are a separate run kind. They can be listed and opened, but they do not have the executable training/runtime contract required by `continue`, `apply`, `evaluate`, or `runs promote`.

## Selector Forms

### Stable Run ID

Use `--run-id` when scripting or when you want the most stable reference:

```powershell
lisai runs open --run-id 01ARZ3NDEKTSV4RRFFQ69G7ACD
lisai evaluate --run-id 01ARZ3NDEKTSV4RRFFQ69G7ACD --split val
lisai apply --run-id 01ARZ3NDEKTSV4RRFFQ69G7ACD /data/images
```

`--run-id` cannot be combined with a positional run selector.

### Full Dataset Path

Use `dataset[/subfolder]/run_dir_name` when you know where the run lives:

```powershell
lisai runs plot Gag/Upsamp/my_model_00
lisai evaluate Gag/Upsamp/my_model_00 --metrics psnr,ssim
lisai apply Gag/Upsamp/my_model_00 /data/images
```

If the model subfolder is nested, include all subfolder parts:

```powershell
lisai runs open Gag/Upsamp_base/SubA/my_model_00
```

Do not combine this form with `--dataset`, `--model-subfolder`, or its aliases; the selector already contains that information.

### Run Directory Name

Use the run folder name directly when it is unique enough:

```powershell
lisai runs open my_model_00
lisai runs plot my_model_00
lisai continue my_model_00 --yes
```

You can add filters if the same run folder exists in multiple datasets or subfolders:

```powershell
lisai runs open my_model_00 --dataset Gag --model-subfolder Upsamp
```

`--subfolder` and `--models-subfolder` are accepted aliases for `--model-subfolder`.

### Partial Experiment Name

For interactive use, you can type part of the experiment name:

```powershell
lisai runs list --exp-name reduced
lisai runs plot reduced
lisai evaluate reduced --split val
```

The resolver first checks for an exact run directory name. If no exact folder match exists, it falls back to partial experiment-name matching.

## Ambiguous Matches

If a selector matches multiple runs, LISAI prints a table and asks you to select one when running in an interactive terminal:

```text
Multiple matching runs found:
...
Select run number from '#' (for example 01), or press Enter to cancel:
```

In non-interactive contexts, LISAI cannot ask you to choose. It returns an error and suggests using `--dataset`, `--model-subfolder`/`--subfolder`, or `--run-id`.

## Common Workflows

Inspect and open a run:

```powershell
lisai runs list --exp-name upsamp
lisai runs open my_model_00
```

Plot losses:

```powershell
lisai runs plot my_model_00
```

Evaluate a run on one of its own dataset splits:

```powershell
lisai evaluate my_model_00 --split val --metrics psnr,ssim
```

Evaluate the same run on the complete contents of a registered evaluation-only dataset:

```powershell
lisai evaluate my_model_00 --on gag_independent --metrics psnr,ssim
```

`--on` expects a dataset registered with `usage: evaluation` and cannot be combined with `--split`. Default outputs are grouped under `run/evaluations/training_<split>/...` for self-evaluation or `run/evaluations/<evaluation_dataset>/...` for independent evaluation.

Apply a run to files:

```powershell
lisai apply my_model_00 /data/images --tiling-size 512
```

Use `--tiling-size auto` to use the saved model default, pass a positive integer
to force a tile size, or pass `--no-tiling` to run without tiling.

Promote a LISAI training run into the reusable model library:

```powershell
lisai runs promote my_model_00 --name my_model
```

Continue training in place:

```powershell
lisai continue my_model_00 --yes
```

## External Runs

Imported external runs use their own metadata under `datasets/training/<dataset>/external_runs/<run_name>/`. They appear in `lisai runs list` and can be opened explicitly:

```powershell
lisai runs list --kind external
lisai runs open <external-run-name> --kind external --dataset <dataset>
```

They are intended for inspection and comparison of imported evaluation outputs. They are not valid selectors for `lisai evaluate`, `lisai apply`, `lisai continue`, `lisai runs plot`, or `lisai runs promote`.

## Python run-history query (without Qt)

For applications and plugins that browse *training history* (including failed
or stopped runs), use the metadata-only query API instead of the stricter
checkpoint-bearing catalog used for inference and restoration:

```python
from lisai.application.runs import RunFilters, list_runs

result = list_runs(settings, filters=RunFilters(dataset="Gag", recent=25))
for run in result.runs:
    print(run.name, run.status, run.display_status, run.run_dir)
```

`RunFilters` supports `text` (run/experiment name, directory or ID), exact
`dataset`, `status`, `model_subfolder`, `kept`, `run_id`, `run_dir_name`,
substring `exp_name`, and `recent` (nonnegative limit). `status` filters on the
*stored* status, while `display_status` also distinguishes stale/crashed
heartbeats. Results are ordered newest first and include `invalid` metadata
records and all discovered `datasets` for filter controls. `has_checkpoint`
checks recognized filenames, **not** loadability or suitability for inference.

To update filters without rescanning the tree, cache a low-level scan:

```python
from lisai.infra.paths import Paths
from lisai.runs import scan_runs

snapshot = scan_runs(paths=Paths(settings))
result = list_runs(settings, scan=snapshot, filters=RunFilters(text="hdn"))
```

Refresh by calling `list_runs(settings)` or `scan_runs(...)` again. Neither
operation changes run metadata or inserts a scheduler job. Imported external
runs remain a separate catalog and are not returned by this training-history
API.
