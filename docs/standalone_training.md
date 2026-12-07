# Standalone training: Train and Restore, Develop and Benchmark, Jobs

LISAI's standalone GUI (`python -m lisai.app`) has **Training**,
**Inference** and **Noise Models** tabs. Training contains **Train and Restore**, **Develop and
Benchmark**, and one shared **Jobs** workspace. See [Standalone application](standalone_app.md)
for installation and workspace selection.

## Overview and working state

Both training workflows open with **Data** and **Configuration** collapsed.
Their compact summary rows show the current selection; expanding one closes
the other. Expanded sections use native Qt group boxes. The persistent
right-hand **Training overview** summarizes the effective session and exposes
**Validate / preview**, **Start training** and **Open Jobs**. A collapsed
section does not discard its selection or unsaved editor text. Each workflow
owns a separate working configuration document.

Validation is explicit: the sidebar must not report a setup as validated until
real preflight succeeds. Editing source text, changing data, or modifying
source files invalidates a prior preview. Start performs/repeats preflight,
shows the effective setup for confirmation, then submits exactly once.

## Train and Restore

1. Open **Data → Use existing** to select a persisted unregistered quick
   snapshot, or **Create new** to add TIFF files/folder, choose YX (single) or
   TYX (timelapse), and explicitly create a snapshot. Snapshots copy and retain
   original recordings and are **not** dataset-registry entries.
2. Open **Configuration** to choose Saved / Presets / Examples / Templates,
   optionally filter by task, and edit **Main parameters**, **Advanced**, or
   **Raw YAML**. This is one in-memory document; saving reusable YAML is
   optional. **Reset** restores the source, and **Save as…** writes a *new*
   reusable file only when requested.
3. Choose the **After training** auto-restore option if desired. Restore
   from a previously completed run or retry failed files independently of
   another training launch; open saved predictions in **Inference**.
4. Validate and submit. Quick training currently permits only **fresh,
   unpaired, unsupervised HDN/LVAE** with a suitable calibrated noise model and
   at least **two independent TIFF recordings**. One multi-frame TYX file
   remains one recording and cannot be split across train and validation.

Only full snapshot loading/preflight checks stored TIFF hashes; the lightweight
catalog does not hash every file just to display the list. Automatic
restoration refers to the **submitted** snapshot and completed run, not the
snapshot currently highlighted if the user navigates elsewhere during training.

See [Quick snapshots](quick_training_snapshots.md),
[Train and Restore application services](train_and_restore.md), and
[Noise-model calibration](noise_model_calibration.md).

## Develop and Benchmark

The expanded **Data** section provides **Use existing** registered dataset
selection and **Import / prepare data** management. **Import data** starts
with a blank dataset name and adds source TIFFs under `dump/`, without
preprocessing. **Prepare data** offers imported sources that do not yet have
ready prepared inputs, and loads a compatible preprocessing YAML for review.
**Reprocess already prepared datasets (advanced)** explicitly reveals prepared
sources; preflight and exact output-directory overwrite confirmation remain
mandatory. After a successful import, **Prepare this dataset** opens step 2;
after preparation, **Use prepared data for training** returns to the browser
without silently selecting input/GT or changing YAML. Dataset Library
shows registered sources, output streams, roles, formats, train/validation/test
counts, and selectable input/ground truth. An output is **Preprocessed** when
it has nonempty `train/` and `val/` TIFF directories; `test/` is optional.
Browsing does not require a preprocessing log or decode the TIFF images.

The selected data is **independent** of the working YAML. For a compatible
supervised model, explicitly select a prepared target. At preview/Start,
`compose_training_setup()` overlays the selected input/GT and routing onto a
private effective YAML, without altering the original config. Registry or
filesystem changes since selection invalidate the training preview.

**Configuration** uses the same Saved / Presets / Examples / Templates browser
and Main / Advanced / Raw YAML editor as quick training, with its own separate
working document. Dataset registration, preprocessing preview, split choices
and overwrite confirmation are inside **Data**; there is no second Dataset
tools panel. See [Benchmark datasets](benchmark_datasets.md).

## Shared configuration editor and Noise Models tool

`TrainingConfigurationWorkspace` hosts the same `TrainingConfigDocument` in
all three views. Main exposes schema-backed task-relevant parameters (e.g.
epochs, HDN βKL/noise model or upsampling settings); Advanced has grouped
scientific parameters; Raw YAML keeps incomplete intermediate edits rather
than overwriting them. The left catalog shows relative source paths with the
full source description in tooltips. Switching source with unsaved edits asks
for confirmation. The task filter never silently switches model architecture.

**Tools → Noise Models** opens the shared top-level **Noise Models** tab.
**Use in configuration** returns to the exact Quick/Benchmark editor that made
this request; opening the tab directly only inspects models. If an HDN working
configuration has disabled `normalization.load_from_noise_model`, a non-blocking
warning recommends using saved noise-model normalization. Selecting a model
can explicitly enable this option; it never changes silently. The warning
also appears in the Training overview and preflight/Start confirmation.
**Files available** means the expected calibration files exist; it does **not**
certify scientific suitability for the microscope or acquisition conditions.
See [Noise-model workspace](noise_models_workspace.md).

## Submission and execution

The shared application-layer draft functions are `preview_training_draft()`
and `submit_training_draft()`; benchmark data composition uses
`compose_training_setup()`. Both workflows create a unique, immutable
effective-YAML submission under `.lisai/queue/submitted_configs/` using
`prepare_training_submission()` and `validate_training_submission()`.
**Submission is not a queue job.** Start uses the existing `TrainingSession`
local QProcess, not the queue worker, and the source YAML is not overwritten.
New quick GUI jobs do not generate the old `configs/training/_quick/` files.
That file-backed API and old completed runs remain supported for compatibility.
See [Submission snapshots](training_submission_snapshots.md).

## Jobs

Both workflows share one `TrainingJobsWidget`, one `TrainingSession`, and one
live `TrainingMonitorWidget`. Jobs shows the current local process and all
metadata-backed training runs, including failed or stopped runs without a
checkpoint. Search by run/experiment name, filter by dataset or stored status,
and choose Recent 25 / Recent 100 / All. Refresh resynchronizes disk history;
editing filters only queries the cached snapshot. A stale/crashed heartbeat is
identified in the display, without changing the stored status. Invalid run
metadata is reported but skipped. The active local session stays visible even
when its dataset/status is excluded by the filters. Jobs uses real session
output or saved log text when present. Stop / Force Stop confirmation, run-folder navigation and
clearing a finished local session live here, rather than duplicated inside
the overview. There is at most one active local training process.

**Curves** reads each selected run's configured `loss.txt` artifact, showing
real training/validation losses with periodic updates for the active job.
HDN/LVAE runs additionally show training reconstruction and raw KL losses;
when the saved `config_train.yaml` contains `experiment.task.betaKL`, the
weighted KL contribution is shown alongside them. These are *training*
components, not validation KL components. The reader ignores incomplete live
loss rows, supports older runs, and can display a saved `loss_plot.png` if
interactive curves are unavailable. A newly launched run is located by
matching fresh run metadata in its dataset/model/experiment folder, without
using console logs. No TensorBoard dependency or new metrics files are added.

The **Queue** tab remains informational: no queue provider is connected, and
no queue entries are invented.
The historical list uses the public Qt-free `lisai.application.runs.list_runs`
interface (see [Run selectors](run_selectors.md)); this does not loosen the
checkpoint requirements for inference/restoration.

## Embedding and verification

The overview components live in `lisai.qt.training`; application/backend
preflight and submissions live in `lisai.application`; standalone file pickers
and page navigation live in `lisai.app`. The reusable widgets do not import
ImProcess or install a global stylesheet. The old three-stage
`TrainingWorkspaceWidget` and its compatibility tests still exist, but it is
**not** the standalone default.

```powershell
$env:QT_QPA_PLATFORM = 'offscreen'
python -m pytest -q tests/qt/test_training_overview.py tests/qt/test_training_jobs_widget.py tests/qt/test_configuration_workspace.py
Remove-Item Env:QT_QPA_PLATFORM
```

On Windows, verify source-YAML integrity, independent workflow drafts,
snapshot creation, prepared input/GT, preflight/Start, graceful and forced
stop, tab changes during training, restoration and inference handoff.
