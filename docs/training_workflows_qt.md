# LISAI training workflows in the standalone Qt app (WF-4)

WF-4 applies after **WF-3** (and the preceding WF-1/2, APP-1–4 and APP-4 startup fix patches).
It introduces a workflow selector inside the existing standalone application's
**Training** tab. The top-level **Training / Inference** tabs remain unchanged.
No ImProcess plugin code is modified; that adapter is planned for WF-5.

## Installation and launch

```powershell
pip install -e ".[qt]"
pip install PySide6
python -m lisai.app --workspace E:/lisai
# or python -m lisai.app to select an initialized workspace
```

For actual HDN training and inference, the environment must also have LISAI's
full training dependencies and a correctly configured compute backend.

## Train and Restore

1. Choose **Training → Train and Restore**.
2. **Add TIFF files** or **Add TIFF folder**. Each selected TIFF is one
   independent recording, whether YX or TYX. At least **two independent files**
   are required for quick unsupervised HDN. No temporal-block splitting is used.
   TIFF headers (dimensions and axes) appear in the list before import.
   ImProcess can later inject named arrays using `set_recordings(...)` without
   showing any file browser.
3. Select the YX or TYX recording format, then select a **known-working user
   training YAML**. `View/edit advanced…` opens the **same scientific editor**
   in Develop and Benchmark, where YAML can be saved. Quick training does not
   produce a second, independently maintained set of HDN parameters.
4. Click **Create/reopen snapshot and preview training**. A new snapshot is
   copied and stored under `datasets/training/quick_.../dump/recon` with
   `quick_import.yml`; it is **not added to the dataset registry**. To avoid
   recopying, the created snapshot is automatically selected for subsequent
   preflights. Preview checks the actual noise-model reference, input data,
   file-level splits, and generated config changes. The original YAML is never
   rewritten. Snapshot creation is a durable operation, even if subsequent
   training preflight fails; an error explicitly reports retained snapshots.
5. Review the train/validation/test file counts and changes, then click
   **Start training**. The reviewed YAML is revalidated and frozen by the shared
   submission service under `.lisai/queue/submitted_configs`; a normal
   `TrainingSession` launches LISAI's existing runner. It creates **no queue
   job** and does not modify the reusable source YAML. The former `_quick`
   generated configs and `commit_quick_training()` remain readable/usable for
   existing runs. Logging, Stop and run provenance are unchanged.
6. With **Restore selected recordings after training** checked, a completed,
   checkpoint-bearing run initiates restoration in a background Qt worker.
   Successful outputs and per-file failures are retained under the run folder;
   **Restore / retry** can be invoked again without retraining. Select a
   successful output and choose **View selected restoration in Inference**
   to see the original and saved prediction side-by-side. No new prediction is
   performed just to display the comparison.

Existing quick snapshots can be reopened via the snapshot selector. The list
uses lightweight manifest summaries; real preflight and restore use the WF-1
integrity-checked loader. The Run selector lists completed runs for the chosen
snapshot; selecting an unrelated run is rejected by WF-2 provenance checks.

**Known limitation:** the single-timelapse case is deliberately unsupported for
Quick HDN unless the user manually creates at least two separate input files.
The split is file-level; two files do **not** constitute independent benchmark
validation by themselves.

## Develop and Benchmark

Choose **Training → Develop and Benchmark**. The reusable
`TrainingWorkspaceWidget` has three stages:

1. **Data / Dataset Library:** browse existing registered datasets, inspect
   `Verified` and `Ready — legacy` prepared outputs, choose an input and optional
   matching GT. This selection remains independent of the reusable YAML.
   The separate **Create / import / prepare** page registers sources and
   performs preprocessing when explicitly requested; older valid prepared
   data requires no migration.
2. **Configuration:** open a reusable YAML, packaged preset/example, or a new
   draft; adjust parameters in the scrollable guided editor or Raw YAML view.
   Scientific edits remain in memory. Selecting a configuration never replaces
   the dataset selection. The base YAML has independent explicit Save/Save As
   controls, but these are **not required** for training.
3. **Training:** **Validate and preview** composes a private effective YAML with
   the chosen data, routing, GT and scientific edits. It shows the resolved
   dataset, mode, experiment, effective data overrides and relevant warnings.
   **Start training** revalidates the draft/selection and freezes a unique YAML
   submission under `.lisai/queue/submitted_configs`, then launches the normal
   subprocess; it never enqueues a job or overwrites the base YAML. Optional
   **Save setup as…** creates a separately named reusable effective YAML.

As before, all three stages share one `TrainingSession`, with progress/logging,
Stop, and Tools → Noise Models. Unprepared and ready legacy datasets remain
supported through their existing backend interfaces. The existing training
engine and `config_train.yml` run artifact are unchanged.

## Reusable boundaries

| Module | Owned functionality |
| --- | --- |
| `lisai.application.quick_snapshots` | Unregistered quick snapshots; fast catalog summaries; integrity-checked opens |
| `lisai.application.train_restore` | Preview, legacy commit, quick-preflight revalidation, restore |
| `lisai.application.dataset_sources` | Registered benchmark sources |
| `lisai.application.preprocessing` | Existing pipeline preflight/execution wrapper |
| `lisai.application.prepared_data` | Verified/legacy-ready output selection |
| `lisai.application.training_setup` | In-memory effective YAML composition, mode preflight, stale selection guards |
| `lisai.application.submissions` | Frozen, queue-compatible training submission snapshots |
| `lisai.qt.training.quick_workflow.TrainAndRestoreWidget` | Reusable quick controls, shared session, async preview/restore |
| `lisai.qt.training.preprocessing.DatasetPreparationWidget` | Reusable dataset management, async import/preprocess |
| `lisai.app.training_page.StandaloneTrainingPage` | File dialogs, workflow composition, advanced-config navigation |
| `lisai.app.main_window.LisaiMainWindow` | Workspace ownership, top tabs and opening saved comparisons |

Neither reusable Qt widget imports `lisai.app` or ImProcess. Standard
`import lisai` and `import lisai.application` remain independent of Qt.

## Verification

```powershell
python -m pytest -q tests/application
$env:QT_QPA_PLATFORM = 'offscreen'
python -m pytest -q tests/qt/test_wf4_workflows.py tests/qt/test_app4_standalone.py
```

Live Qt rendering and GPU training/restoration require validation on a
Windows workstation with the intended Qt binding and GPU environment.
