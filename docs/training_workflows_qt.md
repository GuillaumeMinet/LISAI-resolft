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
   **Start training**. A generated YAML is written to the `_quick` config
   namespace; a normal `TrainingSession` launches LISAI's existing runner.
   The panel provides logging and Stop, and the same process remains active
   when changing tabs. Scientific run metadata and split manifests retain the
   config and snapshot provenance.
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

Choose **Training → Develop and Benchmark**. The reusable R4
`TrainingWorkspaceWidget` remains intact, with **Data / Configuration /
Training**, full Raw YAML, and **Tools → Noise Models**.

Inside **Data → Benchmark preparation**:

1. Enter/select a registered dataset name, data type (normally `recon`) and
   input format. **Register source** copies TIFFs into the workspace and
   registers them, or registers an already populated dump folder. Registration
   does **not** imply that data have been preprocessed.
2. Choose an existing or packaged preprocessing YAML, load a modifiable draft,
   choose a split mode and edit the YAML for pipeline-specific parameters,
   manual assignments or split-manifest reuse. Use **Validate and preview**.
   The preview names the selected pipeline, source count, split mode, output
   destination and stream roles. The preprocessing YAML can optionally be
   saved to the user's writable config directory under a new filename.
3. **Run preprocessing** in a worker. Overwriting existing preprocess outputs
   requires explicitly typing the **exact full output directory**. WF-3 still
   rechecks preflight revisions and uses the regular `PreprocessRun` executor.
4. **Inspect prepared outputs** to view each declared stream and split counts.
   Unverified, partial or missing train/validation outputs are marked *Not
   ready* and cannot be selected as training inputs. Select a ready input and
   optional paired target; **Preview and apply to current training YAML** shows
   exact field changes and requires confirmation.
5. In **Configuration**, inspect the updated authoritative
   `TrainingConfigDocument` (guided or Raw YAML), then validate/save it.
   In **Training**, launch via the existing shared TrainingSession and monitor.

The old `raw/` quick import is retained for compatibility but explicitly
labeled **Import reusable dataset (legacy)**. It still registers its dataset,
and is not used by the new Train and Restore workflow.

## Reusable boundaries

| Module | Owned functionality |
| --- | --- |
| `lisai.application.quick_snapshots` | Unregistered quick snapshots; fast catalog summaries; integrity-checked opens |
| `lisai.application.train_restore` | Preview, commit, completed-run/provenance validation, restore |
| `lisai.application.dataset_sources` | Registered benchmark sources |
| `lisai.application.preprocessing` | Existing pipeline preflight/execution wrapper |
| `lisai.application.prepared_data` | Verified output selection and document edits |
| `lisai.qt.training.quick_workflow.TrainAndRestoreWidget` | Reusable quick controls, shared session, async preview/restore |
| `lisai.qt.training.preprocessing.DatasetPreparationWidget` | Reusable preparation/selection controls, async import/preprocess |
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
