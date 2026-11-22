# Train & Restore — application services (WF-2)

WF-2 implements the headless workflow for training an **existing unsupervised HDN/LVAE configuration** on a WF-1 quick snapshot and restoring those same recordings. These services are **Qt/ImProcess-independent**. A future GUI or host adapter supplies selected TIFFs or named NumPy arrays to WF-1, then invokes the WF-2 services.

## Requirements and scope

- Use a previously saved, working **user-owned training YAML** under the workspace's training-config directory. Packaged presets can be instantiated/saved first using the existing config editor.
- Two or more **separate TIFF files** are mandatory; one TYX stack is one recording. There is no automatic temporal or spatial splitting.
- Only **unsupervised, unpaired HDN/LVAE** is supported by the automatic workflow. Dataset types default to `recon`, but `data_format` comes from the actual snapshot (`single` or `timelapse`).
- The configured calibrated HDN noise model must exist and pass LISAI's existing validation. WF-2 never synthesizes or changes noise calibration.
- New training is routed through `SavedTrainingPlan`, `training_command()` and the standard LISAI runner. No second training engine is added.
- Inference is optional and can be invoked later. Prediction uses the **exact completed run ID** (`RunRef`); installing or promoting a model is not necessary.

## Training flow

```python
from pathlib import Path
from lisai.application import (
    QuickTrainingRequest,
    create_quick_training_snapshot,
    preview_quick_training,
    commit_quick_training,
    training_command,
)

# `settings` is an explicit Settings object for an existing LISAI workspace.
snapshot = create_quick_training_snapshot(
    [Path("cell_01.tif"), Path("cell_02.tif")],
    settings=settings,
    data_format="timelapse",
    source_label="ImProcess selection",
)

request = QuickTrainingRequest(
    snapshot_name=snapshot.name,
    source_config=Path(settings.TRAINING_CONFIG_DIR) / "working_hdn.yml",
    experiment_name="quick_vimentin",
)
preview = preview_quick_training(request, settings=settings)

# Inspect changes and the exact train/val/test file assignments BEFORE committing:
print(preview.changes)
print(preview.split_preview["splits"])

plan = commit_quick_training(preview, settings=settings)
command = training_command(settings, plan)
# Launch `command` using the normal TrainingSession (Qt) or your process runner.
# Do not infer the resulting run directory from `plan.experiment_name`:
# the normal training engine allocates numbered run directories at execution.
```

**Preview is read-only.** Commit creates one exclusively written generated config under `configs/training/_quick/<snapshot>/<experiment>.yml`. A repeated preview/commit gets another filename; the source YAML is never rewritten. The `_quick` namespace is hidden from the ordinary application configuration picker, but generated YAMLs remain inspectable by their explicit path. The generated YAML has a `experiment.quick_training` provenance extension; the existing run configuration persistence preserves this extension in the usual `config_train.yaml`.

Only the data binding and run safety fields are automatically changed: `data.dataset_name`, `data.data_format`, `data.input`, `data.prep_before=false`, `data.already_split=false`, `data.paired=false`, `data.target=null`, `routing.data_subfolder=""`, fresh `experiment.mode=train`, `overwrite=false`, `post_training_inference=false`, and TIFF filters. The scientific architecture, HDN βKL, loss, optimizer, scheduler, normalization, noise model and epochs remain source-driven. The automatic benchmark post-training evaluation is disabled because this workflow has no independent test set; the explicit Restore step handles prediction.

If the source file does not specify split ratios, WF-2 supplies `train=0.8`, `val=0.2`, `test=0.0`. Explicit source ratios and seeds are preserved unless overridden in the request. An explicit nonzero test ratio with only two files is rejected; it is never silently disabled. The standard file-level split algorithm computes the preview and the normal runner persists its v1 `split_manifest.json` with the run.

A generated configuration can still be launched repeatedly for **numbered runs** using the standard `plan_for_training_config()` / `training_command()` APIs. `commit_quick_training()` does not launch or poll training.

## From a completed run to restoration

The host must record the run IDs before launch, and after a successful training process should obtain the actual new completed run ID through the existing `TrainingSession` or `find_new_completed_run()` service. Do not select the newest directory heuristically.

```python
from lisai.application import plan_restore_from_run, restore_quick_training

# `run_id` comes from the completed training session, not a guessed filename.
restore_plan = plan_restore_from_run(
    settings=settings,
    run_id=run_id,
    snapshot_name=snapshot.name,
    checkpoint="best",  # or 'last' if that checkpoint actually exists
)
result = restore_quick_training(restore_plan, settings=settings)
print(result.completed, result.skipped, result.failures)
```

The restore preflight validates completed run metadata, checkpoint availability, the exact dataset identity, the saved config's quick-training provenance, and snapshot integrity. Restoration loads **one TIFF at a time**, runs `lisai.predict(RunRef(...), array, return_info=True)`, and writes each prediction via APP-1 `save_prediction_tiff()` with the original-frame index mapping.

Predictions are saved under the **real run directory**, e.g. `runs/HDN/quick_vimentin_00/restored/best/cell_01.tif.restored.tif`. Best/last checkpoints have separate output directories and manifests to prevent accidentally mixing predictions. A versioned `restore_best_manifest.json` tracks success/failure, source/prediction identity, file checksums, and temporal alignment. A repeat invocation skips intact outputs, retries failures, and does **not** restart training. Existing files are never overwritten when the manifest does not prove they are from the same restore operation. Individual prediction errors do not change the run's successful training status.

## Compatibility and future UX

- Existing registered training imports, existing Quick HDN draft APIs, saved configs, run numbering and the split-manifest format are unchanged.
- `list_user_training_configs()` and `list_config_sources()` exclude only the generated `_quick/` namespace from normal application pickers. Normal explicitly supplied paths still work.
- WF-4 will provide the Train & Restore GUI and call these APIs; it will not duplicate training or inference execution. The Qt `TrainingSession` remains responsible for process lifecycle and reporting the run ID.
- No new single-timelapse workaround is implemented. For a single stack the user can manually create two independent files before importing.

## Known limitations

- Preflight checks TIFF dimensions and noise-model calibration but cannot guarantee that CUDA memory is sufficient or that a scientific model will converge. Such failures are reported by the normal trainer.
- A nonzero test split is not permitted with only two files; this is a deliberate validation, not an automatic change to the configuration.
- Restore operations are sequential in the headless service; WF-4 should invoke them from a Qt worker to avoid blocking its UI.
- Validation from two recordings is a training-monitoring mechanism, **not** an independent benchmark of generalization.
