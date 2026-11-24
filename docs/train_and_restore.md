# Train and Restore: quick HDN training and restoration

The standalone **Training → Train and Restore** workflow trains unsupervised
HDN/LVAE on a persistent **unregistered quick snapshot** of original recordings.
It can use a Saved, Preset, Example or Template configuration as an **unsaved
working document**; saving the source YAML is optional. Preview and Start use
an immutable submitted effective YAML. After a successful, identified run,
restoration can run automatically or be retried from a completed run.

The application-layer quick snapshot, preflight and restoration services are
also usable without Qt or ImProcess.

## Requirements and scope

- Use a scientifically compatible working YAML document. A saved source path is optional when validated in-memory YAML is provided; the legacy file-backed route remains supported.
- Two or more **separate TIFF files** are mandatory; one TYX stack is one recording. There is no automatic temporal or spatial splitting.
- Only **unsupervised, unpaired HDN/LVAE** is supported by the automatic workflow. Dataset types default to `recon`, but `data_format` comes from the actual snapshot (`single` or `timelapse`).
- The configured calibrated HDN noise model must exist and pass LISAI's existing preflight checks. Quick training does not synthesize or change calibration.
- New training is routed through `SavedTrainingPlan`, `training_command()` and the standard LISAI runner. No second training engine is added.
- Inference is optional and can be invoked later. Prediction uses the **exact completed run ID** (`RunRef`); installing or promoting a model is not necessary.

## Training flow

### Existing file-backed API (backward-compatible)

The following explicit `commit_quick_training()` path remains supported for
older integrations. **The current standalone overview does not use it for new
jobs**, because it writes a generated `_quick/` YAML. The GUI instead submits
working YAML through `preview_training_draft()` / `submit_training_draft()`
(see below).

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

If the source configuration does not specify split ratios, quick preflight supplies `train=0.8`, `val=0.2`, `test=0.0`. Explicit source ratios and seeds are preserved unless overridden in the request. An explicit nonzero test ratio with only two files is rejected; it is never silently disabled. The standard file-level split algorithm computes the preview and the normal runner persists its v1 `split_manifest.json` with the run.

A generated configuration can still be launched repeatedly for **numbered runs** using the standard `plan_for_training_config()` / `training_command()` APIs. `commit_quick_training()` does not launch or poll training.

## Current in-memory draft and submission route

```python
from lisai.application import (
    TrainingConfigDocument, TrainingSetupDraft,
    preview_training_draft, submit_training_draft,
)

# A saved file, a preset or a template can provide the editable document.
document = TrainingConfigDocument.open(settings, "hdn.yml")
draft = TrainingSetupDraft("quick", document, snapshot.name,
                           restore_after_training=True)
document.update_field(("training", "n_epochs"), 200)
preview = preview_training_draft(draft, settings=settings)
submission = submit_training_draft(draft, preview, settings=settings)
# submission.config_path is a frozen YAML, *not* a queue job or a run.
```

`QuickTrainingRequest` accepts `source_config` (optional file provenance),
`config_text` (authoritative working YAML) or both. With both supplied, the
working YAML is what gets trained; the original source's revision is also
tracked. Preset/template drafts need no saved file; optional `source_ref`
identifies the packaged origin. Quick provenance retains the snapshot-manifest
SHA-256 and the authored YAML hash (`authored_config_sha256`), while older
file-backed provenance (`source_config_sha256`) stays readable. Previews are
invalidated if YAML, source revisions, snapshot checksums or selected data
change. New standalone launches do **not** create `_quick` YAML files.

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

The restore preflight validates completed run metadata, checkpoint availability, the exact dataset identity, the saved config's quick-training provenance, and snapshot integrity. Restoration loads **one TIFF at a time**, runs `lisai.predict(RunRef(...), array, return_info=True)`, and writes each prediction via `save_prediction_tiff()` with the original-frame index mapping.

Predictions are saved under the **real run directory**, e.g. `runs/HDN/quick_vimentin_00/restored/best/cell_01.tif.restored.tif`. Best/last checkpoints have separate output directories and manifests to prevent accidentally mixing predictions. A versioned `restore_best_manifest.json` tracks success/failure, source/prediction identity, file checksums, and temporal alignment. A repeat invocation skips intact outputs, retries failures, and does **not** restart training. Existing files are never overwritten when the manifest does not prove they are from the same restore operation. Individual prediction errors do not change the run's successful training status.

## Compatibility and limitations

- Existing registered training imports, existing Quick HDN draft APIs, saved configs, run numbering and the split-manifest format are unchanged.
- `list_user_training_configs()` and `list_config_sources()` exclude only the generated `_quick/` namespace from normal application pickers. Normal explicitly supplied paths still work.
- The standalone GUI uses the same shared `TrainingSession` as Develop and Benchmark. Jobs is the only live log and Stop authority.
- No new single-timelapse workaround is implemented. For a single stack the user can manually create two independent files before importing.

## Known limitations

- Preflight checks TIFF dimensions and noise-model calibration but cannot guarantee that CUDA memory is sufficient or that a scientific model will converge. Such failures are reported by the normal trainer.
- A nonzero test split is not permitted with only two files; this is a deliberate validation, not an automatic change to the configuration.
- Restoration is sequential in the headless service; Qt hosts invoke it from a worker to avoid blocking the UI.
- Validation from two recordings is a training-monitoring mechanism, **not** an independent benchmark of generalization.
