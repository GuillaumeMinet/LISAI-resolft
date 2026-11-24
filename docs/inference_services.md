# Inference services: model/run selection and TIFF I/O

`lisai.application` provides reusable inference-selection, input validation and
atomic prediction-save helpers independent of Qt or ImProcess. A standalone
viewer or another host owns user interaction and result presentation.

## Model/run selection

```python
from lisai.application import resolve_inference_selection

selection = resolve_inference_selection(
    settings=settings,                  # explicit Settings.from_workspace(...)
    source="installed",                # or "run"
    identifier="vim_hdn",              # or completed run ID
    tiling_size="model settings",       # no explicit override
    normalization_mode="manual",
    manual_gain=9.94,
    manual_offset=-7.35,
)

# selection.model is str or RunRef; selection.overrides is ApplyOverrides
prediction, info = predict(
    selection.model, raw_array, settings=settings,
    overrides=selection.overrides, return_info=True,
)
```

The selection checks the selected workspace's registered model or completed run,
and checks checkpoint availability for runs. It does **not** load weights. The
`ApplyOverrides` it returns is sparse: "Model settings" does not overwrite the
model's saved settings. Tiling `auto` retains LISAI's existing saved-policy
semantics (it does not estimate available GPU memory).

## TIFF loading and saving

```python
from lisai.application import (
    InferenceProvenance, load_inference_tiff, save_prediction_tiff,
)

raw, input_info = load_inference_tiff("raw.tif")
prediction, info = predict(
    selection.model, raw, settings=settings,
    overrides=selection.overrides, return_info=True,
)
saved = save_prediction_tiff(
    "prediction.tif", prediction, axes=input_info.axes,
    info=info,
    provenance=InferenceProvenance(
        source_path=input_info.path,
        model=selection.model,
        overrides=selection.overrides,
    ),
)
```

`load_inference_tiff` accepts only a single TIFF series with an **explicit YX or
TYX axis interpretation**. It refuses ZYX, channels, and ambiguous 3-D stacks
(`IYX`/`QYX`) instead of silently guessing that the first axis means time.
Unknown axes remain an error; callers must supply unambiguous axes metadata.

`save_prediction_tiff` saves the **already-computed** image as float32. It never
calls a model. It embeds the source path, model/run ID, explicit overrides,
LISAI version, source-frame indices, and black-output indices in the TIFF's
JSON ImageDescription, along with its axes. No separate metadata sidecar is
needed. By default, existing targets are never overwritten; use
`overwrite=True` explicitly. The helper does not reproduce CLI output-directory
numbering, perform resampling, or fabricate physical pixel calibration.

The standalone viewer and other hosts remain responsible for their respective
input-selection and output-presentation policies. This application module has
no Qt/ImProcess dependencies.

## File integrity and inference semantics

- The single-file prediction helper embeds provenance **inside the TIFF**, to
  avoid a partially written TIFF/JSON pair.
- Saving uses a temporary file in the destination directory and an exclusive
  hard link for no-overwrite installation, so a concurrent file cannot be
  silently replaced. On filesystems that do not support hard links, saving
  reports the operating-system error instead of reverting to an unsafe write.
- Incomplete or ambiguous axis metadata is an error; the first standalone
  viewer will not infer TYX from an arbitrary 3D TIFF.
- These helpers do not duplicate the `predict()` implementation, normalization, model bundles, or workspace selection.


## Predict directly from a saved training run

`predict()` supports two **distinct** model sources:

- `predict("installed_model_name", ...)`: an installed **promoted** model.
- `predict(RunRef(run_id="..."), ...)`: a saved training run in the **explicitly selected workspace**.

The second form does not promote, copy, export, or install the training run. It loads the run's saved `config_train.yaml` snapshot, checkpoint, and (for HDN/LVAE) the original workspace noise model.

```python
from lisai import ApplyOverrides, RunRef, predict
from lisai.config.settings import Settings

settings = Settings.from_workspace("D:/LISAI-workspace")
run = RunRef(run_id="01ARZ3NDEKTSV4RRFFQ69G5FAV")  # See `lisai runs list`

# Image is a NumPy YX, TYX or TZYX array. No intermediate TIFF is written.
restored, info = predict(run, image, settings=settings, return_info=True)

# Load the last checkpoint rather than the default best checkpoint.
restored_last = predict(
    run, image, settings=settings,
    overrides=ApplyOverrides(checkpoint={"best_or_last": "last"}),
)

# The same source also accepts a TIFF or directory and returns PredictionResult.
result = predict(run, "D:/images/cell.tif", settings=settings,
                 output_dir="D:/images/restored")
```

The `run_id` is an exact stable ID from run metadata, not the experiment name or a folder name. A duplicate ID is an error, never an interactive prompt. The selected run must have a readable saved configuration, at least one requested checkpoint, and any needed noise-model files. Non-completed runs can still be used if they have a valid checkpoint; ImProcess can filter its picker to completed runs initially.

Run-based inference resolves the same workspace inference defaults and user overrides as the existing `lisai apply --run-id` CLI. Best/last checkpoint resolution and TIFF output policies are shared with that CLI. Changes to the original *editable training YAML* do not alter the saved run snapshot. Existing promoted-model calls remain unchanged.
