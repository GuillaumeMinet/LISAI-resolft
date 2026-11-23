# WF-3 — Develop & Benchmark: registered sources, preprocessing, prepared inputs

WF-3 adds **headless application services** for the managed benchmark-data workflow. It builds directly on the existing LISAI dataset registry, preprocessing pipelines, typed `PreprocessConfig`, `PreprocessRun`, saved logs, and training YAML editor. It does **not** create a second preprocess engine, change training loaders or split algorithms, or add any Qt/ImProcess dependency.

## 1. A registered dataset can exist before preprocessing

```python
from pathlib import Path
from lisai.application import register_training_dataset_source, list_registered_sources

source = register_training_dataset_source(
    settings=settings,
    dataset_name="Vimentin_benchmark",
    data_type="recon",
    data_format="timelapse",           # TYX source recordings
    inputs=[Path("cell_01.tif"), Path("cell_02.tif")],
    description="Vimentin benchmark",
)
print(source.source_root, source.n_files)
print(list_registered_sources(settings, "Vimentin_benchmark"))
```

Copies are staged and published without overwriting an existing source folder. **Alternatively, omit `inputs`** to register source recordings already present at the configured `dump/recon` path (including nested role folders such as `resolft/` and `conf/`). The `sources.recon` registry entry records the source location, format, axes and physical TIFF count; it does **not** populate `outputs.recon` or imply the data is prepared.

```yaml
Vimentin_benchmark:
  data_format: timelapse
  usage: training
  for_training: true
  sources:
    recon:
      root: dump/recon
      data_format: timelapse
      axes: TYX
      n_files: 2
  defaults: {}
  outputs: {}
  size: {}
  split: {}
  structure: {}
```

The real registry remains flat. Existing `outputs`, defaults and user descriptions survive preprocessing. Existing legacy registries with no `sources` are not rewritten when viewed; the source listing can infer physical dump folders for supported old entries.

The API requires a distinct dataset name and rejects implicit overwriting or converting a WF-1 quick snapshot into a registered dataset. Quick snapshots remain unregistered; explicit promotion is deferred.

## 2. Preprocessing: preview, then run the existing engine

The four supported pipeline IDs, reported directly from `PIPELINES_REGISTRY`, are:

- `single_recon`: reconstructed single images, optionally a source subfolder and crop.
- `paired_single_recon`: paired reconstructed images (e.g. `resolft` input and `conf` target).
- `recon_timelapse_simple`: TYX timelapses with optional filtering/transformations.
- `recon_mltpl_snr`: multi-SNR stacks with output streams such as `inp_mltpl_snr`, `inp_single`, `gt_snr0`, `gt_avg`.

```python
from lisai.application import (
    list_preprocess_pipelines, list_preprocess_config_sources,
    preview_preprocessing, run_preprocessing,
)

print(list_preprocess_pipelines())
print(list_preprocess_config_sources(settings))  # packaged templates and writable YAMLs

preview = preview_preprocessing("my_benchmark.yml", settings=settings)
print(preview.source_items, preview.source_files)
print(preview.pipeline, preview.split_mode)
print(preview.output_root, preview.output_paths)
print(preview.existing_output, preview.warnings)

# The caller should display the preview and obtain confirmation first.
result = run_preprocessing(preview, settings=settings)
```

`preview_preprocessing` validates the existing Pydantic config, pipeline-specific config, data-type/format compatibility, registered dataset, actual source file enumeration, split mode, output declarations and output collision. It writes **nothing**. For example, use `create_preprocess_config_from_template(...)` to create a user-owned config under the workspace's writable `configs/preprocess/` root; templates containing `CHANGEME` are not executable. All scientific transformation and split settings remain in the original YAML.

Run execution calls `PreprocessRun.from_cfg(...).execute(...)` with an optional existing `PreprocessReporter`. A Qt host should call this service from a worker thread. `random`, `manual`, and `reuse` splits are implemented **only** by the existing `PreprocessRun` / split planner. The service does not invent a different split format.

**Existing output is never silently deleted.** Even if `overwrite=True`, the caller must pass the exact, already-reviewed path:

```python
run_preprocessing(
    preview,
    settings=settings,
    overwrite=True,
    approved_output_dir=preview.output_root,
)
```

The app rejects changed YAMLs, changed in-memory config, added/removed/modified source files, changed workspace, and changed output layouts since preview. Explicit overwrite still uses the backend's existing deletion behavior; if execution fails after deletion, the previous prepared output cannot be restored automatically. Do not offer overwrite as a casual default.

## 3. Inspect prepared outputs and choose their explicit roles

```python
from lisai.application import list_prepared_inputs

options = list_prepared_inputs(settings, "Vimentin_benchmark", data_type="recon")
for option in options:
    print(option.output_key, option.output_path, option.role,
          option.data_format, option.axes, option.train_count,
          option.val_count, option.test_count,
          option.ready_for_training, option.warnings)
```

An output is **Preprocessed** when its registered output directory has
nonempty `train/` and `val/` TIFF folders. There is no requirement for
preprocessing log verification or TIFF decoding during discovery. `test/` is
optional. A **Not preprocessed** output remains visible but cannot be selected.
Roles and supported data formats determine whether a preprocessed stream can
be used as an input/GT; matching filenames and scientific compatibility are
validated when choosing a training pair or launching training. Root-level
outputs have `output_path=""`.

For supervised tasks, select both an input output key and a compatible `gt` output key; the service does not guess when multiple candidates exist.

## 4. Review and apply prepared inputs to the *same* training document

```python
from lisai.application import (
    TrainingConfigDocument, preview_prepared_dataset_change,
    apply_prepared_dataset_change,
)

document = TrainingConfigDocument.from_source(
    settings, "presets/denoising_hdn_unsup.yml"
)
preview = preview_prepared_dataset_change(
    document, settings, "Vimentin_benchmark",
    data_type="recon", input_key="main",  # explicit registry output key
    # target_key="gt",  # required for a supervised task
)
print(preview.changes, preview.warnings)
apply_prepared_dataset_change(document, preview, settings=settings)
# Continue editing/validating/saving through the existing TrainingConfigDocument.
```

Only these fields are proposed: `routing.data_subfolder`, `data.dataset_name`, `data.input`, `data.target`, `data.data_format`, `data.prep_before=true`, `data.already_split=true`, and `data.paired`. The routing subfolder comes from the *physical configured preprocess path*, not a guessed directory name. Root-level output paths stay the empty string. All scientific training configuration, model/task selection, noise model, training hyperparameters and comments are preserved through the existing round-trip editor.

Apply is a deliberate action with full-document and prepared-data revision checks. If either source changes, preview again. An unsupervised HDN configuration cannot silently become supervised; supervised HDN or CARE/UNet-RCAN must specify a target. The usual training-config resolver and trainer remain responsible for further scientific config validation and training.

## Compatibility and scope

- Source metadata uses an optional additive `sources` map in the current **flat registry**; existing `outputs`, `defaults`, `structure`, `size` and `split` remain the preprocess engine's responsibility.
- The legacy registered `raw/` Quick Import and its special selection preview are untouched. The WF-1 unregistered `recon` snapshots and WF-2 Train & Restore remain separate.
- A source registration does not imply prepared readiness or a train/val/test split.
- No dataset-level `prepared` boolean or new split algorithm is added.
- WF-4 will build the Qt Develop & Benchmark Data page over these reusable application services, preserving the current Training workspace and document editor.
- A completed UI/Windows validation and GPU training smoke test are outside this headless WF-3 patch.
