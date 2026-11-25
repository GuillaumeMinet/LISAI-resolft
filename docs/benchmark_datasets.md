# Benchmark datasets: import, preparation and selection

Develop and Benchmark uses registered source recordings and explicitly selected
prepared inputs (and optional targets). The standalone Training → Develop and
Benchmark → **Data** section offers **Browse prepared datasets** and **Import / prepare data**.
Import / prepare has two distinct steps:

1. **Import data:** enter a *new* dataset name, source type, YX/TYX format and
   TIFF files or folder. Import creates the registered `dump/` source without
   preprocessing. Registering files already placed in the workspace dump folder
   and adding a source type to an existing dataset remain explicit advanced
   options. A successful import offers **Prepare this dataset**.
2. **Prepare data:** choose a registered source that lacks a ready prepared input,
   select a compatible pipeline, load/edit its YAML, then validate/preview and
   run. Existing prepared sources are absent from the default choices. The
   **Reprocess already prepared datasets (advanced)** checkbox includes them;
   overwriting existing output still requires an exact-directory confirmation.
   A successful preparation offers **Use prepared data for training**, returning
   to Dataset Library for explicit input/GT selection. No source YAML or
   training session is changed merely by navigating between these steps.

Underneath the GUI, the services use the existing dataset registry,
preprocessing pipelines, `PreprocessRun` and training config resolver. They do
not duplicate preprocessing or split logic.

## 1. A registered dataset can exist before preprocessing

```python
from pathlib import Path
from lisai.application import (register_training_dataset_source, list_registered_sources,
                               list_dataset_preparation_candidates)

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
print(list_dataset_preparation_candidates(settings))  # imports still awaiting preparation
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

The ordinary Import UI starts with a distinct dataset name; the service also
supports explicitly adding a different source type to an existing dataset.
The API rejects implicit overwriting or converting an unregistered quick snapshot into a registered dataset. Quick snapshots remain unregistered; explicit promotion is deferred.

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
be selected as an input or GT. Paired outputs must share the prepared root and
have matching filenames in every split, but **their data formats need not be
identical**. The training YAML's `data.data_format` follows the **input**, not
the GT. For `recon_mltpl_snr`, `inp_single`, `gt_snr0` and `gt_avg` are YX
single-image streams, whereas `inp_mltpl_snr` is a TYX multi-SNR stream. Older
registry declarations with `axes: YX` but no format override are interpreted as
`single` without rewriting the registry or preprocessing the TIFFs again.

Input/GT combinations not known to work with the current loader (notably TYX
timelapse input with YX single-image GT) produce a **non-blocking compatibility
warning** in Dataset Library and the Training overview/launch confirmation.
The user may proceed, but training may fail or pair targets incorrectly; the
selection warning is not scientific validation of the loaded arrays. Actual
TIFF shape/semantic compatibility remains the responsibility of the loader.
Root-level outputs have `output_path=""`.

For supervised tasks, select both an input output key and a compatible `gt` output key; the service does not guess when multiple candidates exist.

## Using selected prepared data in a training session

In the current overview-first training UI, selected data is kept **separate**
from the working YAML. `select_prepared_training_data()` yields an immutable
`PreparedTrainingSelection`, and `compose_training_setup()` overlays its routing
and input/target fields into the *effective* YAML on preview/launch. Neither
browsing nor selecting modifies the source YAML. A stale registry/filesystem
revision prevents launch; paired input/target filenames must match in every
present split.

```python
from lisai.application import select_prepared_training_data, validate_prepared_training_selection

selection = select_prepared_training_data(
    settings, "Vimentin_benchmark", data_type="recon",
    input_key="resolft", target_key="conf",
)
validated = validate_prepared_training_selection(selection, settings=settings)
print(validated.training_fields())
```

### Explicitly applying prepared data to a reusable YAML (compatibility API)

Some existing hosts still offer the **optional**, explicit editor mutation
workflow below. Do not confuse it with selecting data in the standalone UI:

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

## Readiness and compatibility

An output is **Preprocessed** when the declared output directory has nonempty
`train/` and `val/` directories containing `.tif` or `.tiff` files. The optional
`test/` directory is not required; an output may have an empty relative path
(`""`). Discovery does not parse logs, manifests, or TIFF headers. Older
registered outputs require no migration. Actual scientific compatibility and
image decoding are checked when selecting/using training data.

The reusable `DatasetLibraryWidget(settings)` can be embedded outside the
standalone UI. It offers read-only source/output browsing (roles, formats,
counts) and a separate management view built from
`DatasetPreparationWidget(management_only=True)`. The selected value is
`PreparedTrainingSelection`; it is revalidated at submission.

### Additional constraints

- Source metadata uses an optional additive `sources` map in the current **flat registry**; existing `outputs`, `defaults`, `structure`, `size` and `split` remain the preprocess engine's responsibility.
- The registered `raw/` import compatibility path is distinct from unregistered `recon` snapshots used by Train and Restore.
- A source registration does not imply prepared readiness or a train/val/test split.
- No dataset-level `prepared` boolean or new split algorithm is added.
- Preprocessing logs are useful provenance, but they do not determine whether prepared data can be selected.
