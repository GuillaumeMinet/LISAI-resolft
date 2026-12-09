# LISAI: Light-efficient Imaging and Subsampled-image restoration with AI

*Also short for MoNaLISA + AI.*

This repository is the maintained development home of LISAI, originally developed for:

> **[Time-lapse RESOLFT nanoscopy empowered by deep learning](https://doi.org/10.1038/s41467-026-78580-z)** (Nature Communications, 2026).

This project implements a deep learning framework to enhance RESOLFT (Reversible Saturable Optical Fluorescence Transitions) time-lapse nanoscopy.  More specifically, we use the parallelized RESOLFT implementation **MoNaLISA** together with both denoising and up-sampling approaches to enable **prolonged imaging**, or a **4-fold speed improvement**, pushing the boundaries of **live-cell nanoscopy**.

### Publication resources

- **Archived code:** [Zenodo](https://doi.org/10.5281/zenodo.22924956), corresponding to Git tag [`v.0.2.0`](https://github.com/GuillaumeMinet/LISAI-resolft/releases/tag/v.0.2.0) (commit `b5e2b6e`).
- **Datasets and trained models:** [Zenodo](https://doi.org/10.5281/zenodo.22877255); see **Download paper datasets and models** below for CLI download instructions.
- **Reproducibility:** see [`publication/`](publication/README.md) for historical environments and analysis scripts.

Use the archived code revision to reproduce the published results. The current repository and pip-installable LISAI package continue to evolve independently.

## Package overview

LISAI is a Python framework for training and applying deep-learning image-restoration models to microscopy data. It was developed for the RESOLFT workflows described in our manuscript, but the training and inference infrastructure is designed to be reusable for other microscopy datasets.

Main supported workflows:

- denoising, including supervised and unsupervised HDN/LVAE training
- single-frame subsampled-image restoration
- multi-frame restoration using temporal context
- dataset preprocessing and registration
- experiment tracking and evaluation
- promotion, export, installation, and reuse of trained models

LISAI supports the `lisai` command-line interface, reusable Python APIs, and
an optional standalone Qt desktop application. It uses explicit workspaces for
datasets, models and runs; built-in presets are packaged with the distribution.
The `predict(model, data, settings=...)` Python API accepts NumPy arrays and
TIFF inputs, while `lisai apply` remains available for CLI inference.


## Documentation

- [Documentation index](https://github.com/GuillaumeMinet/LISAI-resolft/blob/main/docs/README.md)
- [Quick start](https://github.com/GuillaumeMinet/LISAI-resolft/blob/main/docs/quickstart.md) and [workspaces](https://github.com/GuillaumeMinet/LISAI-resolft/blob/main/docs/workspaces.md)
- [Standalone training](https://github.com/GuillaumeMinet/LISAI-resolft/blob/main/docs/standalone_training.md): quick snapshots, benchmark data, Jobs
- [Inference services](https://github.com/GuillaumeMinet/LISAI-resolft/blob/main/docs/inference_services.md) and [Qt embedding](https://github.com/GuillaumeMinet/LISAI-resolft/blob/main/docs/qt_embedding.md)
- [Architecture](https://github.com/GuillaumeMinet/LISAI-resolft/blob/main/docs/architecture.md) and [developer tests](https://github.com/GuillaumeMinet/LISAI-resolft/blob/main/docs/development/testing.md)
- [ImSwitch2 / ImProcess host examples](https://github.com/GuillaumeMinet/LISAI-resolft/blob/main/host_examples/imswitch2/README.md): Restore and optional experimental Training plugins

## Getting started

### Installation

Use a dedicated Python environment (Python 3.10 or later). All current LISAI
package dependencies are defined in `pyproject.toml` and installed using pip.

For the standalone application:

```bash
python -m pip install "lisai[app]"
lisai-app
```

For NVIDIA GPU acceleration, install the appropriate CUDA-enabled PyTorch build
**before** LISAI. See the [installation and GPU guide](docs/installation.md).
Use `lisai doctor` to check your environment, or `lisai doctor --require-cuda`
if GPU computation is required.

Other installation options (choose the one that matches your use):

| Package | Purpose |
| --- | --- |
| `lisai` | Python API, inference and CLI |
| `lisai[qt]` | Integration into an existing Qt application, such as ImProcess |
| `lisai[full]` | Training, preprocessing and evaluation |
| `lisai[metrics]` | Optional FRC analysis (can be combined with other extras) |

For development, install from a checkout using the same dependency definitions
(see [Development](#development)). For reproducing the manuscript rather than
using the current release, see [Publication reproducibility](publication/README.md).
The historical Conda YAML files are not part of the current LISAI installation.


### Local Configuration

LISAI resolves datasets, saved runs, inference outputs and noise models from an
explicit workspace. Initialize it once, without modifying the installed package:

```bash
lisai workspace init D:/path/to/lisai-workspace
export LISAI_HOME=D:/path/to/lisai-workspace
lisai settings show
```

Its authoritative settings live in `<workspace>/configs/workspace.yml` and
`<workspace>/configs/data.yml`. For editable development, run `lisai dev init`
to create the checkout-owned configuration files, then **separately** run
`lisai settings set --workspace PATH` to complete developer setup. If the
workspace does not exist, first run `lisai workspace init PATH --core-only`.
`dev init` never selects or creates a workspace. Run `lisai configs schema refresh`
after selection for dataset-aware editor schemas. Ordinary commands have no
live `--workspace` or `--config-root` overrides.
Neither imports nor ordinary CLI commands prompt or write configuration.
See [workspace setup and migration](https://github.com/GuillaumeMinet/LISAI-resolft/blob/main/docs/workspaces.md).

With the default workspace config, the main data locations are:

- datasets: `<workspace_root>/datasets` (split into `training/` and `evaluation/`)
- noise models: `<workspace_root>/noise_models`
- promoted models: `<workspace_root>/models`
- training runs: `<workspace_root>/datasets/training/<dataset>/runs/<models_subfolder>/<exp_name>`
- inference outputs: `<workspace_root>/inference/<source_name>/<model_name>`


### Predict directly from Python

```python
from lisai import predict, ApplyOverrides, ApplyInferenceOverrides
from lisai.config.settings import Settings

settings = Settings.from_workspace("D:/lisai-workspace")
result = predict(
    "vim_upsamp_5frames", input_stack, settings=settings,
    overrides=ApplyOverrides(
        inference=ApplyInferenceOverrides(temporal_edge_mode="black_output")
    ),
    return_info=True,
)
prediction, info = result  # ndarray and zero-based frame alignment

files = predict("vim_upsamp_5frames", "D:/images/stack.tif",
                settings=settings, output_dir="D:/predictions")
print(files.output_dir, files.prediction_paths, files.info_by_path)
```

Array inputs (`YX`, `TYX`, `TZYX`) never create temporary prediction files.
TIFF directory inputs are processed nonrecursively. The `drop` (default),
`black_output`, and `black_input` temporal modes require a time series of at
least the trained model's context length; all three raise `ValueError` for
shorter series. HDN output is stochastic unless the random state is controlled.
The model must first be installed into the selected workspace with
`lisai models download NAME --install` or `lisai models install`.

### HDN inference performance and GPU diagnostics

For new apply configurations, HDN uses **FP16 autocast on compatible CUDA
GPUs**, **one stochastic draw per forward pass** (larger batches are advanced
and experimental), and **spatial tiling Off** by default. An explicit legacy
`tiling_size: auto` still uses the saved model setting; it is not automatic
memory-aware tiling. CUDA out-of-memory errors suggest a manually confirmed
smaller tile, without a silent retry.

Pass `measure_gpu_memory=True` to `predict(..., return_info=True)` to record
PyTorch peak/allocated/reserved GPU memory around model execution. The default
is `False`; the ImProcess plugin currently enables it so that last-run memory
appears beside inference/total timing. See
[inference controls and diagnostics](https://github.com/GuillaumeMinet/LISAI-resolft/blob/main/docs/inference_controls_qt.md).

### Generate an HDN noise model from paired arrays

Applications can calibrate an HDN noise model directly from aligned high-SNR
reference and noisy NumPy images without registering a dataset or writing
intermediate TIFFs:

For a complete example that reads paired TIFF images and explains the main
calibration parameters, see
[`scripts/generate_noise_model.py`](https://github.com/GuillaumeMinet/LISAI-resolft/blob/main/scripts/generate_noise_model.py).

For a step-by-step tutorial with visualizations of the calibration data,
noise histogram and fitted GMM, see the [Jupyter notebook](https://github.com/GuillaumeMinet/LISAI-resolft/blob/main/notebooks/noise_model_example.ipynb).

```python
from lisai.config.settings import Settings
from lisai.noise_models import NoiseModelOptions, create_noise_model

settings = Settings.from_workspace("D:/lisai-workspace")
calibration = create_noise_model(
    signal=reference_stack, observation=noisy_stack,  # matching YX or NYX arrays
    name="camera_488", settings=settings,
    options=NoiseModelOptions(save_gmm_plot=True),
)
print(calibration.save_dir)  # <workspace>/noise_models/camera_488
```

The saved `GMM.npz`, `norm_prm.json`, histogram, info file and optional plots
use the existing HDN format. Pass `calibration.name` to the quick-HDN training
helper; see [noise-model calibration](https://github.com/GuillaumeMinet/LISAI-resolft/blob/main/docs/noise_model_calibration.md) for
acquisition, input pairing, options, overwriting and validation requirements.

### Download paper datasets and models

To start with concrete examples, you can directly use datasets available from the paper Zenodo repository.
LISAI can browse, download and install the published datasets directly into the selected workspace:

```bash
lisai datasets catalog
lisai datasets download <dataset-name>
lisai datasets download --all
```
If dataset archives have already been downloaded manually from Zenodo, they can
instead be installed from a file or folder:

```bash
lisai datasets install <path-to-archive-or-folder>
```

Published promoted models can similarly be downloaded and installed with:

```bash
lisai models catalog
lisai models download <model-name> --install
lisai models download --all --install
```

## Typical workflow

### 1. Inspect or preprocess datasets

LISAI keeps a registry of datasets inside the selected workspace.

```bash
lisai datasets list
lisai datasets list --training
lisai datasets list --evaluation
lisai datasets show <dataset>
```

> *Note*: LISAI differentiate between **training** and **evaluation-only** datasets. While a training dataset typically contains a test split which can be used to evaluate the trained models, an evaluation-only dataset contains only test data, typically acquired separately in specific conditions. 

Raw datasets can be converted into the standard LISAI training/evaluation layout with:

```bash
lisai configs list --domain preprocess
lisai configs new preprocess single_recon --dataset <dataset-name>
# Edit the generated <config-root>/preprocess/<dataset-name>.yml
lisai preprocess <dataset-name>
```

Successful preprocessing registers the resulting dataset automatically.

### 2. Create a Training Configuration

Training presets provide starting points for the main supported tasks:

```bash
lisai configs list --kind preset
lisai configs new denoising_hdn_unsup --output my_hdn
```

Available presets include supervised and unsupervised HDN denoising, CARE and UNet-RCAN denoising, and single- or multi-frame upsampling.

Or, to start from the generic base template instead of a preset:

```bash
lisai configs new --custom --name my_experiment --output my_experiment
```

For registered dataset, you can include the dataset name at creation to pre-fill input/ground-truth fields:

```bash
lisai configs new denoising_hdn_unsup --output my_hdn --dataset <dataset-name>
```

You can then edit the configuration file: experiment name, saving parameters, training parameters, etc. You can validate the config and resolve it to see the final resolve config before launching training:

```
lisai configs validate my_hdn
lisai configs resolve my_hdn
```

> *Note*: To help edit configuration, YAML config files include JSON Schema definitions for autocompletion, type/value suggestions, inline validation, and documentation in compatible editors such as VS Code.


### 3. Train, inspect and manage training runs

Finally, you can run the training:

```
lisai train my_hdn
```

To inspect ongoing or finished runs:

```bash
lisai runs list
lisai runs list --dataset vim_fixed
lisai runs plot <run-selector>
lisai runs open <run-selector>
```

Runs store their resolved training configuration, checkpoints, logs, validation outputs, split information, and stable run ID.

To continue a run that stopped prematurely:

```bash
lisai continue <run-selector>
```

Run selectors can be a stable `--run-id`, a run directory name, a partial experiment name (if ambiguous, you will be prompted to choose between candidates runs) or `dataset[/models_subfolder]/run_dir_name`.


### 4. Evaluate or apply a trained model

By default, a run is evaluated on its test dataset as soon as the training finished.

To evaluate on another split, or a different evaluation-only dataset:

```bash
lisai evaluate <run-selector>               # test split by default
lisai evaluate <run-selector> --split val   # validation split
lisai evaluate <run-selector> --split train # training split
lisai evaluate <run-selector> --on <eval-dataset-name>
```

To **apply** a model:

```bash
lisai apply <run-selector> /path/to/images
```

>**NOTE**: The main difference between apply and evaluate is that evaluate expects data in the same form than the training data, while apply is to be used on "real application data". For example for the *upsampling task*, the test dataset contains fully-sampled data that is first downsampled, like in training, while apply expects real-world sub-sampled data. Also, evaluate will runs some metrics if a GT is available.

#### Inference configuration

`apply` and `evaluate` use typed, nested inference configurations, like training configurations.

Machine-local defaults live in:

```bash
configs/inference/defaults.yml
```

Additional sparse configurations can be stored under `configs/inference/`, including task-specific presets such as the HDN inference settings.

Configuration is resolved in the following order, with later values taking precedence:

```text
built-in defaults
    < inference/defaults.yml
    < promoted-model inference config
    < selected inference config
    < explicit CLI options
```

The promoted-model layer applies when using `lisai apply --model ...`.

For example:

```bash
lisai apply --model my_hdn images/ --config my_inference
lisai apply <run-selector> images/ --tiling-size 512
```

#### Output handling

*evaluate* results are saved directly in the runs folder:
```bash
<run-name>/
└── evaluations/
   └── training_test/
      └── last_epoch/
      └── best_epoch/
   └── <evaluation-dataset-X>
```


*apply* outputs are by defaults saved to the normal LISAI inference directory. But for daily usage convenience, they can be saved closer to the the source data with 3 options:
- in_place: beside source_data, in same folder
- folder_inside: in a folder located inside the source_data root
- folder_outside: in a folder located outside the source_data root

Set workspace-wide inference preferences in `<workspace>/configs/workspace.yml`, or use whitelisted per-developer overrides in `<config-root>/local.yml`. For a single invocation, specify the CLI argument:

```bash
lisai apply <run-selector> images/ --output-mode in_place
```

Existing inference folders can also be resumed safely:

```bash
lisai apply <run-selector> images/ --skip-existing
lisai apply <run-selector> images/ --reuse-folder
```

Check typed inference configs, or use `apply -h` and `evaluate -h` for full options.

### 5. Promote a trained run to a reusable model

Completed runs can be detached from the experiment hierarchy and promoted into the local model library:

```bash
lisai runs promote <run-selector> --name my_model
lisai models list
lisai models show my_model
```

Promoted models can be used directly for inference:

```bash
lisai apply --model my_model /path/to/images
```

A model-specific inference configuration can be attached during promotion or afterwards:

```bash
lisai runs promote <run-selector> \
    --name my_hdn \
    --inference-config presets/hdn

lisai models set-config my_hdn presets/hdn
```

Models can also be packaged for transfer:

```bash
lisai models export my_hdn
lisai models install /path/to/my_hdn.lisai.zip
```

LISAI also supports a downloadable model catalog:

```bash
lisai models catalog
lisai models download <model-name> --install
```

For now, models catalog only includes models linked to the original publication and its Zenodo repository. Future version might include a shared workflow to upload models, if needs be.


## Concepts and configuration reference

### Configuration

All main workflows are configured with YAML files:

- `<workspace>/configs/workspace.yml`: authoritative paths, run layout, naming, recovery and queue defaults
- `<workspace>/configs/data.yml`: supported data formats and filename templates
- `lisai` package resources: read-only training presets/templates/examples, inference presets and generic preprocess templates
- `<config-root>/training/*.yml`: editable training experiments
- `<config-root>/preprocess/*.yml`: editable preprocessing configurations
- `<config-root>/inference/*.yml`: editable inference defaults and post-training settings
- `<config-root>/schema/*.json`: explicitly refreshed, registry-aware editor schemas

The writable config root defaults to `<workspace>/configs`, but can be the
verified editable checkout's `configs/` in developer mode.
Open the active workspace directory with `lisai workspace open`.

Short config names are resolved from their workflow folder. For example, `lisai train examples/vim_denoising_unet` selects a packaged example, while `lisai train my_training` selects an editable YAML from the selected writable root. Preprocess templates must first be instantiated with `lisai configs new preprocess <template> --dataset <name>`. Inference user files are editable, and `presets/` refer to packaged inference resources. Explicit values in the selected inference config override `defaults.yml`, and explicit CLI options override both.

Training presets and templates are catalog inputs, not direct training inputs. Use `lisai configs new ...` to instantiate a preset or template into `configs/training/`, then train the local config.


### Data Preparation

LISAI supports two training-data paths:

- Unprepared data: use this when the data has not been written by the LISAI preprocessing step. In the training config, set `data.prep_before: false`. The loader scans the configured dataset folder and creates a file-level split manifest during training. This path is currently intended for unpaired datasets.

- Preprocessed data: run a local preprocessing configuration first, for example `lisai preprocess my_preprocess`. The preprocess step writes the dataset into the expected training layout, can create `train`/`val`/`test` splits, and registers the result in the dataset registry under `<workspace_root>/datasets/dataset_registry.yml`. Training configs for this path use `data.prep_before: true` and `data.already_split: true`.

See [Preprocessing](https://github.com/GuillaumeMinet/LISAI-resolft/blob/main/docs/preprocess.md) and [Data organization](https://github.com/GuillaumeMinet/LISAI-resolft/blob/main/docs/data_organization.md) for the detailed folder semantics.


### Data And Runs

Filesystem paths are resolved through `src/lisai/infra/paths/paths.py`, not hardcoded throughout the codebase. Preprocessing can update the dataset registry, training creates a run directory with the resolved `config_train.yaml`, logs, checkpoints, validation images, and split metadata, and evaluation reloads saved run metadata before building the inference runtime.

Supported data formats are currently:

- `single`
- `mltpl_snr`
- `timelapse`

Registered preprocessing pipelines include:

- `single_recon`
- `recon_mltpl_snr`
- `recon_timelapse_simple`


## Additional tools

### Optional Queue Runner

The package also installs `lisai-runner`, a simple local queueing helper for training jobs. This part of LISAI is still under active development, but it is useful for launching runs sequentially, watching logs, and managing lightweight parameter sweeps.

```bash
lisai-runner queue submit --config examples/vim_denoising_unet
lisai-runner queue list
lisai-runner queue worker
```

For example, the packaged `examples/sweep_hdn_betaKL` defines a sweep over `experiment.task.betaKL` values using a shared HDN base config:

```bash
lisai-runner queue submit-sweep --file examples/sweep_hdn_betaKL.yaml
```

The queue currently supports job submission, sweep submission, listing, logs, cancellation and cleanup. By default, queue state lives at `<workspace>/.lisai/queue/` (override with `LISAI_QUEUE_ROOT`), and TensorBoard output is under `<workspace>/tensorboard/`. The worker records both the submitted workspace and writable config root, so a subprocess does not depend on the source checkout or its working directory.


### Reproducibility and external baselines

The repository also contains utilities for importing predictions produced by external implementations into the LISAI evaluation layout. This is used, for example, to compare external baselines with LISAI runs using the same evaluation and plotting code.

Imported external runs preserve their checkpoint/configuration provenance and evaluation outputs, but they are not executable LISAI training runs: commands such as `continue`, `apply`, and `evaluate` do not operate on them.

These reusable utilities remain under `src/scripts/`. The manuscript-specific figure scripts, plotting utilities and historical environment files are collected in [`publication/`](publication/README.md).


## Documentation

- [Quick start](https://github.com/GuillaumeMinet/LISAI-resolft/blob/main/docs/quickstart.md)
- [Architecture](https://github.com/GuillaumeMinet/LISAI-resolft/blob/main/docs/architecture.md)
- [Data organization](https://github.com/GuillaumeMinet/LISAI-resolft/blob/main/docs/data_organization.md)
- [Preprocessing](https://github.com/GuillaumeMinet/LISAI-resolft/blob/main/docs/preprocess.md)
- [Run selectors](https://github.com/GuillaumeMinet/LISAI-resolft/blob/main/docs/run_selectors.md)


## Repository Layout

- `src/lisai/`: core package and source of truth for configuration, paths, preprocessing, training, evaluation, run tracking, and model loading
- `src/lisai_runner/`: optional local queue runner for training jobs
- `src/scripts/`: reusable utility scripts such as schema generation, legacy model import, etc.
- `configs/`: project, data, preprocessing, training, inference, and schema YAML/JSON files
- `docs/`: architecture, quickstart, preprocessing, data organization, and run-selector notes
- `tests/`: unit tests for configuration, paths, training, evaluation, preprocessing, runs, and queue logic
- [`publication/`](publication/README.md): figure scripts, analysis utilities and historical research environments.


## Development

Use a separate Python environment for development. If needed, install the
appropriate PyTorch build first (see [GPU setup](docs/installation.md)). From
the repository root, install the editable package and run the tests:

```bash
python -m pip install -e ".[dev]"
python -m pip check
python -m pytest -q
```

The `dev` extra in `pyproject.toml` is the authoritative dependency definition
for development; no Conda YAML file is required. Keep production changes
focused under `src/lisai`.

For architecture-level changes, update the relevant docs and schemas alongside the code.

### Validate published promoted models (Windows)

After installing LISAI into a Windows Python 3.10 environment with a CUDA-enabled
PyTorch build, initialize a LISAI workspace and explicitly select it for the CLI.
The optional validation script can then download/install the two reference
models and verify *actual checkpoint inference* without a source checkout:

```powershell
# From the repository root (or copy the standalone script to the target environment):
python scripts/validate_promoted_model_inference.py --workspace E:/lisai --download --device cuda --full --report promoted-model-validation.json
```

The reference models are `vim_denoise_hdnsup` and `vim_upsamp_5frames`.
The script checks the promoted-model installation path, array/TIFF numerical
agreement (with a controlled random seed), normalization modes, temporal
alignment, output shapes, finite predictions and GPU device availability.
It generates **synthetic input images**, so its successful completion does not
establish scientific reconstruction accuracy on real microscopy recordings.
The normal automated tests use **locally generated untrained** LVAE and
UNet-RCAN bundles; they are not substitutes for this published-weight test.
No source checkout is required for LISAI itself, but the standalone validation
script must be copied into the environment where it is executed.

### Optional standalone Qt application

```powershell
python -m pip install "lisai[app]"
lisai-app
# Or supply an explicit workspace for a single launch:
lisai-app --workspace E:/lisai
```

The native ImSwitch-style GUI has **Training** (Train and Restore, Develop
and Benchmark, Jobs) and **Inference** (TIFF → model → side-by-side viewer).
Training uses independent in-memory working YAML documents, one persistent
launch overview and one shared local Jobs monitor. **Save As is optional**;
Start freezes an effective YAML and does not create a queue job. The standalone
GUI remembers the last successfully selected workspace, independently of CLI
and developer settings.

See [Standalone app](https://github.com/GuillaumeMinet/LISAI-resolft/blob/main/docs/standalone_app.md) and
[Standalone training](https://github.com/GuillaumeMinet/LISAI-resolft/blob/main/docs/standalone_training.md).

## License

LISAI is licensed under GNU GPL v3.0 only. See [LICENSE](https://github.com/GuillaumeMinet/LISAI-resolft/blob/main/LICENSE) and
[third-party notices](https://github.com/GuillaumeMinet/LISAI-resolft/blob/main/THIRD_PARTY_NOTICES.md). Downloadable models and datasets
have their own distribution terms.
