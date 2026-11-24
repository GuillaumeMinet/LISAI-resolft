# Quick HDN from Python (registered-data integration)

This is the **registered-data, low-level** quick-HDN integration for Python
hosts. It differs from the standalone **Train and Restore** UI, which uses
unregistered snapshots and a shared in-memory training-document editor.
These helpers prepare unsupervised HDN training from independent recordings
without separate preprocessed train/validation folders. The normal LISAI
training runner performs execution.

Prerequisites: an initialized workspace, LISAI installed with `[full]` for
training, and an existing calibrated HDN GMM noise model (`GMM.npz` and
`norm_prm.json` in the workspace noise-model folder). To generate one from
paired images, see the [noise-model calibration guide](noise_model_calibration.md)
or the runnable, documented
[`scripts/generate_noise_model.py`](../scripts/generate_noise_model.py) example.
Use the saved model name as `noise_model_name` below.

```python
from lisai.config.settings import Settings
from lisai.data import import_training_dataset
from lisai.training.quick_hdn import prepare_quick_hdn_training

settings = Settings.from_workspace("E:/lisai")

# Each path or (name, ndarray) is ONE original recording. No frame splitting.
imported = import_training_dataset(
    ["D:/acquisitions/cell01.tif", "D:/acquisitions/cell02.tif"],
    settings=settings, dataset_name="quick_hdn_cells", data_format="timelapse",
)

arguments = dict(
    settings=settings, dataset_name=imported.dataset_name,
    noise_model_name="my_calibrated_noise",
    experiment_name="my_first_hdn", epochs=20, patch_size=64,
    seed=0,  # file-level split, default 80%/20%/0% train/val/test
)
preview = prepare_quick_hdn_training(**arguments)
print(preview.split_counts, preview.split_filenames)

# After user confirmation, save a new, non-overwriting experiment YAML:
ready = prepare_quick_hdn_training(**arguments, write=True)
print(ready.config_path)
```

To run in an independent Python process (as ImProcess will do):

```python
import subprocess
import sys

subprocess.run(
    [sys.executable, "-m", "lisai_runner.training_entrypoint",
     "--config", str(ready.config_path),
     "--workspace", str(settings.WORKSPACE_ROOT),
     "--config-root", str(settings.CONFIGS_ROOT)],
    check=True,
)
```

## Constraints and decisions

- A timelapse `TYX` is saved as **one TIFF file**. All of its frames belong to the **same** training, validation, or test split. HDN sees the frames individually *inside* the assigned split (`timelapse_prm.context_length: null`).
- At least **two distinct input files** are required (train and validation). Three are required if the optional test fraction is positive. A single 200-frame recording is insufficient.
- Default split ratios are 0.8 train / 0.2 validation / 0 test. The preview uses LISAI's existing split-manifest generator and reports **actual integer file counts** and exact filenames; only the training runtime writes the v1 manifest to its run directory.
- `import_training_dataset` accepts `YX` or `TYX` NumPy arrays, optional `(filename, array)` pairs, and TIFF file paths. Use a named pair when saving an ImProcess result to retain its source name. Raw numeric pixel values are not rescaled. Imported datasets cannot overwrite existing datasets.
- `prepare_quick_hdn_training` requires the dataset to be registered for training and the selected noise model to have readable `GMM.npz` and `norm_prm.json` resources. It resolves the packaged unsupervised HDN preset and standard LISAI typed training config, without maintaining a second YAML resolver.
- `write=False` is a read-only preview. `write=True` writes a new configuration under `<selected-config-root>/training/improcess/<experiment>.yml`, refusing an existing name. It does not start training or create a run.
- Do **not** call dataset import on a single recording in a first-version ImProcess quick-training flow: validate the number of recordings and the intended split *before import*, so invalid input does not leave an unused registered dataset.
- Training normalization currently incorporates train **and** validation statistics in the original loader. Changing this is a separate scientific-correctness fix, not part of this helper.

See [Train and Restore](train_and_restore.md) for the current snapshot-based GUI and restoration path. GPU validation still requires a suitable machine.
