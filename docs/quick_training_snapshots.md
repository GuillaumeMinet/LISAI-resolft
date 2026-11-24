# Unregistered quick training snapshots

A **quick training snapshot** is a persistent, **unregistered** collection of
copied TIFF recordings. It is intended for **Train & Restore**: use an existing
training configuration on newly acquired images, save a normal LISAI training
run, and restore those images. Training preflight and restoration are separate operations; creating a
snapshot does not start either.

A snapshot uses LISAI's normal training dataset root and `Paths` configuration.
The default data type is `recon` (reconstructed microscopy images), irrespective
of whether the images have been preprocessed into training patches. Snapshot
recordings are **unprepared**. `prep_before=false` is selected by quick training when it
constructs the training configuration, **not** during snapshot creation.

## Example

```python
from pathlib import Path
from lisai.application import (
    create_quick_training_snapshot,
    list_quick_training_snapshots,
    load_quick_training_snapshot,
)
from lisai.config.settings import Settings

settings = Settings.from_workspace(Path("E:/lisai"))
snapshot = create_quick_training_snapshot(
    [Path("E:/images/cell_001.tif"), Path("E:/images/cell_002.tif")],
    settings=settings,
    data_format="timelapse",       # TYX; use "single" for YX
    # data_type="recon",           # default
    source_label="Microscope recordings",
)
print(snapshot.name, snapshot.input_dir, snapshot.recording_paths)

# May be reopened later, after restarting LISAI:
reopened = load_quick_training_snapshot(settings, snapshot.name)
all_snapshots = list_quick_training_snapshots(settings)
```

The function also accepts `ndarray` inputs and `(filename, ndarray)` pairs,
following `import_training_dataset`. Every provided TYX array is **one**
indivisible recording, not one recording per frame. File inputs are copied,
whereas arrays are written as TIFFs with explicit `YX` or `TYX` axes metadata.

Example default layout (actual dump and training folder names come from `Paths`):

```text
workspace/datasets/training/quick_YYYYMMDD_001/
├── dump/recon/
│   ├── cell_001.tif
│   └── cell_002.tif
├── quick_import.yml
└── runs/                     # added by subsequent standard training runs
```

The manifest records snapshot identity, creation time, imported names,
source paths when available (informational only), axes, shape, dtype, bytes,
and SHA-256 of each copied TIFF. Manifest paths are relative so moving the
workspace does not invalidate the snapshot.

The standalone list uses lightweight manifest summaries for display; it does
not hash every source TIFF during navigation. Full listing via the public
`list_quick_training_snapshots` and explicit loading verify integrity.

`load_quick_training_snapshot` verifies the presence and SHA-256 of every
copied recording; errors are reported if data has been deleted, damaged or
modified. `list_quick_training_snapshots` uses the same checks rather than
silently omitting damaged snapshots. For large datasets, this full verification
may take time because it rereads all TIFF bytes.

No dataset registry record is written. The normal `list_training_datasets`
continues to list **registered** datasets only. The legacy
`import_training_dataset` continues to copy under `raw/` and register datasets
without any behavior change. The standalone Train and Restore page uses this unregistered snapshot flow.

Snapshots are retained indefinitely by default. Do not manually delete one if
saved training runs depend on its recordings for reproducibility or evaluation.

**Quick HDN limitation:** training requires **at
least two separate input TIFF files** so the existing file-level train/val
split can operate. A single TYX timelapse is one file and does not satisfy this
requirement. Snapshot creation itself does not enforce an HDN-specific minimum.
