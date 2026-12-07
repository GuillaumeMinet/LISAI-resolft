from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from tifffile import imwrite

from lisai.application.validation_artifacts import read_patch_images, read_validation_artifacts


class _Paths:
    def validation_images_dir(self, *, run_dir):
        return Path(run_dir) / "validation_images"


def _write(path: Path, array: np.ndarray, axes: str):
    imwrite(path, array, imagej=True, metadata={"axes": axes})


def test_read_validation_artifacts_discovers_patches_and_epochs(tmp_path):
    run = tmp_path / "run"
    folder = run / "validation_images"
    folder.mkdir(parents=True)
    _write(folder / "patch00_input.tiff", np.ones((5, 7), dtype=np.float32), "YX")
    _write(folder / "patch00_groundtruth.tiff", np.full((5, 7), 2, dtype=np.float32), "YX")
    _write(folder / "patch00_prediction.tiff", np.stack([
        np.full((5, 7), 3, dtype=np.float32), np.full((5, 7), 4, dtype=np.float32)]), "TYX")
    (folder / "patch00_prediction_epochs.json").write_text(json.dumps({"epochs": [10, 20]}), encoding="utf-8")

    arts = read_validation_artifacts(paths=_Paths(), run_dir=run)
    assert arts is not None
    assert arts.patch_count == 1
    patch = arts.patches[0]
    assert patch.snapshot_count == 2
    assert patch.epochs == (10, 20)
    inp, gt, pred = read_patch_images(patch, snapshot_index=1)
    assert inp.shape == (5, 7)
    assert gt.shape == (5, 7)
    assert np.all(pred == 4)


def test_read_validation_artifacts_falls_back_to_snapshot_indices(tmp_path):
    run = tmp_path / "run"
    folder = run / "validation_images"
    folder.mkdir(parents=True)
    _write(folder / "patch01_input.tiff", np.ones((5, 7), dtype=np.float32), "YX")
    _write(folder / "patch01_prediction.tiff", np.full((5, 7), 3, dtype=np.float32), "YX")
    arts = read_validation_artifacts(paths=_Paths(), run_dir=run)
    assert arts is not None
    patch = arts.patches[0]
    assert patch.snapshot_count == 1
    assert patch.epochs == (1,)
    inp, gt, pred = read_patch_images(patch, snapshot_index=0)
    assert gt is None
    assert np.all(pred == 3)
