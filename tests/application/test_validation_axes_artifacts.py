"""JV-3 axis semantics, lazy TIFF pages and historical validation stacks."""
from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import pytest
from tifffile import imwrite

from lisai.application.validation_axes_artifacts import (
    AmbiguousValidationAxes, discover_patch_numbers, inspect_patch, read_plane,
)
from lisai.training.callbacks.validation_axes import save_validation_images_with_axes


class FakeTensor:
    def __init__(self, value):
        self.arr = np.asarray(value, dtype="float32")

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.arr


def _image(value, shape):
    return FakeTensor(np.full(shape, value, dtype="float32"))


def _run(tmp_path, *, task=None, volumetric=False, context_length=None):
    root = tmp_path / "run"
    folder = root / "validation_images"
    folder.mkdir(parents=True)
    if task or volumetric or context_length:
        import yaml
        (root / "config_train.yaml").write_text(yaml.safe_dump({
            "model": {"architecture": "unet3d" if volumetric else "unet"},
            "experiment": {"task": {"name": task or "denoising"}},
            "data": {"timelapse_prm": {"context_length": context_length}},
        }), encoding="utf-8")
    return root, folder


def test_2d_snapshots_keep_time_separate_and_lazy(tmp_path, monkeypatch):
    root, folder = _run(tmp_path)
    for epoch, intensity in ((10, 4), (20, 7), (30, 9)):
        save_validation_images_with_axes(folder, [(
            _image(1, (1, 7, 9)), _image(2, (1, 7, 9)),
            _image(intensity, (1, 7, 9)))], epoch, volumetric=False)
    patch = inspect_patch(folder, 0, run_dir=root)
    assert patch.snapshot_count == 3
    assert patch.epochs == (10, 20, 30)
    assert patch.plane_kind is None
    assert np.all(read_plane(patch.prediction, snapshot=1) == 7)
    assert np.all(read_plane(patch.input) == 1)

    # The lazy reader must not call series.asarray()/imread() for a stack.
    import tifffile
    monkeypatch.setattr(tifffile.TiffPageSeries, "asarray",
                        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("eager stack read")))
    assert np.all(read_plane(patch.prediction, snapshot=2) == 9)


def test_volume_single_snapshot_is_one_epoch_and_three_z_slices(tmp_path):
    root, folder = _run(tmp_path, volumetric=True)
    data = np.arange(3 * 7 * 9, dtype="float32").reshape(1, 3, 7, 9)
    save_validation_images_with_axes(folder, [(
        FakeTensor(data), FakeTensor(data + 1), FakeTensor(data + 2)
    )], 10, volumetric=True)
    patch = inspect_patch(folder, 0, run_dir=root)
    assert patch.snapshot_count == 1
    assert patch.plane_kind == "Z" and patch.plane_count == 3
    np.testing.assert_array_equal(read_plane(patch.prediction, snapshot=0, plane=2, plane_kind="Z"),
                                  data[0, 2] + 2)
    save_validation_images_with_axes(folder, [(
        FakeTensor(data), FakeTensor(data + 1), FakeTensor(data + 3)
    )], 20, volumetric=True)
    patch = inspect_patch(folder, 0, run_dir=root)
    assert patch.snapshot_count == 2 and patch.epochs == (10, 20)
    np.testing.assert_array_equal(read_plane(patch.prediction, snapshot=1, plane=1, plane_kind="Z"),
                                  data[0, 1] + 3)


def test_temporal_context_input_only_and_two_epochs(tmp_path):
    root, folder = _run(tmp_path, task="upsamp_multiframes", context_length=5)
    input_data = np.stack([np.full((7, 9), i + 1) for i in range(5)], axis=0)
    for epoch in (10, 20):
        save_validation_images_with_axes(folder, [(
            FakeTensor(input_data), _image(5, (1, 7, 9)), _image(epoch, (1, 7, 9))
        )], epoch, volumetric=False)
    patch = inspect_patch(folder, 0, run_dir=root)
    assert patch.plane_kind == "context" and patch.plane_count == 5
    assert patch.snapshot_count == 2
    assert np.all(read_plane(patch.input, plane=0, plane_kind="context") == 1)
    assert np.all(read_plane(patch.input, plane=4, plane_kind="context") == 5)
    assert np.all(read_plane(patch.prediction, snapshot=1, plane=4, plane_kind="context") == 20)
    assert np.all(read_plane(patch.groundtruth, plane=4, plane_kind="context") == 5)


def test_legacy_first_volume_with_ambiguous_TYX_uses_run_architecture(tmp_path):
    root, folder = _run(tmp_path, volumetric=True)
    arr = np.arange(3 * 7 * 9, dtype="float32").reshape(3, 7, 9)
    imwrite(folder / "patch00_input.tiff", arr, imagej=True, metadata={"axes": "TYX"})
    imwrite(folder / "patch00_prediction.tiff", arr + 5, imagej=True, metadata={"axes": "TYX"})
    patch = inspect_patch(folder, 0, run_dir=root)
    assert patch.snapshot_count == 1 and patch.plane_count == 3
    np.testing.assert_array_equal(read_plane(patch.prediction, plane=2, plane_kind="Z"), arr[2] + 5)


def test_legacy_temporal_input_uses_saved_task(tmp_path):
    root, folder = _run(tmp_path, task="upsamp_multiframes")
    arr = np.ones((5, 7, 9), dtype="float32")
    imwrite(folder / "patch00_input.tiff", arr, imagej=True, metadata={"axes": "TYX"})
    imwrite(folder / "patch00_prediction.tiff", arr[0], imagej=True, metadata={"axes": "YX"})
    patch = inspect_patch(folder, 0, run_dir=root)
    assert patch.snapshot_count == 1
    assert patch.plane_kind == "context" and patch.plane_count == 5
    assert read_plane(patch.input, plane=3, plane_kind="context").shape == (7, 9)


def test_legacy_unclassified_input_does_not_guess_what_T_means(tmp_path):
    root, folder = _run(tmp_path)
    arr = np.ones((5, 7, 9), dtype="float32")
    imwrite(folder / "patch00_input.tiff", arr, imagej=True, metadata={"axes": "TYX"})
    imwrite(folder / "patch00_prediction.tiff", arr[0], imagej=True, metadata={"axes": "YX"})
    with pytest.raises(AmbiguousValidationAxes, match="saved run configuration"):
        inspect_patch(folder, 0, run_dir=root)


def test_discover_patches_ignores_nonmatching_files(tmp_path):
    root, folder = _run(tmp_path)
    (folder / "patch00_prediction.tiff").touch()
    (folder / "patch01_prediction.tiff").touch()
    (folder / "patch01_input.tiff").touch()
    assert discover_patch_numbers(folder) == (1,)


def test_old_epoch_sidecar_and_metadata_mismatch_stay_nonfatal(tmp_path):
    root, folder = _run(tmp_path)
    arr = np.arange(2 * 7 * 9, dtype="float32").reshape(2, 7, 9)
    imwrite(folder / "patch00_input.tiff", arr[0], imagej=True, metadata={"axes": "YX"})
    imwrite(folder / "patch00_prediction.tiff", arr, imagej=True, metadata={"axes": "TYX"})
    (folder / "patch00_prediction_epochs.json").write_text(json.dumps({"epochs": [5]}))
    patch = inspect_patch(folder, 0, run_dir=root)
    assert patch.snapshot_count == 2
    assert patch.epochs == (5, None)


def test_3d_multichannel_keeps_existing_first_channel_convention(tmp_path):
    root, folder = _run(tmp_path, volumetric=True)
    arr = np.arange(2 * 3 * 7 * 9, dtype='float32').reshape(2, 3, 7, 9)
    save_validation_images_with_axes(folder, [(FakeTensor(arr), None, FakeTensor(arr))],
                                     10, volumetric=True)
    patch = inspect_patch(folder, 0, run_dir=root)
    assert patch.plane_kind == "Z" and patch.plane_count == 3
    np.testing.assert_array_equal(read_plane(patch.input, plane=1, plane_kind="Z"), arr[0, 1])
