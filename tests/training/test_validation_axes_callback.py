"""JV-3 ensures the actual callback uses the explicit-axis writer."""
from __future__ import annotations

import numpy as np

from lisai.training.callbacks.validation_images import ValidationImagesCallback
from lisai.application.validation_axes_artifacts import inspect_patch, read_plane


class FakeTensor:
    def __init__(self, value):
        self.arr = np.asarray(value, dtype="float32")
    def detach(self):
        return self
    def cpu(self):
        return self
    def numpy(self):
        return self.arr


def test_callback_preserves_frequency_and_publishes_true_z_axis(tmp_path):
    folder = tmp_path / "validation_images"
    callback = ValidationImagesCallback(folder, enabled=True, freq=10, volumetric=True)
    arr = np.arange(3 * 7 * 9, dtype='float32').reshape(1, 3, 7, 9)
    inputs = [(FakeTensor(arr), None, FakeTensor(arr + 2))]
    callback.on_validation_images_end(None, 9, inputs)
    assert not list(folder.glob("*.tiff"))
    callback.on_validation_images_end(None, 10, inputs)
    patch = inspect_patch(folder, 0, run_dir=tmp_path)
    assert patch.snapshot_count == 1
    assert patch.plane_kind == "Z"
    np.testing.assert_array_equal(read_plane(patch.prediction, plane=2, plane_kind="Z"), arr[0, 2] + 2)
