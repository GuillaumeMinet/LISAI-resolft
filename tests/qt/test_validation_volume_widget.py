"""JV-3 offscreen UI tests; require an installed Qt runtime and pyqtgraph."""
import os
import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")
pytest.importorskip("pyqtgraph")
from qtpy import QtWidgets

from lisai.application.workspace import create_workspace
from lisai.infra.paths import Paths
from lisai.training.callbacks.validation_axes import save_validation_images_with_axes
from lisai.qt.training.validation_images_v3 import ValidationImagesWidget


class FakeTensor:
    def __init__(self, value):
        self.arr = np.asarray(value, dtype="float32")
    def detach(self):
        return self
    def cpu(self):
        return self
    def numpy(self):
        return self.arr


def test_volume_z_slider_and_live_epoch_follow(tmp_path):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    settings = create_workspace(tmp_path / "ws")
    paths = Paths(settings)
    root = tmp_path / "run"
    root.mkdir()
    paths.cfg_train_path(run_dir=root).write_text(
        'model:\n  architecture: unet3d\n', encoding="utf-8")
    folder = paths.validation_images_dir(run_dir=root)
    folder.mkdir()
    data = np.arange(3 * 7 * 9, dtype='float32').reshape(1, 3, 7, 9)
    for epoch in (10, 20):
        save_validation_images_with_axes(folder, [(FakeTensor(data), None,
                                                  FakeTensor(data + epoch))], epoch, volumetric=True)
    w = ValidationImagesWidget(settings)
    w.show()
    w.set_run(root, running=True)
    app.processEvents()
    assert w.plane_controls.isVisible()
    assert w.plane_label.text() == "Z slice"
    assert w.plane_slider.maximum() == 3
    assert w.epoch_slider.maximum() == 2
    np.testing.assert_array_equal(w.pred_viewer.image, data[0, 1] + 20)
    w.plane_slider.setValue(3)
    np.testing.assert_array_equal(w.pred_viewer.image, data[0, 2] + 20)
    w.epoch_slider.setValue(1)
    assert not w.follow_latest.isChecked()
    save_validation_images_with_axes(folder, [(FakeTensor(data), None,
                                              FakeTensor(data + 30))], 30, volumetric=True)
    w.refresh()
    assert w.epoch_slider.maximum() == 3
    assert w.epoch_slider.value() == 1
    w.follow_latest.setChecked(True)
    assert w.epoch_slider.value() == 3
    w.close()


def test_temporal_context_slider_changes_only_input(tmp_path):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    settings = create_workspace(tmp_path / "ws")
    paths = Paths(settings)
    root = tmp_path / "run"
    root.mkdir()
    paths.cfg_train_path(run_dir=root).write_text(
        'experiment:\n  task:\n    name: upsamp_multiframes\n', encoding="utf-8")
    folder = paths.validation_images_dir(run_dir=root)
    folder.mkdir()
    context = np.stack([np.full((7, 9), i) for i in range(5)], axis=0)
    save_validation_images_with_axes(folder, [(
        FakeTensor(context), FakeTensor(np.ones((1, 7, 9))),
        FakeTensor(np.full((1, 7, 9), 5)))], 10, volumetric=False)
    w = ValidationImagesWidget(settings)
    w.show()
    w.set_run(root)
    app.processEvents()
    assert w.plane_label.text() == "Input context frame"
    assert w.plane_slider.value() == 3
    assert np.all(w.input_viewer.image == 2)
    w.plane_slider.setValue(5)
    assert np.all(w.input_viewer.image == 4)
    assert np.all(w.pred_viewer.image == 5)
    assert np.all(w.gt_viewer.image == 1)
    assert len(w._cache) <= w.CACHE_CAPACITY
    w.close()
