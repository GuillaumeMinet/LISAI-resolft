"""NM-2 editor pairing, real preview, histogram, export and transition contracts."""
from __future__ import annotations

import os
import time

import numpy as np
import pytest
import tifffile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")
from qtpy import QtCore, QtWidgets
from lisai.application.workspace import create_workspace
from lisai.app.main_window import LisaiMainWindow
from lisai.qt.noise_models import NoiseModelsWorkspace


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _pump(qapp, condition, seconds=20):
    end = time.monotonic() + seconds
    while time.monotonic() < end and not condition():
        qapp.processEvents()
        time.sleep(0.02)
    qapp.processEvents()
    assert condition(), "Timed out waiting for Qt worker"


def test_nm2_creation_has_pairing_controls_and_histogram_export_only_in_step_2(qapp, tmp_path, monkeypatch):
    settings = create_workspace(tmp_path / "ws")
    widget = NoiseModelsWorkspace(settings)
    creator = widget.creator
    assert widget.mode_tabs.count() == 2
    assert [section.is_expanded() for section in creator.sections] == [True, False, False]
    ref = tmp_path / "ref.tif"
    obs = tmp_path / "noisy.tif"
    rng = np.random.default_rng(123)
    a = rng.normal(size=(2, 16, 18)).astype(np.float32)
    tifffile.imwrite(ref, a)
    tifffile.imwrite(obs, a + rng.normal(0, 0.4, a.shape).astype(np.float32))
    creator.paths[0].setText(str(ref))
    creator.paths[1].setText(str(obs))
    creator.review_pairs()
    assert creator.pair_table.rowCount() == 1
    creator.accept_reviewed_pairs()
    _pump(qapp, lambda: creator._preview_worker is None)
    assert "Real TIFF preview" in creator.preview_label.text()
    assert creator.generate_button.isEnabled()
    assert creator.export_button.isHidden()
    creator.show_step(1)
    creator.bins_spin.setValue(12)
    creator.generate_histogram()
    _pump(qapp, lambda: creator._worker is None, 40)
    assert creator.histogram_result is not None
    assert creator.histogram_result.shape == (3, 12, 12)
    assert not creator.histogram_outdated
    assert not creator.export_button.isHidden()
    path = tmp_path / "exported_histogram.npy"
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName",
                        lambda *args, **kwargs: (str(path), "NumPy array (*.npy)"))
    creator.export_histogram()
    np.testing.assert_array_equal(np.load(path), creator.histogram_result)
    assert not (tmp_path / "ws" / "noise_models" / "exported_histogram").exists()
    creator.norm_sig.setChecked(False)
    assert creator.histogram_outdated
    assert creator.export_button.isHidden()
    assert creator.has_unsaved_results
    creator.discard_session()
    assert not creator.has_unsaved_results
    widget.close()


def test_unsaved_histogram_requires_confirmation_on_workspace_change(qapp, tmp_path, monkeypatch):
    settings = create_workspace(tmp_path / "ws")
    window = LisaiMainWindow(settings)
    window.noise_models.creator.histogram_result = np.ones((3, 2, 2))
    monkeypatch.setattr(QtWidgets.QMessageBox, "question", lambda *a, **k: QtWidgets.QMessageBox.No)
    assert not window._check_transition(closing=False)
    window.noise_models.creator.histogram_result = None
    assert window._check_transition(closing=False)
    window.close()


def test_multi_file_dialog_and_two_column_review(qapp, tmp_path, monkeypatch):
    settings = create_workspace(tmp_path / "ws")
    widget = NoiseModelsWorkspace(settings)
    creator = widget.creator
    ref_files, obs_files = [], []
    for n in (2, 10):
        reference = tmp_path / "ref" / f"cell_{n}.tif"
        observation = tmp_path / "obs" / f"cell_{n}.tif"
        reference.parent.mkdir(exist_ok=True)
        observation.parent.mkdir(exist_ok=True)
        tifffile.imwrite(reference, np.ones((12, 13), np.float32))
        tifffile.imwrite(observation, np.ones((12, 13), np.float32))
        ref_files.append(str(reference))
        obs_files.append(str(observation))
    selected = iter([(ref_files, "TIFF images"), (obs_files, "TIFF images")])
    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileNames", lambda *a, **k: next(selected))
    creator._choose_file(creator.paths[0])
    creator._choose_file(creator.paths[1])
    assert creator.paths[0].text() == "2 TIFF files selected"
    assert "cell_2.tif" in creator.paths[0].toolTip()
    creator.review_pairs()
    assert creator.pair_table.columnCount() == 2
    assert creator.pair_table.rowCount() == 2
    assert creator.pair_table.item(0, 0).toolTip() == ref_files[0]
    assert creator.pair_table.cellWidget(0, 1).currentData() == obs_files[0]
    # Mouse-wheel navigation is disabled unless the correspondence popup is open.
    combo = creator.pair_table.cellWidget(0, 1)
    class _IgnoredWheel:
        ignored = False
        def ignore(self):
            self.ignored = True
    wheel = _IgnoredWheel()
    combo.wheelEvent(wheel)
    assert wheel.ignored
    creator.accept_reviewed_pairs()
    _pump(qapp, lambda: creator._preview_worker is None)
    assert len(creator.accepted_pairs) == 2
    widget.close()
