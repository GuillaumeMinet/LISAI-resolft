"""NM-2 editor pairing, real preview, histogram, export and transition contracts."""
from __future__ import annotations

import os
import time

import numpy as np
import pytest
import tifffile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")
from qtpy import QtWidgets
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
