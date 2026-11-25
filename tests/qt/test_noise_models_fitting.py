"""Qt GMM fitting stage, explicit publication and request-context contracts."""
from __future__ import annotations

import os
import time
from dataclasses import asdict

import numpy as np
import pytest
import tifffile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")
from qtpy import QtWidgets

from lisai.application.noise_calibration import GMMOptions, HistogramOptions, ImagePair, create_histogram, fit_session_gmm
from lisai.application.workspace import create_workspace
from lisai.qt.noise_models import NoiseModelsWorkspace


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _session(creator, tmp_path):
    rng = np.random.default_rng(3)
    ref = rng.normal(4, 1.5, (2, 12, 15)).astype(np.float32)
    obs = ref + rng.normal(0, .4, ref.shape).astype(np.float32)
    p_ref, p_obs = tmp_path / "ref.tif", tmp_path / "obs.tif"
    tifffile.imwrite(p_ref, ref)
    tifffile.imwrite(p_obs, obs)
    creator.accepted_pairs = (ImagePair(p_ref, p_obs),)
    histogram = create_histogram(creator.accepted_pairs, options=HistogramOptions())
    creator.histogram_result = histogram.histogram
    metadata = asdict(histogram)
    metadata.pop("histogram")
    creator.histogram_metadata = metadata
    creator.histogram_outdated = False
    creator._set_running(False)
    return histogram


def test_fitted_result_only_publishes_after_save(qapp, tmp_path, monkeypatch):
    settings = create_workspace(tmp_path / "workspace")
    widget = NoiseModelsWorkspace(settings)
    creator = widget.creator
    assert not creator.fit_button.isEnabled()
    hist = _session(creator, tmp_path)
    assert creator.fit_button.isEnabled()
    options = GMMOptions(gmm_n_gaussian=1, gmm_n_coeff=2, gmm_n_epochs=2,
                         gmm_batch_size=400)
    creator.fit_result = fit_session_gmm(
        creator.accepted_pairs,
        histogram_options=HistogramOptions(), histogram=hist.histogram,
        histogram_metadata=creator.histogram_metadata, options=options,
        scratch_dir=tmp_path / "scratch", device="cpu",
    )
    creator.fit_options_used = options
    creator._set_running(False)
    assert creator.save_model_button.isEnabled()
    assert creator.has_unsaved_results
    assert not widget.browser.entries
    creator.model_name.setText("test_fitted")
    monkeypatch.setattr(QtWidgets.QMessageBox, "question", lambda *a, **k: QtWidgets.QMessageBox.Yes)
    creator.save_new_model()
    assert "test_fitted" in widget.browser.entries
    assert widget.mode_tabs.currentIndex() == 0
    assert not creator.has_unsaved_results
    assert (widget.browser.entries["test_fitted"].directory / "calibration.json").is_file()
    creator.fit_controls["gmm_n_gaussian"].setValue(2)
    assert creator.fit_outdated
    assert not creator.save_model_button.isEnabled()
    widget.close()


def test_fit_subprocess_and_stop_buttons_are_contextual(qapp, tmp_path):
    settings = create_workspace(tmp_path / "workspace")
    widget = NoiseModelsWorkspace(settings)
    creator = widget.creator
    _session(creator, tmp_path)
    creator.fit_controls["gmm_n_gaussian"].setValue(1)
    creator.fit_controls["gmm_n_coeff"].setValue(2)
    creator.fit_controls["gmm_n_epochs"].setValue(2)
    creator.fit_controls["gmm_batch_size"].setValue(300)
    creator.device_combo.setCurrentIndex(1)  # CPU
    creator.start_gmm_fit()
    assert creator.is_busy()
    assert creator.fit_stop.isEnabled()
    assert not creator.cancel_button.isEnabled()
    deadline = time.monotonic() + 45
    while creator.is_busy() and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(.025)
    qapp.processEvents()
    assert not creator.is_busy()
    assert creator.fit_result is not None, creator.fit_log.toPlainText()
    assert "GMM fitting completed" in creator.fit_log.toPlainText()
    assert creator.save_model_button.isEnabled()
    assert widget.browser.entries == {}
    widget.close()
