"""NM-1 native Qt shell, navigation, and context-safe training selection."""
from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")
from qtpy import QtWidgets

from lisai.application import TrainingConfigDocument, create_workspace
from lisai.app.main_window import LisaiMainWindow
from lisai.infra.paths import Paths
from lisai.qt.noise_models import NoiseModelsWorkspace


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def setup(tmp_path):
    settings = create_workspace(tmp_path / "ws")
    model = Paths(settings).noise_model_dir(noiseModel_name="camera")
    model.mkdir(parents=True)
    (model / "GMM.npz").write_bytes(b"mock")
    (model / "norm_prm.json").write_text("{}", encoding="utf-8")
    return settings


def _hdn_document():
    return TrainingConfigDocument.from_text("""experiment:
  task:
    name: denoising_hdn
noise_model:
  name: old_camera
normalization:
  load_from_noise_model: false
training:
  n_epochs: 200
""")


def test_native_workspace_has_two_modes_and_three_exclusive_sections(qapp, setup):
    workspace = NoiseModelsWorkspace(setup)
    assert workspace.mode_tabs.count() == 2
    assert [workspace.mode_tabs.tabText(i) for i in range(2)] == [
        "Browse models", "Create new model"]
    assert [section.is_expanded() for section in workspace.creator.sections] == [True, False, False]
    workspace.creator.sections[2].editRequested.emit()
    assert [section.is_expanded() for section in workspace.creator.sections] == [False, False, True]
    assert workspace.creator.viewer_stack.currentIndex() == 2
    assert workspace.browser.entries["camera"].usable
    assert not workspace.browser.use_button.isVisible()
    assert "No GMM fitted" in workspace.creator.viewer_stack.widget(2).findChildren(QtWidgets.QLabel)[1].text()
    workspace.close()


def test_direct_browsing_is_read_only_and_selection_targets_requesting_draft(qapp, setup, monkeypatch):
    window = LisaiMainWindow(setup)
    quick = window.training.quick
    benchmark = window.training.benchmark
    quick.configuration.set_document(_hdn_document())
    benchmark.configuration.set_document(_hdn_document())
    assert window.tabs.count() == 3
    assert window.tabs.tabText(2) == "Noise Models"
    window.tabs.setCurrentWidget(window.noise_models)  # direct navigation
    assert window._noise_target is None
    assert not window.noise_models.browser.use_button.isEnabled()
    assert quick.configuration.document.read_field(("noise_model", "name")) == "old_camera"

    window.tabs.setCurrentWidget(window.training)
    quick.configuration.open_noise_models()
    assert window._noise_target is quick.configuration
    assert window.tabs.currentWidget() is window.noise_models
    assert window.noise_models.browser.use_button.isEnabled()
    assert not window.noise_models.use_normalization.isHidden()
    window.noise_models.use_normalization.setChecked(True)
    window.training.workflow.setCurrentWidget(benchmark)  # changing nested workflow does not retarget
    window.noise_models.modelUseRequested.emit("camera", True)
    assert quick.configuration.document.read_field(("noise_model", "name")) == "camera"
    assert quick.configuration.document.read_field(("normalization", "load_from_noise_model")) is True
    assert benchmark.configuration.document.read_field(("noise_model", "name")) == "old_camera"
    assert window.tabs.currentWidget() is window.training
    assert window.training.workflow.currentWidget() is quick
    assert quick._expanded == "config"

    # Leaving a pending browser request cancels it; re-entering directly is read-only.
    benchmark.configuration.open_noise_models()
    assert window._noise_target is benchmark.configuration
    window.tabs.setCurrentWidget(window.training)
    assert window._noise_target is None
    window.tabs.setCurrentWidget(window.noise_models)
    assert not window.noise_models.browser.use_button.isEnabled()
    assert benchmark.configuration.document.read_field(("noise_model", "name")) == "old_camera"
    monkeypatch.setattr(QtWidgets.QMessageBox, "question", lambda *a, **k: QtWidgets.QMessageBox.No)
    window.close()


def test_existing_legacy_model_metadata_not_required_and_workspace_switch(qapp, setup, tmp_path):
    workspace = NoiseModelsWorkspace(setup)
    assert "Legacy model" in workspace.browser.details.toPlainText()
    other = create_workspace(tmp_path / "other_ws")
    workspace.set_settings(other)
    assert workspace.browser.list.count() == 0
    assert not workspace.browser.use_button.isEnabled()
    workspace.close()
