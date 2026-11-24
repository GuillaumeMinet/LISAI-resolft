"""Small Shared training jobs + ImSwitch-style UX refinements; run with a real Qt binding."""
from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")
from qtpy import QtCore, QtWidgets

from lisai.application.workspace import create_workspace
from lisai.app.main_window import WorkspaceSelectionDialog
from lisai.app import workspace_preferences
from lisai.qt.noise_models_panel import NoiseModelsPanel
from lisai.qt.training.compact_section import CompactSection
from lisai.qt.training.configuration_workspace import TrainingConfigurationWorkspace
from lisai.qt.training.overview import TrainingOverviewWidget


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_disclosure_chevron_is_text_not_native_styled_arrow(qapp):
    section = CompactSection("Data", 1)
    assert section.toggle.arrowType() == QtCore.Qt.NoArrow
    assert section.toggle.toolButtonStyle() == QtCore.Qt.ToolButtonTextOnly
    assert section.toggle.text() == "› 1. Data"
    section.set_expanded(True)
    assert section.details.title().startswith("⌄ 1. Data")
    section.set_expanded(False)
    assert section.toggle.text() == "› 1. Data"
    section.close()


def test_configuration_sources_display_relative_path_once(qapp, tmp_path):
    settings = create_workspace(tmp_path / "ws")
    saved = settings.TRAINING_CONFIG_DIR / "sample.yml"
    saved.write_text("experiment:\n  exp_name: one\n", encoding="utf-8")
    browser = TrainingConfigurationWorkspace(settings)
    entries = browser._entries
    assert entries
    assert [browser.source_list.item(i).text() for i in range(browser.source_list.count())] == [
        e.relative_path for e in entries
    ]
    assert all("\n" not in browser.source_list.item(i).text() for i in range(browser.source_list.count()))
    browser.close()


def test_dataset_tools_not_duplicated_outside_benchmark_data(qapp, tmp_path):
    settings = create_workspace(tmp_path / "ws")
    page = TrainingOverviewWidget(settings, workflow="benchmark")
    assert not any(box.title() == "Dataset tools" for box in page.findChildren(QtWidgets.QGroupBox))
    assert page.data_widget.library.views.count() == 2
    page.expand("data")
    assert page.data_card.is_expanded()
    page.close()


def test_noise_model_status_is_file_availability_only(qapp, tmp_path):
    from lisai.infra.paths import Paths

    settings = create_workspace(tmp_path / "ws")
    paths = Paths(settings)
    model = paths.noise_model_path(noiseModel_name="test_camera")
    norm = paths.noise_model_norm_prm_path(noiseModel_name="test_camera")
    model.parent.mkdir(parents=True, exist_ok=True)
    model.touch()
    norm.touch()
    page = NoiseModelsPanel(settings)
    assert "Files available" in page.list.item(0).text()
    assert "File check: complete" in page.details.toPlainText()
    assert "NOT VALIDATED" not in page.details.toPlainText()
    assert any("matches your microscope" in label.text()
               for label in page.findChildren(QtWidgets.QLabel))
    page.close()


def test_workspace_preference_is_isolated_to_gui_qsettings(qapp, tmp_path, monkeypatch):
    preference_file = tmp_path / "gui.ini"
    monkeypatch.setattr(
        workspace_preferences, "_settings",
        lambda: QtCore.QSettings(str(preference_file), QtCore.QSettings.IniFormat),
    )
    assert workspace_preferences.last_workspace_path() is None
    workspace_preferences.remember_workspace_path(tmp_path / "workspace")
    assert workspace_preferences.last_workspace_path() == str((tmp_path / "workspace").resolve())
    workspace_preferences.remember_workspace_path(tmp_path / "workspace2")
    assert workspace_preferences.last_workspace_path() == str((tmp_path / "workspace2").resolve())


def test_invalid_stored_workspace_can_be_corrected_in_chooser(qapp, tmp_path):
    old_path = str(tmp_path / "no-longer-there")
    chooser = WorkspaceSelectionDialog(initial_path=old_path, initial_error="Workspace unavailable")
    assert chooser.path_edit.text() == old_path
    assert "Workspace unavailable" in chooser.message.text()
    chooser.close()
