"""Optional GUI smoke tests (run on a machine with QtPy and a Qt binding)."""
from __future__ import annotations

import pytest

try:
    from qtpy import QtWidgets
except Exception:
    pytest.skip("Qt binding not installed", allow_module_level=True)

from lisai.config.settings import Settings
from lisai.config.workspace import initialize_workspace
from lisai.qt.config_editor import TrainingConfigEditorWidget
from lisai.qt.training_panel import TrainingMonitorWidget, TrainingPanel
from lisai.qt.training_session import current_training_session, get_training_session


@pytest.fixture(scope="module")
def qapp():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    yield app


def test_reusable_training_widgets_can_be_created_without_improcess(qapp):
    session = get_training_session()
    assert session is get_training_session()
    assert current_training_session() is session
    assert not session.is_active()
    monitor = TrainingMonitorWidget(session)
    assert not monitor.stop_button.isEnabled()
    assert not monitor.force_button.isEnabled()
    monitor.close()


def _init_workspace(root):
    initialize_workspace(root)
    return root


def test_training_document_is_single_editor_state(qapp, tmp_path):
    """Raw and guided views update the same toolkit-independent object."""
    from lisai.application import TrainingConfigDocument

    settings = Settings.from_workspace(_init_workspace(tmp_path / "doc-ws"))
    editor = TrainingConfigEditorWidget(settings)
    draft = TrainingConfigDocument.from_text(
        "# retain this note\nexperiment:\n  exp_name: demo\n"
        "  task:\n    name: denoising_hdn\n    betaKL: 0.5\n"
    )
    assert editor.set_document(draft, confirm_discard=False)
    assert editor.document is draft
    assert editor.has_unsaved_changes
    editor.guided.fieldEdited.emit(("experiment", "task", "betaKL"), 0.4)
    assert "betaKL: 0.4" in editor.document.yaml_text
    assert editor.raw.toPlainText() == editor.document.yaml_text
    assert "# retain this note" in editor.document.yaml_text
    editor.raw.setPlainText("experiment: [broken")
    assert editor.document.yaml_text == "experiment: [broken"
    editor.reload_guided()
    assert not editor.guided.isEnabled()
    editor.raw.setPlainText("experiment:\n  exp_name: fixed\n")
    editor.reload_guided()
    assert editor.guided.isEnabled()
    editor.close()


def test_legacy_training_panel_data_and_catalog_available(qapp, tmp_path):
    settings = Settings.from_workspace(_init_workspace(tmp_path / "legacy-panel"))
    panel = TrainingPanel(settings)
    panel.tabs.setCurrentIndex(0)
    assert panel.tabs.currentWidget() is panel.data_page
    panel.tabs.setCurrentIndex(1)
    assert panel.editor.source_creator is not None
    assert not panel.execution_page.start_button.isEnabled()
    panel.close()
