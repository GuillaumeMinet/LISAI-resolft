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
from lisai.qt.training_panel import TrainingMonitorWidget, TrainingPanel, TrainingRecording
from lisai.application.datasets import training_recording_sources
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


def test_editor_has_guided_and_full_raw_yaml(qapp, tmp_path):
    root = tmp_path / "ws"
    initialize_workspace(root)
    settings = Settings.from_workspace(root)
    editor = TrainingConfigEditorWidget(settings)
    assert editor.tabs.tabText(0) == "Experiment parameters"
    assert "Raw YAML" in editor.tabs.tabText(1)
    raw = """# preserve this comment
experiment:
  task:
    name: denoising_hdn
    betaKL: 0.5
    supervised: false
  exp_name: demo
training:
  n_epochs: 1
"""
    editor.raw.setPlainText(raw)
    editor.reload_guided()
    editor.guided.fieldEdited.emit(("experiment", "task", "betaKL"), 0.4)
    assert "# preserve this comment" in editor.raw.toPlainText()
    assert "betaKL: 0.4" in editor.raw.toPlainText()
    editor.close()


def test_training_panel_has_three_stages_and_internal_tools(qapp, tmp_path):
    settings = Settings.from_workspace(_init_workspace(tmp_path / "r3-ws"))
    records = [TrainingRecording("frame1", __import__("numpy").ones((16, 16)), ("Y", "X"), True)]
    panel = TrainingPanel(settings, records)
    assert panel.tabs.count() == 3
    assert [panel.tabs.tabText(i) for i in range(3)] == [
        "1 · Data", "2 · Configuration", "3 · Training"]
    assert panel.editor.tabs.tabText(0) == "Experiment parameters"
    assert "Raw YAML" in panel.editor.tabs.tabText(1)
    assert not panel.execution_page.start_button.isEnabled()
    document = panel.editor.document
    panel.tabs.setCurrentIndex(1)
    panel.open_noise_models()
    assert panel.stack.currentWidget() is panel.noise_page
    panel.back_from_tools()
    assert panel.stack.currentWidget() is panel.tabs
    assert panel.tabs.currentIndex() == 1
    assert panel.editor.document is document
    panel.close()


def _init_workspace(root):
    initialize_workspace(root)
    return root


def test_training_recordings_validate_axes_without_improcess(qapp):
    import numpy as np
    records = [
        TrainingRecording("a", np.ones((4, 16, 16)), ("T", "Y", "X")),
        TrainingRecording("b", np.ones((4, 16, 16)), ("T", "Y", "X")),
    ]
    sources = training_recording_sources(records, [], "timelapse", minimum_recordings=2)
    assert [entry[0] for entry in sources] == ["a.tif", "b.tif"]
    with pytest.raises(ValueError, match="YX"):
        training_recording_sources(records, [], "single", minimum_recordings=2)


def test_r4_document_is_single_editor_state(qapp, tmp_path):
    """R4-A: raw and guided views update the same toolkit-independent object."""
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


def test_r4_b_catalog_draft_and_general_data_widget(qapp, tmp_path):
    """R4-B components can operate without a host and share the document."""
    import numpy as np
    from lisai.application import TrainingConfigDocument
    from lisai.data.import_training import import_training_dataset
    from lisai.qt.training_data import TrainingDataWidget

    settings = Settings.from_workspace(_init_workspace(tmp_path / "r4b-ws"))
    import_training_dataset(
        [np.ones((3, 24, 24), dtype=np.uint16), np.ones((3, 24, 24), dtype=np.uint16)],
        settings=settings, dataset_name="mito", data_format="timelapse",
    )
    data = TrainingDataWidget(settings)
    # Registered but unprepared recordings are not silently selected as a
    # prepared benchmark input. The user must make that selection explicitly.
    assert data.selected_dataset_name is None
    assert data.library.dataset_name == "mito"
    editor = TrainingConfigEditorWidget(settings)
    editor.dataset_selection_provider = lambda: "mito"
    creator = editor.source_creator
    source = "presets/denoising_hdn_unsup.yml"
    index = creator.source.findData(source)
    assert index >= 0
    creator.source.setCurrentIndex(index)
    creator.experiment.setText("quick_config")
    creator.create_draft()
    assert editor.document.source_kind == "preset"
    assert editor.document.read_field(("experiment", "exp_name")) == "quick_config"
    assert editor.document.read_field(("data", "dataset_name")) == "mito"
    assert editor.current_path is None and editor.has_unsaved_changes
    assert "Raw YAML" in editor.tabs.tabText(1)
    data.set_document(editor.document)
    data.close()
    editor.close()


def test_r4_b_training_panel_data_and_catalog_available_in_configuration(qapp, tmp_path):
    settings = Settings.from_workspace(_init_workspace(tmp_path / "r4b-panel"))
    panel = TrainingPanel(settings)
    panel.tabs.setCurrentIndex(0)
    assert panel.tabs.currentWidget() is panel.data_page
    panel.tabs.setCurrentIndex(1)
    assert panel.editor.source_creator is not None
    assert not panel.execution_page.start_button.isEnabled()
    panel.close()


def test_r4_c_select_noise_model_updates_only_shared_hdn_document(qapp, tmp_path):
    from lisai.application import TrainingConfigDocument

    settings = Settings.from_workspace(_init_workspace(tmp_path / "noise-page"))
    panel = TrainingPanel(settings)
    doc = TrainingConfigDocument.from_text(
        "experiment:\n  task:\n    name: denoising_hdn\n    betaKL: 0.5\n"
        "noise_model:\n  name: old\n"
    )
    panel.editor.set_document(doc, confirm_discard=False)
    panel.tabs.setCurrentIndex(1)
    panel.open_noise_models()
    panel._use_noise_model("new_calibration")
    assert panel.stack.currentWidget() is panel.tabs
    assert panel.editor.document is doc
    assert doc.read_field(("noise_model", "name")) == "new_calibration"
    assert doc.read_field(("experiment", "task", "betaKL")) == 0.5
    assert panel.editor.has_unsaved_changes
    panel.close()
