"""Configuration workspace offscreen UI contracts; runs on a machine with an installed Qt binding."""
from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import pytest

pytest.importorskip("qtpy")
from qtpy import QtWidgets

from lisai.application import TrainingConfigDocument, create_workspace, list_config_sources
from lisai.qt.training.configuration_workspace import TrainingConfigurationWorkspace


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def environment(tmp_path):
    settings = create_workspace(tmp_path / "ws")
    path = settings.TRAINING_CONFIG_DIR / "test_hdn.yml"
    path.write_text("""experiment:
  exp_name: experiment
  task:
    name: denoising_hdn
    betaKL: 0.5
    supervised: false
training:
  n_epochs: 200
noise_model:
  name: example_noise
""", encoding="utf-8")
    return settings, path


def _click_item(panel, index=0):
    item = panel.source_list.item(index)
    panel.source_list.setCurrentRow(index)
    panel.source_list.itemClicked.emit(item)


def test_saved_browse_then_main_advanced_raw_edit_one_document(qapp, environment):
    settings, path = environment
    panel = TrainingConfigurationWorkspace(settings)
    assert panel.source_list.count() >= 1
    _click_item(panel)
    assert panel.document.save_path == path
    assert [panel.editor.tabs.tabText(i) for i in range(3)] == [
        "Main parameters", "Advanced", "Raw YAML"]
    doc = panel.document
    changes = []
    panel.documentChanged.connect(lambda document: changes.append(document.yaml_text))
    panel.editor._edited_field(("training", "n_epochs"), 201)
    assert changes and "n_epochs: 201" in changes[-1]
    panel.editor.tabs.setCurrentIndex(2)
    raw = panel.editor.raw
    raw.setPlainText(raw.toPlainText().replace("n_epochs: 201", "n_epochs: 42"))
    panel.editor.tabs.setCurrentIndex(1)
    panel.editor.tabs.setCurrentIndex(0)
    assert doc is panel.document
    assert doc.read_field(("training", "n_epochs")) == 42
    assert panel.has_unsaved_changes
    assert "Edited" in panel.dirty_label.text()
    assert path.read_text().count("n_epochs: 200") == 1
    panel.close()


def test_sources_task_filter_and_preset_draft_do_not_write_yaml(qapp, environment):
    settings, path = environment
    panel = TrainingConfigurationWorkspace(settings)
    panel.set_source_kind("preset")
    entries = list_config_sources(settings, kind="preset")
    assert panel.source_list.count() == len(entries)
    panel.task_filter.setCurrentIndex(panel.task_filter.findData("upsamp"))
    assert panel.source_list.count() == len([e for e in entries if (e.task or "").startswith("upsamp_")])
    panel.task_filter.setCurrentIndex(0)
    _click_item(panel)
    assert panel.document.source_kind == "preset"
    assert panel.document.save_path is None
    assert panel.document.source_ref
    assert not list(settings.TRAINING_CONFIG_DIR.glob("*run*.yml"))
    panel.close()


def test_discard_prompt_and_reset(qapp, environment, monkeypatch):
    settings, path = environment
    panel = TrainingConfigurationWorkspace(settings)
    _click_item(panel)
    original = panel.document.yaml_text
    panel.editor.tabs.setCurrentIndex(2)
    panel.editor.raw.setPlainText(original.replace("n_epochs: 200", "n_epochs: 20"))
    panel.set_source_kind("preset")
    monkeypatch.setattr(QtWidgets.QMessageBox, "question", lambda *a, **kw: QtWidgets.QMessageBox.No)
    _click_item(panel)
    assert panel.document.save_path == path
    assert panel.document.read_field(("training", "n_epochs")) == 20
    monkeypatch.setattr(QtWidgets.QMessageBox, "question", lambda *a, **kw: QtWidgets.QMessageBox.Yes)
    panel.reset_source()
    assert panel.document.yaml_text == original
    assert path.read_text() == original
    panel.close()


def test_invalid_raw_yaml_is_preserved_and_noise_tool_is_internal(qapp, environment):
    settings, path = environment
    panel = TrainingConfigurationWorkspace(settings)
    _click_item(panel)
    panel.editor.tabs.setCurrentIndex(2)
    panel.editor.raw.setPlainText("experiment: [invalid\n")
    panel.editor.tabs.setCurrentIndex(0)
    assert not panel.editor.main.isEnabled()
    assert panel.editor.raw.toPlainText() == "experiment: [invalid\n"
    panel.editor.raw.setPlainText(path.read_text())
    panel.editor.tabs.setCurrentIndex(1)
    assert panel.editor.guided.isEnabled()
    panel.open_noise_models()
    assert panel.stack.currentWidget() is panel.noise_page
    panel.back_from_tools()
    assert panel.stack.currentWidget() is panel.editor_page
    panel.use_noise_model("calibrated")
    assert panel.document.read_field(("noise_model", "name")) == "calibrated"
    panel.close()


def test_independent_instances_preserve_drafts(qapp, environment):
    settings, path = environment
    quick = TrainingConfigurationWorkspace(settings, document=TrainingConfigDocument.open(settings, path))
    benchmark = TrainingConfigurationWorkspace(settings, document=TrainingConfigDocument.open(settings, path))
    quick.document.update_field(("training", "n_epochs"), 51)
    quick.editor.refresh_document_view()
    assert quick.document.read_field(("training", "n_epochs")) == 51
    assert benchmark.document.read_field(("training", "n_epochs")) == 200
    quick.close()
    benchmark.close()


def test_save_as_does_not_overwrite_source(qapp, environment, monkeypatch):
    settings, path = environment
    panel = TrainingConfigurationWorkspace(settings)
    _click_item(panel)
    panel.document.update_field(("training", "n_epochs"), 77)
    panel.editor.refresh_document_view()
    monkeypatch.setattr(QtWidgets.QInputDialog, "getText",
                        lambda *a, **kw: ("my_copy.yml", True))
    panel.save_as_button.click()
    copied = settings.TRAINING_CONFIG_DIR / "my_copy.yml"
    assert copied.is_file()
    assert "n_epochs: 77" in copied.read_text()
    assert "n_epochs: 200" in path.read_text()
    panel.close()
