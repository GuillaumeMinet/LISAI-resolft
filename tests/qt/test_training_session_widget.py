"""Training setup integration; offscreen when QtPy and a Qt binding are available."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import tifffile
import yaml

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")
from qtpy import QtWidgets

from lisai.application import (create_workspace, TrainingConfigDocument,
                               select_prepared_training_data)
from lisai.data.dataset_registry import save_dataset_registry
from lisai.infra.paths import Paths
from lisai.qt.training.workspace import TrainingWorkspaceWidget
from lisai.qt.training_session import get_training_session
from lisai_runner.queue.storage import default_queue_root, discover_jobs


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _setup(tmp_path):
    settings = create_workspace(tmp_path / "ws")
    paths = Paths(settings)
    root = paths.dataset_preprocess_dir(dataset_name="prepared", data_type="recon")
    for split in ("train", "val"):
        directory = root / "resolft" / split
        directory.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(directory / "a.tif", np.ones((3, 128, 128), np.uint16),
                         photometric="minisblack", metadata={"axes": "TYX"})
    save_dataset_registry({"prepared": {"usage": "training", "format": "timelapse",
        "defaults": {"recon": {"input": "resolft"}},
        "structure": {"recon": ["resolft"]}}}, paths.dataset_registry_path())
    example = Path(__file__).resolve().parents[2] / "src/lisai/resources/configs/training/examples/vim_upsamp_singleframe.yml"
    text = example.read_text(encoding="utf-8").replace("vim_live", "unselected")
    return settings, paths, text


def test_dataset_then_draft_preview_and_unsaved_launch(qapp, tmp_path, monkeypatch):
    settings, paths, text = _setup(tmp_path)
    panel = TrainingWorkspaceWidget(settings, session=get_training_session())
    chosen = select_prepared_training_data(settings, "prepared", data_type="recon", input_key="resolft")
    panel.data_page.selector.set_selection(chosen)
    draft = TrainingConfigDocument.from_text(text)
    assert panel.editor.set_document(draft, confirm_discard=False)
    assert panel.data_page.selection == chosen
    panel.editor.raw.setPlainText(panel.editor.raw.toPlainText().replace("n_epochs: 300", "n_epochs: 42"))
    assert panel.editor.has_unsaved_changes
    panel.validate_for_launch()
    assert panel._validated_preview is not None, panel.execution_page.message.text()
    assert panel.execution_page.start_button.isEnabled()
    assert "prepared" in panel.execution_page.preview.toPlainText()
    assert "resolft" in panel.execution_page.preview.toPlainText()
    started = []
    monkeypatch.setattr(panel.session, "start", lambda **kw: started.append(kw))
    monkeypatch.setattr("lisai.qt.training.workspace.importlib.util.find_spec", lambda _: object())
    panel.start_training()
    assert started, panel.execution_page.message.text()
    plan = started[0]["plan"]
    assert plan.config_path.parent.name == "submitted_configs"
    submitted = yaml.safe_load(plan.config_path.read_text(encoding="utf-8"))
    assert submitted["data"]["dataset_name"] == "prepared"
    assert submitted["training"]["n_epochs"] == 42
    assert draft.yaml_text == panel.editor.raw.toPlainText()
    assert draft.save_path is None
    assert discover_jobs(queue_root=default_queue_root(paths=paths)) == ((), ())
    panel.close()


def test_save_setup_as_is_explicit_and_does_not_edit_base(qapp, tmp_path, monkeypatch):
    settings, _, text = _setup(tmp_path)
    base_path = settings.TRAINING_CONFIG_DIR / "source.yml"
    base_path.write_text(text, encoding="utf-8")
    original = base_path.read_bytes()
    panel = TrainingWorkspaceWidget(settings, session=get_training_session())
    assert panel.editor.load_path(base_path, confirm_discard=False)
    selection = select_prepared_training_data(settings, "prepared", data_type="recon", input_key="resolft")
    panel.data_page.selector.set_selection(selection)
    monkeypatch.setattr(QtWidgets.QInputDialog, "getText",
                        lambda *a, **kw: ("my_training_setup.yml", True))
    panel.save_setup_as()
    written = settings.TRAINING_CONFIG_DIR / "my_training_setup.yml"
    assert written.is_file(), panel.execution_page.message.text()
    assert yaml.safe_load(written.read_text(encoding="utf-8"))["data"]["dataset_name"] == "prepared"
    assert base_path.read_bytes() == original
    assert panel.editor.current_path == base_path
    panel.close()


def test_preview_invalidated_by_data_or_yaml_change(qapp, tmp_path):
    settings, _, text = _setup(tmp_path)
    panel = TrainingWorkspaceWidget(settings, session=get_training_session())
    panel.editor.set_document(TrainingConfigDocument.from_text(text), confirm_discard=False)
    selected = select_prepared_training_data(settings, "prepared", data_type="recon", input_key="resolft")
    panel.data_page.selector.set_selection(selected)
    panel.validate_for_launch()
    assert panel._validated_preview is not None
    panel.editor.raw.setPlainText(panel.editor.raw.toPlainText() + "\n# changed")
    assert panel._validated_preview is None
    assert not panel.execution_page.start_button.isEnabled()
    panel.validate_for_launch()
    assert panel._validated_preview is not None
    panel.data_page.selector.set_selection(None)
    assert panel._validated_preview is None
    panel.close()
