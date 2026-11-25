"""Offscreen regressions for import-first dataset management."""
from __future__ import annotations

import os
import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")
from qtpy import QtWidgets

from lisai.application import (
    create_workspace, list_dataset_preparation_candidates,
    register_training_dataset_source, preview_preprocessing, run_preprocessing,
)
from lisai.data.dataset_registry import load_dataset_registry
from lisai.infra.paths import Paths
from lisai.qt.dataset_library import DatasetLibraryWidget
from lisai.qt.training.preprocessing import DatasetPreparationWidget


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def settings(tmp_path):
    return create_workspace(tmp_path / "workspace")


def _import(settings, name):
    return register_training_dataset_source(
        settings=settings, dataset_name=name, data_format="single",
        inputs=[(f"cell_{i}.tif", np.ones((16, 16), np.uint16) * (i + 1))
                for i in range(5)],
    )


def _prepare(settings, name):
    config = {"dataset_name": name, "pipeline": "single_recon", "data_type": "recon",
              "fmt": "single", "pipeline_cfg": {},
              "split": {"enabled": True, "mode": "manual", "manual": {
                  "val": ["cell_3.tif"], "test": ["cell_4.tif"]}}}
    return run_preprocessing(preview_preprocessing(config, settings=settings), settings=settings)


def _drain(app, worker):
    assert worker.wait(25000)
    for _ in range(25):
        app.processEvents()


def test_management_opens_on_blank_import_not_existing_dataset(app, settings):
    _import(settings, "previous")
    _prepare(settings, "previous")
    library = DatasetLibraryWidget(settings)
    library.show_management()
    panel = library.preparation
    assert panel.sections.count() == 2
    assert "Import data" in panel.sections.tabText(0)
    assert "Prepare data" in panel.sections.tabText(1)
    assert panel.sections.currentIndex() == 0
    assert panel.dataset_combo.currentText() == ""  # never preselect previous
    assert not panel.import_button.isEnabled()
    panel.sections.setCurrentIndex(1)
    assert panel.prepare_dataset_combo.count() == 0  # already prepared only
    assert not panel.execute_button.isEnabled()
    panel.reprocess_check.setChecked(True)
    assert panel.prepare_dataset_combo.count() == 1
    assert panel.prepare_dataset_combo.currentData() == "previous"
    library.close()


def test_import_then_prepare_is_explicit_and_returns_to_browser(app, settings, monkeypatch):
    monkeypatch.setattr(QtWidgets.QMessageBox, "question",
                        lambda *a, **kw: QtWidgets.QMessageBox.Yes)
    library = DatasetLibraryWidget(settings)
    library.show_management()
    panel = library.preparation
    panel.dataset_combo.setCurrentText("new_cells")
    panel.data_format.setCurrentIndex(panel.data_format.findData("single"))
    # Populate the worker with actual TIFF paths, matching the real UI path.
    import tifffile
    folder = Paths(settings).workspace_root() / "incoming"
    folder.mkdir()
    files = []
    for i in range(5):
        path = folder / f"cell_{i}.tif"
        tifffile.imwrite(path, np.full((16, 16), i + 1, np.uint16))
        files.append(path)
    panel.add_files(files)
    assert panel.import_button.isEnabled()
    panel.register_source()
    worker = panel._source_worker
    _drain(app, worker)
    assert panel._last_imported_name == "new_cells", panel.status.text()
    assert not panel.prepare_next_button.isHidden()
    assert "new_cells" in load_dataset_registry(Paths(settings).dataset_registry_path())
    assert [c.name for c in list_dataset_preparation_candidates(settings)] == ["new_cells"]
    assert not (Paths(settings).dataset_dir(dataset_name="new_cells") / "preprocess").exists()

    panel.prepare_last_import()
    assert panel.sections.currentIndex() == 1
    assert panel.prepare_dataset_combo.currentData() == "new_cells"
    assert panel.prepare_type_combo.currentData() == "recon"
    assert panel.pipeline_combo.currentData() == "single_recon"
    assert "dataset_name: new_cells" in panel.preprocess_yaml.toPlainText()
    # No preparation on navigation; a separate explicit preview/run is needed.
    assert panel._process_worker is None
    panel.preview()
    assert panel._preview is not None, panel.status.text()
    panel.execute()
    worker = panel._process_worker
    _drain(app, worker)
    assert panel._last_prepared_name == "new_cells", panel.status.text()
    assert not panel.use_prepared_button.isHidden()
    assert list_dataset_preparation_candidates(settings) == ()
    panel._use_prepared()
    assert library.views.currentIndex() == 0
    assert library.dataset_name == "new_cells"
    assert library.input_combo.count() >= 1
    # Merely navigating back never binds data to a training configuration.
    assert library._selection is None
    library.close()


def test_prepared_dataset_requires_explicit_advanced_reprocessing(app, settings, monkeypatch):
    _import(settings, "prepared")
    _prepare(settings, "prepared")
    panel = DatasetPreparationWidget(settings, management_only=True)
    panel.sections.setCurrentIndex(1)
    assert panel.prepare_dataset_combo.count() == 0
    panel.reprocess_check.setChecked(True)
    assert panel.prepare_dataset_combo.currentData() == "prepared"
    panel.load_selected_config()
    assert panel._active_source().data_type == "recon"
    panel.preview()
    assert panel._preview is not None
    assert panel._preview.existing_output
    # Merely showing a prepared dataset is not permission to overwrite it.
    monkeypatch.setattr(QtWidgets.QInputDialog, "getText", lambda *a, **kw: ("", False))
    panel.execute()
    assert panel._process_worker is None
    assert "cancelled" in panel.status.text().lower()
    # Disabling advanced mode removes this target from the normal list.
    panel.reprocess_check.setChecked(False)
    assert panel.prepare_dataset_combo.count() == 0
    assert panel._preview is None
    panel.close()


def test_legacy_embedded_preparation_compatibility_retained(app, settings):
    _import(settings, "existing")
    panel = DatasetPreparationWidget(settings, management_only=False)
    panel.dataset_combo.setCurrentText("existing")
    assert panel.sections.count() == 3
    assert panel.dataset_name == "existing"
    assert panel.sections.tabText(2).startswith("3")
    panel.close()
