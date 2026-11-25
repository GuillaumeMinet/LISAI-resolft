"""Optional Qt smoke checks for the self-contained library/selection workflow."""
from __future__ import annotations

import os
import numpy as np
import pytest
import tifffile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")
from qtpy import QtWidgets

from lisai.application import create_workspace
from lisai.data.dataset_registry import save_dataset_registry
from lisai.infra.paths import Paths
from lisai.qt.dataset_library import DatasetLibraryWidget, DatasetSelectorWidget
from lisai.qt.training_data import TrainingDataWidget


@pytest.fixture
def app():
    existing = QtWidgets.QApplication.instance()
    if existing is None:
        existing = QtWidgets.QApplication([])
    return existing


def _prepared(tmp_path):
    settings = create_workspace(tmp_path / "ws")
    paths = Paths(settings)
    root = paths.dataset_preprocess_dir(dataset_name="legacy", data_type="recon")
    for subdir in ("resolft", "conf"):
        for split in ("train", "val"):
            folder = root / subdir / split
            folder.mkdir(parents=True, exist_ok=True)
            tifffile.imwrite(folder / "a.tif", np.ones((15, 15), np.uint16))
    save_dataset_registry({"legacy": {"usage": "training", "format": "single",
        "defaults": {"recon": {"input": "resolft", "target": "conf"}},
        "structure": {"recon": ["resolft", "conf"]}}}, paths.dataset_registry_path())
    return settings, paths


def test_library_selects_without_editing_yaml_or_registry(app, tmp_path):
    settings, paths = _prepared(tmp_path)
    before = paths.dataset_registry_path().read_bytes()
    lib = DatasetLibraryWidget(settings)
    assert lib.views.currentIndex() == 0
    assert lib.dataset_name == "legacy"
    assert lib.table.rowCount() == 2
    assert lib.input_combo.count() == 1 and lib.target_combo.count() == 2
    assert lib.preparation.document_provider is None
    selection = []
    lib.selectionPicked.connect(selection.append)
    lib.target_combo.setCurrentIndex(1)
    lib.choose()
    assert len(selection) == 1 and selection[0].target_key == "conf"
    assert paths.dataset_registry_path().read_bytes() == before
    assert not list(paths.workspace_root().rglob("*.submission.json"))
    compact = DatasetSelectorWidget(settings)
    compact.set_selection(selection[0])
    assert compact.selected_dataset_name == "legacy"
    compact.close()
    lib.close()


def test_training_data_has_library_but_no_yaml_apply_button(app, tmp_path):
    settings, _ = _prepared(tmp_path)
    data = TrainingDataWidget(settings)
    assert data.pages.count() == 2
    assert data.pages.tabText(0) == "Choose dataset"
    assert data.pages.tabText(1) == "Dataset Library"
    assert not hasattr(data, "apply_button")
    data.open_library()
    assert data.pages.currentWidget() is data.library
    data.library.choose()
    assert data.selection is not None
    assert data.selected_dataset_name == "legacy"
    data.close()


def test_mixed_format_pair_warns_without_blocking_selection(app, tmp_path):
    settings = create_workspace(tmp_path / "mixed_ws")
    paths = Paths(settings)
    root = paths.dataset_preprocess_dir(dataset_name="mixed", data_type="recon")
    for key, shape in (("inp_tl", (5, 16, 16)), ("gt_avg", (16, 16))):
        for split in ("train", "val"):
            folder = root / key / split
            folder.mkdir(parents=True)
            tifffile.imwrite(folder / "a.tif", np.ones(shape, np.uint16),
                             photometric="minisblack")
    save_dataset_registry({"mixed": {
        "usage": "training", "data_format": "timelapse",
        "outputs": {"recon": [
            {"key": "inp_tl", "role": "inp", "path": "inp_tl", "axes": "TYX"},
            {"key": "gt_avg", "role": "gt", "path": "gt_avg", "axes": "YX"},
        ]}}}, paths.dataset_registry_path())
    library = DatasetLibraryWidget(settings)
    choices = []
    library.selectionPicked.connect(choices.append)
    library.target_combo.setCurrentIndex(library.target_combo.findData(("recon", "gt_avg")))
    assert not library.compatibility_warning.isHidden()
    assert "timelapse" in library.compatibility_warning.text()
    assert library.choose_button.isEnabled()
    library.choose()
    assert choices and choices[0].warnings
    assert "Cannot select" not in library.selection_status.text()
    library.target_combo.setCurrentIndex(0)
    assert library.compatibility_warning.isHidden()
    library.close()
