"""Training overview native Qt smoke tests (QT_QPA_PLATFORM=offscreen)."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
import yaml

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")
from qtpy import QtWidgets

from lisai.application import create_workspace, create_quick_training_snapshot, TrainingConfigDocument
from lisai.app.main_window import LisaiMainWindow
from lisai.infra.paths import Paths
from lisai.qt.training.data_panels import QuickTrainingDataWidget


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def setup(tmp_path):
    settings = create_workspace(tmp_path / "ws")
    noise = Paths(settings).noise_model_dir(noiseModel_name="calibrated")
    noise.mkdir(parents=True)
    np.savez(noise / "GMM.npz", min_signal=[0.0], max_signal=[255.0],
             trained_weight=np.zeros((3, 2)), min_sigma=[1.0])
    (noise / "norm_prm.json").write_text(json.dumps({"clip": 0, "normalize_data": False}))
    preset = Path(__file__).resolve().parents[2] / "src/lisai/resources/configs/training/presets/denoising_hdn_unsup.yml"
    body = yaml.safe_load(preset.read_text())
    body.pop("metadata")
    body["noise_model"]["name"] = "calibrated"
    body["data"].update(patch_size=32, val_patch_size=32)
    body["experiment"]["exp_name"] = "ov34_quick"
    path = settings.TRAINING_CONFIG_DIR / "quick.yml"
    path.write_text(yaml.safe_dump(body, sort_keys=False), encoding="utf-8")
    return settings, path


def _drain(app, worker):
    assert worker.wait(15000)
    for _ in range(20):
        app.processEvents()


def test_quick_select_or_create_from_arrays(app, setup):
    settings, _ = setup
    panel = QuickTrainingDataWidget(settings)
    events = []
    panel.selectionChanged.connect(events.append)
    panel.set_recordings([
        ("a.tif", np.ones((3, 72, 80), dtype=np.uint16)),
        ("b.tif", np.ones((3, 72, 80), dtype=np.uint16) * 2),
    ])
    assert panel.mode.currentIndex() == 1
    assert panel.sources.count() == 2
    panel.create_snapshot()
    worker = panel._worker
    _drain(app, worker)
    assert panel.snapshot_name is not None, panel.status.text()
    assert events[-1] == panel.snapshot_name
    old = panel.snapshot_name
    panel.use_existing()
    assert panel.snapshot_name == old
    from lisai.data.dataset_registry import load_dataset_registry
    assert not load_dataset_registry(Paths(settings).dataset_registry_path())
    panel.close()


def test_one_recording_cannot_create_quick_hdn_snapshot(app, setup):
    settings, _ = setup
    panel = QuickTrainingDataWidget(settings)
    panel.set_recordings([("a.tif", np.ones((3, 72, 80), dtype=np.uint16))])
    panel.create_snapshot()
    assert panel._worker is None
    assert "at least two" in panel.status.text()
    panel.close()


def test_quick_in_memory_preflight_and_stale_edit(app, setup, monkeypatch):
    settings, path = setup
    snapshot = create_quick_training_snapshot([
        ("a.tif", np.ones((3, 72, 80), dtype=np.uint16)),
        ("b.tif", np.ones((3, 72, 80), dtype=np.uint16) * 2),
    ], settings=settings, name="quick_cells")
    window = LisaiMainWindow(settings)
    quick = window.training.quick
    quick.configuration.set_document(TrainingConfigDocument.open(settings, path))
    quick.data_widget._select(snapshot.name)
    assert quick.validate_for_launch(), quick.validation.text()
    assert quick._preview is not None
    assert quick.start_button.isEnabled()
    quick.configuration.document.update_field(("training", "n_epochs"), 12)
    quick.configuration.editor.refresh_document_view()
    # An edit invalidates the previous preflight, but Start can validate again.
    assert quick._preview is None
    assert quick.start_button.isEnabled()
    assert quick.validate_for_launch(), quick.validation.text()
    assert quick._preview.result.effective_config["training"]["n_epochs"] == 12
    assert "12 epochs" in quick.overview_method.text()
    monkeypatch.setattr(QtWidgets.QMessageBox, "question", lambda *a, **k: QtWidgets.QMessageBox.No)
    window.close()


def test_start_from_unmodified_sources_needs_no_save_or_manual_preview(app, setup, monkeypatch):
    import importlib.util
    from lisai_runner.queue.storage import default_queue_root, discover_jobs
    from lisai.application import list_user_training_configs

    settings, path = setup
    snapshot = create_quick_training_snapshot([
        ("a.tif", np.ones((3, 72, 80), dtype=np.uint16)),
        ("b.tif", np.ones((3, 72, 80), dtype=np.uint16) * 2),
    ], settings=settings, name="quick_run")
    before = path.read_bytes()
    window = LisaiMainWindow(settings)
    quick = window.training.quick
    quick.configuration.set_document(TrainingConfigDocument.open(settings, path))
    quick.data_widget._select(snapshot.name)
    assert quick.start_button.isEnabled()
    assert quick._preview is None  # Start itself performs the preflight
    calls = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "question",
                        lambda *a, **k: QtWidgets.QMessageBox.Yes)
    normal_find_spec = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name: object() if name == "tensorboard" else normal_find_spec(name))
    monkeypatch.setattr(window.session, "start", lambda **kwargs: calls.append(kwargs))
    quick.start_training()
    assert len(calls) == 1, quick.validation.text()
    assert calls[0]["plan"].config_path.parent.name == "submitted_configs"
    assert path.read_bytes() == before
    assert len(list_user_training_configs(settings)) == 1
    assert discover_jobs(queue_root=default_queue_root(paths=Paths(settings))) == ((), ())
    # The confirmation mock is restored before window closure; no dirty YAML.
    window.close()
