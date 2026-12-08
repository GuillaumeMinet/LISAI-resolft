"""An independent host composes the panels without importing lisai.app."""
from __future__ import annotations

import importlib.util
import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")
from qtpy import QtWidgets

from lisai.application import TrainingConfigDocument, TrainingRecording
from lisai.qt.inference import HDNInferenceOptionsWidget, InferenceControlsWidget
from lisai.qt.noise_models import NoiseModelsWorkspace
from lisai.qt.training.configuration_workspace import TrainingConfigurationWorkspace
from lisai.qt.training.controller import TrainingWorkflowController
from lisai.qt.training.data_panels import QuickTrainingDataWidget
from lisai.qt.training.jobs import TrainingJobsWidget
from lisai.qt.training.launch import TrainingLaunchWidget
from lisai.qt.training_session import get_training_session
from tests.application.test_training_setup_drafts import env  # noqa: F401 - shared fixture


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_host_composition(qapp, env, monkeypatch):
    settings, _, source = env
    host = QtWidgets.QWidget()
    layout = QtWidgets.QVBoxLayout(host)
    tabs = QtWidgets.QTabWidget(host)
    layout.addWidget(tabs)
    session = get_training_session()
    data = QuickTrainingDataWidget(settings, tabs)
    noise = NoiseModelsWorkspace(settings, tabs)
    controller = TrainingWorkflowController(settings, host, session=session,
        is_busy=lambda: data.is_busy() or noise.is_busy())
    config = TrainingConfigurationWorkspace(settings, tabs,
        dataset_provider=lambda: controller.draft.data_selection)
    jobs = TrainingJobsWidget(settings, session, tabs)
    launch = TrainingLaunchWidget(controller, host)
    layout.addWidget(launch)
    for title, panel in (("Jobs", jobs), ("Noise", noise), ("Data", data), ("Config", config)):
        tabs.addTab(panel, title)
    data.selectionChanged.connect(controller.set_data_selection)
    config.documentChanged.connect(controller.set_document)
    noise.modelSaved.connect(lambda *_: config.refresh_noise_models())
    config.set_document(TrainingConfigDocument.open(settings, source))
    a = np.ones((3, 72, 80), dtype=np.uint16)
    data.set_recordings([TrainingRecording("cell_A", a, ("T", "Y", "X")),
                         TrainingRecording("cell_B", a * 2, ("T", "Y", "X"))])
    assert data.has_pending_recordings
    data.create_snapshot()
    data.shutdown()
    for _ in range(20):
        qapp.processEvents()
    assert data.selected_snapshot_name
    assert not data.has_pending_recordings
    assert controller.draft.data_selection == data.selected_snapshot_name
    preview = controller.validate()
    original = source.read_bytes()
    # Edits invalidate the exact preview even when the host reorders its panels.
    edited = TrainingConfigDocument.open(settings, source)
    edited.update_field(("training", "n_epochs"), 7)
    config.set_document(edited, confirm_discard=False)
    with pytest.raises(RuntimeError, match="changed since preview"):
        controller.launch(preview)
    preview = controller.validate()
    assert controller.confirmation_text(preview)
    calls = []
    monkeypatch.setattr(session, "start", lambda **kw: calls.append(kw))
    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name: object() if name == "tensorboard" else real_find_spec(name))
    submission = controller.launch(preview)
    assert submission.config_path.is_file()
    assert calls[0]["workflow_origin"] == "quick"
    assert source.read_bytes() == original
    host.hide()
    host.show()
    assert get_training_session() is session
    assert jobs.session is session
    host.close()
    host.deleteLater()


def test_hdn_options_partial_updates_and_availability(qapp, env):
    settings, _, _ = env
    controls = InferenceControlsWidget(settings)
    controls.set_values({"normalization_mode": "image", "tiling_size": "off"})
    controls.set_values({"tiling_size": "256"})
    assert controls.get_values()["normalization_mode"] == "image"
    hdn = HDNInferenceOptionsWidget()
    hdn.set_values({"hdn_num_samples": 12, "publish_hdn_samples": True,
                    "hdn_batch_size": 3, "hdn_precision": "fp32"})
    hdn.set_values({"hdn_batch_size": 1})
    assert hdn.get_values()["hdn_num_samples"] == 12
    assert hdn.get_values()["publish_hdn_samples"] is True
    assert hdn.get_values()["hdn_precision"] == "fp32"
    hdn.set_hdn_available(False)
    assert hdn.get_values()["hdn_num_samples"] == 0
    hdn.set_hdn_available(True)
    assert hdn.get_values()["hdn_num_samples"] == 12
    hdn.set_values({"hdn_batch_size": 0})
    assert hdn.get_values()["hdn_batch_size"] == 1
    hdn.close()
    controls.close()
