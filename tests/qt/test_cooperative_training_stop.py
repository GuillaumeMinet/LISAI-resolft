"""Offscreen Qt integration: Stop must work even if the child exits with code 0."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")
from qtpy import QtWidgets

from lisai.qt.training_session import TrainingSession


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _spin_until(qapp, predicate, *, timeout=12):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        qapp.processEvents()
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError("Timed out waiting for Qt process state")


def test_graceful_stop_is_acknowledged_and_not_marked_completed(qapp, tmp_path):
    settings = SimpleNamespace(WORKSPACE_ROOT=tmp_path, CONFIGS_ROOT=tmp_path)
    cfg_file = tmp_path / "test.yml"
    cfg_file.write_text("test: true")
    plan = SimpleNamespace(config_path=cfg_file, mode="train", dataset_name="dummy",
                           experiment_name="dummy")
    session = TrainingSession(qapp)
    completions = []
    session.completed.connect(completions.append)
    script = (
        "from lisai.infra.cancellation import check_cancelled\n"
        "import time\n"
        "print('READY', flush=True)\n"
        "try:\n"
        "    while True:\n"
        "        check_cancelled()\n"
        "        time.sleep(.01)\n"
        "except KeyboardInterrupt:\n"
        "    print('STOPPED', flush=True)\n"
        "    # Training CLI historically exits 0 even after interrupted outcome.\n"
    )
    session.start(settings=settings, plan=plan,
                  command=[sys.executable, "-u", "-c", script],
                  run_ids_before=set(), run_dir=None)
    try:
        _spin_until(qapp, lambda: "READY" in session.log_text)
        session.request_stop()
        assert session.snapshot().status == "stopping"
        _spin_until(qapp, lambda: not session.is_active())
        assert session.snapshot().status == "stopped"
        assert "stopped cooperatively" in session.status_text
        assert "STOPPED" in session.log_text
        assert not completions
        assert session._cancel_scope is None
    finally:
        if session.is_active():
            session.request_stop(force=True)
            _spin_until(qapp, lambda: not session.is_active())


def test_noise_creator_uses_marker_instead_of_terminate(qapp, tmp_path):
    from lisai.qt.noise_models.creation import NoiseModelCreator
    creator = NoiseModelCreator()

    class FakeProcess:
        def __init__(self):
            self.terminated = False
        def terminate(self):
            self.terminated = True

    creator._worker = FakeProcess()
    creator._worker_kind = "gmm_fit"
    creator._cancel_file = tmp_path / "stop.request"
    creator.stop_histogram()
    assert creator._cancel_file.is_file()
    assert creator.fit_force.isEnabled()
    assert not creator._worker.terminated
    creator._worker = None
    creator.close()
