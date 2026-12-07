"""Cancellation is opt-in, cross-platform, and acknowledged by the worker."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from lisai.infra.cancellation import (
    CANCEL_FILE_ENV, acknowledgement_path, check_cancelled,
    is_cancel_acknowledged, request_cancel,
)


def test_cancellation_is_opt_in_and_acknowledged(tmp_path, monkeypatch):
    marker = tmp_path / "stop.request"
    request_cancel(marker)
    monkeypatch.delenv(CANCEL_FILE_ENV, raising=False)
    check_cancelled()  # Non-GUI callers are unaffected.
    assert not is_cancel_acknowledged(marker)
    monkeypatch.setenv(CANCEL_FILE_ENV, str(marker))
    with pytest.raises(KeyboardInterrupt, match="stop requested"):
        check_cancelled()
    assert acknowledgement_path(marker).is_file()


def test_cooperative_stop_during_active_python_subprocess(tmp_path):
    marker = tmp_path / "stop.request"
    env = os.environ.copy()
    env[CANCEL_FILE_ENV] = str(marker)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2] / "src")
    script = ("from lisai.infra.cancellation import check_cancelled\n"
              "import sys, time\n"
              "print('READY', flush=True)\n"
              "try:\n"
              "    while True:\n"
              "        check_cancelled()\n"
              "        time.sleep(0.01)\n"
              "except KeyboardInterrupt:\n"
              "    print('STOPPED', flush=True)\n"
              "    sys.exit(0)\n")
    with subprocess.Popen([sys.executable, "-u", "-c", script],
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=True, env=env) as proc:
        assert proc.stdout.readline().strip() == "READY"
        request_cancel(marker)
        stdout, stderr = proc.communicate(timeout=15)
    assert proc.returncode == 0, stderr
    assert "STOPPED" in stdout
    assert is_cancel_acknowledged(marker)


def test_histogram_checks_cancellation_between_images():
    from lisai.lib.hdn.histNoiseModel import createHistogram
    signal = np.ones((3, 8, 8), dtype=np.float32)
    observation = signal + 0.1
    count = 0

    def stop_after_first_image():
        nonlocal count
        count += 1
        if count >= 2:
            raise KeyboardInterrupt("stop requested")

    with pytest.raises(KeyboardInterrupt):
        createHistogram(6, 0., 2., observation, signal, cancel_check=stop_after_first_image)
    assert count == 2


def test_gmm_checks_cancellation_between_epochs(tmp_path):
    import torch
    from lisai.lib.hdn.gaussianMixtureNoiseModel import GaussianMixtureNoiseModel
    model = GaussianMixtureNoiseModel(
        min_signal=-2., max_signal=2., path=str(tmp_path) + os.sep,
        weight=None, n_gaussian=1, n_coeff=2, min_sigma=0.1,
        device=torch.device("cpu"),
    )
    samples = np.linspace(-1, 1, 60, dtype=np.float32).reshape(3, 4, 5)
    checks = 0

    def stop_after_two_epochs():
        nonlocal checks
        checks += 1
        if checks >= 3:
            raise KeyboardInterrupt("stop requested")

    with pytest.raises(KeyboardInterrupt):
        model.train(samples, samples + 0.1, batchSize=30, n_epochs=500,
                    name="GMM", cancel_check=stop_after_two_epochs)
    assert checks == 3


def test_training_batch_boundaries_are_cancellable(monkeypatch):
    import torch
    from lisai.training.trainers import standard, lvae
    monkeypatch.setattr(standard, "check_cancelled", lambda: (_ for _ in ()).throw(KeyboardInterrupt()))
    monkeypatch.setattr(lvae, "check_cancelled", lambda: (_ for _ in ()).throw(KeyboardInterrupt()))
    for module, cls in ((standard, standard.StandardTrainer), (lvae, lvae.LVAETrainer)):
        trainer = object.__new__(cls)
        trainer.model = torch.nn.Linear(2, 2)
        trainer.device = torch.device("cpu")
        trainer.pbar = False
        trainer.update_console = False
        trainer.train_loader = [(None, None)]
        trainer._last_safe_training_state = object()  # Avoid snapshot initialization in LVAE.
        with pytest.raises(KeyboardInterrupt):
            trainer.train_epoch(0)
