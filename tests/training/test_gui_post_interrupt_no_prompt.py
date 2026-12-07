"""GUI-owned training cannot prompt for evaluation after a cancelled run."""
from __future__ import annotations

from types import SimpleNamespace

from lisai.infra.cancellation import CANCEL_FILE_ENV
from lisai.training.orchestration import post_training
from lisai.training.trainers.base import TrainingOutcome


def test_gui_stop_skips_interactive_post_training_prompt(monkeypatch, tmp_path):
    monkeypatch.setenv(CANCEL_FILE_ENV, str(tmp_path / "stop.request"))
    monkeypatch.setattr(post_training, "_prompt_yes_no", lambda *_: (_ for _ in ()).throw(
        AssertionError("GUI worker must never request interactive input")))
    cfg = SimpleNamespace(experiment=SimpleNamespace(post_training_inference=True))
    runtime = SimpleNamespace(run_dir=tmp_path)
    outcome = TrainingOutcome(reason="interrupted", last_completed_epoch=3)
    assert not post_training._should_run_post_training_evaluation(cfg, runtime, outcome)
