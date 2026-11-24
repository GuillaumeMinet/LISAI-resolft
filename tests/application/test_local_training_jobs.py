"""Shared training jobs local Jobs adapter: no Qt, no queue insertion, no invented history."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from lisai.application.jobs import JobSnapshot, LocalTrainingJobs
from lisai.application.workspace import create_workspace
from lisai.infra.paths import Paths


class Session:
    has_started = False
    stop_requested = False
    workflow_origin = "quick"
    plan = None
    log_text = ""
    status_text = "No training running."
    active = False
    exit_code = None
    run_dir = None
    run_id = None

    def is_active(self):
        return self.active

    def snapshot(self):
        return JobSnapshot(None, "stopping" if self.stop_requested else
                           ("running" if self.active else "completed"),
                           self.run_id, self.run_dir, None, self.status_text)

    def request_stop(self, *, force=False):
        self.stop_requested = True
        self.stop_force = force


def test_only_real_jobs_and_saved_log_tail(tmp_path):
    settings = create_workspace(tmp_path / "ws")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    path = Paths(settings).log_file_path(run_dir=run_dir)
    path.write_text("real saved training log\n", encoding="utf-8")
    session = Session()
    provider = LocalTrainingJobs(settings, session, run_catalog=lambda _: [{
        "run_id": "123", "run_dir": run_dir, "name": "hdn", "dataset": "cells",
    }])
    provider.refresh()
    jobs = provider.jobs()
    assert len(jobs) == 1 and not jobs[0].is_local
    assert jobs[0].status == "completed"
    assert provider.log(jobs[0]) == "real saved training log\n"
    provider.select("run:123")
    assert provider.selected_job() == jobs[0]
    assert provider.open_run_folder(jobs[0]) == run_dir
    with pytest.raises(RuntimeError, match="active local"):
        provider.stop()
    path.unlink()
    assert provider.log(jobs[0]) is None


def test_active_local_process_has_one_stop_authority_and_no_duplicate(tmp_path):
    settings = create_workspace(tmp_path / "ws")
    session = Session()
    session.has_started = True
    session.active = True
    session.log_text = "actual QProcess output\n"
    session.plan = SimpleNamespace(dataset_name="quick_001", experiment_name="HDN",
                                   mode="train", config_path=Path("submitted_configs/a.yml"))
    session.status_text = "Running"
    provider = LocalTrainingJobs(settings, session, run_catalog=lambda _: [{
        "run_id": "123", "run_dir": tmp_path, "name": "HDN", "dataset": "quick_001",
    }])
    provider.refresh()
    assert len(provider.jobs()) == 2
    assert provider.jobs()[0].workflow == "Train and Restore"
    assert provider.log(provider.jobs()[0]) == "actual QProcess output\n"
    with pytest.raises(RuntimeError, match="graceful"):
        provider.stop(force=True)
    provider.stop()
    assert session.stop_requested and session.stop_force is False
    provider.stop(force=True)
    assert session.stop_force is True
    session.active = False
    session.run_id = "123"
    assert len(provider.jobs()) == 1  # The completed local run is not listed twice.
    with pytest.raises(RuntimeError, match="active local"):
        provider.stop()


def test_catalog_failure_is_diagnostic_not_fabricated_history(tmp_path):
    settings = create_workspace(tmp_path / "ws")
    # Real catalog failures (filesystem, input, unavailable dependency) are explicit.
    provider = LocalTrainingJobs(settings, Session(), run_catalog=lambda _: (_ for _ in ()).throw(OSError("disk")))
    assert provider.refresh() == ()
    assert "disk" in provider.catalog_error
