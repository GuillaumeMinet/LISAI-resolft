"""Shared training jobs shared Jobs UI: offscreen smoke when a Qt binding is available."""
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")
from qtpy import QtWidgets

from lisai.application.jobs import LocalTrainingJobs
from lisai.application.workspace import create_workspace
from lisai.qt.training.jobs import TrainingJobsWidget
from lisai.qt.training_session import get_training_session
from lisai.app.training_page import StandaloneTrainingPage


@pytest.fixture
def job_ui(tmp_path):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    settings = create_workspace(tmp_path / "ws")
    session = get_training_session()
    if session.has_started and not session.is_active():
        session.reset_for_new_training()
    yield app, settings, session
    if session.has_started and not session.is_active():
        session.reset_for_new_training()


def test_one_monitor_and_truthful_empty_ui(job_ui):
    _app, settings, session = job_ui
    page = StandaloneTrainingPage(settings, session=session)
    assert page.monitor is page.jobs.monitor
    assert len(page.findChildren(type(page.monitor))) == 1
    assert page.jobs.job_list.count() == len(page.jobs.provider.jobs())
    assert page.jobs.tabs.tabText(1).endswith("future")
    assert "not connected" in page.jobs.tabs.widget(2).findChildren(QtWidgets.QLabel)[1].text()
    page.open_jobs()
    assert page.workflow.currentWidget() is page.jobs
    page.close()


def test_job_list_history_real_log_stop_gates_and_clearing(job_ui, tmp_path, monkeypatch):
    app, settings, session = job_ui
    run = tmp_path / "run"
    run.mkdir()
    from lisai.infra.paths import Paths
    Paths(settings).log_file_path(run_dir=run).write_text("Recorded log", encoding="utf-8")
    provider = LocalTrainingJobs(settings, session, run_catalog=lambda _: [
        {"run_id": "historical", "name": "real_hdn", "dataset": "actin", "run_dir": run}])
    page = TrainingJobsWidget(settings, session, provider=provider)
    assert page.job_list.count() == 1
    assert page.historical_log.toPlainText() == "Recorded log"
    assert not page.monitor.isVisible()
    session.plan = SimpleNamespace(dataset_name="quick_001", experiment_name="HDN",
                                   config_path=Path("submitted_configs/sub.yml"), mode="train")
    session.has_started = True
    session.running = True
    session.stop_requested = False
    session.workflow_origin = "quick"
    session.status_text = "Training running"
    session.changed.emit()
    app.processEvents()
    assert page.job_list.count() == 2
    assert page.job_list.currentItem().data(0x100) == "run:historical"  # selection retained
    page.job_list.setCurrentRow(0)
    app.processEvents()
    assert page.monitor.stop_button.isEnabled()
    assert not page.monitor.force_button.isEnabled()
    calls = []
    monkeypatch.setattr(session, "request_stop", lambda *, force=False: calls.append(force))
    monkeypatch.setattr(QtWidgets.QMessageBox, "question", lambda *a, **k: QtWidgets.QMessageBox.Yes)
    page.monitor.stop_button.click()
    assert calls == [False]
    session.stop_requested = True
    session.changed.emit()
    assert page.monitor.force_button.isEnabled()
    page.monitor.force_button.click()
    assert calls == [False, True]
    session.running = False
    session.exit_code = 1
    session.changed.emit()
    assert page.clear_button.isEnabled()
    page.clear_button.click()
    assert not session.has_started
    assert page.job_list.count() == 1
    page.close()


def test_compact_filters_use_cached_history_and_keep_local_process(job_ui, monkeypatch):
    from lisai.runs.scanner import DiscoveredRun, ScanResults
    from lisai.runs.schema import RunMetadata
    from lisai.infra.paths import Paths
    import lisai.application.jobs as jobs_module

    app, settings, session = job_ui
    paths = Paths(settings)
    saved = []
    for name, dataset, status, rid in (
        ("experiment_completed", "Actin", "completed", "01ARZ3NDEKTSV4RRFFQ69G5FA0"),
        ("experiment_failed", "Gag", "failed", "01ARZ3NDEKTSV4RRFFQ69G5FA1"),
        ("other_stopped", "Gag", "stopped", "01ARZ3NDEKTSV4RRFFQ69G5FA2"),
    ):
        folder = paths.training_datasets_root() / dataset / "runs" / "HDN" / name
        folder.mkdir(parents=True)
        md = RunMetadata.model_validate({
            "run_id": rid, "run_name": name, "run_index": 0,
            "dataset": dataset, "model_subfolder": "HDN", "status": status,
            "closed_cleanly": True, "created_at": "2026-10-01T00:00:00Z",
            "updated_at": "2026-10-01T00:00:00Z", "last_heartbeat_at": "2026-10-01T00:00:00Z",
            "ended_at": "2026-10-01T00:00:00Z",
            "path": folder.relative_to(paths.workspace_root()).as_posix(),
        })
        saved.append(DiscoveredRun(md, folder / ".lisai_run_meta.json", folder,
                                  dataset, "HDN", None, md.path))
    scans = []
    monkeypatch.setattr(jobs_module, "scan_runs", lambda **kwargs: (
        scans.append(True) or ScanResults(tuple(saved), ())))
    provider = LocalTrainingJobs(settings, session)
    page = TrainingJobsWidget(settings, session, provider=provider)
    assert page.job_list.count() == 3
    page.search_edit.setText("experiment")
    page.dataset_filter.setCurrentIndex(page.dataset_filter.findData("Gag"))
    page.status_filter.setCurrentIndex(page.status_filter.findData("failed"))
    assert len(scans) == 1
    assert page.job_list.count() == 1
    assert "experiment_failed" in page.job_list.item(0).text()
    assert "Failed" in page.job_list.item(0).text()
    session.plan = SimpleNamespace(dataset_name="Quick", experiment_name="HDN",
                                   config_path=Path("submitted.yml"), mode="train")
    session.has_started = True
    session.running = True
    session.workflow_origin = "quick"
    session.changed.emit()
    app.processEvents()
    assert page.job_list.count() == 2
    assert page.job_list.item(0).data(0x100) == "local"
    page.search_edit.clear()
    page.dataset_filter.setCurrentIndex(0)
    page.status_filter.setCurrentIndex(0)
    assert page.job_list.count() == 4
    page.close()
