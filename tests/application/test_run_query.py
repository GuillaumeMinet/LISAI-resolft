"""Public, Qt-free training-run query: filters, diagnostics, and filesystem safety."""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

from lisai.application.runs import RunFilters, list_runs
from lisai.infra.paths import Paths
from lisai.runs.io import write_run_metadata_atomic
from lisai.runs.scanner import scan_runs
from lisai.runs.schema import RunMetadata


def _saved_run(settings, dataset, name, status, run_id, *, kept=False, heartbeat=None):
    paths = Paths(settings)
    root = paths.training_datasets_root()
    folder = root / dataset / paths.run_container_dirname() / "HDN" / name
    folder.mkdir(parents=True, exist_ok=True)
    metadata = RunMetadata.model_validate({
        "schema_version": 2, "run_id": run_id, "run_name": name, "run_index": 0,
        "dataset": dataset, "model_subfolder": "HDN", "kept": kept,
        "status": status, "closed_cleanly": status != "running",
        "created_at": "2026-03-20T10:14:00Z", "updated_at": "2026-03-20T10:15:00Z",
        "ended_at": None if status == "running" else "2026-03-20T10:20:00Z",
        "last_heartbeat_at": heartbeat or "2026-03-20T10:15:00Z",
        "path": (folder.relative_to(paths.workspace_root())).as_posix(),
    })
    write_run_metadata_atomic(folder, metadata)
    return folder


def test_query_includes_failed_and_stopped_without_checkpoints(settings):
    done = _saved_run(settings, "Actin", "HDN_complete_00", "completed",
                      "01ARZ3NDEKTSV4RRFFQ69G5FA0", kept=True)
    _saved_run(settings, "Actin", "HDN_failed_00", "failed", "01ARZ3NDEKTSV4RRFFQ69G5FA1")
    _saved_run(settings, "Gag", "HDN_stop_00", "stopped", "01ARZ3NDEKTSV4RRFFQ69G5FA2")
    paths = Paths(settings)
    ckpt = paths.checkpoint_path(run_dir=done, load_method="state_dict", best_or_last="best")
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    ckpt.write_bytes(b"not a model (existence only)")
    result = list_runs(settings)
    assert result.total == 3
    assert result.datasets == ("Actin", "Gag")
    assert {r.status for r in result.runs} == {"completed", "failed", "stopped"}
    assert all(r.run_dir.is_dir() and r.path_consistent for r in result.runs)
    assert {r.status: r.has_checkpoint for r in result.runs} == {
        "completed": True, "failed": False, "stopped": False,
    }
    assert not list_runs(settings, filters=RunFilters(status="failed")).runs[0].has_checkpoint
    assert len(list_runs(settings, filters=RunFilters(kept=True)).runs) == 1
    assert len(list_runs(settings, filters=RunFilters(dataset="Actin")).runs) == 2
    assert len(list_runs(settings, filters=RunFilters(model_subfolder="HDN")).runs) == 3


def test_cached_scan_and_text_search_are_nonmutating(settings, monkeypatch):
    _saved_run(settings, "Actin", "Alpha_00", "completed", "01ARZ3NDEKTSV4RRFFQ69G5FA0")
    _saved_run(settings, "Gag", "Beta_00", "failed", "01ARZ3NDEKTSV4RRFFQ69G5FA1")
    paths = Paths(settings)
    scan = scan_runs(paths=paths)
    monkeypatch.setattr("lisai.application.runs.scan_runs", lambda **kwargs: pytest.fail("rescanned"))
    result = list_runs(settings, scan=scan, filters=RunFilters(text="alpha"))
    assert len(result.runs) == 1 and result.runs[0].name == "Alpha_00"
    assert len(list_runs(settings, scan=scan, filters=RunFilters(text="5FA1")).runs) == 1
    assert len(list_runs(settings, scan=scan, filters=RunFilters(recent=0)).runs) == 0
    assert len(list_runs(settings, scan=scan, filters=RunFilters(recent=1)).runs) == 1
    assert len(list_runs(settings, scan=scan, filters=RunFilters(exp_name="beta")).runs) == 1
    assert result.total == 2 and result.datasets == ("Actin", "Gag")


def test_invalid_metadata_and_inconsistent_paths_are_reported(settings):
    folder = _saved_run(settings, "Actin", "Run_00", "failed", "01ARZ3NDEKTSV4RRFFQ69G5FA0")
    from lisai.runs.io import read_run_metadata
    meta = read_run_metadata(folder)
    updated = meta.model_copy(update={"path": "inconsistent/old_folder"})
    write_run_metadata_atomic(folder, updated)
    invalid = folder.parent / "broken" / ".lisai_run_meta.json"
    invalid.parent.mkdir(parents=True)
    invalid.write_text("{broken", encoding="utf8")
    result = list_runs(settings)
    assert len(result.invalid) == 1 and result.invalid[0].kind == "json_parse_error"
    assert result.runs[0].path_consistent is False
    assert any("path_mismatch" in issue for issue in result.runs[0].consistency_issues)


def test_stale_running_is_display_only(settings):
    _saved_run(settings, "Gag", "Running_00", "running", "01ARZ3NDEKTSV4RRFFQ69G5FA0")
    result = list_runs(settings, now=datetime(2026, 3, 20, 12, tzinfo=timezone.utc))
    assert result.runs[0].status == "running"
    assert result.runs[0].display_status.startswith(("stale", "crash"))
    assert len(list_runs(settings, filters=RunFilters(status="running")).runs) == 1


@pytest.mark.parametrize("bad", [-1, 1.2, True, "1"])
def test_recent_limit_rejects_invalid_values(bad):
    with pytest.raises(ValueError, match="recent"):
        RunFilters(recent=bad)


def test_query_import_does_not_require_qt():
    import os
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    env = dict(os.environ, PYTHONPATH=str(root / "src"))
    run = subprocess.run(
        [sys.executable, "-c", "import sys; import lisai.application.runs; "
         "assert 'qtpy' not in sys.modules; assert 'PySide6' not in sys.modules"],
        env=env, capture_output=True, text=True, check=False,
    )
    assert run.returncode == 0, run.stderr
