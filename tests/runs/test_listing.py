from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import re

import pytest

from lisai.runs.listing import (
    display_run_status,
    is_run_likely_active,
    is_run_likely_stale,
    render_runs_table,
)
from lisai.runs.scanner import DiscoveredRun
from lisai.runs.schema import RunMetadata


def _running_run(*, run_id: str, heartbeat: datetime, live_runtime_stats=None) -> DiscoveredRun:
    metadata = RunMetadata.model_validate(
        {
            "schema_version": 2,
            "run_id": run_id,
            "run_name": "demo",
            "run_index": 0,
            "dataset": "Gag",
            "model_subfolder": "HDN",
            "kept": True,
            "status": "running",
            "closed_cleanly": False,
            "created_at": "2026-03-20T10:00:00Z",
            "updated_at": "2026-03-20T10:00:00Z",
            "ended_at": None,
            "last_heartbeat_at": heartbeat,
            "last_epoch": 1,
            "max_epoch": 10,
            "best_val_loss": 0.1,
            "path": "datasets/Gag/models/HDN/demo_00",
            "group_path": None,
            "live_runtime_stats": live_runtime_stats,
        }
    )
    run_dir = Path("/tmp/Gag/demo_00")
    return DiscoveredRun(
        metadata=metadata,
        metadata_path=run_dir / ".lisai_run_meta.json",
        run_dir=run_dir,
        dataset="Gag",
        model_subfolder="HDN",
        group_path=None,
        path="datasets/Gag/models/HDN/demo_00",
        path_consistent=True,
        consistency_issues=(),
    )


def _table_value(table: str, column: str) -> str:
    lines = table.splitlines()
    headers = [part for part in re.split(r"\s{2,}", lines[0].strip()) if part]
    values = [part for part in re.split(r"\s{2,}", lines[2].strip()) if part]
    return values[headers.index(column)]


def test_listing_fallback_uses_config_timeout_when_live_stats_missing(monkeypatch):
    now = datetime(2026, 3, 20, 12, 0, tzinfo=timezone.utc)
    run = _running_run(
        run_id="01ARZ3NDEKTSV4RRFFQ69G5FAA",
        heartbeat=now - timedelta(minutes=10),
        live_runtime_stats=None,
    )


    assert is_run_likely_active(run, now=now, fallback_timeout=timedelta(minutes=10)) is False
    assert is_run_likely_stale(run, now=now, fallback_timeout=timedelta(minutes=10)) is True
    assert display_run_status(run, now=now, fallback_timeout=timedelta(minutes=10)) == "stale (x1)"


def test_listing_dynamic_timeout_uses_median_of_recent_window_with_floor():
    now = datetime(2026, 3, 20, 12, 0, tzinfo=timezone.utc)

    run_two_epochs = _running_run(
        run_id="01ARZ3NDEKTSV4RRFFQ69G5FAB",
        heartbeat=now - timedelta(seconds=165),
        live_runtime_stats={
            "last_epoch_duration_s": 200.0,
            "recent_epoch_durations_s": [100.0, 200.0],
        },
    )
    run_floor = _running_run(
        run_id="01ARZ3NDEKTSV4RRFFQ69G5FAC",
        heartbeat=now - timedelta(seconds=61),
        live_runtime_stats={
            "last_epoch_duration_s": 20.0,
            "recent_epoch_durations_s": [20.0],
        },
    )

    # median([100, 200]) = 150 -> threshold = 165 -> stale at boundary.
    assert display_run_status(run_two_epochs, now=now) == "stale (x1)"
    # threshold floor applies (max(60, 20 * 1.1) = 60) -> stale after 61s.
    assert display_run_status(run_floor, now=now) == "stale (x1)"


@pytest.mark.parametrize(
    ("delay_seconds", "expected"),
    [
        (600, "stale (x1)"),
        (3000, "stale (x5)"),
        (3001, "crash"),
    ],
)
def test_listing_stale_and_crash_labels_follow_multiplier_rule(monkeypatch, delay_seconds: int, expected: str):
    now = datetime(2026, 3, 20, 12, 0, tzinfo=timezone.utc)
    run = _running_run(
        run_id="01ARZ3NDEKTSV4RRFFQ69G5FAD",
        heartbeat=now - timedelta(seconds=delay_seconds),
        live_runtime_stats=None,
    )


    assert display_run_status(run, now=now, fallback_timeout=timedelta(minutes=10)) == expected


def test_render_runs_table_displays_eta_left_from_mean_recent_epoch_durations():
    now = datetime(2026, 3, 20, 12, 0, tzinfo=timezone.utc)
    run = _running_run(
        run_id="01ARZ3NDEKTSV4RRFFQ69G5FAE",
        heartbeat=now - timedelta(seconds=5),
        live_runtime_stats={
            "last_epoch_duration_s": 200.0,
            "recent_epoch_durations_s": [100.0, 200.0],
        },
    )
    # completed=2 (zero-based last_epoch=1), max=10 => remaining=8.
    # mean recent epoch duration=150s => eta=1200s=20m.
    table = render_runs_table([run], now=now)

    assert "eta_left" in table.splitlines()[0]
    assert _table_value(table, "eta_left") == "0d0h20m"
