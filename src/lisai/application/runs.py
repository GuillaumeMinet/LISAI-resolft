"""Public, Qt-independent query interface for LISAI training-run history.

The CLI and this API share the existing scanner, filters and heartbeat status
classification.  This API does not resolve/load checkpoints, schedule jobs or
include imported external runs.  A scan may be reused when filtering a GUI list.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from lisai.infra.paths import Paths
from lisai.runs.listing import active_heartbeat_timeout, display_run_status, filter_runs
from lisai.runs.scanner import InvalidRunMetadata, ScanResults, scan_runs


@dataclass(frozen=True)
class RunFilters:
    """Run history filters; ``status`` matches stored metadata (as in the CLI).

    ``text`` is a case-insensitive substring of the run/experiment name, run
    directory name or run ID. ``recent`` limits the *filtered* newest-first
    results; ``None`` means all.  Dataset/subfolder/status are exact matches.
    """

    text: str | None = None
    dataset: str | None = None
    status: str | None = None
    model_subfolder: str | None = None
    kept: bool | None = None
    recent: int | None = None
    run_id: str | None = None
    run_dir_name: str | None = None
    exp_name: str | None = None

    def __post_init__(self):
        if self.recent is not None and (isinstance(self.recent, bool) or
                                        not isinstance(self.recent, int) or self.recent < 0):
            raise ValueError("recent must be a nonnegative integer or None")


@dataclass(frozen=True)
class RunSummary:
    """Metadata-backed training run; paths are discovered, not guessed.

    ``has_checkpoint`` only checks for a known checkpoint *filename*, not
    whether the checkpoint is loadable.  Consumers must still validate any
    checkpoint-dependent operation independently.
    """

    run_id: str
    name: str
    run_dir: Path
    dataset: str
    model_subfolder: str
    status: str
    display_status: str
    created_at: datetime
    last_seen: datetime
    ended_at: datetime | None
    kept: bool
    has_checkpoint: bool
    path_consistent: bool
    consistency_issues: tuple[str, ...]
    failure_reason: str | None
    last_epoch: int | None
    max_epoch: int | None


@dataclass(frozen=True)
class RunQueryResult:
    """Filtered run summaries plus scan diagnostics and available datasets."""

    runs: tuple[RunSummary, ...]
    invalid: tuple[InvalidRunMetadata, ...]
    datasets: tuple[str, ...]
    total: int


def _checkpoint_present(run_dir: Path, paths: Paths) -> bool:
    directory = paths.checkpoints_dir(run_dir=run_dir)
    try:
        for selector in ("best", "last"):
            for method in ("state_dict", "full_model"):
                if paths.checkpoint_path(run_dir=run_dir, load_method=method,
                                         best_or_last=selector).is_file():
                    return True
        # The loader also accepts best-epoch checkpoints.
        return any(p.is_file() for pat in ("model_epoch_*_state_dict.pt", "model_epoch_*.pt")
                   for p in directory.glob(pat))
    except OSError:
        return False


def list_runs(settings, *, filters: RunFilters | None = None,
              scan: ScanResults | None = None,
              now: datetime | None = None) -> RunQueryResult:
    """Discover/filter local LISAI training runs without loading models.

    ``scan`` can be a previously returned ``lisai.runs.scan_runs`` result.
    Passing it avoids filesystem-wide re-scans on GUI filter changes.  Call
    again without it to refresh. No metadata or queue entries are modified.
    """
    chosen = filters if filters is not None else RunFilters()
    paths = Paths(settings)
    discovered = scan if scan is not None else scan_runs(paths=paths)
    matches = filter_runs(
        discovered.runs, run_id=chosen.run_id, run_dir_name=chosen.run_dir_name,
        exp_name=chosen.exp_name, dataset=chosen.dataset,
        model_subfolder=chosen.model_subfolder, status=chosen.status, kept=chosen.kept,
    )
    if chosen.text and chosen.text.strip():
        needle = chosen.text.strip().casefold()
        matches = [run for run in matches if any(
            needle in text.casefold() for text in (
                run.metadata.run_name, run.run_dir.name, run.metadata.run_id,
            )
        )]
    # scan_runs is already newest-first; retaining the order also agrees with the CLI.
    if chosen.recent is not None:
        matches = matches[:chosen.recent]
    fallback = active_heartbeat_timeout(paths=paths)
    runs = tuple(RunSummary(
        run_id=run.metadata.run_id, name=run.metadata.run_name, run_dir=run.run_dir,
        dataset=run.dataset, model_subfolder=run.model_subfolder,
        status=run.metadata.status,
        display_status=display_run_status(run, now=now, fallback_timeout=fallback),
        created_at=run.metadata.created_at, last_seen=run.last_seen,
        ended_at=run.metadata.ended_at, kept=run.metadata.kept,
        has_checkpoint=_checkpoint_present(run.run_dir, paths),
        path_consistent=run.path_consistent, consistency_issues=run.consistency_issues,
        failure_reason=run.metadata.failure_reason,
        last_epoch=run.metadata.last_epoch, max_epoch=run.metadata.max_epoch,
    ) for run in matches)
    return RunQueryResult(
        runs=runs, invalid=discovered.invalid,
        datasets=tuple(sorted({run.dataset for run in discovered.runs}, key=str.casefold)),
        total=len(discovered.runs),
    )


__all__ = ["RunFilters", "RunQueryResult", "RunSummary", "list_runs"]
