"""Minimal, Qt-independent descriptions of local training jobs.

These value contracts do not schedule, poll, or execute work.  A future
lisai_runner adapter can publish the same snapshot without changing the GUI.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TrainingLaunchRequest:
    config_path: Path
    workspace_root: Path
    config_root: Path
    mode: str


@dataclass(frozen=True)
class JobSnapshot:
    job_id: str | None
    status: str  # idle, starting, running, stopping, completed, failed
    run_id: str | None
    run_dir: Path | None
    progress: float | None  # None: local process does not publish structured progress
    message: str




@dataclass(frozen=True)
class LocalTrainingJob:
    """Display-only local session or a real, checkpoint-bearing completed run.

    ``key='local'`` denotes the QProcess session, *not* a runner queue ID.
    Completed runs are discovered from the existing run catalog; neither type
    creates, modifies, or represents an entry in the runner's queue.
    """

    key: str
    label: str
    status: str
    dataset: str | None
    run_id: str | None
    run_dir: Path | None
    workflow: str | None = None
    mode: str | None = None
    config: str | None = None
    message: str = ""
    is_local: bool = False


class LocalTrainingJobs:
    """Read-only job discovery with explicit session stop/folder operations.

    The historical catalog is refreshed by the UI at entry/completion, never
    polled.  This adapter does not schedule or start jobs, and does not own a
    Qt signal subscription.  Future runner providers can implement its small
    ``jobs / select / selected_job / log / stop / open_run_folder`` interface.
    """

    def __init__(self, settings, session, *, run_catalog=None):
        from .catalogs import list_usable_training_runs

        self.settings = settings
        self.session = session
        self._run_catalog = run_catalog or list_usable_training_runs
        self._history: list[dict] = []
        self._selected = "local"
        self.catalog_error = ""

    def refresh(self):
        try:
            self._history = self._run_catalog(self.settings)
            self.catalog_error = ""
        except (OSError, ValueError, RuntimeError, ImportError) as exc:
            self._history = []
            self.catalog_error = f"Completed runs unavailable: {type(exc).__name__}: {exc}"
        return self.jobs()

    def jobs(self) -> tuple[LocalTrainingJob, ...]:
        records = []
        current_id = None
        if self.session.has_started:
            snap = self.session.snapshot()
            plan = self.session.plan
            current_id = snap.run_id
            origin = getattr(self.session, "workflow_origin", None)
            origin_label = {"quick": "Train and Restore", "benchmark": "Develop and Benchmark"}.get(
                origin, "Local training")
            dataset = getattr(plan, "dataset_name", None)
            experiment = getattr(plan, "experiment_name", None)
            records.append(LocalTrainingJob(
                key="local", label=experiment or origin_label, status=snap.status,
                dataset=dataset, run_id=snap.run_id, run_dir=snap.run_dir,
                workflow=origin_label, mode=getattr(plan, "mode", None),
                config=str(getattr(plan, "config_path", "")) or None,
                message=snap.message, is_local=True,
            ))
        for run in self._history:
            rid = str(run["run_id"])
            if rid == current_id:
                continue  # No duplicate entry when the local run completes.
            records.append(LocalTrainingJob(
                key=f"run:{rid}", label=str(run["name"]), status="completed",
                dataset=str(run["dataset"]), run_id=rid,
                run_dir=Path(run["run_dir"]), workflow="Saved training run",
                message="Completed run discovered in this workspace.",
            ))
        return tuple(records)

    def select(self, key: str):
        if key not in {record.key for record in self.jobs()}:
            raise KeyError(f"Job is not available: {key}")
        self._selected = key

    def selected_job(self) -> LocalTrainingJob | None:
        jobs = self.jobs()
        return next((item for item in jobs if item.key == self._selected),
                    jobs[0] if jobs else None)

    def log(self, job: LocalTrainingJob) -> str | None:
        if job.is_local:
            return self.session.log_text
        if job.run_dir is None:
            return None
        from lisai.infra.paths import Paths

        log_file = Paths(self.settings).log_file_path(run_dir=job.run_dir)
        if not log_file.is_file():
            return None
        # Read only a bounded tail of the actual training log; never invent one.
        with log_file.open("rb") as handle:
            handle.seek(0, 2)
            handle.seek(max(0, handle.tell() - 500_000))
            return handle.read().decode("utf-8", errors="replace")

    def stop(self, *, force=False):
        selected = self.selected_job()
        if selected is None or not selected.is_local or not self.session.is_active():
            raise RuntimeError("Only the active local training can be stopped.")
        if force and not self.session.stop_requested:
            raise RuntimeError("Request a graceful stop before Force stop.")
        self.session.request_stop(force=force)

    def open_run_folder(self, job: LocalTrainingJob) -> Path | None:
        return job.run_dir if job.run_dir is not None and job.run_dir.is_dir() else None


__all__ = ["TrainingLaunchRequest", "JobSnapshot", "LocalTrainingJob", "LocalTrainingJobs"]
