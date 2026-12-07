"""Read-only training run metrics for Jobs viewers (no Qt or trainer imports).

Loss files are written incrementally by CheckpointManager.  The final line
may be temporarily incomplete while training is active; retain all preceding
complete rows and never infer data that were not recorded.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from math import isfinite
from pathlib import Path

from yaml import YAMLError

from lisai.infra.paths import Paths


@dataclass(frozen=True)
class TrainingCurves:
    epochs: tuple[float, ...]
    train_loss: tuple[float, ...]
    val_loss: tuple[float, ...]
    reconstruction_loss: tuple[float, ...] | None = None
    kl_loss: tuple[float, ...] | None = None
    beta_kl: float | None = None
    weighted_kl: tuple[float, ...] | None = None

    @property
    def has_hdn_components(self) -> bool:
        return self.reconstruction_loss is not None and self.kl_loss is not None


@dataclass(frozen=True)
class JobCurveArtifacts:
    curves: TrainingCurves | None
    message: str
    saved_plot: Path | None = None


def discover_active_run_dir(
    *, paths: Paths, dataset_name: str | None, experiment_name: str | None,
    models_subfolder: str | None, existing_run_ids=(), launched_at: datetime | None = None,
) -> Path | None:
    """Identify the one *new* run launched by a local session, if unambiguous.

    Fresh runs are numbered by the worker after Start, so TrainingSession does
    not initially know its run_dir.  Restrict discovery to that dataset/model/
    experiment directory and to new metadata rather than scanning the whole
    workspace or guessing the latest numbered folder.
    """
    if not dataset_name or not experiment_name:
        return None
    from lisai.runs.io import read_run_metadata
    try:
        example = paths.run_dir(dataset_name=dataset_name,
                                models_subfolder=models_subfolder or "HDN",
                                exp_name=experiment_name)
        root = example.parent
        if not root.is_dir():
            return None
        before = set(existing_run_ids)
        cutoff = launched_at.astimezone(timezone.utc) - timedelta(seconds=2) if launched_at else None
        matches = []
        for folder in root.iterdir():
            if not folder.is_dir() or not folder.name.startswith(experiment_name + "_"):
                continue
            suffix = folder.name[len(experiment_name) + 1:]
            if not suffix.isdigit():
                continue
            try:
                meta = read_run_metadata(folder)
            except (OSError, ValueError, TypeError):
                continue
            if meta.run_id in before or meta.dataset != dataset_name:
                continue
            if cutoff is not None and meta.created_at < cutoff:
                continue
            matches.append(folder)
        return matches[0] if len(matches) == 1 else None
    except (OSError, ValueError, TypeError):
        return None


def _loss_columns(header: str, width: int) -> tuple[int, int, int, int | None, int | None] | None:
    tokens = [word.strip().lower() for word in header.split()]
    names = {token: i for i, token in enumerate(tokens)}
    primary = (names.get("epoch"), names.get("train_loss"), names.get("val_loss"))
    if all(index is not None for index in primary):
        rec = names.get("recons_loss")
        kl = names.get("kl_loss")
        # A single component is not sufficient to draw an HDN decomposition.
        if rec is None or kl is None:
            rec = kl = None
        return (primary[0], primary[1], primary[2], rec, kl)
    # Older LISAI loss files use the same positional convention, even if the
    # column labels differ.  Do not interpret arbitrary extra columns as KL.
    if width < 3:
        return None
    is_legacy_hdn = width >= 5 and (not tokens or
                                      any("recons" in name for name in tokens) and
                                      any(name.startswith("kl") for name in tokens))
    return (0, 1, 2, 3 if is_legacy_hdn else None, 4 if is_legacy_hdn else None)


def _read_rows(path: Path, *, running: bool) -> tuple[tuple[str, ...], list[tuple[float, ...]]]:
    # Read a snapshot of the file; never retain a handle across refreshes.
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
    if not lines:
        return (), []
    header = ""
    first = lines[0].strip().split()
    try:
        float(first[0])
    except (ValueError, IndexError):
        header = lines[0].strip()
        lines = lines[1:]

    parsed = []
    width = len(header.split()) if header else None
    for index, line in enumerate(lines):
        # During a live append, a line without its newline is not published yet.
        if running and index == len(lines) - 1 and not line.endswith(("\n", "\r")):
            break
        words = line.split()
        if not words:
            continue
        if width is None:
            width = len(words)
        if len(words) != width:
            # Skip malformed/partial rows.  Do not block the history on them.
            continue
        try:
            values = tuple(float(word) for word in words)
        except ValueError:
            continue
        if not all(isfinite(value) for value in values):
            continue
        parsed.append(values)
    return tuple(header.split()), parsed


def _beta_kl(path: Path) -> float | None:
    if not path.is_file():
        return None
    try:
        from lisai.config.io.yaml import load_yaml
        config = load_yaml(path)
        task = (config.get("experiment") or {}).get("task")
        if not isinstance(task, dict):
            return None
        beta = task.get("betaKL")
        if isinstance(beta, bool) or not isinstance(beta, (int, float)):
            return None
        beta = float(beta)
        if not isfinite(beta) or beta < 0:
            return None
        return beta
    except (OSError, ValueError, TypeError, AttributeError, YAMLError):
        return None


def read_job_curves(
    *, run_dir: str | Path | None, paths: Paths, running: bool = False,
) -> JobCurveArtifacts:
    """Load the saved loss metrics; tolerate a writer's incomplete last row.

    `running` affects only whether an unterminated final line is trusted.
    The run's saved config is authoritative for the fixed HDN betaKL.
    """
    if run_dir is None:
        return JobCurveArtifacts(None, "Run folder is not available yet.")
    root = Path(run_dir)
    loss_file = paths.loss_file_path(run_dir=root)
    plot = paths.loss_plot_path(run_dir=root)
    fallback = plot if plot.is_file() else None
    if not loss_file.is_file():
        return JobCurveArtifacts(None, "No recorded loss data for this run yet.", fallback)
    try:
        headers, rows = _read_rows(loss_file, running=running)
    except OSError as exc:
        return JobCurveArtifacts(None, f"Cannot read loss data: {exc}", fallback)
    if not rows:
        return JobCurveArtifacts(None, "No complete training epochs recorded yet.", fallback)
    indices = _loss_columns(" ".join(headers), len(rows[0]))
    if indices is None or any(index >= len(rows[0]) for index in indices if index is not None):
        return JobCurveArtifacts(None, "Loss file does not contain epoch/train/validation columns.", fallback)
    epoch, train, val, rec, kl = indices
    # Float conversion here is already vetted by _read_rows.  Other columns
    # may exist, but the viewer displays only columns with known semantics.
    def column(index: int) -> tuple[float, ...]:
        return tuple(row[index] for row in rows if len(row) > index)
    epochs = column(epoch)
    train_loss = column(train)
    val_loss = column(val)
    if len(epochs) != len(train_loss) or len(epochs) != len(val_loss):
        return JobCurveArtifacts(None, "Loss file columns are inconsistent.", fallback)
    recons = column(rec) if rec is not None else None
    kl_values = column(kl) if kl is not None else None
    beta = _beta_kl(paths.cfg_train_path(run_dir=root)) if recons is not None else None
    weighted = tuple(beta * value for value in kl_values) if beta is not None and kl_values is not None else None
    curves = TrainingCurves(epochs, train_loss, val_loss, recons, kl_values, beta, weighted)
    return JobCurveArtifacts(curves, "" if beta is not None or recons is None else
                             "Saved betaKL unavailable; weighted KL is not shown.", fallback)


__all__ = ["TrainingCurves", "JobCurveArtifacts", "read_job_curves", "discover_active_run_dir"]
