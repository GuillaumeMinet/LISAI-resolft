"""Validated training submission snapshots, independent of execution and Qt.

A submission is frozen YAML, NOT a lisai_runner queue record. Immediate Qt
workers and future queued workers can consume the same immutable-by-contract
configuration path without changing a reusable YAML in the user's workspace.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from lisai.infra.paths import Paths
from lisai.infra.training_snapshots import (
    write_training_config_snapshot, default_training_queue_root,
)

from .config_editor import validate_training_yaml_text
from .training import SavedTrainingPlan, _plan_from_resolved_training_config


@dataclass(frozen=True)
class TrainingSubmission:
    submission_id: str
    config_path: Path
    config_sha256: str
    workspace_root: Path
    config_root: Path
    source_config: Path | None
    metadata_path: Path
    plan: SavedTrainingPlan


def _metadata_atomic(path: Path, payload: dict) -> None:
    data = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    fd, temp = tempfile.mkstemp(prefix=".submission_", suffix=".tmp", dir=path.parent)
    tmp = Path(temp)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(tmp, path)  # Never replace metadata for another submission.
    finally:
        tmp.unlink(missing_ok=True)


def prepare_training_submission(
    *, settings, config_text: str | None = None,
    config_path: str | Path | None = None,
    source_config: str | Path | None = None,
) -> TrainingSubmission:
    """Validate and freeze in-memory or file-backed YAML; never enqueue or run.

    Source provenance is informational. The snapshot is the authoritative
    submitted config, and a later execution must revalidate external resources.
    """
    if (config_text is None) == (config_path is None):
        raise ValueError("Provide exactly one of config_text and config_path.")
    source = Path(config_path).expanduser().resolve() if config_path is not None else None
    if source is not None:
        if not source.is_file():
            raise FileNotFoundError(f"Training config does not exist: {source}")
        content = source.read_text(encoding="utf-8")
    else:
        if not isinstance(config_text, str):
            raise ValueError("Training YAML must be text.")
        content = config_text
    origin = (Path(source_config).expanduser().resolve() if source_config is not None
              else source)
    if origin is not None and not origin.is_file():
        raise FileNotFoundError(f"Training source provenance file does not exist: {origin}")

    # Complete preflight before creating submission files or queue directories.
    resolved = validate_training_yaml_text(content, settings)
    workspace = Path(settings.WORKSPACE_ROOT).resolve()
    config_root = Path(settings.CONFIGS_ROOT).resolve()
    _plan_from_resolved_training_config(
        resolved, settings=settings, config_path=config_root / "_submission_preflight.yml"
    )
    queue_root = default_training_queue_root(paths=Paths(settings))
    snapshot = write_training_config_snapshot(
        queue_root=queue_root,
        config_path=source if source is not None else None,
        config_text=content if source is None else None,
        stem=origin.stem if origin is not None else "training",
    )
    metadata = snapshot.config_path.with_suffix(snapshot.config_path.suffix + ".submission.json")
    try:
        plan = _plan_from_resolved_training_config(
            resolved, settings=settings, config_path=snapshot.config_path
        )
        _metadata_atomic(metadata, {
            "version": 1,
            "submission_id": snapshot.snapshot_id,
            "config": str(snapshot.config_path),
            "sha256": snapshot.sha256,
            "source_config": str(origin) if origin is not None else None,
            "workspace_root": str(workspace),
            "config_root": str(config_root),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "execution": "unassigned",  # No queue record; no process was launched.
        })
    except BaseException:
        metadata.unlink(missing_ok=True)
        snapshot.config_path.unlink(missing_ok=True)
        raise
    return TrainingSubmission(
        snapshot.snapshot_id, snapshot.config_path, snapshot.sha256,
        workspace, config_root, origin, metadata, plan,
    )


def validate_training_submission(submission: TrainingSubmission, *, settings) -> SavedTrainingPlan:
    """Recheck snapshot integrity, workspace binding, and runtime preflight."""
    if (Path(settings.WORKSPACE_ROOT).resolve() != submission.workspace_root
            or Path(settings.CONFIGS_ROOT).resolve() != submission.config_root):
        raise ValueError("Submission belongs to a different workspace or configuration root.")
    path = submission.config_path.resolve()
    snapshot_root = (default_training_queue_root(paths=Paths(settings)) / "submitted_configs").resolve()
    if not path.is_relative_to(snapshot_root) or not path.is_file() or path.is_symlink():
        raise ValueError("Submission snapshot is missing or outside the current submission store.")
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != submission.config_sha256:
        raise RuntimeError("Submitted training configuration has changed since submission.")
    resolved = validate_training_yaml_text(content.decode("utf-8"), settings)
    return _plan_from_resolved_training_config(resolved, settings=settings, config_path=path)


__all__ = ["TrainingSubmission", "prepare_training_submission",
           "validate_training_submission", "load_training_submission"]


def load_training_submission(config_path: str | Path, *, settings) -> TrainingSubmission:
    """Reopen an existing snapshot for eventual queue adoption or inspection.

    A snapshot is never implicitly enqueued. All references are revalidated
    against its metadata, workspace and current contents.
    """
    path = Path(config_path).expanduser().resolve()
    root = (default_training_queue_root(paths=Paths(settings)) / "submitted_configs").resolve()
    if not path.is_relative_to(root) or path.is_symlink() or not path.is_file():
        raise ValueError("Snapshot must exist inside the current submission store.")
    metadata = path.with_suffix(path.suffix + ".submission.json")
    try:
        body = json.loads(metadata.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        raise ValueError(f"Submission provenance metadata is missing or invalid: {metadata}") from exc
    workspace = Path(settings.WORKSPACE_ROOT).resolve()
    config_root = Path(settings.CONFIGS_ROOT).resolve()
    if (body.get("version") != 1 or body.get("config") != str(path)
            or body.get("workspace_root") != str(workspace)
            or body.get("config_root") != str(config_root)):
        raise ValueError("Submission metadata does not match the current workspace or snapshot.")
    source = Path(body["source_config"]) if body.get("source_config") else None
    # The source may have moved after submission; the frozen YAML is authoritative.
    text = path.read_text(encoding="utf-8")
    resolved = validate_training_yaml_text(text, settings)
    plan = _plan_from_resolved_training_config(resolved, settings=settings, config_path=path)
    submission = TrainingSubmission(body["submission_id"], path, body["sha256"],
                                    workspace, config_root, source, metadata, plan)
    validate_training_submission(submission, settings=settings)
    return submission
