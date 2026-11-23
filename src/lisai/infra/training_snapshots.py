"""Atomic, queue-compatible training YAML snapshots shared by GUI and runner.

This module intentionally knows nothing about validation, queue jobs, or Qt.
Queue submission and immediate training are different consumers of snapshots.
"""
from __future__ import annotations

import hashlib
import os
import re
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path

def default_training_queue_root(*, paths) -> Path:
    """Canonical queue location shared by runner and app submissions."""
    override = os.environ.get("LISAI_QUEUE_ROOT")
    if override:
        return Path(override).expanduser().resolve()
    return (paths.workspace_root() / ".lisai" / "queue").resolve()


SNAPSHOTS_DIRNAME = "submitted_configs"


@dataclass(frozen=True)
class TrainingConfigSnapshot:
    snapshot_id: str
    config_path: Path
    sha256: str
    source_config: Path | None


def write_training_config_snapshot(
    *, queue_root: str | Path,
    config_text: str | None = None,
    config_path: str | Path | None = None,
    stem: str | None = None,
) -> TrainingConfigSnapshot:
    """Freeze exactly one YAML source without changing it or creating a queue job.

    Publish is atomic and exclusive: the final path is invisible until its
    contents have been written and flushed. No existing submission is replaced.
    """
    if (config_text is None) == (config_path is None):
        raise ValueError("Provide exactly one of config_text and config_path.")
    source = None
    if config_path is not None:
        source = Path(config_path).expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(f"Training configuration not found: {source}")
        content = source.read_bytes()
    else:
        if not isinstance(config_text, str) or not config_text.strip():
            raise ValueError("Training YAML text cannot be empty.")
        content = config_text.encode("utf-8")
    root = Path(queue_root).expanduser().resolve() / SNAPSHOTS_DIRNAME
    root.mkdir(parents=True, exist_ok=True)
    raw_name = stem or (source.stem if source is not None else "training")
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_name.strip()).strip("._-") or "training"
    suffix = source.suffix if source is not None and source.suffix.lower() in {".yml", ".yaml"} else ".yml"
    checksum = hashlib.sha256(content).hexdigest()

    fd, temporary_name = tempfile.mkstemp(prefix=".training_", suffix=".tmp", dir=root)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        for _ in range(8):
            snapshot_id = uuid.uuid4().hex
            target = root / f"{safe_stem}_{snapshot_id}{suffix}"
            try:
                # Exclusive atomic publish on the same filesystem, including NTFS.
                os.link(temporary, target)
                try:
                    directory_fd = os.open(root, os.O_RDONLY)
                    try:
                        os.fsync(directory_fd)
                    finally:
                        os.close(directory_fd)
                except OSError:
                    pass  # Windows cannot fsync a directory handle.
                break
            except FileExistsError:
                continue
        else:
            raise FileExistsError("Could not allocate a unique submission snapshot.")
        return TrainingConfigSnapshot(snapshot_id, target.resolve(), checksum, source)
    finally:
        temporary.unlink(missing_ok=True)
