"""Persistent, **unregistered** collections of unprepared training images.

Quick snapshots have normal LISAI dataset paths, so ordinary training runs and
split manifests can live alongside them.  This module does not register a
dataset, launch training, create splits, or depend on Qt/ImProcess.
"""
from __future__ import annotations

import hashlib
import re
import shutil
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Sequence

import numpy as np
import yaml
import tifffile

from lisai.data.dataset_registry import load_dataset_registry
from lisai.data.import_training import (
    RecordingInput, _SAFE_NAME, _WINDOWS_RESERVED, _safe_filename,
    _validate_recordings, _write_recordings,
)
from lisai.infra.paths import Paths

from .datasets import TrainingRecording, training_recording_sources

if TYPE_CHECKING:
    from lisai.config.settings import Settings


_MANIFEST = "quick_import.yml"
_KIND = "lisai_quick_training_snapshot"
_VERSION = 1
_SHA256 = re.compile(r"^[a-f0-9]{64}$")


@dataclass(frozen=True)
class QuickTrainingSnapshot:
    name: str
    dataset_dir: Path
    input_dir: Path
    manifest_path: Path
    data_type: str
    data_format: str
    recording_paths: tuple[Path, ...]


def _safe_component(value: str, *, label: str) -> str:
    if (not isinstance(value, str) or not _SAFE_NAME.fullmatch(value)
            or value in {".", ".."} or value.endswith(".")
            or value.upper().split(".")[0] in _WINDOWS_RESERVED):
        raise ValueError(f"Unsafe {label}: {value!r}.")
    return value


def _registered_names(paths: Paths) -> set[str]:
    return {name.casefold() for name in load_dataset_registry(paths.dataset_registry_path())}


def _occupied_names(paths: Paths) -> set[str]:
    root = paths.training_datasets_root()
    directories = {p.name.casefold() for p in root.iterdir()} if root.is_dir() else set()
    return directories | _registered_names(paths)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_source_tiff_axes(
    records: Sequence[tuple[str, np.ndarray, Path | None]], data_format: str,
) -> None:
    """Reject explicitly incompatible TIFF axes without guessing Z or channels.

    Multi-page TIFFs may report QYX/IYX when their page axis is unlabeled.
    The explicitly chosen ``data_format=timelapse`` interprets those as TYX;
    explicitly annotated ZYX, CYX and color TIFFs are never silently treated
    as temporal recordings.
    """
    expected = "YX" if data_format == "single" else "TYX"
    accepted = {expected} | ({"QYX", "IYX"} if data_format == "timelapse" else set())
    for filename, _array, source_path in records:
        if source_path is None:
            continue
        with tifffile.TiffFile(source_path) as stream:
            if len(stream.series) != 1:
                raise ValueError(f"{filename}: expected one TIFF image series.")
            axes = str(stream.series[0].axes).upper()
            if axes not in accepted:
                raise ValueError(
                    f"{filename}: TIFF axes {axes!r} are incompatible with {expected}; "
                    "Z/channels/color axes are not treated as time."
                )


def _relative_subdir(path: Path, dataset_dir: Path) -> Path:
    try:
        rel = path.relative_to(dataset_dir)
    except ValueError as exc:
        raise ValueError("Configured dump directory must be inside the dataset.") from exc
    if not rel.parts or any(part in {".", ".."} for part in rel.parts):
        raise ValueError("Configured dump directory is not a safe dataset-relative folder.")
    return rel


def _new_name(paths: Paths) -> str:
    occupied = _occupied_names(paths)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
    for index in range(1, 10000):
        candidate = f"quick_{stamp}_{index:03d}"
        if candidate.casefold() not in occupied:
            return candidate
    raise FileExistsError("No available quick snapshot name for today.")


def _safe_relative(value: str, *, label: str) -> PurePosixPath:
    if not isinstance(value, str) or "\\" in value:
        raise ValueError(f"Unsafe {label}: {value!r}.")
    path = PurePosixPath(value)
    if (path.is_absolute() or not path.parts or any(part in {".", ".."} for part in path.parts)
            or path.as_posix() != value):
        raise ValueError(f"Unsafe {label}: {value!r}.")
    return path


def create_quick_training_snapshot(
    inputs: Sequence[RecordingInput | TrainingRecording], *, settings: Settings,
    name: str | None = None,
    data_type: str = "recon", data_format: str = "timelapse",
    source_label: str | None = None,
) -> QuickTrainingSnapshot:
    """Atomically publish copied TIFFs and a manifest without changing the registry.

    One input is one recording; the two-recording HDN requirement is validated
    by the later Train & Restore workflow, not this generic storage service.
    """
    paths = Paths(settings)
    data_type = _safe_component(data_type, label="data type")
    normalized = [training_recording_sources([item], [], data_format)[0]
                  if isinstance(item, TrainingRecording) else item for item in inputs]
    records, _total_frames = _validate_recordings(normalized, data_format)
    _validate_source_tiff_axes(records, data_format)
    if source_label is not None and not isinstance(source_label, str):
        raise TypeError("source_label must be a string or None.")
    name = _safe_component(name, label="snapshot name") if name is not None else _new_name(paths)
    dataset_dir = paths.dataset_dir(dataset_name=name, usage="training")
    input_relative = _relative_subdir(
        paths.dataset_dump_dir(dataset_name=name, data_type=data_type, usage="training"),
        dataset_dir,
    )
    input_rel_string = input_relative.as_posix()
    if name.casefold() in _occupied_names(paths):
        raise FileExistsError(f"Dataset or snapshot {name!r} already exists or is registered.")

    dataset_dir.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{name}.quick-", dir=dataset_dir.parent))
    try:
        _write_recordings(records, stage / input_relative,
                          axes="YX" if data_format == "single" else "TYX")
        recordings = []
        for filename, array, source_path in records:
            copied = stage / input_relative / filename
            item = {
                "name": filename,
                "relative_path": (input_relative / filename).as_posix(),
                "axes": "YX" if data_format == "single" else "TYX",
                "shape": list(array.shape),
                "dtype": str(array.dtype),
                "size_bytes": copied.stat().st_size,
                "sha256": _sha256(copied),
            }
            if source_path is not None:
                item["source_path"] = str(source_path)
            recordings.append(item)
        manifest = {
            "schema_version": _VERSION,
            "kind": _KIND,
            "name": name,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "purpose": "train_and_restore",
            "data_type": data_type,
            "data_format": data_format,
            "input_path": input_rel_string,
            "recordings": recordings,
        }
        if source_label:
            manifest["source_label"] = source_label
        temp_manifest = stage / ("." + _MANIFEST + ".tmp")
        temp_manifest.write_text(yaml.safe_dump(manifest, sort_keys=False, allow_unicode=True),
                                 encoding="utf-8")
        temp_manifest.replace(stage / _MANIFEST)
        # Repeat collision checks just before publishing.  Never create a
        # partial destination or touch an existing dataset/registry record.
        if name.casefold() in _occupied_names(paths) or dataset_dir.exists():
            raise FileExistsError(f"Dataset or snapshot {name!r} appeared during import.")
        stage.rename(dataset_dir)
    finally:
        if stage.exists():
            shutil.rmtree(stage)

    return QuickTrainingSnapshot(
        name=name, dataset_dir=dataset_dir,
        input_dir=dataset_dir / input_relative,
        manifest_path=dataset_dir / _MANIFEST,
        data_type=data_type, data_format=data_format,
        recording_paths=tuple(dataset_dir / input_relative / item["name"] for item in recordings),
    )


def load_quick_training_snapshot(settings: Settings, name: str) -> QuickTrainingSnapshot:
    """Load a snapshot by name; verify each copied TIFF's recorded hash.

    Never follow a manifest entry outside the dataset directory, and never
    substitute the original source file for missing snapshot data.
    """
    name = _safe_component(name, label="snapshot name")
    paths = Paths(settings)
    dataset_dir = paths.dataset_dir(dataset_name=name, usage="training")
    if not dataset_dir.is_dir() or dataset_dir.is_symlink():
        raise FileNotFoundError(f"Quick snapshot directory not found: {dataset_dir}")
    if name.casefold() in _registered_names(paths):
        raise ValueError(f"Snapshot {name!r} is also registered; ambiguous dataset identity.")
    manifest_path = dataset_dir / _MANIFEST
    if not manifest_path.is_file() or manifest_path.is_symlink():
        raise FileNotFoundError(f"Quick snapshot manifest not found: {manifest_path}")
    try:
        metadata = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"Invalid quick snapshot manifest for {name!r}: {exc}") from exc
    if (not isinstance(metadata, dict) or metadata.get("schema_version") != _VERSION
            or metadata.get("kind") != _KIND or metadata.get("name") != name):
        raise ValueError(f"Unsupported or inconsistent quick snapshot manifest: {manifest_path}")
    data_type = _safe_component(metadata.get("data_type"), label="data type")
    data_format = metadata.get("data_format")
    if data_format not in {"single", "timelapse"}:
        raise ValueError(f"Snapshot {name!r} has an invalid data format.")
    input_relative = _safe_relative(metadata.get("input_path"), label="input path")
    input_dir = dataset_dir.joinpath(*input_relative.parts)
    # Reject links at any intermediate level, not just at the leaf. Otherwise
    # a tampered manifest could cause us to verify data outside the snapshot.
    for index in range(1, len(input_relative.parts) + 1):
        directory = dataset_dir.joinpath(*input_relative.parts[:index])
        if directory.is_symlink():
            raise ValueError(f"Quick snapshot input path contains a symlink: {directory}")
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Quick snapshot input directory not found: {input_dir}")
    if not input_dir.resolve().is_relative_to(dataset_dir.resolve()):
        raise ValueError(f"Quick snapshot input path escapes the dataset: {input_dir}")
    entries = metadata.get("recordings")
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"Quick snapshot {name!r} has no recorded files.")
    expected_axes = "YX" if data_format == "single" else "TYX"
    copied_paths = []
    unique_names = set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError(f"Malformed recording in quick snapshot {name!r}.")
        filename = entry.get("name")
        if not isinstance(filename, str) or _safe_filename(filename) != filename:
            raise ValueError(f"Unsafe filename in quick snapshot {name!r}: {filename!r}.")
        if filename.casefold() in unique_names:
            raise ValueError(f"Duplicate recording name in quick snapshot {name!r}.")
        unique_names.add(filename.casefold())
        rel = _safe_relative(entry.get("relative_path"), label="recording path")
        if rel != input_relative / filename:
            raise ValueError(f"Recording {filename!r} is outside the snapshot input folder.")
        copied = dataset_dir.joinpath(*rel.parts)
        if copied.is_symlink() or not copied.is_file():
            raise FileNotFoundError(f"Quick snapshot recording missing or unsafe: {copied}")
        if not copied.resolve().is_relative_to(input_dir.resolve()):
            raise ValueError(f"Quick snapshot recording escapes its input folder: {copied}")
        shape = entry.get("shape")
        if (entry.get("axes") != expected_axes or not isinstance(shape, list)
                or len(shape) != len(expected_axes)
                or any(type(i) is not int or i <= 0 for i in shape)):
            raise ValueError(f"Recording {filename!r} has invalid axes or shape metadata.")
        try:
            dtype = np.dtype(entry.get("dtype"))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Recording {filename!r} has an invalid dtype.") from exc
        if dtype.kind not in "uif":
            raise ValueError(f"Recording {filename!r} has a non-image dtype.")
        expected_size = entry.get("size_bytes")
        if type(expected_size) is not int or expected_size < 1:
            raise ValueError(f"Recording {filename!r} has invalid size metadata.")
        expected_hash = entry.get("sha256")
        if not isinstance(expected_hash, str) or not _SHA256.fullmatch(expected_hash):
            raise ValueError(f"Recording {filename!r} has invalid SHA-256 metadata.")
        if copied.stat().st_size != expected_size or _sha256(copied) != expected_hash:
            raise ValueError(f"Quick snapshot recording changed since import: {copied}")
        copied_paths.append(copied)
    return QuickTrainingSnapshot(
        name=name, dataset_dir=dataset_dir, input_dir=input_dir,
        manifest_path=manifest_path, data_type=data_type,
        data_format=data_format, recording_paths=tuple(copied_paths),
    )


@dataclass(frozen=True)
class QuickSnapshotSummary:
    """Lightweight discovery metadata; not an integrity-verified snapshot.

    Use ``load_quick_training_snapshot`` before training or restoration.
    """
    name: str
    data_type: str
    data_format: str
    recording_count: int


def list_quick_snapshot_summaries(settings: Settings) -> list[QuickSnapshotSummary]:
    """List snapshot manifests without hashing entire microscopy recordings.

    This is only for catalog display. Real use always calls the integrity-
    checked loader. A malformed manifest is reported rather than trusted.
    """
    root = Paths(settings).training_datasets_root()
    if not root.is_dir():
        return []
    results = []
    for folder in sorted(root.iterdir(), key=lambda p: p.name.casefold()):
        manifest = folder / _MANIFEST
        if (not folder.is_dir() or folder.is_symlink() or folder.name.startswith('.')
                or not manifest.exists()):
            continue
        if manifest.is_symlink() or not manifest.is_file():
            raise ValueError(f"Unsafe quick snapshot manifest: {manifest}")
        try:
            body = yaml.safe_load(manifest.read_text(encoding='utf-8'))
        except (OSError, yaml.YAMLError) as exc:
            raise ValueError(f"Invalid quick snapshot manifest: {manifest}") from exc
        if (not isinstance(body, dict) or body.get('schema_version') != _VERSION
                or body.get('kind') != _KIND or body.get('name') != folder.name):
            raise ValueError(f"Invalid quick snapshot manifest identity: {manifest}")
        fmt = body.get('data_format')
        if fmt not in {'single', 'timelapse'} or not isinstance(body.get('recordings'), list):
            raise ValueError(f"Invalid quick snapshot format or recording index: {manifest}")
        results.append(QuickSnapshotSummary(
            _safe_component(folder.name, label='snapshot name'),
            _safe_component(body.get('data_type'), label='data type'),
            fmt, len(body['recordings']),
        ))
    return results


def list_quick_training_snapshots(settings: Settings) -> list[QuickTrainingSnapshot]:
    """Discover valid local snapshots; fail visibly for damaged manifests/data.

    Deep SHA-256 checks intentionally favor reproducibility over scan speed.
    This is not a second registry: only datasets with a quick-import manifest
    are discovered; malformed or modified snapshots are reported to the caller.
    """
    root = Paths(settings).training_datasets_root()
    if not root.is_dir():
        return []
    snapshots = []
    for candidate in sorted(root.iterdir(), key=lambda item: item.name.casefold()):
        if (candidate.is_dir() and not candidate.is_symlink()
                and not candidate.name.startswith(".")
                and (candidate / _MANIFEST).exists()):
            snapshots.append(load_quick_training_snapshot(settings, candidate.name))
    return snapshots


__all__ = [
    "QuickTrainingSnapshot", "QuickSnapshotSummary", "list_quick_snapshot_summaries",
    "create_quick_training_snapshot",
    "load_quick_training_snapshot", "list_quick_training_snapshots",
]
