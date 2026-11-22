"""Registered benchmark source recordings, distinct from prepared output streams.

A source entry records *where inputs are*, not that preprocessing has succeeded.
The registry remains the flat canonical LISAI dataset registry; this module
creates no alternate catalog or train/validation split format.
"""
from __future__ import annotations

import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Sequence

from lisai.data.dataset_registry import load_dataset_registry, save_dataset_registry
from lisai.data.import_training import RecordingInput, _validate_recordings, _write_recordings
from lisai.infra.paths import Paths

from .quick_snapshots import _safe_component, _validate_source_tiff_axes

if TYPE_CHECKING:
    from lisai.config.settings import Settings


@dataclass(frozen=True)
class RegisteredSource:
    dataset_name: str
    data_type: str
    data_format: str
    axes: str
    source_root: Path
    relative_root: str
    recording_paths: tuple[Path, ...]
    declared: bool = True

    @property
    def n_files(self) -> int:
        return len(self.recording_paths)


def _relative_subfolder(value: str) -> str:
    if not isinstance(value, str) or "\\" in value:
        raise ValueError("Source subfolder must be a relative POSIX path.")
    if not value:
        return ""
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in {".", ".."} for part in value.split("/")) or "//" in value:
        raise ValueError("Source subfolder cannot be absolute or contain '..'.")
    return path.as_posix()


def _source_path(paths: Paths, *, name: str, data_type: str, subfolder: str) -> tuple[Path, str]:
    dataset_dir = paths.dataset_dir(dataset_name=name, usage="training").resolve()
    source_root = paths.dataset_dump_dir(
        dataset_name=name, data_type=data_type, additional_subfolder=subfolder, usage="training"
    ).resolve()
    if not source_root.is_relative_to(dataset_dir):
        raise ValueError("Configured source folder escapes dataset root.")
    return source_root, source_root.relative_to(dataset_dir).as_posix()


def _inventory(folder: Path, data_format: str) -> tuple[Path, ...]:
    """Inspect image headers; never load full benchmark acquisitions to list them."""
    import tifffile

    allowed = {"YX"} if data_format == "single" else {"TYX", "QYX", "IYX"}
    if not folder.is_dir():
        raise FileNotFoundError(f"Dataset source directory missing: {folder}")
    if folder.is_symlink():
        raise ValueError(f"Symbolic-link source folder is not supported: {folder}")
    recordings = tuple(sorted(
        (path for path in folder.rglob("*") if path.is_file() and path.suffix.lower() in {".tif", ".tiff"}),
        key=lambda p: p.relative_to(folder).as_posix().casefold(),
    ))
    if not recordings:
        raise ValueError(f"No TIFF recordings in source directory: {folder}")
    for path in recordings:
        if path.is_symlink():
            raise ValueError(f"Symbolic-link source recordings are not supported: {path}")
        with tifffile.TiffFile(path) as stream:
            if len(stream.series) != 1:
                raise ValueError(f"{path.name}: expected one TIFF series.")
            series = stream.series[0]
            axes = str(series.axes).upper()
            if axes not in allowed:
                raise ValueError(
                    f"{path.name}: axes {axes!r} incompatible with data_format={data_format!r}; "
                    "Z, channel and color images cannot be used as time."
                )
            if not series.shape or any(dim <= 0 for dim in series.shape):
                raise ValueError(f"{path.name}: empty TIFF image.")
    return recordings


def list_registered_sources(settings: Settings, dataset_name: str) -> tuple[RegisteredSource, ...]:
    """Read both explicit source declarations and legacy dump folders; never mutate."""
    paths = Paths(settings)
    name = _safe_component(dataset_name, label="dataset name")
    info = load_dataset_registry(paths.dataset_registry_path()).get(name)
    if info is None:
        raise ValueError(f"Dataset {name!r} is not registered.")
    sources = info.get("sources", {})
    entries: list[RegisteredSource] = []
    if isinstance(sources, dict):
        for data_type, source in sorted(sources.items()):
            if not isinstance(source, dict):
                continue
            fmt = source.get("data_format", info.get("data_format"))
            root = source.get("root")
            if fmt not in {"single", "timelapse"} or not isinstance(root, str):
                continue
            base = paths.dataset_dir(dataset_name=name, usage="training").resolve()
            relative = PurePosixPath(root)
            if relative.is_absolute() or any(p in {"..", "."} for p in root.split("/")) or "\\" in root:
                continue
            path = (base / relative).resolve()
            if not path.is_relative_to(base):
                continue
            try:
                recordings = _inventory(path, fmt)
            except (FileNotFoundError, ValueError, OSError):
                recordings = ()
            entries.append(RegisteredSource(name, str(data_type), fmt,
                                            "YX" if fmt == "single" else "TYX",
                                            path, root, recordings))
    # Older registries may describe only processed outputs. Derive source folders
    # where they physically exist, without adding new registry metadata.
    declared_types = {entry.data_type for entry in entries}
    legacy_types = set(info.get("outputs", {})) | set(info.get("defaults", {}))
    for kind in sorted(legacy_types - declared_types):
        try:
            _safe_component(kind, label="data type")
            fmt = str(info.get("data_format") or "")
            source_format = "timelapse" if fmt in {"timelapse", "mltpl_snr"} else fmt
            if source_format not in {"single", "timelapse"}:
                continue
            root, relative = _source_path(paths, name=name, data_type=kind, subfolder="")
            files = _inventory(root, source_format)
        except (FileNotFoundError, ValueError, OSError):
            continue
        entries.append(RegisteredSource(name, kind, source_format,
                                        "YX" if source_format == "single" else "TYX",
                                        root, relative, files, declared=False))
    return tuple(entries)


def register_training_dataset_source(
    *, settings: Settings, dataset_name: str, data_type: str = "recon",
    data_format: str = "timelapse", inputs: Sequence[RecordingInput] | None = None,
    source_subfolder: str = "", description: str | None = None,
) -> RegisteredSource:
    """Register existing dataset source TIFFs, optionally importing copies first.

    Existing sources/outputs are never replaced. With ``inputs=None`` a folder
    already populated via the filesystem is registered in place. With inputs,
    copies are staged and published into a previously absent source directory.
    A failure never adds a registry source entry or leaves a partial import.
    """
    name = _safe_component(dataset_name, label="dataset name")
    kind = _safe_component(data_type, label="data type")
    if data_format not in {"single", "timelapse"}:
        raise ValueError("data_format must be 'single' or 'timelapse'.")
    subfolder = _relative_subfolder(source_subfolder)
    paths = Paths(settings)
    registry_path = paths.dataset_registry_path()
    registered = load_dataset_registry(registry_path)
    if name not in registered and any(key.casefold() == name.casefold() for key in registered):
        raise FileExistsError(f"A differently-cased dataset {name!r} is already registered.")
    current = registered.get(name, {})
    if current and (current.get("usage", "training") != "training"
                    or current.get("for_training", True) is False):
        raise ValueError("Cannot attach a training source to an evaluation-only dataset.")
    if current.get("sources", {}).get(kind) is not None:
        raise FileExistsError(f"Source {kind!r} already registered for {name!r}.")
    if inputs is not None and not inputs:
        raise ValueError("Supply recordings or omit inputs to register an existing source directory.")
    dataset_dir = paths.dataset_dir(dataset_name=name, usage="training").resolve()
    if (dataset_dir / "quick_import.yml").exists():
        raise ValueError("Quick snapshots require explicit promotion before dataset registration.")
    source_dir, relative_root = _source_path(paths, name=name, data_type=kind, subfolder=subfolder)
    stage: Path | None = None
    published = False
    try:
        if inputs is not None:
            if source_dir.exists():
                raise FileExistsError(f"Dataset source folder already exists: {source_dir}")
            records, _ = _validate_recordings(inputs, data_format)
            _validate_source_tiff_axes(records, data_format)
            source_dir.parent.mkdir(parents=True, exist_ok=True)
            stage = Path(tempfile.mkdtemp(prefix=".lisai-source-", dir=source_dir.parent))
            _write_recordings(records, stage / "recordings", axes="YX" if data_format == "single" else "TYX")
            (stage / "recordings").rename(source_dir)
            published = True
        recordings = _inventory(source_dir, data_format)
        # Load again to avoid silently stomping metadata changed during file copying.
        registered = load_dataset_registry(registry_path)
        entry = dict(registered.get(name, {}))
        if entry.get("sources", {}).get(kind) is not None:
            raise FileExistsError(f"Source {kind!r} was registered concurrently for {name!r}.")
        if entry and (entry.get("usage", "training") != "training"
                      or entry.get("for_training", True) is False):
            raise ValueError("The dataset is not registered for training.")
        entry.setdefault("usage", "training")
        entry.setdefault("for_training", True)
        entry.setdefault("data_format", data_format)
        if description is not None and not entry.get("description"):
            entry["description"] = description
        for section in ("defaults", "outputs", "size", "split", "structure"):
            entry.setdefault(section, {})
        entry.setdefault("sources", {})[kind] = {
            "root": relative_root, "data_format": data_format,
            "axes": "YX" if data_format == "single" else "TYX",
            "n_files": len(recordings),
        }
        registered[name] = entry
        save_dataset_registry(registered, registry_path)
    except Exception:
        if published:
            shutil.rmtree(source_dir)
        raise
    finally:
        if stage is not None and stage.exists():
            shutil.rmtree(stage)
    return RegisteredSource(name, kind, data_format,
                            "YX" if data_format == "single" else "TYX",
                            source_dir, relative_root, recordings)


__all__ = ["RegisteredSource", "register_training_dataset_source", "list_registered_sources"]
