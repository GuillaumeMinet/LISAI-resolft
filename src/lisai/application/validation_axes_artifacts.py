"""Lazy, axis-aware reader for Jobs validation TIFFs (no Qt dependency).

A TIFF page is a YX image. T is a *training snapshot* index, Z a volume
slice, C an input context/channel index. Older ImageJ TIFFs sometimes used T
for Z or context; use saved run configuration to disambiguate those files.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import yaml
from tifffile import TiffFile


class AmbiguousValidationAxes(ValueError):
    """An old TIFF has an axis that cannot be safely interpreted."""


@dataclass(frozen=True)
class PlaneFile:
    path: Path
    axes: str
    shape: tuple[int, ...]

    @property
    def size(self) -> dict[str, int]:
        return dict(zip(self.axes, self.shape))


@dataclass(frozen=True)
class ValidationPatch:
    number: int  # Original patch number, 0-based in its filenames.
    input: PlaneFile
    prediction: PlaneFile
    groundtruth: PlaneFile | None
    epochs: tuple[int | None, ...]
    plane_kind: str | None  # 'Z', 'context', 'channel', or None.
    plane_count: int

    @property
    def snapshot_count(self) -> int:
        return self.prediction.size.get("T", 1)


def discover_patch_numbers(folder: Path) -> tuple[int, ...]:
    """Discover existing patch pairs without opening any TIFF files."""
    folder = Path(folder)
    if not folder.is_dir():
        return ()
    numbers = []
    for path in folder.glob("patch*_prediction.tiff"):
        try:
            index = int(path.name[len("patch"):-len("_prediction.tiff")])
        except ValueError:
            continue
        if (folder / f"patch{index:02d}_input.tiff").is_file():
            numbers.append(index)
    return tuple(sorted(set(numbers)))


def _tiff_shape(path: Path) -> tuple[str, tuple[int, ...]]:
    # Metadata inspection does not decode image pixels or hold an open TIFF.
    with TiffFile(path) as tif:
        series = tif.series[0]
        return str(series.axes), tuple(int(v) for v in series.shape)


def _run_hints(run_dir: Path, config_path: Path | None = None) -> tuple[bool, bool]:
    """Return (volumetric, temporal-context) from the effective saved config."""
    path = Path(config_path) if config_path is not None else Path(run_dir) / "config_train.yaml"
    if not path.is_file():
        return False, False
    try:
        cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        model = cfg.get("model") or {}
        exp = cfg.get("experiment") or {}
        data = cfg.get("data") or {}
        task = exp.get("task") or {}
        tprm = data.get("timelapse_prm") or {}
        context = tprm.get("context_length")
        return (model.get("architecture") == "unet3d",
                task.get("name") == "upsamp_multiframes" or
                (context is not None and int(context) > 1))
    except (OSError, ValueError, TypeError, yaml.YAMLError, AttributeError):
        return False, False


def _epoch_sidecar(folder: Path, number: int) -> dict:
    path = folder / f"patch{number:02d}_prediction_epochs.json"
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else {}
    except (OSError, ValueError):
        return {}


def _as_plane(path: Path, axes: str, shape: tuple[int, ...]) -> PlaneFile:
    if len(axes) != len(shape) or not axes.endswith("YX") or any(
            a not in "TCZYX" for a in axes) or len(set(axes)) != len(axes):
        raise ValueError(f"Unsupported TIFF axes {axes} / {shape} in {path.name}")
    return PlaneFile(path, axes, shape)


def inspect_patch(folder: Path, number: int, *, run_dir: Path,
                  config_path: Path | None = None) -> ValidationPatch:
    folder = Path(folder)
    prefix = f"patch{number:02d}"
    paths = {role: folder / f"{prefix}_{suffix}.tiff" for role, suffix in (
        ("input", "input"), ("prediction", "prediction"),
        ("groundtruth", "groundtruth"))}
    if not paths["input"].is_file() or not paths["prediction"].is_file():
        raise FileNotFoundError(f"Missing input or prediction for {prefix}")
    meta = _epoch_sidecar(folder, number)
    supplied_axes = meta.get("axes") if isinstance(meta.get("axes"), dict) else {}
    supplied_shapes = meta.get("shapes") if isinstance(meta.get("shapes"), dict) else {}
    volumetric, temporal = _run_hints(run_dir, config_path)
    files: dict[str, PlaneFile] = {}
    for role, path in paths.items():
        if not path.is_file():
            continue
        real_axes, real_shape = _tiff_shape(path)
        axes = supplied_axes.get(role)
        shape = supplied_shapes.get(role)
        if isinstance(axes, str) and isinstance(shape, list) and all(
                isinstance(v, int) and v > 0 for v in shape):
            # TIFF ImageJ may squeeze a singleton leading T, but page count is
            # checked during read, not by guessing from TIFF series.axes.
            files[role] = _as_plane(path, axes, tuple(shape))
            continue

        # Legacy validation callback mislabeled both Z and input context as T.
        if volumetric:
            if role == "prediction" and real_axes == "TYX":
                real_axes = "ZYX"
            elif role in {"input", "groundtruth"} and real_axes == "TYX":
                real_axes = "ZYX"
        elif temporal and role == "input" and real_axes == "TYX":
            real_axes = "CYX"
        elif role == "input" and real_axes == "TYX":
            raise AmbiguousValidationAxes(
                f"{path.name} uses legacy TYX axes for a possible temporal context or volume. "
                "The saved run configuration is needed to interpret it safely.")
        # Volumes with >1 snapshot are already TZYX in legacy files.
        if role == "prediction" and real_axes == "YX":
            real_axes, real_shape = "TYX", (1, *real_shape)
        elif role == "prediction" and real_axes == "ZYX":
            real_axes, real_shape = "TZYX", (1, *real_shape)
        files[role] = _as_plane(path, real_axes, real_shape)

    prediction = files["prediction"]
    count = prediction.size.get("T", 1)
    saved_epochs = meta.get("epochs", [])
    if not isinstance(saved_epochs, list):
        saved_epochs = []
    epochs: tuple[int | None, ...] = tuple(
        saved_epochs[i] if i < len(saved_epochs) and type(saved_epochs[i]) is int else None
        for i in range(count))

    inp = files["input"]
    gt = files.get("groundtruth")
    max_z = max(f.size.get("Z", 1) for f in files.values())
    if max_z > 1:
        plane_kind, plane_count = "Z", max_z
    elif inp.size.get("C", 1) > 1 and prediction.size.get("C", 1) == 1:
        plane_kind, plane_count = ("context" if temporal else "channel"), inp.size["C"]
    elif prediction.size.get("C", 1) > 1:
        plane_kind, plane_count = "channel", prediction.size["C"]
    else:
        plane_kind, plane_count = None, 1
    return ValidationPatch(number, inp, prediction, gt, epochs, plane_kind, plane_count)


def read_plane(file: PlaneFile, *, snapshot: int = 0, plane: int = 0,
               plane_kind: str | None = None) -> np.ndarray:
    """Decode only one YX TIFF page, even from a large TZYX stack."""
    size = file.size
    t = snapshot if "T" in size else 0
    if t >= size.get("T", 1) or t < 0:
        raise IndexError("Snapshot index outside available prediction stack")
    idx = {"T": t, "Z": 0, "C": 0}
    if plane_kind == "Z" and "Z" in size:
        idx["Z"] = plane
    elif plane_kind == "context" and "C" in size and "T" not in size:
        idx["C"] = plane
    elif plane_kind == "channel" and "C" in size:
        idx["C"] = plane
    offset = 0
    for axis in file.axes[:-2]:
        count = size[axis]
        if idx.get(axis, 0) >= count:
            raise IndexError(f"{axis} plane {idx[axis]} outside {count} available planes")
        offset = offset * count + idx.get(axis, 0)

    with TiffFile(file.path) as tif:
        pages = tif.series[0].pages
        if offset >= len(pages):
            raise ValueError(f"TIFF page mismatch for {file.path.name}: wanted {offset}, found {len(pages)}")
        image = np.asarray(pages[offset].asarray())
    if image.ndim != 2:
        raise ValueError(f"Expected a YX plane in {file.path.name}, got {image.shape}")
    return image


__all__ = ["AmbiguousValidationAxes", "PlaneFile", "ValidationPatch",
           "discover_patch_numbers", "inspect_patch", "read_plane"]
