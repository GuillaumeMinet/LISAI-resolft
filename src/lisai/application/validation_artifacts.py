"""Read-only training validation image artifacts for Jobs viewers.

Qt-free helpers discover saved validation patches and lazily read the selected
prediction snapshot. They tolerate older runs that do not yet save epoch sidecar
metadata.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Sequence

import numpy as np
from tifffile import TiffFile, imread


@dataclass(frozen=True)
class ValidationPatchInfo:
    patch_index: int
    input_path: Path
    prediction_path: Path
    groundtruth_path: Path | None
    snapshot_count: int
    epochs: tuple[int, ...]


@dataclass(frozen=True)
class ValidationArtifacts:
    run_dir: Path
    patches: tuple[ValidationPatchInfo, ...]

    @property
    def patch_count(self) -> int:
        return len(self.patches)


def _validation_dir(paths, run_dir: Path) -> Path:
    return Path(paths.validation_images_dir(run_dir=run_dir))


def _prediction_epochs_path(prediction_path: Path) -> Path:
    return prediction_path.with_name(prediction_path.stem + "_epochs.json")


def _read_epoch_metadata(prediction_path: Path, snapshot_count: int) -> tuple[int, ...]:
    sidecar = _prediction_epochs_path(prediction_path)
    if sidecar.exists():
        try:
            payload = json.loads(sidecar.read_text(encoding="utf-8"))
            epochs = tuple(int(v) for v in payload.get("epochs", []))
            if len(epochs) == snapshot_count:
                return epochs
        except Exception:
            pass
    return tuple(range(1, snapshot_count + 1))


def _snapshot_count(prediction_path: Path) -> int:
    with TiffFile(prediction_path) as tif:
        axes = getattr(tif.series[0], "axes", "") or ""
        arr = tif.series[0]
        shape = tuple(int(v) for v in arr.shape)
        if not shape:
            return 0
        if axes.startswith("T"):
            return shape[0]
        # Older 2D single-snapshot TIFFs have no leading T axis.
        return 1


def read_validation_artifacts(*, paths, run_dir: Path | None) -> ValidationArtifacts | None:
    if run_dir is None:
        return None
    root = Path(run_dir)
    folder = _validation_dir(paths, root)
    if not folder.exists():
        return None
    patches: list[ValidationPatchInfo] = []
    for pred in sorted(folder.glob("patch*_prediction.tiff")):
        stem_prefix = pred.name[:-len("_prediction.tiff")]
        try:
            patch_index = int(stem_prefix.replace("patch", ""))
        except ValueError:
            continue
        inp = folder / f"{stem_prefix}_input.tiff"
        if not inp.exists():
            continue
        gt = folder / f"{stem_prefix}_groundtruth.tiff"
        snapshot_count = _snapshot_count(pred)
        epochs = _read_epoch_metadata(pred, snapshot_count)
        patches.append(ValidationPatchInfo(
            patch_index=patch_index,
            input_path=inp,
            prediction_path=pred,
            groundtruth_path=gt if gt.exists() else None,
            snapshot_count=snapshot_count,
            epochs=epochs,
        ))
    return ValidationArtifacts(root, tuple(sorted(patches, key=lambda p: p.patch_index)))


def _read_tiff_frame(path: Path, frame_index: int | None = None) -> np.ndarray:
    with TiffFile(path) as tif:
        series = tif.series[0]
        axes = getattr(series, "axes", "") or ""
        shape = tuple(int(v) for v in series.shape)
        if frame_index is None or not axes.startswith("T"):
            data = series.asarray()
        else:
            if frame_index < 0 or frame_index >= shape[0]:
                raise IndexError(f"frame_index {frame_index} out of range for {path.name}")
            data = tif.pages[frame_index].asarray()
    array = np.asarray(data)
    # 2D viewer contract: reduce trivial leading axes, preserve actual 2D image.
    while array.ndim > 2 and array.shape[0] == 1:
        array = array[0]
    if array.ndim != 2:
        raise ValueError(f"Validation viewer currently supports 2D slices, got {array.shape} from {path.name}")
    return array


def read_patch_images(
    patch: ValidationPatchInfo,
    *,
    snapshot_index: int,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    inp = _read_tiff_frame(patch.input_path)
    gt = _read_tiff_frame(patch.groundtruth_path) if patch.groundtruth_path is not None else None
    pred = _read_tiff_frame(patch.prediction_path, snapshot_index)
    return inp, gt, pred


__all__ = [
    "ValidationPatchInfo",
    "ValidationArtifacts",
    "read_validation_artifacts",
    "read_patch_images",
]
