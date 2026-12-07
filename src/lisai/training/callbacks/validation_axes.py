"""Publish explicit validation snapshot axes without changing validation math.

T is reserved for *saved training snapshots*; Z means axial slices and C
means input context/channels.  All metadata is additive to the JV-2 epoch
sidecar so older readers still recognize the epoch list.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import time
import uuid

import numpy as np
from tifffile import imread, imwrite


def _atomic_tiff(path: Path, array: np.ndarray, axes: str) -> None:
    # A unique temp file avoids collision with interrupted and retried writes.
    tmp = path.with_name(f".{path.stem}.{uuid.uuid4().hex}.tmp.tiff")
    try:
        imwrite(tmp, array, imagej=True, metadata={"axes": axes})
        for attempt in range(3):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                if attempt == 2:
                    raise
                time.sleep(0.05 * (attempt + 1))
    finally:
        tmp.unlink(missing_ok=True)


def _atomic_json(path: Path, payload: dict) -> None:
    tmp = path.with_name(f".{path.stem}.{uuid.uuid4().hex}.tmp.json")
    try:
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _numpy(tensor) -> np.ndarray:
    # The trainer can supply GPU tensors; keep the callback's established conversion.
    return np.asarray(tensor.detach().cpu().numpy())


def _normalized(array: np.ndarray, *, volumetric: bool, role: str) -> tuple[np.ndarray, str]:
    """Return the physical image axes, without a training-snapshot axis."""
    if volumetric:
        # Preserve the legacy callback's first-channel convention for 3D
        # validation inputs/outputs; the viewer navigates Z, not channels.
        if array.ndim != 4 or array.shape[0] < 1:
            raise ValueError(f"Expected [C,Z,Y,X] {role}, got {array.shape}")
        return array[0], "ZYX"
    if array.ndim == 2:
        return array, "YX"
    if array.ndim == 3:
        if array.shape[0] == 1:
            return array[0], "YX"
        return array, "CYX"
    raise ValueError(f"Expected [C,Y,X] or [Y,X] {role}, got {array.shape}")


def _existing_prediction(pred_path: Path, *, axes: str) -> np.ndarray | None:
    if not pred_path.exists():
        return None
    old = np.asarray(imread(pred_path))
    # Distinguish initial unsuffixed image from a 1-snapshot volume/context.
    # ImageJ drops leading singleton T dimensions from its TIFF series shape.
    per_snapshot_ndim = len(axes) - 1
    if old.ndim == per_snapshot_ndim:
        old = old[np.newaxis, ...]
    if old.ndim != len(axes):
        raise ValueError(f"Existing prediction has incompatible shape {old.shape} ({pred_path.name})")
    return old


def _existing_epochs(sidecar: Path, count: int) -> list[int]:
    if sidecar.exists():
        try:
            epochs = [int(value) for value in json.loads(sidecar.read_text(encoding="utf-8"))["epochs"]]
            if len(epochs) == count:
                return epochs
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            pass
    # Do not invent historical epochs: null indicates an unknown mapping.
    return [None] * count


def save_validation_images_with_axes(folder: Path, list_imgs, epoch: int, *, volumetric: bool) -> None:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for i, (x, y, prediction) in enumerate(list_imgs):
        inp, input_axes = _normalized(_numpy(x), volumetric=volumetric, role="input")
        pred, pred_axes = _normalized(_numpy(prediction), volumetric=volumetric, role="prediction")
        gt, gt_axes = (None, None) if y is None else _normalized(
            _numpy(y), volumetric=volumetric, role="ground truth")

        prefix = f"patch{i:02d}"
        inp_path = folder / f"{prefix}_input.tiff"
        gt_path = folder / f"{prefix}_groundtruth.tiff"
        pred_path = folder / f"{prefix}_prediction.tiff"
        sidecar = folder / f"{prefix}_prediction_epochs.json"

        # New runs always start with explicit role-specific TIFF axes.
        # Existing input/GT files remain immutable across epochs.
        if not inp_path.exists():
            _atomic_tiff(inp_path, inp, input_axes)
        if gt is not None and not gt_path.exists():
            _atomic_tiff(gt_path, gt, gt_axes)

        snapshot_axes = "T" + pred_axes
        prev = _existing_prediction(pred_path, axes=snapshot_axes)
        if prev is None:
            stack = pred[np.newaxis, ...]
            epochs: list[int | None] = []
        else:
            if prev.shape[1:] != pred.shape:
                raise ValueError(f"Prediction shape changed for {prefix}: {prev.shape[1:]} -> {pred.shape}")
            stack = np.concatenate((prev, pred[np.newaxis, ...]), axis=0)
            epochs = _existing_epochs(sidecar, len(prev))

        _atomic_tiff(pred_path, stack, snapshot_axes)
        epochs.append(int(epoch))
        _atomic_json(sidecar, {
            "epochs": epochs,
            "axes": {
                "input": input_axes,
                "prediction": snapshot_axes,
                "groundtruth": gt_axes,
            },
            # Keep full logical dimensions, including singleton T/C/Z axes
            # that ImageJ may omit in series.axes.
            "shapes": {
                "input": list(inp.shape),
                "prediction": list(stack.shape),
                "groundtruth": list(gt.shape) if gt is not None else None,
            },
            "input_kind": "volume" if volumetric else (
                "channels" if input_axes == "CYX" and pred_axes == "YX" else "image"),
            "schema_version": 1,
        })
