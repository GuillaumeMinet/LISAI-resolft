import json
import os
from pathlib import Path

import numpy as np
from tifffile import imread, imwrite

from .base import Callback
from .validation_axes import save_validation_images_with_axes


def _atomic_imwrite(path: Path, data, *, metadata: dict):
    tmp = path.with_name(path.name + ".tmp.tiff")
    imwrite(tmp, data, imagej=True, metadata=metadata)
    os.replace(tmp, path)


def _prediction_epochs_path(pred_path: Path) -> Path:
    return pred_path.with_name(pred_path.stem + "_epochs.json")


def _write_prediction_epochs(pred_path: Path, epochs: list[int]):
    sidecar = _prediction_epochs_path(pred_path)
    tmp = sidecar.with_name(sidecar.name + ".tmp")
    tmp.write_text(json.dumps({"epochs": [int(v) for v in epochs]}, indent=2), encoding="utf-8")
    os.replace(tmp, sidecar)


class ValidationImagesCallback(Callback):
    def __init__(
        self,
        images_dir: Path | None,
        *,
        enabled: bool = False,
        freq: int = 10,
        volumetric: bool = False,
    ):
        self.enabled = enabled and images_dir is not None
        self.freq = freq
        self.volumetric = volumetric

        if self.enabled:
            self.folder = images_dir
            os.makedirs(self.folder, exist_ok=True)

    def on_validation_images_end(self, trainer, epoch: int, list_imgs):
        if not self.enabled:
            return
        if epoch % self.freq != 0:
            return
        save_validation_images_with_axes(self.folder, list_imgs, epoch, volumetric=self.volumetric)

    def _save_valid_images(self, list_imgs, epoch: int):
        for i, (x, y, pred) in enumerate(list_imgs):
            paired = (y is not None)

            inp = x.cpu().numpy()
            gt = y.cpu().numpy() if paired else None
            pred = pred.detach().cpu().numpy()

            # adjust shape (legacy behavior)
            if self.volumetric:  # [C,Z,H,W] => [Z,H,W]
                inp = inp[0, ...]
                pred = pred[0, ...]
                if paired:
                    gt = gt[0, ...]

            elif pred.shape[0] > 1:  # [C,H,W]
                mltpl_ch = True
            else:  # [1,H,W] => [H,W]
                mltpl_ch = False
                pred = pred[0, ...]

            pred_path = self.folder / f"patch{i:02d}_prediction.tiff"
            inp_path = self.folder / f"patch{i:02d}_input.tiff"
            gt_path = self.folder / f"patch{i:02d}_groundtruth.tiff"

            if os.path.exists(pred_path):
                prev = imread(pred_path)
                if len(prev.shape) == 2:
                    prev = np.expand_dims(prev, axis=0)
                elif len(prev.shape) == 3 and (self.volumetric or mltpl_ch):
                    prev = np.expand_dims(prev, axis=0)

                pred = np.expand_dims(pred, axis=0)
                tosave = np.concatenate(([prev, pred]), axis=0)

                shape = "TZYX" if len(tosave.shape) == 4 else "TYX"
                _atomic_imwrite(pred_path, tosave, metadata={"axes": shape})
                prev_epochs_path = _prediction_epochs_path(pred_path)
                epochs = []
                if prev_epochs_path.exists():
                    try:
                        epochs = list(json.loads(prev_epochs_path.read_text(encoding="utf-8")).get("epochs", []))
                    except Exception:
                        epochs = []
                if len(epochs) != int(tosave.shape[0]) - 1:
                    epochs = list(range(1, int(tosave.shape[0])))
                epochs.append(int(epoch))
                _write_prediction_epochs(pred_path, epochs)

            else:
                shape = "TYX" if len(pred.shape) == 3 else "YX"
                _atomic_imwrite(pred_path, pred, metadata={"axes": shape})
                _write_prediction_epochs(pred_path, [int(epoch)])

                # save inp
                if inp.shape[0] > 1:
                    _inp = inp
                    shape = "TYX"
                else:
                    _inp = inp[0]
                    shape = "YX"
                _atomic_imwrite(inp_path, _inp, metadata={"axes": shape})

                # save gt
                if paired:
                    if inp.shape[0] > 1:
                        shape = "TYX"
                    else:
                        gt = gt[0, ...]
                        shape = "YX"
                    _atomic_imwrite(gt_path, gt, metadata={"axes": shape})
