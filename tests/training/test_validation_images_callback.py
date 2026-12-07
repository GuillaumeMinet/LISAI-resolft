from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from lisai.training.callbacks.validation_images import ValidationImagesCallback


class _Tensor:
    def __init__(self, array):
        self._a = np.asarray(array, dtype=np.float32)

    def cpu(self):
        return self

    def numpy(self):
        return self._a

    def detach(self):
        return self


def test_validation_images_callback_writes_epochs_sidecar_and_prediction_stack(tmp_path):
    cb = ValidationImagesCallback(tmp_path, enabled=True, freq=1, volumetric=False)
    img1 = (_Tensor(np.ones((1, 4, 4))), _Tensor(np.ones((1, 4, 4)) * 2), _Tensor(np.ones((1, 4, 4)) * 3))
    img2 = (_Tensor(np.ones((1, 4, 4))), _Tensor(np.ones((1, 4, 4)) * 2), _Tensor(np.ones((1, 4, 4)) * 4))
    cb.on_validation_images_end(None, 5, [img1])
    cb.on_validation_images_end(None, 10, [img2])
    sidecar = tmp_path / "patch00_prediction_epochs.json"
    assert sidecar.exists()
    payload = json.loads(sidecar.read_text(encoding="utf-8"))
    assert payload["epochs"] == [5, 10]
