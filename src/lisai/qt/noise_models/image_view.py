"""Reusable Qt reference/observation grayscale image viewers.

Native Qt image rendering; no host dependency, no save side effects.
"""
from __future__ import annotations

import numpy as np
from qtpy import QtCore, QtGui, QtWidgets


class _ZoomView(QtWidgets.QGraphicsView):
    """Scroll-wheel zoom while keeping independent image contrast."""

    def wheelEvent(self, event):
        scale = 1.15 if event.angleDelta().y() > 0 else 1 / 1.15
        self.scale(scale, scale)
        event.accept()


class ArrayImageView(QtWidgets.QWidget):
    """Simple real-data image viewer with independent contrast and wheel zoom."""

    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        self._array = None
        body = QtWidgets.QVBoxLayout(self)
        body.setContentsMargins(0, 0, 0, 0)
        body.addWidget(QtWidgets.QLabel(title, self))
        self.view = _ZoomView(self)
        self.scene = QtWidgets.QGraphicsScene(self.view)
        self.view.setScene(self.scene)
        self.pixmap_item = self.scene.addPixmap(QtGui.QPixmap())
        self.view.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)
        self.view.setMinimumSize(135, 170)
        body.addWidget(self.view, 1)
        controls = QtWidgets.QHBoxLayout()
        self.auto_contrast = QtWidgets.QCheckBox("Auto contrast", self)
        self.auto_contrast.setChecked(True)
        controls.addWidget(self.auto_contrast)
        self.min_level = QtWidgets.QDoubleSpinBox(self)
        self.max_level = QtWidgets.QDoubleSpinBox(self)
        for spin in (self.min_level, self.max_level):
            spin.setRange(-1e12, 1e12)
            spin.setDecimals(3)
            spin.setMaximumWidth(100)
            spin.setEnabled(False)
            controls.addWidget(spin)
        body.addLayout(controls)
        self.auto_contrast.toggled.connect(self._change_auto)
        self.min_level.valueChanged.connect(self._render)
        self.max_level.valueChanged.connect(self._render)

    def clear(self):
        self._array = None
        self.pixmap_item.setPixmap(QtGui.QPixmap())

    def _change_auto(self, checked):
        self.min_level.setEnabled(not checked)
        self.max_level.setEnabled(not checked)
        self._render()

    def set_array(self, array: np.ndarray) -> None:
        self._array = np.asarray(array)
        finite = self._array[np.isfinite(self._array)]
        lo, hi = (float(np.min(finite)), float(np.max(finite))) if finite.size else (0.0, 1.0)
        self.min_level.blockSignals(True)
        self.max_level.blockSignals(True)
        self.min_level.setValue(lo)
        self.max_level.setValue(hi)
        self.min_level.blockSignals(False)
        self.max_level.blockSignals(False)
        self._render()
        self.view.fitInView(self.pixmap_item, QtCore.Qt.KeepAspectRatio)

    def _render(self, *_):
        if self._array is None:
            return
        arr = self._array.astype(np.float64, copy=False)
        finite = arr[np.isfinite(arr)]
        if self.auto_contrast.isChecked() and finite.size:
            lo, hi = np.percentile(finite, [1, 99])
        else:
            lo, hi = self.min_level.value(), self.max_level.value()
        span = max(float(hi - lo), 1e-12)
        pixels = (np.clip(np.nan_to_num((arr - lo) / span, nan=0, posinf=1, neginf=0),
                          0, 1) * 255).astype(np.uint8)
        pixels = np.ascontiguousarray(pixels)
        height, width = pixels.shape
        qimage = QtGui.QImage(pixels.data, width, height, pixels.strides[0],
                              QtGui.QImage.Format_Grayscale8).copy()
        self.pixmap_item.setPixmap(QtGui.QPixmap.fromImage(qimage))
        self.scene.setSceneRect(self.pixmap_item.boundingRect())



__all__ = ["ArrayImageView"]
