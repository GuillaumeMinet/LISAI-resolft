"""Jobs validation browser with lazy epoch/Z/context plane selection.

This supersedes the JV-2 2D-only widget without changing its public API.
"""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

from qtpy import QtCore, QtWidgets

from lisai.application.validation_axes_artifacts import (
    discover_patch_numbers, inspect_patch, read_plane,
)
from lisai.infra.paths import Paths
from lisai.qt.inference.image_viewer import ImageViewer2D


class ValidationImagesWidget(QtWidgets.QWidget):
    """One patch, one saved epoch, and at most one XY plane per displayed role."""

    CACHE_CAPACITY = 6

    def __init__(self, settings, parent=None):
        super().__init__(parent)
        self.paths = Paths(settings)
        self._run_dir: Path | None = None
        self._running = False
        self._patch_numbers: tuple[int, ...] = ()
        self._patch = None
        self._signature = None
        self._cache: OrderedDict[tuple, object] = OrderedDict()
        self._last_plane_kind = None
        self._last_plane_count = None
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(4, 5, 4, 4)

        header = QtWidgets.QHBoxLayout()
        self.message = QtWidgets.QLabel("Select a training job to view validation images.", self)
        self.message.setWordWrap(True)
        self.message.setObjectName("validationImagesMessage")
        header.addWidget(self.message, 1)
        self.refresh_button = QtWidgets.QPushButton("Refresh images", self)
        self.refresh_button.clicked.connect(lambda: self.refresh(force=True))
        header.addWidget(self.refresh_button)
        layout.addLayout(header)

        selection = QtWidgets.QHBoxLayout()
        selection.addWidget(QtWidgets.QLabel("Patch", self))
        self.patch_spin = QtWidgets.QSpinBox(self)
        self.patch_spin.setObjectName("validationPatchSpin")
        self.patch_spin.setRange(1, 1)
        selection.addWidget(self.patch_spin)
        selection.addSpacing(12)
        self.previous_button = QtWidgets.QPushButton("‹", self)
        self.previous_button.setToolTip("Previous saved validation snapshot")
        self.previous_button.setMaximumWidth(28)
        selection.addWidget(self.previous_button)
        self.epoch_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal, self)
        self.epoch_slider.setObjectName("validationEpochSlider")
        self.epoch_slider.setRange(1, 1)
        selection.addWidget(self.epoch_slider, 1)
        self.next_button = QtWidgets.QPushButton("›", self)
        self.next_button.setToolTip("Next saved validation snapshot")
        self.next_button.setMaximumWidth(28)
        selection.addWidget(self.next_button)
        self.epoch_label = QtWidgets.QLabel("No snapshots", self)
        selection.addWidget(self.epoch_label)
        self.follow_latest = QtWidgets.QCheckBox("Follow latest", self)
        self.follow_latest.setChecked(True)
        selection.addWidget(self.follow_latest)
        layout.addLayout(selection)

        plane_controls = QtWidgets.QHBoxLayout()
        self.plane_label = QtWidgets.QLabel("Z slice", self)
        plane_controls.addWidget(self.plane_label)
        self.plane_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal, self)
        self.plane_slider.setObjectName("validationPlaneSlider")
        self.plane_slider.setRange(1, 1)
        plane_controls.addWidget(self.plane_slider, 1)
        self.plane_value = QtWidgets.QLabel("1 / 1", self)
        plane_controls.addWidget(self.plane_value)
        self.plane_controls = QtWidgets.QWidget(self)
        plane_layout = QtWidgets.QHBoxLayout(self.plane_controls)
        plane_layout.setContentsMargins(0, 0, 0, 0)
        plane_layout.addLayout(plane_controls)
        self.plane_controls.setVisible(False)
        layout.addWidget(self.plane_controls)

        plots = QtWidgets.QSplitter(QtCore.Qt.Horizontal, self)
        plots.setChildrenCollapsible(False)
        self.input_viewer = self._labeled_view(plots, "Input")
        self.pred_viewer = self._labeled_view(plots, "Prediction")
        self.gt_viewer = self._labeled_view(plots, "Ground truth")
        plots.setSizes([320, 320, 320])
        layout.addWidget(plots, 1)

        self.patch_spin.valueChanged.connect(self._patch_changed)
        self.epoch_slider.valueChanged.connect(self._epoch_changed)
        self.previous_button.clicked.connect(lambda: self.epoch_slider.setValue(
            self.epoch_slider.value() - 1))
        self.next_button.clicked.connect(lambda: self.epoch_slider.setValue(
            self.epoch_slider.value() + 1))
        self.follow_latest.toggled.connect(self._follow_changed)
        self.plane_slider.valueChanged.connect(self._plane_changed)
        self.refresh_button.setEnabled(False)
        self.previous_button.setEnabled(False)
        self.next_button.setEnabled(False)

    @staticmethod
    def _labeled_view(splitter, title):
        panel = QtWidgets.QWidget(splitter)
        section = QtWidgets.QVBoxLayout(panel)
        section.setContentsMargins(0, 0, 0, 0)
        caption = QtWidgets.QLabel(title, panel)
        caption.setAlignment(QtCore.Qt.AlignCenter)
        section.addWidget(caption)
        viewer = ImageViewer2D(panel)
        section.addWidget(viewer, 1)
        splitter.addWidget(panel)
        return viewer

    def set_run(self, run_dir: Path | str | None, *, running=False):
        directory = Path(run_dir) if run_dir is not None else None
        if directory != self._run_dir:
            self._run_dir = directory
            self._signature = None
            self._patch_numbers = ()
            self._patch = None
            self._cache.clear()
            self._last_plane_kind = self._last_plane_count = None
            self.follow_latest.setChecked(True)
        self._running = bool(running)
        self.refresh_button.setEnabled(directory is not None)
        self.refresh()

    @staticmethod
    def _stamp(path: Path | None):
        if path is None:
            return None
        try:
            stat = path.stat()
            return (stat.st_mtime_ns, stat.st_size)
        except OSError:
            return None

    def refresh(self, *, force=False):
        if self._run_dir is None:
            self._clear("Run folder is not available yet.")
            return
        folder = self.paths.validation_images_dir(run_dir=self._run_dir)
        numbers = discover_patch_numbers(folder)
        if not numbers:
            self._clear("No saved validation images yet.")
            return
        selection = min(self.patch_spin.value(), len(numbers))
        selected = numbers[selection - 1]
        prefix = f"patch{selected:02d}"
        prediction = folder / f"{prefix}_prediction.tiff"
        signature = (self._run_dir, numbers, selected,
                     self._stamp(prediction),
                     self._stamp(folder / f"{prefix}_prediction_epochs.json"),
                     self._stamp(folder / f"{prefix}_input.tiff"),
                     self._stamp(folder / f"{prefix}_groundtruth.tiff"))
        if not force and signature == self._signature:
            return
        try:
            patch = inspect_patch(
                folder, selected, run_dir=self._run_dir,
                config_path=self.paths.cfg_train_path(run_dir=self._run_dir))
        except (OSError, ValueError, IndexError) as exc:
            self.message.setText(f"Validation images not yet readable: {exc}")
            return
        previous = self._patch
        self._patch_numbers = numbers
        self._patch = patch
        if previous is None or previous.number != patch.number:
            self._cache.clear()
        self._signature = signature
        self.patch_spin.blockSignals(True)
        self.patch_spin.setRange(1, len(numbers))
        self.patch_spin.setValue(selection)
        self.patch_spin.blockSignals(False)
        self.epoch_slider.blockSignals(True)
        self.epoch_slider.setRange(1, max(1, patch.snapshot_count))
        if self.follow_latest.isChecked() or previous is None or previous.number != patch.number:
            self.epoch_slider.setValue(max(1, patch.snapshot_count))
        self.epoch_slider.blockSignals(False)
        self._sync_plane_controls()
        self._render_selected()

    def _sync_plane_controls(self):
        patch = self._patch
        if patch is None:
            self.plane_controls.setVisible(False)
            return
        kind, count = patch.plane_kind, patch.plane_count
        self.plane_controls.setVisible(kind is not None and count > 1)
        if kind == "Z":
            self.plane_label.setText("Z slice")
        elif kind == "context":
            self.plane_label.setText("Input context frame")
        else:
            self.plane_label.setText("Channel")
        self.plane_slider.blockSignals(True)
        self.plane_slider.setRange(1, max(1, count))
        if (kind, count) != (self._last_plane_kind, self._last_plane_count):
            self.plane_slider.setValue((count + 1) // 2)
        self.plane_slider.blockSignals(False)
        self._last_plane_kind, self._last_plane_count = kind, count
        self.plane_value.setText(f"{self.plane_slider.value()} / {count}")

    def _read_cached(self, file, snapshot: int, plane: int, kind: str | None):
        # Include file stat because an atomic rename may replace a TIFF while
        # the same epoch index is selected. Keep only a handful of YX planes.
        key = (str(file.path), self._stamp(file.path), snapshot, plane, kind)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        image = read_plane(file, snapshot=snapshot, plane=plane, plane_kind=kind)
        self._cache[key] = image
        if len(self._cache) > self.CACHE_CAPACITY:
            self._cache.popitem(last=False)
        return image

    def _render_selected(self):
        patch = self._patch
        if patch is None:
            return
        snap = self.epoch_slider.value() - 1
        plane = self.plane_slider.value() - 1
        epoch = patch.epochs[snap] if snap < len(patch.epochs) else None
        label = f"Epoch {epoch}" if epoch is not None else f"Snapshot {snap + 1}"
        self.epoch_label.setText(f"{snap + 1}/{patch.snapshot_count} · {label}")
        self.previous_button.setEnabled(snap > 0)
        self.next_button.setEnabled(snap + 1 < patch.snapshot_count)
        self.plane_value.setText(f"{plane + 1} / {patch.plane_count}")
        try:
            inp = self._read_cached(patch.input, 0, plane, patch.plane_kind)
            pred = self._read_cached(patch.prediction, snap, plane, patch.plane_kind)
            gt = (self._read_cached(patch.groundtruth, 0, plane, patch.plane_kind)
                  if patch.groundtruth is not None else None)
            self.input_viewer.set_image(inp)
            self.pred_viewer.set_image(pred)
            if gt is None:
                self.gt_viewer.clear("No ground truth saved for this patch.")
            else:
                self.gt_viewer.set_image(gt)
        except (OSError, ValueError, IndexError) as exc:
            # A concurrently replaced TIFF or temporary Windows lock must not
            # interrupt training or discard the last displayed valid image.
            self.message.setText(f"Validation preview unavailable: {exc}")
            return
        self.message.setText(f"Patch {self.patch_spin.value()} of {len(self._patch_numbers)} · {label}")

    def _clear(self, message):
        self._patch = None
        self._signature = None
        self.message.setText(message)
        self.input_viewer.clear(message)
        self.pred_viewer.clear(message)
        self.gt_viewer.clear(message)
        self.plane_controls.setVisible(False)
        self.epoch_label.setText("No snapshots")
        self.previous_button.setEnabled(False)
        self.next_button.setEnabled(False)

    def _patch_changed(self, _value):
        self._signature = None
        self._last_plane_kind = self._last_plane_count = None
        self.refresh(force=True)

    def _epoch_changed(self, value):
        if self._patch is not None and value < self._patch.snapshot_count:
            self.follow_latest.setChecked(False)
        self._render_selected()

    def _follow_changed(self, checked):
        if checked and self._patch is not None:
            self.epoch_slider.setValue(max(1, self._patch.snapshot_count))
            self._render_selected()

    def _plane_changed(self, _value):
        self._render_selected()


__all__ = ["ValidationImagesWidget"]
