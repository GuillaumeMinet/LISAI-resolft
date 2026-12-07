"""Read-only Jobs validation image viewer with lazy TIFF loading."""
from __future__ import annotations

from pathlib import Path

from qtpy import QtCore, QtWidgets

from lisai.application.validation_artifacts import read_patch_images, read_validation_artifacts
from lisai.infra.paths import Paths
from lisai.qt.inference.image_viewer import ImageViewer2D


class ValidationImagesWidget(QtWidgets.QWidget):
    def __init__(self, settings, parent=None):
        super().__init__(parent)
        self.paths = Paths(settings)
        self._run_dir: Path | None = None
        self._running = False
        self._artifacts = None
        self._signature = None
        self._current_patch = 1
        self._latest_mode = True
        self._cache: dict[tuple[int, int], tuple] = {}

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(4, 5, 4, 4)
        header = QtWidgets.QHBoxLayout()
        self.message = QtWidgets.QLabel("Select a saved run to view validation images.", self)
        self.message.setWordWrap(True)
        header.addWidget(self.message, 1)
        self.refresh_button = QtWidgets.QPushButton("Refresh images", self)
        self.refresh_button.clicked.connect(lambda: self.refresh(force=True))
        header.addWidget(self.refresh_button)
        layout.addLayout(header)

        controls = QtWidgets.QHBoxLayout()
        controls.addWidget(QtWidgets.QLabel("Patch", self))
        self.patch_spin = QtWidgets.QSpinBox(self)
        self.patch_spin.setMinimum(1)
        self.patch_spin.setMaximum(1)
        controls.addWidget(self.patch_spin)
        controls.addSpacing(16)
        controls.addWidget(QtWidgets.QLabel("Snapshot", self))
        self.epoch_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal, self)
        self.epoch_slider.setMinimum(1)
        self.epoch_slider.setMaximum(1)
        controls.addWidget(self.epoch_slider, 1)
        self.epoch_label = QtWidgets.QLabel("1 / 1", self)
        controls.addWidget(self.epoch_label)
        self.follow_latest = QtWidgets.QCheckBox("Follow latest", self)
        self.follow_latest.setChecked(True)
        controls.addWidget(self.follow_latest)
        layout.addLayout(controls)

        splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal, self)
        splitter.setChildrenCollapsible(False)
        self.input_viewer = self._labeled_view(splitter, "Input")
        self.pred_viewer = self._labeled_view(splitter, "Prediction")
        self.gt_viewer = self._labeled_view(splitter, "Ground truth")
        splitter.setSizes([320, 320, 320])
        layout.addWidget(splitter, 1)

        self.patch_spin.valueChanged.connect(self._patch_changed)
        self.epoch_slider.valueChanged.connect(self._snapshot_changed)
        self.follow_latest.toggled.connect(self._follow_toggled)
        self.refresh_button.setEnabled(False)

    @staticmethod
    def _labeled_view(parent, title: str):
        panel = QtWidgets.QWidget(parent)
        v = QtWidgets.QVBoxLayout(panel)
        v.setContentsMargins(0, 0, 0, 0)
        label = QtWidgets.QLabel(title, panel)
        label.setAlignment(QtCore.Qt.AlignCenter)
        v.addWidget(label)
        viewer = ImageViewer2D(panel)
        v.addWidget(viewer, 1)
        parent.addWidget(panel)
        return viewer

    def set_run(self, run_dir: Path | str | None, *, running=False):
        directory = Path(run_dir) if run_dir is not None else None
        if directory != self._run_dir:
            self._run_dir = directory
            self._signature = None
            self._cache.clear()
        self._running = bool(running)
        self.refresh_button.setEnabled(directory is not None)
        self.refresh()

    def refresh(self, *, force=False):
        if self._run_dir is None:
            self._clear("Run folder is not available yet.")
            return
        folder = self.paths.validation_images_dir(run_dir=self._run_dir)
        try:
            stat = folder.stat()
            signature = (self._run_dir, stat.st_mtime_ns)
        except OSError:
            signature = (self._run_dir, None)
        if not force and signature == self._signature:
            return
        self._signature = signature
        self._artifacts = read_validation_artifacts(paths=self.paths, run_dir=self._run_dir)
        self._sync_artifacts()

    def _sync_artifacts(self):
        arts = self._artifacts
        if arts is None or arts.patch_count == 0:
            self._clear("No saved validation images yet.")
            return
        self.patch_spin.blockSignals(True)
        self.patch_spin.setMaximum(arts.patch_count)
        self.patch_spin.setValue(min(max(1, self._current_patch), arts.patch_count))
        self.patch_spin.blockSignals(False)
        self._current_patch = self.patch_spin.value()
        patch = arts.patches[self._current_patch - 1]
        self.epoch_slider.blockSignals(True)
        self.epoch_slider.setMinimum(1)
        self.epoch_slider.setMaximum(max(1, patch.snapshot_count))
        if self._latest_mode:
            self.epoch_slider.setValue(max(1, patch.snapshot_count))
        else:
            self.epoch_slider.setValue(min(self.epoch_slider.value(), max(1, patch.snapshot_count)))
        self.epoch_slider.blockSignals(False)
        self._update_epoch_label(patch)
        self._render_selected()

    def _update_epoch_label(self, patch):
        snap = self.epoch_slider.value()
        total = patch.snapshot_count
        epoch = patch.epochs[snap - 1] if 0 < snap <= len(patch.epochs) else snap
        self.epoch_label.setText(f"{snap} / {total}  ·  epoch {epoch}")

    def _render_selected(self):
        arts = self._artifacts
        if arts is None or arts.patch_count == 0:
            self._clear("No saved validation images yet.")
            return
        patch = arts.patches[self.patch_spin.value() - 1]
        self._update_epoch_label(patch)
        snap_idx = self.epoch_slider.value() - 1
        key = (patch.patch_index, snap_idx)
        if key not in self._cache:
            try:
                self._cache[key] = read_patch_images(patch, snapshot_index=snap_idx)
            except Exception as exc:
                self.message.setText(f"Could not read validation images: {exc}")
                return
        inp, gt, pred = self._cache[key]
        self.input_viewer.set_image(inp, label=f"Patch {patch.patch_index:02d} input")
        self.pred_viewer.set_image(pred, label=f"Patch {patch.patch_index:02d} prediction snapshot {snap_idx + 1}")
        if gt is None:
            self.gt_viewer.clear("Ground truth not saved for this patch.")
        else:
            self.gt_viewer.set_image(gt, label=f"Patch {patch.patch_index:02d} ground truth")
        self.message.setText(
            f"Showing patch {self.patch_spin.value()} of {arts.patch_count}. "
            f"{patch.snapshot_count} saved snapshot{'s' if patch.snapshot_count != 1 else ''}."
        )

    def _clear(self, message: str):
        self.message.setText(message)
        self.input_viewer.clear(message)
        self.pred_viewer.clear(message)
        self.gt_viewer.clear(message)
        self.epoch_label.setText("1 / 1")

    def _patch_changed(self, value):
        self._current_patch = int(value)
        self._cache.clear()
        self._sync_artifacts()

    def _snapshot_changed(self, value):
        if self.follow_latest.isChecked() and self._artifacts is not None:
            patch = self._artifacts.patches[self.patch_spin.value() - 1]
            self._latest_mode = int(value) >= patch.snapshot_count
        else:
            self._latest_mode = False
        self._render_selected()

    def _follow_toggled(self, checked):
        self._latest_mode = bool(checked)
        if checked:
            self._sync_artifacts()


__all__ = ["ValidationImagesWidget"]
