"""NM-2 paired-TIFF and histogram editor; no calibration is published here.

The numerical pipeline is in lisai.application.noise_calibration. Heavy TIFF
loading and histogram creation never run on the GUI thread; a QProcess handles
histogram computation so this widget can be embedded in other Qt hosts.
"""
from __future__ import annotations

import json
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
from qtpy import QtCore, QtGui, QtWidgets

from lisai.application.noise_calibration import (
    HistogramOptions, ImagePair, accept_pairs, load_pair_images, plan_tiff_pairs,
)
from .workspace import NoiseModelCreationShell


class _ZoomView(QtWidgets.QGraphicsView):
    """Scroll-wheel zoom while keeping independent image contrast."""

    def wheelEvent(self, event):
        scale = 1.15 if event.angleDelta().y() > 0 else 1 / 1.15
        self.scale(scale, scale)
        event.accept()


class _ArrayView(QtWidgets.QWidget):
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


class _PreviewWorker(QtCore.QThread):
    loaded = QtCore.Signal(object)
    failed = QtCore.Signal(str)

    def __init__(self, pair: ImagePair, parent=None):
        super().__init__(parent)
        self.pair = pair

    def run(self):
        try:
            # Share the same loader and shape semantics as the headless API.
            self.loaded.emit(load_pair_images(self.pair))
        except Exception as exc:
            self.failed.emit(str(exc))


class NoiseModelCreator(NoiseModelCreationShell):
    """Three-stage creation editor; NM-2 implements only stages 1 and 2.

    ``histogram_result`` is an unsaved in-memory result. ``is_busy`` and
    ``has_unsaved_results`` allow any host to implement close/switch safeguards.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.pairing_plan = None
        self.accepted_pairs: tuple[ImagePair, ...] = ()
        self.histogram_result = None
        self.histogram_metadata = None  # normalization and stats from the worker
        self.histogram_outdated = False
        self._worker = None
        self._scratch = None
        self._preview_worker = None
        self._preview_arrays = None
        self._preview_pending = False
        self._build_data_form()
        self._build_histogram_form()

    def _replace_section_message(self, index: int):
        layout = self.sections[index].content_layout
        while layout.count():
            item = layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        return layout

    def _replace_viewer_message(self, index: int):
        page = self.viewer_stack.widget(index)
        layout = page.layout()
        item = layout.takeAt(1)
        if item and item.widget():
            item.widget().deleteLater()
        return layout

    def _build_data_form(self):
        parent = self.sections[0].content
        layout = self._replace_section_message(0)
        self.paths = []
        self.source_buttons = []
        for label in ("Reference (high SNR)", "Noisy observation"):
            group = QtWidgets.QGroupBox(label, parent)
            row = QtWidgets.QHBoxLayout(group)
            edit = QtWidgets.QLineEdit(group)
            edit.setPlaceholderText("Choose a TIFF file or folder")
            edit.textChanged.connect(self._input_changed)
            row.addWidget(edit, 1)
            file_button = QtWidgets.QPushButton("File…", group)
            folder_button = QtWidgets.QPushButton("Folder…", group)
            file_button.clicked.connect(lambda _, e=edit: self._choose_file(e))
            folder_button.clicked.connect(lambda _, e=edit: self._choose_folder(e))
            row.addWidget(file_button)
            row.addWidget(folder_button)
            self.source_buttons.extend((file_button, folder_button))
            layout.addWidget(group)
            self.paths.append(edit)

        strategy_line = QtWidgets.QHBoxLayout()
        strategy_line.addWidget(QtWidgets.QLabel("Pairing strategy", parent))
        self.strategy_combo = QtWidgets.QComboBox(parent)
        self.strategy_combo.addItem("Exact match", "exact")
        self.strategy_combo.addItem("Partial match", "partial")
        self.strategy_combo.addItem("Name sorting", "name_sorting")
        self.strategy_combo.currentIndexChanged.connect(self._input_changed)
        strategy_line.addWidget(self.strategy_combo, 1)
        layout.addLayout(strategy_line)
        self.review_button = QtWidgets.QPushButton("Review correspondences", parent)
        self.review_button.clicked.connect(self.review_pairs)
        layout.addWidget(self.review_button)
        self.pair_table = QtWidgets.QTableWidget(0, 3, parent)
        self.pair_table.setHorizontalHeaderLabels(["Reference", "Observation (editable)", "Proposal"])
        self.pair_table.verticalHeader().setVisible(False)
        self.pair_table.horizontalHeader().setStretchLastSection(True)
        self.pair_table.setMinimumHeight(145)
        layout.addWidget(self.pair_table)
        self.pair_info = QtWidgets.QLabel("Choose sources and review their pairing.", parent)
        self.pair_info.setWordWrap(True)
        layout.addWidget(self.pair_info)
        self.accept_button = QtWidgets.QPushButton("Accept pairs and load preview", parent)
        self.accept_button.setEnabled(False)
        self.accept_button.clicked.connect(self.accept_reviewed_pairs)
        layout.addWidget(self.accept_button)

        viewer = self._replace_viewer_message(0)
        nav = QtWidgets.QHBoxLayout()
        nav.addWidget(QtWidgets.QLabel("Pair", self))
        self.pair_spin = QtWidgets.QSpinBox(self)
        self.pair_spin.setRange(1, 1)
        self.pair_spin.setEnabled(False)
        self.pair_spin.valueChanged.connect(self._start_preview)
        nav.addWidget(self.pair_spin)
        nav.addWidget(QtWidgets.QLabel("Frame", self))
        self.frame_spin = QtWidgets.QSpinBox(self)
        self.frame_spin.setRange(1, 1)
        self.frame_spin.setEnabled(False)
        self.frame_spin.valueChanged.connect(self._draw_preview)
        nav.addWidget(self.frame_spin)
        nav.addStretch()
        viewer.addLayout(nav)
        images = QtWidgets.QHBoxLayout()
        self.reference_view = _ArrayView("Reference", self)
        self.observation_view = _ArrayView("Noisy observation", self)
        images.addWidget(self.reference_view, 1)
        images.addWidget(self.observation_view, 1)
        viewer.addLayout(images, 1)
        self.preview_label = QtWidgets.QLabel("No data loaded", self)
        self.preview_label.setWordWrap(True)
        viewer.addWidget(self.preview_label)

    def _build_histogram_form(self):
        parent = self.sections[1].content
        layout = self._replace_section_message(1)
        options = HistogramOptions()
        self.norm_sig = QtWidgets.QCheckBox("Match reference intensity statistics to observations", parent)
        self.norm_sig.setChecked(options.norm_sig_to_obs)
        self.norm_all = QtWidgets.QCheckBox("Normalize signal and observations", parent)
        self.norm_all.setChecked(options.normalize_everything)
        layout.addWidget(self.norm_sig)
        layout.addWidget(self.norm_all)
        form = QtWidgets.QFormLayout()
        clip_row = QtWidgets.QHBoxLayout()
        self.clip_enable = QtWidgets.QCheckBox("Enable", parent)
        self.clip_enable.setChecked(options.clip is not None)
        self.clip_spin = QtWidgets.QDoubleSpinBox(parent)
        self.clip_spin.setRange(-1e9, 1e9)
        self.clip_spin.setDecimals(3)
        self.clip_spin.setValue(options.clip if options.clip is not None else -3.0)
        self.clip_enable.toggled.connect(self.clip_spin.setEnabled)
        clip_row.addWidget(self.clip_enable)
        clip_row.addWidget(self.clip_spin)
        form.addRow("Clip below", clip_row)
        crop_row = QtWidgets.QHBoxLayout()
        self.crop_enable = QtWidgets.QCheckBox("Center crop", parent)
        self.crop_height = QtWidgets.QSpinBox(parent)
        self.crop_width = QtWidgets.QSpinBox(parent)
        for spin in (self.crop_height, self.crop_width):
            spin.setRange(1, 100_000)
            spin.setValue(512)
            spin.setEnabled(False)
        self.crop_enable.toggled.connect(self.crop_height.setEnabled)
        self.crop_enable.toggled.connect(self.crop_width.setEnabled)
        crop_row.addWidget(self.crop_enable)
        crop_row.addWidget(QtWidgets.QLabel("H", parent))
        crop_row.addWidget(self.crop_height)
        crop_row.addWidget(QtWidgets.QLabel("W", parent))
        crop_row.addWidget(self.crop_width)
        form.addRow("Crop", crop_row)
        self.bins_spin = QtWidgets.QSpinBox(parent)
        self.bins_spin.setRange(2, 4096)
        self.bins_spin.setValue(options.histogram_bins)
        form.addRow("Bins per axis", self.bins_spin)
        layout.addLayout(form)
        for control in (self.norm_sig, self.norm_all, self.clip_enable, self.clip_spin,
                        self.crop_enable, self.crop_height, self.crop_width, self.bins_spin):
            control.toggled.connect(self._hist_options_changed) if isinstance(
                control, QtWidgets.QCheckBox) else control.valueChanged.connect(self._hist_options_changed)
        buttons = QtWidgets.QHBoxLayout()
        self.generate_button = QtWidgets.QPushButton("Create histogram", parent)
        self.generate_button.setEnabled(False)
        self.generate_button.clicked.connect(self.generate_histogram)
        buttons.addWidget(self.generate_button)
        self.cancel_button = QtWidgets.QPushButton("Stop", parent)
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self.stop_histogram)
        buttons.addWidget(self.cancel_button)
        self.force_button = QtWidgets.QPushButton("Force stop", parent)
        self.force_button.setEnabled(False)
        self.force_button.clicked.connect(self.force_stop_histogram)
        buttons.addWidget(self.force_button)
        layout.addLayout(buttons)
        self.export_button = QtWidgets.QPushButton("Export histogram… (optional)", parent)
        self.export_button.setToolTip("Save Histogram.npy for external use; not a required step or a noise model")
        self.export_button.setVisible(False)
        self.export_button.clicked.connect(self.export_histogram)
        layout.addWidget(self.export_button)
        self.hist_status = QtWidgets.QLabel("Confirm data pairs before creating a histogram.", parent)
        self.hist_status.setWordWrap(True)
        layout.addWidget(self.hist_status)

        viewer = self._replace_viewer_message(1)
        self.histogram_view = _ArrayView("Conditional histogram · reference intensity versus observation", self)
        self.histogram_view.auto_contrast.setChecked(True)
        viewer.addWidget(self.histogram_view, 1)
        self.histogram_info = QtWidgets.QLabel("No histogram computed", self)
        self.histogram_info.setWordWrap(True)
        viewer.addWidget(self.histogram_info)
        self.hist_log = QtWidgets.QPlainTextEdit(self)
        self.hist_log.setReadOnly(True)
        self.hist_log.setMaximumHeight(115)
        viewer.addWidget(self.hist_log)

    def _choose_file(self, edit):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Choose TIFF", edit.text(),
                                                        "TIFF images (*.tif *.tiff)")
        if path:
            edit.setText(path)

    def _choose_folder(self, edit):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "Choose TIFF folder", edit.text())
        if path:
            edit.setText(path)

    def _input_changed(self, *_):
        self.pairing_plan = None
        self.accepted_pairs = ()
        self._clear_preview()
        self.accept_button.setEnabled(False)
        self.generate_button.setEnabled(False)
        self.pair_table.setRowCount(0)
        self.pair_info.setText("Sources changed. Review correspondences again.")
        self.sections[0].set_summary("Pairing not confirmed")
        self._invalidate_histogram()

    def _hist_options_changed(self, *_):
        self._invalidate_histogram()

    def _invalidate_histogram(self):
        if self.histogram_result is None:
            return
        self.histogram_outdated = True
        self.sections[1].set_summary("Outdated · recreate histogram")
        self.sections[2].set_summary("No current histogram · fitting unavailable")
        self.hist_status.setText("Histogram outdated — regenerate after updating settings or pairs.")
        self.histogram_info.setText("Displaying an outdated histogram. Regenerate before using or exporting it.")
        self.export_button.setVisible(False)

    def review_pairs(self):
        try:
            plan = plan_tiff_pairs(self.paths[0].text().strip(), self.paths[1].text().strip(),
                                   strategy=self.strategy_combo.currentData())
        except (OSError, ValueError) as exc:
            self.pair_info.setText(str(exc))
            return
        # A fresh review replaces the proposed mapping. Require the user to
        # accept the visible rows again before computing with them.
        self.accepted_pairs = ()
        self.generate_button.setEnabled(False)
        self._clear_preview()
        self._invalidate_histogram()
        self.pairing_plan = plan
        self.pair_table.setRowCount(len(plan.proposals))
        for row, proposal in enumerate(plan.proposals):
            self.pair_table.setItem(row, 0, QtWidgets.QTableWidgetItem(
                plan.display_name(proposal.reference, reference=True)))
            combo = QtWidgets.QComboBox(self.pair_table)
            combo.addItem("— Unmatched / skip —", None)
            # Include every observation for deliberate manual correction, even
            # those not suggested by the matcher.
            for path in plan.observations:
                combo.addItem(plan.display_name(path, reference=False), str(path))
            if proposal.observation:
                combo.setCurrentIndex(combo.findData(str(proposal.observation)))
            combo.currentIndexChanged.connect(self._review_edited)
            self.pair_table.setCellWidget(row, 1, combo)
            description = proposal.status
            if proposal.status == "ambiguous":
                description += f" ({len(proposal.candidates)} candidate(s); choose manually)"
            elif proposal.status == "proposed":
                description += f" ({plan.strategy}; inspect before accepting)"
            self.pair_table.setItem(row, 2, QtWidgets.QTableWidgetItem(description))
        self.pair_table.resizeColumnToContents(0)
        self.accept_button.setEnabled(True)
        self._update_pair_info()

    def _review_edited(self, *_):
        self.accepted_pairs = ()
        self._clear_preview()
        self.generate_button.setEnabled(False)
        self._invalidate_histogram()
        self._update_pair_info()

    def _update_pair_info(self):
        if self.pairing_plan is None:
            return
        chosen = sum(1 for row in range(self.pair_table.rowCount()) if
                     self.pair_table.cellWidget(row, 1).currentData())
        self.pair_info.setText(
            f"{chosen} proposed pairs / {len(self.pairing_plan.references)} references; "
            f"{len(self.pairing_plan.unmatched_observations)} observations not auto-matched. "
            "Inspect or correct the correspondence, then accept. Unmatched entries are skipped.")

    def accept_reviewed_pairs(self):
        if self.pairing_plan is None:
            return
        choices = {}
        for row, proposal in enumerate(self.pairing_plan.proposals):
            value = self.pair_table.cellWidget(row, 1).currentData()
            choices[proposal.reference] = Path(value) if value else None
        try:
            self.accepted_pairs = accept_pairs(self.pairing_plan, choices)
        except ValueError as exc:
            self.pair_info.setText(f"Cannot accept pairs: {exc}")
            return
        self.sections[0].set_summary(f"{len(self.accepted_pairs)} accepted TIFF pairs")
        self.hist_status.setText("Pairs accepted; create a histogram when ready.")
        self.generate_button.setEnabled(True)
        self.pair_spin.blockSignals(True)
        self.pair_spin.setRange(1, len(self.accepted_pairs))
        self.pair_spin.setValue(1)
        self.pair_spin.setEnabled(True)
        self.pair_spin.blockSignals(False)
        self._start_preview()

    def _clear_preview(self):
        self._preview_arrays = None
        self.pair_spin.setEnabled(False)
        self.frame_spin.setEnabled(False)
        self.reference_view.clear()
        self.observation_view.clear()
        self.preview_label.setText("Select and accept TIFF pairs to preview")

    def _start_preview(self, *_):
        if not self.accepted_pairs:
            return
        if self._preview_worker is not None and self._preview_worker.isRunning():
            self._preview_pending = True
            return
        index = self.pair_spin.value() - 1
        self.preview_label.setText(f"Loading pair {index + 1}…")
        worker = _PreviewWorker(self.accepted_pairs[index], self)
        self._preview_worker = worker
        worker.loaded.connect(self._receive_preview)
        worker.failed.connect(lambda error: self.preview_label.setText(f"Cannot preview: {error}"))
        worker.finished.connect(self._preview_finished)
        worker.start()

    def _preview_finished(self):
        worker = self._preview_worker
        self._preview_worker = None
        if worker is not None:
            worker.deleteLater()
        if self._preview_pending:
            self._preview_pending = False
            self._start_preview()

    def _receive_preview(self, arrays):
        if not self.accepted_pairs or self._preview_worker is None or (
            self.accepted_pairs[self.pair_spin.value() - 1] != self._preview_worker.pair
        ):
            return  # stale preview from a pair that was changed while loading
        self._preview_arrays = arrays
        reference, observation = arrays
        nframes = 1 if reference.ndim == 2 else reference.shape[0]
        self.frame_spin.blockSignals(True)
        self.frame_spin.setRange(1, nframes)
        self.frame_spin.setValue(1)
        self.frame_spin.setEnabled(nframes > 1)
        self.frame_spin.blockSignals(False)
        self._draw_preview()
        self.preview_label.setText(f"Real TIFF preview · {nframes} frame(s) · {reference.shape[-2:]} pixels")

    def _draw_preview(self, *_):
        if self._preview_arrays is None:
            return
        a, b = self._preview_arrays
        frame = self.frame_spin.value() - 1
        self.reference_view.set_array(a if a.ndim == 2 else a[frame])
        self.observation_view.set_array(b if b.ndim == 2 else b[frame])

    def histogram_options(self) -> HistogramOptions:
        return HistogramOptions(
            norm_sig_to_obs=self.norm_sig.isChecked(),
            normalize_everything=self.norm_all.isChecked(),
            clip=self.clip_spin.value() if self.clip_enable.isChecked() else None,
            crop_size=(self.crop_height.value(), self.crop_width.value())
                      if self.crop_enable.isChecked() else None,
            histogram_bins=self.bins_spin.value(),
        )

    def generate_histogram(self):
        if not self.accepted_pairs or self.is_busy():
            return
        try:
            options = self.histogram_options()
            self._scratch = tempfile.TemporaryDirectory(prefix="lisai-histogram-scratch-")
            root = Path(self._scratch.name)
            request = {
                "schema_version": 1, "operation": "histogram",
                "pairs": [{"reference": str(pair.reference), "observation": str(pair.observation)}
                          for pair in self.accepted_pairs],
                "options": asdict(options),
            }
            request_file = root / "request.json"
            request_file.write_text(json.dumps(request), encoding="utf-8")
            self.hist_log.clear()
            self.hist_status.setText("Generating histogram in a local subprocess…")
            self._set_running(True)
            worker = QtCore.QProcess(self)
            self._worker = worker
            worker.setProcessChannelMode(QtCore.QProcess.MergedChannels)
            worker.readyReadStandardOutput.connect(self._read_process_output)
            worker.errorOccurred.connect(self._process_error)
            worker.finished.connect(self._process_finished)
            worker.start(sys.executable, ["-m", "lisai.application.noise_calibration_worker",
                                          str(request_file), str(root)])
        except (ValueError, OSError) as exc:
            self.hist_status.setText(f"Histogram failed: {exc}")
            self._set_running(False)
            self._cleanup_scratch()

    def _set_running(self, running):
        self.generate_button.setEnabled(not running and bool(self.accepted_pairs))
        self.cancel_button.setEnabled(running)
        self.force_button.setEnabled(False)
        self.review_button.setEnabled(not running)
        self.accept_button.setEnabled(not running and self.pairing_plan is not None)
        self.strategy_combo.setEnabled(not running)
        self.export_button.setEnabled(not running)
        for path in self.paths:
            path.setEnabled(not running)
        for button in self.source_buttons:
            button.setEnabled(not running)
        self.pair_table.setEnabled(not running)
        for control in (self.norm_sig, self.norm_all, self.clip_enable, self.clip_spin,
                        self.crop_enable, self.crop_height, self.crop_width, self.bins_spin):
            control.setEnabled(not running)
        self.clip_spin.setEnabled(not running and self.clip_enable.isChecked())
        self.crop_height.setEnabled(not running and self.crop_enable.isChecked())
        self.crop_width.setEnabled(not running and self.crop_enable.isChecked())

    def _read_process_output(self):
        if self._worker is not None:
            message = bytes(self._worker.readAllStandardOutput()).decode("utf-8", errors="replace")
            self.hist_log.insertPlainText(message)
            self.hist_log.verticalScrollBar().setValue(self.hist_log.verticalScrollBar().maximum())

    def _process_error(self, error):
        if self._worker is None:
            return
        self.hist_status.setText(f"Histogram worker error: {self._worker.errorString()}")
        if error == QtCore.QProcess.FailedToStart:
            worker, self._worker = self._worker, None
            worker.deleteLater()
            self._set_running(False)
            self._cleanup_scratch()

    def _process_finished(self, exit_code, exit_status):
        self._read_process_output()
        worker = self._worker
        self._worker = None
        if worker is not None:
            worker.deleteLater()
        try:
            if exit_status != QtCore.QProcess.NormalExit or exit_code != 0:
                lines = self.hist_log.toPlainText().strip().splitlines()
                reason = lines[-1] if lines else f"Worker exited with code {exit_code}"
                raise RuntimeError(f"Histogram failed: {reason}")
            root = Path(self._scratch.name)
            result = np.load(root / "histogram.npy", allow_pickle=False).copy()
            details = json.loads((root / "histogram_result.json").read_text(encoding="utf-8"))
            if result.ndim != 3 or result.shape[0] != 3:
                raise ValueError(f"Invalid histogram worker result: {result.shape}")
            self.histogram_result = result
            self.histogram_metadata = details
            self.histogram_outdated = False
            self.histogram_view.set_array(np.log1p(np.maximum(result[0], 0)).T)
            self.histogram_info.setText(
                f"{details['frame_count']} paired frames · {details['pair_count']} TIFF pairs · "
                f"{result.shape[1]} × {result.shape[2]} bins · "
                f"signal range {details['min_signal']:.3g} to {details['max_signal']:.3g}")
            self.hist_status.setText("Histogram created. Export is optional; fitting comes next.")
            self.sections[1].set_summary(f"Histogram · {result.shape[1]} bins · unsaved")
            self.sections[2].set_summary("Histogram ready · fitting in next step")
            self.export_button.setVisible(True)
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            self.hist_status.setText(str(exc))
        finally:
            self._set_running(False)
            self._cleanup_scratch()

    def _cleanup_scratch(self):
        scratch, self._scratch = self._scratch, None
        if scratch is not None:
            scratch.cleanup()

    def stop_histogram(self):
        if self.is_busy():
            self._worker.terminate()
            self.hist_status.setText("Stopping histogram worker…")
            self.cancel_button.setEnabled(False)
            self.force_button.setEnabled(True)

    def force_stop_histogram(self):
        if self.is_busy():
            self._worker.kill()

    def is_busy(self) -> bool:
        return self._worker is not None and self._worker.state() != QtCore.QProcess.NotRunning

    def preview_busy(self) -> bool:
        return self._preview_worker is not None and self._preview_worker.isRunning()

    @property
    def has_unsaved_results(self) -> bool:
        return self.histogram_result is not None

    def export_histogram(self):
        if self.histogram_result is None or self.histogram_outdated or self.is_busy():
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export histogram (optional)", "Histogram.npy", "NumPy array (*.npy)")
        if not path:
            return
        try:
            destination = Path(path)
            if destination.suffix.lower() != ".npy":
                destination = destination.with_suffix(".npy")
            np.save(destination, self.histogram_result, allow_pickle=False)
            self.hist_status.setText(f"Histogram exported to {destination}. Session unchanged.")
        except (OSError, ValueError) as exc:
            self.hist_status.setText(f"Could not export histogram: {exc}")

    def discard_session(self):
        if self.is_busy():
            raise RuntimeError("Stop histogram creation before discarding the calibration session")
        if self.preview_busy():
            raise RuntimeError("Finish the TIFF preview before discarding the calibration session")
        self.accepted_pairs = ()
        self.pairing_plan = None
        self.histogram_result = None
        self.histogram_metadata = None  # normalization and stats from the worker
        self.histogram_outdated = False
        self._clear_preview()
        self.pair_table.setRowCount(0)
        self.pair_spin.setEnabled(False)
        self.frame_spin.setEnabled(False)
        self.generate_button.setEnabled(False)
        self.export_button.setVisible(False)
        self.hist_log.clear()
        self.sections[0].set_summary("No data loaded")
        self.sections[1].set_summary("No histogram")
        self.sections[2].set_summary("Not fitted")
        self.histogram_info.setText("No histogram computed")
        self.hist_status.setText("Confirm data pairs before creating a histogram.")
        for edit in self.paths:
            edit.blockSignals(True)
            edit.clear()
            edit.blockSignals(False)
        self.show_step(0)
