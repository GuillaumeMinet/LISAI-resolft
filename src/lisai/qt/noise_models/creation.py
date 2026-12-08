"""Reusable three-step paired-TIFF noise calibration editor.

Histogram and GMM operations run in private local subprocesses; only an
explicit final Save publishes a complete model in the selected workspace.
No dependency on the standalone LISAI application or ImProcess host.
"""
from __future__ import annotations

import json
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
from qtpy import QtCore, QtWidgets

from lisai.infra.cancellation import (
    CANCEL_FILE_ENV, is_cancel_acknowledged, request_cancel,
)

from lisai.application.noise_calibration import (
    GMMOptions, HistogramOptions, ImagePair, accept_pairs, load_pair_images, plan_tiff_pairs,
)
from .workspace import NoiseModelCreationShell
from .diagnostics import NoiseDiagnosticsViewer, GMMProgressView


from .image_view import ArrayImageView as _ArrayView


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


class _NoWheelComboBox(QtWidgets.QComboBox):
    """Prevent accidental correspondence changes during table scrolling."""

    def wheelEvent(self, event):
        if self.view().isVisible():
            super().wheelEvent(event)  # Normal browsing with the popup open.
        else:
            event.ignore()  # Scrolling the table must not silently change a pair.


class NoiseModelCreator(NoiseModelCreationShell):
    """Three-stage creation editor; stages never publish without explicit Save.

    ``histogram_result`` is an unsaved in-memory result. ``is_busy`` and
    ``has_unsaved_results`` allow any host to implement close/switch safeguards.
    """

    modelSaved = QtCore.Signal(str)
    busyChanged = QtCore.Signal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.settings = None
        self.fit_result = None
        self.fit_options_used = None
        self.fit_outdated = False
        self._histogram_saved = False
        self._fit_saved = False
        self._worker_kind = None
        self.pairing_plan = None
        self.accepted_pairs: tuple[ImagePair, ...] = ()
        self.histogram_result = None
        self.histogram_metadata = None  # normalization and stats from the worker
        self.histogram_outdated = False
        self._worker = None
        self._scratch = None
        self._cancel_file = None
        self._cancel_requested = False
        self._force_stop_requested = False
        self._preview_worker = None
        self._preview_arrays = None
        self._preview_pending = False
        self._build_data_form()
        self._build_histogram_form()
        self._build_fit_form()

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
        self._selected_files = {}  # Multi-file dialog selections, keyed by editor.
        self.source_buttons = []
        for label in ("Reference (high SNR)", "Noisy observation"):
            group = QtWidgets.QGroupBox(label, parent)
            row = QtWidgets.QHBoxLayout(group)
            edit = QtWidgets.QLineEdit(group)
            edit.setPlaceholderText("Choose TIFF files or a folder")
            edit.textEdited.connect(lambda _text, e=edit: self._source_edited(e))
            edit.textChanged.connect(self._input_changed)
            row.addWidget(edit, 1)
            file_button = QtWidgets.QPushButton("Files…", group)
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
        self.pair_table = QtWidgets.QTableWidget(0, 2, parent)
        self.pair_table.setHorizontalHeaderLabels(["Reference", "Observation (editable)"])
        self.pair_table.verticalHeader().setVisible(False)
        self.pair_table.horizontalHeader().setStretchLastSection(True)
        self.pair_table.setColumnWidth(0, 200)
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
        # Resize the complete plotting area relative to the status/log panel.
        # The heatmap and selected-bin plot remain equal-width neighbours.
        self.histogram_splitter = QtWidgets.QSplitter(QtCore.Qt.Vertical, self)
        self.histogram_splitter.setChildrenCollapsible(False)
        self.histogram_view = NoiseDiagnosticsViewer(self.histogram_splitter)
        self.histogram_splitter.addWidget(self.histogram_view)
        histogram_footer = QtWidgets.QWidget(self.histogram_splitter)
        footer_layout = QtWidgets.QVBoxLayout(histogram_footer)
        footer_layout.setContentsMargins(0, 0, 0, 0)
        footer_layout.setSpacing(2)
        self.histogram_info = QtWidgets.QLabel("No histogram computed", histogram_footer)
        self.histogram_info.setWordWrap(True)
        footer_layout.addWidget(self.histogram_info)
        self.hist_log = QtWidgets.QPlainTextEdit(histogram_footer)
        self.hist_log.setReadOnly(True)
        self.hist_log.setMinimumHeight(55)
        footer_layout.addWidget(self.hist_log, 1)
        self.histogram_splitter.addWidget(histogram_footer)
        self.histogram_splitter.setStretchFactor(0, 3)
        self.histogram_splitter.setStretchFactor(1, 1)
        self.histogram_splitter.setSizes([440, 110])
        viewer.addWidget(self.histogram_splitter, 1)

    def _build_fit_form(self):
        parent = self.sections[2].content
        layout = self._replace_section_message(2)
        defaults = GMMOptions()
        form = QtWidgets.QFormLayout()
        self.fit_controls = {}
        for label, key, minimum, maximum in (
            ("Gaussians", "gmm_n_gaussian", 1, 64),
            ("Polynomial coefficients", "gmm_n_coeff", 2, 64),
            ("Epochs", "gmm_n_epochs", 2, 1000000),
            ("Batch size", "gmm_batch_size", 1, 100000000),
            ("Diagnostic signal points", "gmm_plot_points", 1, 128),
        ):
            control = QtWidgets.QSpinBox(parent)
            control.setRange(minimum, maximum)
            control.setValue(getattr(defaults, key))
            form.addRow(label, control)
            self.fit_controls[key] = control
        for label, key, minimum, maximum, decimals in (
            ("Learning rate", "gmm_learning_rate", 0.000001, 100.0, 6),
            ("Minimum sigma", "gmm_min_sigma", 0.000001, 100000.0, 5),
        ):
            control = QtWidgets.QDoubleSpinBox(parent)
            control.setRange(minimum, maximum)
            control.setDecimals(decimals)
            control.setSingleStep(0.01)
            control.setValue(getattr(defaults, key))
            form.addRow(label, control)
            self.fit_controls[key] = control
        self.device_combo = QtWidgets.QComboBox(parent)
        self.device_combo.addItem("Auto (GPU if available)", "auto")
        self.device_combo.addItem("CPU", "cpu")
        self.device_combo.addItem("CUDA GPU", "cuda")
        form.addRow("Device", self.device_combo)
        self.fit_plot = QtWidgets.QCheckBox("Also save PNG/SVG diagnostic plots (optional; requires Matplotlib)", parent)
        self.fit_plot.setChecked(defaults.save_gmm_plot)
        layout.addLayout(form)
        layout.addWidget(self.fit_plot)
        for control in self.fit_controls.values():
            control.valueChanged.connect(self._fit_options_changed)
        self.device_combo.currentIndexChanged.connect(self._fit_options_changed)
        self.fit_plot.toggled.connect(self._fit_options_changed)
        buttons = QtWidgets.QHBoxLayout()
        self.fit_button = QtWidgets.QPushButton("Fit GMM", parent)
        self.fit_button.clicked.connect(self.start_gmm_fit)
        self.fit_button.setEnabled(False)
        buttons.addWidget(self.fit_button)
        self.fit_stop = QtWidgets.QPushButton("Stop", parent)
        self.fit_stop.clicked.connect(self.stop_histogram)
        self.fit_stop.setEnabled(False)
        buttons.addWidget(self.fit_stop)
        self.fit_force = QtWidgets.QPushButton("Force stop", parent)
        self.fit_force.clicked.connect(self.force_stop_histogram)
        self.fit_force.setEnabled(False)
        buttons.addWidget(self.fit_force)
        layout.addLayout(buttons)
        self.fit_status = QtWidgets.QLabel("Create a histogram before fitting.", parent)
        self.fit_status.setWordWrap(True)
        layout.addWidget(self.fit_status)
        layout.addWidget(QtWidgets.QLabel("Save only after fitting succeeds:", parent))
        self.model_name = QtWidgets.QLineEdit("noise_model", parent)
        self.model_name.setPlaceholderText("New noise-model name")
        layout.addWidget(self.model_name)
        self.numbered = QtWidgets.QCheckBox("Append a numeric suffix if the name exists", parent)
        layout.addWidget(self.numbered)
        self.save_model_button = QtWidgets.QPushButton("Save as new noise model…", parent)
        self.save_model_button.setEnabled(False)
        self.save_model_button.clicked.connect(self.save_new_model)
        layout.addWidget(self.save_model_button)

        viewer = self._replace_viewer_message(2)
        self.fit_result_label = QtWidgets.QLabel("Fit not started", self)
        self.fit_result_label.setWordWrap(True)
        viewer.addWidget(self.fit_result_label)
        self.fit_splitter = QtWidgets.QSplitter(QtCore.Qt.Vertical, self)
        self.fit_splitter.setChildrenCollapsible(False)
        self.fit_chart_stack = QtWidgets.QStackedWidget(self.fit_splitter)
        self.fit_progress = GMMProgressView(self.fit_chart_stack)
        self.fit_diagnostics = NoiseDiagnosticsViewer(self.fit_chart_stack)
        self.fit_diagnostics.clear("Fit GMM to compare empirical and fitted likelihoods.")
        self.fit_chart_stack.addWidget(self.fit_progress)
        self.fit_chart_stack.addWidget(self.fit_diagnostics)
        self.fit_chart_stack.setCurrentWidget(self.fit_diagnostics)
        self.fit_splitter.addWidget(self.fit_chart_stack)
        self.fit_log = QtWidgets.QPlainTextEdit(self.fit_splitter)
        self.fit_log.setReadOnly(True)
        self.fit_log.setMinimumHeight(60)
        self.fit_log.setPlaceholderText("Authentic GMM fitting output will appear here")
        self.fit_splitter.addWidget(self.fit_log)
        self.fit_splitter.setStretchFactor(0, 3)
        self.fit_splitter.setStretchFactor(1, 1)
        self.fit_splitter.setSizes([450, 150])
        viewer.addWidget(self.fit_splitter, 1)

    def gmm_options(self) -> GMMOptions:
        params = {key: control.value() for key, control in self.fit_controls.items()}
        return GMMOptions(**params, save_gmm_plot=self.fit_plot.isChecked())

    def _invalidate_fit(self):
        if self.fit_result is not None:
            self.fit_outdated = True
            self.fit_diagnostics._set_status("Showing outdated GMM diagnostics; refit before saving.")
            self.sections[2].set_summary("Outdated · refit required")
            self.fit_status.setText("GMM result outdated; refit before saving.")
        self.fit_button.setEnabled(self.histogram_result is not None and
                                   not self.histogram_outdated and not self.is_busy()
                                   and bool(self.accepted_pairs))
        self.save_model_button.setEnabled(False)

    def _fit_options_changed(self, *_):
        self._invalidate_fit()

    def start_gmm_fit(self):
        if self.is_busy() or not self.accepted_pairs or self.histogram_result is None or self.histogram_outdated:
            return
        try:
            options = self.gmm_options()
            self._invalidate_fit()
            self._scratch = tempfile.TemporaryDirectory(prefix="lisai-gmm-scratch-")
            root = Path(self._scratch.name)
            # Process transport only: never place intermediate GMMs in a model root.
            np.save(root / "histogram.npy", self.histogram_result, allow_pickle=False)
            (root / "histogram_result.json").write_text(json.dumps(self.histogram_metadata), encoding="utf-8")
            request = {
                "schema_version": 1, "operation": "gmm_fit", "device": self.device_combo.currentData(),
                "pairs": [{"reference": str(pair.reference), "observation": str(pair.observation)}
                          for pair in self.accepted_pairs],
                "options": asdict(self.histogram_options()),
                "gmm_options": asdict(options),
            }
            request_file = root / "request.json"
            request_file.write_text(json.dumps(request), encoding="utf-8")
            self.fit_log.clear()
            self.fit_progress.reset()
            self.fit_chart_stack.setCurrentWidget(self.fit_progress)
            self.fit_result_label.setText("Fitting GMM in isolated subprocess…")
            self.fit_status.setText("Fitting GMM; loss updates come from the numerical trainer.")
            self.show_step(2)
            self._worker_kind = "gmm_fit"
            worker = QtCore.QProcess(self)
            self._worker = worker
            self._set_running(True)
            worker.setProcessChannelMode(QtCore.QProcess.MergedChannels)
            self._configure_worker_cancel(worker, root)
            worker.readyReadStandardOutput.connect(self._read_process_output)
            worker.errorOccurred.connect(self._process_error)
            worker.finished.connect(self._process_finished)
            worker.start(sys.executable, ["-u", "-m", "lisai.application.noise_calibration_worker",
                                          str(request_file), str(root)])
        except (OSError, ValueError, TypeError) as exc:
            self.fit_status.setText(f"Could not start fitting: {exc}")
            worker, self._worker = self._worker, None
            self._worker_kind = None
            if worker is not None:
                worker.deleteLater()
            self._set_running(False)
            self._cleanup_scratch()

    def _gmm_process_finished(self, exit_code, exit_status):
        self._read_process_output()
        stop_outcome = self._cancel_outcome()
        worker, self._worker = self._worker, None
        self._worker_kind = None
        if worker is not None:
            worker.deleteLater()
        try:
            if stop_outcome:
                self.fit_status.setText(f"GMM fitting {stop_outcome}; no model was saved.")
                self.fit_result_label.setText("No completed GMM from this attempt")
                return
            if exit_code != 0 or exit_status != QtCore.QProcess.NormalExit:
                lines = self.fit_log.toPlainText().strip().splitlines()
                reason = lines[-1] if lines else f"Process exited with code {exit_code}"
                raise RuntimeError(reason)
            from lisai.application.noise_calibration import read_fitted_gmm
            self.fit_result = read_fitted_gmm(Path(self._scratch.name))
            self.fit_options_used = self.gmm_options()
            self.fit_outdated = False
            self._fit_saved = False
            self.sections[2].set_summary("GMM fitted · unsaved")
            self.fit_status.setText("GMM fitted. Review before saving as a new noise model.")
            self.fit_result_label.setText("Fitted GMM ready in this unsaved session.")
            try:
                self.fit_diagnostics.set_arrays(self.histogram_result, self.fit_result.parameters)
                self.fit_chart_stack.setCurrentWidget(self.fit_diagnostics)
            except (ValueError, RuntimeError, TypeError) as exc:
                # Viewing is optional: it must not turn a successful fit into
                # a failed model or prevent explicit saving.
                self.fit_diagnostics.clear(f"Fit succeeded; diagnostics unavailable: {exc}")
                self.fit_chart_stack.setCurrentWidget(self.fit_diagnostics)

        except (OSError, RuntimeError, ValueError, KeyError) as exc:
            self.fit_status.setText(f"GMM fitting failed or stopped: {exc}")
            self.fit_result_label.setText("No completed GMM from this attempt")
        finally:
            self._set_running(False)
            self._cleanup_scratch()

    def save_new_model(self):
        if (self.fit_result is None or self.fit_outdated or self.histogram_outdated
                or self.histogram_result is None or self.is_busy()):
            return
        from lisai.application.noise_calibration import save_session_noise_model
        from lisai.data.noise_model.io import _select_noise_model_destination
        from lisai.infra.paths import Paths
        name = self.model_name.text().strip()
        try:
            from lisai.application.noise_calibration import _safe_model_name
            _safe_model_name(name)
            destination = _select_noise_model_destination(
                Paths(self.settings).noise_model_dir(noiseModel_name=name),
                overwrite=False, numbered=self.numbered.isChecked(),
            )
        except (OSError, ValueError, RuntimeError, FileExistsError) as exc:
            QtWidgets.QMessageBox.warning(self, "Cannot save noise model", str(exc))
            return
        if QtWidgets.QMessageBox.question(
            self, "Save new noise model?",
            f"Save complete noise model as '{destination.name}' in\n{destination}?",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No, QtWidgets.QMessageBox.No,
        ) != QtWidgets.QMessageBox.Yes:
            return
        try:
            from lisai.application.noise_calibration import HistogramResult
            data = self.histogram_metadata
            histogram = HistogramResult(
                histogram=self.histogram_result, norm_prm=data["norm_prm"],
                pair_count=data["pair_count"], frame_count=data["frame_count"],
                spatial_shape=tuple(data["spatial_shape"]),
                min_signal=data["min_signal"], max_signal=data["max_signal"],
                avg_signal=data["avg_signal"], avg_observation=data["avg_observation"],
            )
            saved = save_session_noise_model(
                settings=self.settings, name=name, pairs=self.accepted_pairs,
                pairing_strategy=self.strategy_combo.currentData(),
                histogram_options=self.histogram_options(), histogram_result=histogram,
                fit_options=self.fit_options_used, fitted=self.fit_result,
                numbered=self.numbered.isChecked(),
            )
        except (OSError, ValueError, RuntimeError, TypeError, KeyError) as exc:
            QtWidgets.QMessageBox.warning(self, "Could not save noise model", str(exc))
            return
        self._histogram_saved = True
        self._fit_saved = True
        self.fit_status.setText(f"Noise model saved at {saved}")
        self.sections[2].set_summary(f"Saved · {saved.name}")
        self.modelSaved.emit(saved.name)

    def _browse_start_directory(self, edit):
        selected = self._selected_files.get(edit)
        if selected:
            return str(selected[0].parent)
        path = Path(edit.text().strip()).expanduser()
        return str(path if path.is_dir() else path.parent)

    def _source_edited(self, edit):
        self._selected_files.pop(edit, None)
        edit.setToolTip(edit.text())

    def _choose_file(self, edit):
        # The source field stays concise; the complete selections are retained
        # as real paths, never parsed from a presentation-only summary string.
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self, "Choose TIFF files", self._browse_start_directory(edit),
            "TIFF images (*.tif *.tiff)")
        if not paths:
            return
        selected = tuple(Path(path).expanduser().resolve() for path in paths)
        self._selected_files[edit] = selected
        edit.blockSignals(True)
        edit.setText(str(selected[0]) if len(selected) == 1 else f"{len(selected)} TIFF files selected")
        edit.setToolTip("\n".join(str(path) for path in selected))
        edit.blockSignals(False)
        self._input_changed()

    def _choose_folder(self, edit):
        path = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Choose TIFF folder", self._browse_start_directory(edit))
        if path:
            self._selected_files.pop(edit, None)
            edit.blockSignals(True)
            edit.setText(path)
            edit.setToolTip(path)
            edit.blockSignals(False)
            self._input_changed()

    def _source_value(self, edit):
        return self._selected_files.get(edit, edit.text().strip())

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
        self._invalidate_fit()
        if self.histogram_result is None:
            return
        self.histogram_outdated = True
        self.fit_button.setEnabled(False)
        self.sections[1].set_summary("Outdated · recreate histogram")
        self.sections[2].set_summary("No current histogram · fitting unavailable")
        self.hist_status.setText("Histogram outdated — regenerate after updating settings or pairs.")
        self.histogram_info.setText("Displaying an outdated histogram. Regenerate before using or exporting it.")
        self.histogram_view._set_status("Outdated histogram: recreate before fitting or exporting.")
        self.export_button.setVisible(False)

    def review_pairs(self):
        try:
            plan = plan_tiff_pairs(self._source_value(self.paths[0]),
                                   self._source_value(self.paths[1]),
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
            reference_item = QtWidgets.QTableWidgetItem(
                plan.display_name(proposal.reference, reference=True))
            reference_item.setFlags(reference_item.flags() & ~QtCore.Qt.ItemIsEditable)
            reference_item.setToolTip(str(proposal.reference))
            self.pair_table.setItem(row, 0, reference_item)
            combo = _NoWheelComboBox(self.pair_table)
            combo.addItem("— Unmatched / skip —", None)
            # Include every observation for deliberate manual correction, even
            # those not suggested by the matcher.
            for path in plan.observations:
                combo.addItem(plan.display_name(path, reference=False), str(path))
                combo.setItemData(combo.count() - 1, str(path), QtCore.Qt.ToolTipRole)
            if proposal.observation:
                combo.setCurrentIndex(combo.findData(str(proposal.observation)))
            combo.currentIndexChanged.connect(self._review_edited)
            self.pair_table.setCellWidget(row, 1, combo)
            if proposal.status == "ambiguous":
                combo.setToolTip(f"{len(proposal.candidates)} possible matches; select one explicitly")
            elif proposal.status == "unmatched":
                combo.setToolTip("No match proposed; select an observation or leave unmatched")
            else:
                combo.setToolTip("Review this match before accepting. Mouse wheel cannot change it.")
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
        selected = [self.pair_table.cellWidget(row, 1).currentData()
                    for row in range(self.pair_table.rowCount())]
        selected = [path for path in selected if path]
        self.pair_info.setText(
            f"{len(selected)} selected pairs / {len(self.pairing_plan.references)} references; "
            f"{len(self.pairing_plan.observations) - len(set(selected))} observations not selected. "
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
        self.busyChanged.emit(True)

    def _preview_finished(self):
        worker = self._preview_worker
        self._preview_worker = None
        if worker is not None:
            worker.deleteLater()
        if self._preview_pending:
            self._preview_pending = False
            self._start_preview()
        self.busyChanged.emit(self.is_busy() or self.preview_busy())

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
            self._invalidate_fit()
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
            self._worker_kind = "histogram"
            worker = QtCore.QProcess(self)
            self._worker = worker
            self._set_running(True)
            worker.setProcessChannelMode(QtCore.QProcess.MergedChannels)
            self._configure_worker_cancel(worker, root)
            worker.readyReadStandardOutput.connect(self._read_process_output)
            worker.errorOccurred.connect(self._process_error)
            worker.finished.connect(self._process_finished)
            worker.start(sys.executable, ["-m", "lisai.application.noise_calibration_worker",
                                          str(request_file), str(root)])
        except (ValueError, OSError) as exc:
            self.hist_status.setText(f"Histogram failed: {exc}")
            worker, self._worker = self._worker, None
            self._worker_kind = None
            if worker is not None:
                worker.deleteLater()
            self._set_running(False)
            self._cleanup_scratch()

    def _configure_worker_cancel(self, worker, scratch_dir: Path):
        # Per-operation token: never leak cancellation into unrelated processes.
        self._cancel_file = scratch_dir / "stop.request"
        self._cancel_requested = False
        self._force_stop_requested = False
        environment = QtCore.QProcessEnvironment.systemEnvironment()
        environment.insert(CANCEL_FILE_ENV, str(self._cancel_file))
        worker.setProcessEnvironment(environment)

    def _cancel_outcome(self) -> str | None:
        if self._force_stop_requested:
            return "force stopped"
        if self._cancel_file is not None and is_cancel_acknowledged(self._cancel_file):
            return "stopped"
        return None

    def _set_running(self, running):
        self.generate_button.setEnabled(not running and bool(self.accepted_pairs))
        self.cancel_button.setEnabled(running and self._worker_kind == "histogram")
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
        self.fit_button.setEnabled(not running and self.histogram_result is not None
                                   and not self.histogram_outdated and bool(self.accepted_pairs))
        self.save_model_button.setEnabled(not running and self.fit_result is not None
                                          and not self.fit_outdated and not self.histogram_outdated)
        self.fit_stop.setEnabled(running and self._worker_kind == "gmm_fit")
        self.fit_force.setEnabled(False)
        self.model_name.setEnabled(not running)
        self.numbered.setEnabled(not running)
        for control in self.fit_controls.values():
            control.setEnabled(not running)
        self.device_combo.setEnabled(not running)
        self.fit_plot.setEnabled(not running)
        self.busyChanged.emit(bool(running) or self.preview_busy())

    def _read_process_output(self):
        if self._worker is not None:
            message = bytes(self._worker.readAllStandardOutput()).decode("utf-8", errors="replace")
            log = self.fit_log if self._worker_kind == "gmm_fit" else self.hist_log
            log.insertPlainText(message)
            log.verticalScrollBar().setValue(log.verticalScrollBar().maximum())
            if self._worker_kind == "gmm_fit":
                self.fit_progress.feed_output(message)

    def _process_error(self, error):
        if self._worker is None:
            return
        (self.fit_status if self._worker_kind == "gmm_fit" else self.hist_status).setText(
            f"Calibration worker error: {self._worker.errorString()}")
        if error == QtCore.QProcess.FailedToStart:
            worker, self._worker = self._worker, None
            self._worker_kind = None
            worker.deleteLater()
            self._set_running(False)
            self._cleanup_scratch()

    def _process_finished(self, exit_code, exit_status):
        if self._worker_kind == "gmm_fit":
            return self._gmm_process_finished(exit_code, exit_status)
        self._read_process_output()
        stop_outcome = self._cancel_outcome()
        worker = self._worker
        self._worker = None
        self._worker_kind = None
        if worker is not None:
            worker.deleteLater()
        try:
            if stop_outcome:
                self.hist_status.setText(f"Histogram computation {stop_outcome}; no result saved.")
                return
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
            self._histogram_saved = False
            self.histogram_view.set_arrays(result)
            self.fit_diagnostics.set_arrays(result)
            self.histogram_info.setText(
                f"{details['frame_count']} paired frames · {details['pair_count']} TIFF pairs · "
                f"{result.shape[1]} × {result.shape[2]} bins · "
                f"signal range {details['min_signal']:.3g} to {details['max_signal']:.3g}")
            self.hist_status.setText("Histogram created. Export is optional; fitting comes next.")
            self.sections[1].set_summary(f"Histogram · {result.shape[1]} bins · unsaved")
            self.sections[2].set_summary("Histogram ready · fit GMM")
            self.export_button.setVisible(True)
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            self.hist_status.setText(str(exc))
        finally:
            self._set_running(False)
            self._cleanup_scratch()

    def _cleanup_scratch(self):
        self._cancel_file = None
        self._cancel_requested = False
        self._force_stop_requested = False
        scratch, self._scratch = self._scratch, None
        if scratch is not None:
            scratch.cleanup()

    def stop_histogram(self):
        if self.is_busy():
            self._cancel_requested = True
            try:
                request_cancel(self._cancel_file)
                message = "Stop requested; waiting for a safe computation boundary…"
            except (OSError, TypeError) as exc:
                message = f"Could not request graceful stop: {exc}. Use Force stop."
            if self._worker_kind == "gmm_fit":
                self.fit_status.setText(message)
                self.fit_stop.setEnabled(False)
                self.fit_force.setEnabled(True)
            else:
                self.hist_status.setText(message)
                self.cancel_button.setEnabled(False)
                self.force_button.setEnabled(True)

    def force_stop_histogram(self):
        if self.is_busy():
            self._force_stop_requested = True
            self._worker.kill()

    def shutdown(self):
        """Reap active workers on application exit, not merely when hiding a page."""
        worker = self._worker
        if worker is not None:
            self.stop_histogram()
            if not worker.waitForFinished(1500):
                self._force_stop_requested = True
                worker.kill()
                worker.waitForFinished(1500)
        self._preview_pending = False
        preview = self._preview_worker
        if preview is not None:
            preview.wait()

    def is_busy(self) -> bool:
        return self._worker is not None

    def preview_busy(self) -> bool:
        return self._preview_worker is not None and self._preview_worker.isRunning()

    @property
    def has_unsaved_results(self) -> bool:
        return ((self.histogram_result is not None and not self._histogram_saved)
                or (self.fit_result is not None and not self._fit_saved))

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
            raise RuntimeError("Stop noise-model computation before discarding the calibration session")
        if self.preview_busy():
            raise RuntimeError("Finish the TIFF preview before discarding the calibration session")
        self.accepted_pairs = ()
        self.pairing_plan = None
        self.histogram_result = None
        self.histogram_metadata = None  # normalization and stats from the worker
        self.histogram_outdated = False
        self.fit_result = None
        self.fit_options_used = None
        self.fit_outdated = False
        self._histogram_saved = False
        self._fit_saved = False
        self.fit_diagnostics.clear("Fit GMM to compare empirical and fitted likelihoods.")
        self.fit_progress.reset()
        self.fit_chart_stack.setCurrentWidget(self.fit_diagnostics)
        self.histogram_view.clear()
        self.fit_log.clear()
        self.fit_result_label.setText("Fit not started")
        self.fit_status.setText("Create a histogram before fitting.")
        self.save_model_button.setEnabled(False)
        self.fit_button.setEnabled(False)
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
        self._selected_files.clear()
        for edit in self.paths:
            edit.blockSignals(True)
            edit.clear()
            edit.setToolTip("")
            edit.blockSignals(False)
        self.show_step(0)
