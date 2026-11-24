"""Reusable Train and Restore controls, independent of TIFF dialogs and ImProcess.

The host supplies recording paths (or named arrays); this widget owns a quick
snapshot, a reviewed quick-training configuration, the common
TrainingSession, and restoration.
All expensive copying, preflight and prediction occur off the GUI thread.
"""
from __future__ import annotations

from pathlib import Path

from qtpy import QtCore, QtWidgets

from lisai.application import (
    QuickTrainingRequest, validate_quick_training_preflight, create_quick_training_snapshot,
    list_quick_snapshot_summaries, list_usable_training_runs, list_user_training_configs,
    load_quick_training_snapshot, plan_restore_from_run, preview_quick_training,
    prepare_training_submission, validate_training_submission,
    restore_quick_training, training_command,
)
from lisai.qt.training_session import get_training_session


class _QuickPrepareWorker(QtCore.QThread):
    succeeded = QtCore.Signal(object, object)
    failed = QtCore.Signal(str)

    def __init__(self, settings, *, inputs, snapshot_name, data_format, source_config, experiment_name,
                 restore_after_training):
        super().__init__()
        self.settings = settings
        self.inputs = tuple(inputs) if inputs is not None else None
        self.snapshot_name = snapshot_name
        self.data_format = data_format
        self.source_config = Path(source_config)
        self.experiment_name = experiment_name or None
        self.restore_after_training = restore_after_training

    def run(self):
        snapshot = None
        try:
            snapshot = (create_quick_training_snapshot(
                self.inputs, settings=self.settings, name=self.snapshot_name,
                data_type="recon", data_format=self.data_format,
            ) if self.inputs is not None else load_quick_training_snapshot(self.settings, self.snapshot_name))
            request = QuickTrainingRequest(
                snapshot_name=snapshot.name, source_config=self.source_config,
                experiment_name=self.experiment_name,
                restore_after_training=self.restore_after_training,
            )
            preview = preview_quick_training(request, settings=self.settings)
            self.succeeded.emit(snapshot, preview)
        except Exception as exc:
            extra = (f" Snapshot {snapshot.name!r} was retained." if snapshot is not None else "")
            self.failed.emit(f"{type(exc).__name__}: {exc}{extra}")


class _QuickRestoreWorker(QtCore.QThread):
    succeeded = QtCore.Signal(object)
    failed = QtCore.Signal(str)

    def __init__(self, settings, *, run_id, snapshot_name):
        super().__init__()
        self.settings = settings
        self.run_id = run_id
        self.snapshot_name = snapshot_name

    def run(self):
        try:
            plan = plan_restore_from_run(
                settings=self.settings, run_id=self.run_id, snapshot_name=self.snapshot_name,
            )
            self.succeeded.emit(restore_quick_training(plan, settings=self.settings))
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class TrainAndRestoreWidget(QtWidgets.QWidget):
    """Host-independent quick training and optional restoration.

    ``set_recordings`` accepts Paths or (filename, ndarray) recording sources;
    no TIFF chooser, viewer, or ImProcess types are imported here. Hosts may
    request picking files via ``chooseFilesRequested`` and ``chooseFolderRequested``.
    """

    chooseFilesRequested = QtCore.Signal()
    chooseFolderRequested = QtCore.Signal()
    resultsReady = QtCore.Signal(object)
    openRestoredRequested = QtCore.Signal(object, str)
    editConfigRequested = QtCore.Signal(str)
    busyChanged = QtCore.Signal(bool)

    def __init__(self, settings, parent=None, *, session=None):
        super().__init__(parent)
        self.settings = settings
        self.session = session or get_training_session()
        self._inputs = []
        self._preview = None
        self._snapshot = None
        self._prepare_worker = None
        self._restore_worker = None
        self._quick_run_id = None
        self._quick_snapshot_name = None
        self._auto_restore = False
        self._last_restore = None
        outer = QtWidgets.QVBoxLayout(self)
        scroll = QtWidgets.QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        outer.addWidget(scroll, 1)
        content = QtWidgets.QWidget(scroll)
        layout = QtWidgets.QVBoxLayout(content)
        scroll.setWidget(content)
        info = QtWidgets.QLabel(
            "Train an existing unsupervised HDN configuration directly on reconstructed "
            "recordings. At least two independent TIFF files are required. "
            "Files are preserved in an unregistered, unprepared snapshot.", self)
        info.setWordWrap(True)
        layout.addWidget(info)
        source_row = QtWidgets.QHBoxLayout()
        self.files_button = QtWidgets.QPushButton("Add TIFF files…", self)
        self.folder_button = QtWidgets.QPushButton("Add TIFF folder…", self)
        self.remove_button = QtWidgets.QPushButton("Remove selected", self)
        for button in (self.files_button, self.folder_button, self.remove_button):
            source_row.addWidget(button)
        source_row.addStretch()
        layout.addLayout(source_row)
        self.sources = QtWidgets.QListWidget(self)
        self.sources.setMaximumHeight(170)
        layout.addWidget(self.sources)
        self.files_button.clicked.connect(self.chooseFilesRequested.emit)
        self.folder_button.clicked.connect(self.chooseFolderRequested.emit)
        self.remove_button.clicked.connect(self.remove_selected)
        form = QtWidgets.QFormLayout()
        self.format_combo = QtWidgets.QComboBox(self)
        self.format_combo.addItem("Timelapses (TYX)", "timelapse")
        self.format_combo.addItem("Single images (YX)", "single")
        form.addRow("Recording format", self.format_combo)
        self.snapshot_combo = QtWidgets.QComboBox(self)
        self.snapshot_combo.addItem("New snapshot from the selected recordings", "")
        form.addRow("Snapshot", self.snapshot_combo)
        self.refresh_snapshots_button = QtWidgets.QPushButton("Refresh snapshots", self)
        form.addRow("", self.refresh_snapshots_button)
        self.config_combo = QtWidgets.QComboBox(self)
        config_row = QtWidgets.QHBoxLayout()
        config_row.addWidget(self.config_combo, 1)
        self.edit_config_button = QtWidgets.QPushButton("View/edit advanced…", self)
        config_row.addWidget(self.edit_config_button)
        form.addRow("Existing training YAML", config_row)
        self.edit_config_button.clicked.connect(self._edit_config)
        self.config_refresh = QtWidgets.QPushButton("Refresh configurations", self)
        form.addRow("", self.config_refresh)
        self.experiment_name = QtWidgets.QLineEdit(self)
        self.experiment_name.setPlaceholderText("Use experiment name from existing YAML")
        form.addRow("Experiment name override", self.experiment_name)
        self.after_training = QtWidgets.QCheckBox("Restore selected recordings after training", self)
        self.after_training.setChecked(True)
        form.addRow("", self.after_training)
        layout.addLayout(form)
        self.prepare_button = QtWidgets.QPushButton("1 · Create/reopen snapshot and preview training", self)
        layout.addWidget(self.prepare_button)
        self.preview_text = QtWidgets.QPlainTextEdit(self)
        self.preview_text.setReadOnly(True)
        self.preview_text.setMinimumHeight(85)
        self.preview_text.setMaximumHeight(155)
        self.preview_text.setPlaceholderText("Review source YAML, snapshot, splits and changed fields before training.")
        layout.addWidget(self.preview_text)
        row = QtWidgets.QHBoxLayout()
        self.train_button = QtWidgets.QPushButton("2 · Start training", self)
        self.restore_button = QtWidgets.QPushButton("Restore / retry from completed run", self)
        self.stop_button = QtWidgets.QPushButton("Stop training…", self)
        for button in (self.train_button, self.restore_button, self.stop_button):
            row.addWidget(button)
        layout.addLayout(row)
        run_row = QtWidgets.QHBoxLayout()
        self.run_combo = QtWidgets.QComboBox(self)
        self.refresh_runs_button = QtWidgets.QPushButton("Refresh runs", self)
        run_row.addWidget(self.run_combo, 1)
        run_row.addWidget(self.refresh_runs_button)
        layout.addLayout(run_row)
        self.output_combo = QtWidgets.QComboBox(self)
        self.view_button = QtWidgets.QPushButton("View selected restoration in Inference", self)
        output_row = QtWidgets.QHBoxLayout()
        output_row.addWidget(self.output_combo, 1)
        output_row.addWidget(self.view_button)
        layout.addLayout(output_row)
        self.view_button.clicked.connect(self._view_restored)
        self.refresh_runs_button.clicked.connect(self.refresh_runs)
        self.status = QtWidgets.QLabel("Choose at least two recordings and an existing HDN configuration.", self)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.log = QtWidgets.QPlainTextEdit(self)
        self.log.setReadOnly(True)
        self.log.document().setMaximumBlockCount(1600)
        self.log.setMaximumHeight(170)
        layout.addWidget(self.log)
        layout.addStretch()
        self.refresh_snapshots_button.clicked.connect(self.refresh_snapshots)
        self.config_refresh.clicked.connect(self.refresh_configs)
        self.config_combo.currentIndexChanged.connect(self._invalidate_preview)
        self.snapshot_combo.currentIndexChanged.connect(self._snapshot_selected)
        self.format_combo.currentIndexChanged.connect(self._invalidate_preview)
        self.experiment_name.textChanged.connect(self._invalidate_preview)
        self.after_training.toggled.connect(self._invalidate_preview)
        self.prepare_button.clicked.connect(self.prepare)
        self.train_button.clicked.connect(self.start_training)
        self.restore_button.clicked.connect(self.restore)
        self.stop_button.clicked.connect(self.stop_training)
        self.session.changed.connect(self._session_changed)
        self.session.log_appended.connect(self._log_output)
        self.refresh_configs()
        self.refresh_snapshots()
        if self.session.log_text:
            self.log.setPlainText(self.session.log_text)
        self._sync()

    def set_recordings(self, recordings):
        """Replace input candidates; preserving a prepared snapshot is deliberate."""
        if self.is_busy() or self.session.is_active():
            raise RuntimeError("Cannot change recordings while a workflow is active.")
        from lisai.data.import_training import _safe_filename
        from lisai.application.datasets import TrainingRecording
        import numpy as np
        import tifffile
        formatted = []
        normalized = []
        expected = ('Y', 'X') if self.format_combo.currentData() == 'single' else ('T', 'Y', 'X')
        for index, item in enumerate(recordings, 1):
            if isinstance(item, TrainingRecording):
                if tuple(item.axes) != expected:
                    raise ValueError(f"{item.name}: axes {item.axes!r}, expected {expected!r}.")
                name = item.name or f'recording_{index:04d}.tif'
                if not name.lower().endswith(('.tif', '.tiff')):
                    name += '.tif'
                item = (name, np.asarray(item.data))
            normalized.append(item)
            if isinstance(item, (str, Path)):
                path = Path(item).expanduser().resolve()
                if not path.is_file():
                    raise FileNotFoundError(path)
                _safe_filename(path.name)
                with tifffile.TiffFile(path) as tif:
                    if len(tif.series) != 1:
                        raise ValueError(f"{path.name}: expected a single TIFF series.")
                    series = tif.series[0]
                    formatted.append(f"{path.name} · {series.axes} · {series.shape} · {series.dtype}")
            elif isinstance(item, tuple) and len(item) == 2 and isinstance(item[1], np.ndarray):
                name, array = item
                _safe_filename(name if name.lower().endswith(('.tif', '.tiff')) else name + '.tif')
                formatted.append(f"{name} · {'YX' if array.ndim == 2 else 'TYX' if array.ndim == 3 else '?'} · {array.shape} · {array.dtype}")
            elif isinstance(item, np.ndarray):
                formatted.append(f"Array · {item.shape} · {item.dtype}")
            else:
                raise TypeError(f"Unsupported quick recording input: {type(item).__name__}")
        self._inputs = normalized
        self.sources.clear()
        self.sources.addItems(formatted)
        self._quick_snapshot_name = None
        self.snapshot_combo.setCurrentIndex(0)
        self._invalidate_preview()

    def add_recordings(self, recordings):
        combined = list(self._inputs)
        prior_files = {Path(item).expanduser().resolve() for item in combined
                       if isinstance(item, (str, Path))}
        for item in recordings:
            if isinstance(item, (str, Path)):
                resolved = Path(item).expanduser().resolve()
                if resolved in prior_files:
                    continue
                prior_files.add(resolved)
            combined.append(item)
        self.set_recordings(combined)

    def remove_selected(self):
        remove = {self.sources.row(item) for item in self.sources.selectedItems()}
        self.set_recordings([item for i, item in enumerate(self._inputs) if i not in remove])

    def _snapshot_selected(self, *_):
        name = self.snapshot_combo.currentData()
        self.sources.setEnabled(not bool(name))
        self.files_button.setEnabled(not bool(name) and not self.is_busy())
        self.folder_button.setEnabled(not bool(name) and not self.is_busy())
        self.remove_button.setEnabled(not bool(name) and not self.is_busy())
        self.format_combo.setEnabled(not bool(name) and not self.is_busy())
        self._invalidate_preview()
        self.refresh_runs()

    def refresh_snapshots(self):
        previous = self.snapshot_combo.currentData()
        self.snapshot_combo.blockSignals(True)
        self.snapshot_combo.clear()
        self.snapshot_combo.addItem("New snapshot from selected recordings", "")
        try:
            snapshots = list_quick_snapshot_summaries(self.settings)
            for snapshot in snapshots:
                self.snapshot_combo.addItem(
                    f"{snapshot.name} ({snapshot.recording_count} files, {snapshot.data_format})", snapshot.name)
            index = self.snapshot_combo.findData(previous)
            if index >= 0:
                self.snapshot_combo.setCurrentIndex(index)
        except Exception as exc:
            self.status.setText(f"Cannot list quick snapshots: {exc}")
        finally:
            self.snapshot_combo.blockSignals(False)
        self._snapshot_selected()

    def refresh_configs(self):
        previous = self.config_combo.currentData()
        self.config_combo.blockSignals(True)
        self.config_combo.clear()
        for label, path in list_user_training_configs(self.settings):
            self.config_combo.addItem(label, str(path))
        index = self.config_combo.findData(previous)
        if index >= 0:
            self.config_combo.setCurrentIndex(index)
        self.config_combo.blockSignals(False)
        self._invalidate_preview()

    def _invalidate_preview(self, *_):
        self._preview = None
        self.preview_text.clear()
        self._sync()

    def _sync(self):
        active = self.session.is_active()
        busy = self.is_busy()
        self.prepare_button.setEnabled(not busy and not active and self.config_combo.currentData() is not None)
        self.train_button.setEnabled(not busy and not active and self._preview is not None)
        self.restore_button.setEnabled(not busy and not active and bool(self.run_combo.currentData())
                                       and bool(self.snapshot_combo.currentData() or self._quick_snapshot_name))
        self.view_button.setEnabled(not busy and self._last_restore is not None
                                    and bool(self.output_combo.currentData()))
        self.refresh_runs_button.setEnabled(not busy and not active)
        self.stop_button.setEnabled(active)
        for control in (self.config_combo, self.edit_config_button, self.experiment_name, self.after_training,
                        self.snapshot_combo, self.refresh_snapshots_button, self.config_refresh):
            control.setEnabled(not busy and not active)
        self._snapshot_selected_controls(not busy and not active)

    def _snapshot_selected_controls(self, enabled):
        fresh = not bool(self.snapshot_combo.currentData())
        for control in (self.files_button, self.folder_button, self.remove_button,
                        self.sources, self.format_combo):
            control.setEnabled(enabled and fresh)

    def is_busy(self):
        return self._prepare_worker is not None or self._restore_worker is not None

    def prepare(self):
        if self.is_busy() or self.session.is_active():
            return
        config = self.config_combo.currentData()
        snapshot_name = self.snapshot_combo.currentData() or None
        if not config:
            self.status.setText("Select an existing training configuration.")
            return
        if snapshot_name is None and len(self._inputs) < 2:
            self.status.setText("Quick HDN needs at least two independent TIFF recordings; no snapshot was created.")
            return
        if snapshot_name is not None:
            # Stored snapshots can contain one file, but Quick HDN cannot train on it.
            try:
                if len(load_quick_training_snapshot(self.settings, snapshot_name).recording_paths) < 2:
                    raise ValueError("Quick HDN needs at least two independent recordings.")
            except Exception as exc:
                self.status.setText(str(exc))
                return
        worker = _QuickPrepareWorker(
            self.settings, inputs=self._inputs if snapshot_name is None else None,
            snapshot_name=snapshot_name, data_format=self.format_combo.currentData(),
            source_config=config, experiment_name=self.experiment_name.text().strip(),
            restore_after_training=self.after_training.isChecked(),
        )
        self._prepare_worker = worker
        worker.succeeded.connect(self._prepared)
        worker.failed.connect(self._prepare_failed)
        worker.finished.connect(lambda: self._worker_done("_prepare_worker", worker))
        self.status.setText("Copying/verifying snapshot and validating existing HDN configuration…")
        self.busyChanged.emit(True)
        self._sync()
        worker.start()

    def _prepared(self, snapshot, preview):
        self._snapshot = snapshot
        # Select the newly created snapshot without discarding the reviewed
        # preview, so editing the config does not accidentally copy it again.
        self.refresh_snapshots()
        with QtCore.QSignalBlocker(self.snapshot_combo):
            index = self.snapshot_combo.findData(snapshot.name)
            if index >= 0:
                self.snapshot_combo.setCurrentIndex(index)
        self._snapshot_selected_controls(not self.is_busy() and not self.session.is_active())
        splits = preview.split_preview.get('splits', {})
        counts = ', '.join(f"{name}={len(splits.get(name, []))}" for name in ('train', 'val', 'test'))
        changes = "\n".join(
            f"  {key}: {item['before']!r} → {item['after']!r}"
            for key, item in preview.changes.items()
        )
        self.preview_text.setPlainText(
            f"Source: {preview.request.source_config}\nSnapshot: {snapshot.name} "
            f"({len(snapshot.recording_paths)} files; {snapshot.data_type}; unprepared)\n"
            f"Split: {counts}\n"
            "Submitted YAML: frozen internally when training starts\n"
            f"Changes:\n{changes or '  No data changes'}\n"
            + "\n".join(preview.warnings)
        )
        self._quick_snapshot_name = snapshot.name
        self._preview = preview  # refresh_snapshots invalidates the previous preview
        self.refresh_runs()
        self.status.setText("Preflight passed. Review the changes, then Start training.")
        # Do not change snapshot selection: selection changes invalidate preview.
        self._sync()

    def _prepare_failed(self, message):
        self.status.setText("Cannot prepare quick training: " + message)
        self._invalidate_preview()

    def _worker_done(self, attribute, worker):
        if getattr(self, attribute) is worker:
            setattr(self, attribute, None)
        worker.deleteLater()
        self.busyChanged.emit(self.is_busy())
        self._sync()

    def start_training(self):
        preview = self._preview
        if preview is None or self.is_busy() or self.session.is_active():
            return
        if QtWidgets.QMessageBox.question(
            self, "Start quick training?",
            f"Train using snapshot {preview.request.snapshot_name!r}?\n"
            "LISAI will freeze the reviewed YAML as a submission snapshot. "
            "The original training YAML remains unchanged.",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No, QtWidgets.QMessageBox.No,
        ) != QtWidgets.QMessageBox.Yes:
            return
        try:
            # The snapshot and source YAML must still match the reviewed preflight.
            effective_yaml = validate_quick_training_preflight(preview, settings=self.settings)
            submission = prepare_training_submission(
                settings=self.settings, config_text=effective_yaml,
                source_config=preview.request.source_config,
            )
            plan = validate_training_submission(submission, settings=self.settings)
            command = training_command(self.settings, plan)
            run_ids = {entry['run_id'] for entry in list_usable_training_runs(self.settings)}
            self._auto_restore = preview.request.restore_after_training
            self._quick_snapshot_name = preview.request.snapshot_name
            self._quick_run_id = None
            self.session.start(
                settings=self.settings, plan=plan, command=command,
                run_ids_before=run_ids, run_dir=plan.run_dir,
                on_completed=self._training_completed,
            )
            self._preview = None
            self.status.setText(
                f"Training submitted as {submission.submission_id}. "
                "The quick snapshot and frozen configuration are retained."
            )
        except Exception as exc:
            self.status.setText(f"Cannot start quick training: {type(exc).__name__}: {exc}")
        self._sync()

    def _training_completed(self, run_id):
        self._quick_run_id = run_id
        self.refresh_runs()
        self.status.setText(f"Quick training completed. Run ID: {run_id}")
        if self._auto_restore:
            self._start_restore(run_id, self._quick_snapshot_name)

    def refresh_runs(self):
        previous = self._quick_run_id or self.run_combo.currentData()
        snapshot = self.snapshot_combo.currentData() or self._quick_snapshot_name
        self.run_combo.clear()
        if not snapshot:
            self._sync()
            return
        try:
            for run in list_usable_training_runs(self.settings):
                if not snapshot or run['dataset'] != snapshot:
                    continue
                self.run_combo.addItem(run['label'], run['run_id'])
            index = self.run_combo.findData(previous)
            if index >= 0:
                self.run_combo.setCurrentIndex(index)
        except Exception as exc:
            self.status.setText(str(exc))
        self._sync()

    def restore(self):
        run_id = self.run_combo.currentData()
        snapshot_name = self.snapshot_combo.currentData() or self._quick_snapshot_name
        if run_id and snapshot_name:
            self._start_restore(run_id, snapshot_name)
        else:
            self.status.setText("Select a completed run and its matching quick snapshot first.")

    def _start_restore(self, run_id, snapshot_name):
        if self.is_busy() or self.session.is_active() or not snapshot_name:
            return
        worker = _QuickRestoreWorker(self.settings, run_id=run_id, snapshot_name=snapshot_name)
        self._restore_worker = worker
        worker.succeeded.connect(self._restored)
        worker.failed.connect(self._restore_failed)
        worker.finished.connect(lambda: self._worker_done("_restore_worker", worker))
        self.status.setText("Restoring recordings using the completed run (without retraining)…")
        self.busyChanged.emit(True)
        self._sync()
        worker.start()

    def _restored(self, result):
        self._last_restore = result
        self.output_combo.clear()
        for path in (*result.completed, *result.skipped):
            self.output_combo.addItem(path.name, str(path))
        self.resultsReady.emit(result)
        summary = (f"Restored {len(result.completed)} files; "
                   f"already present {len(result.skipped)}; failed {len(result.failures)}.\n"
                   f"Results: {result.plan.output_dir}")
        if result.failures:
            summary += "\n" + "\n".join(f"{name}: {error}" for name, error in result.failures.items())
        self.status.setText(summary)

    def _edit_config(self):
        path = self.config_combo.currentData()
        if path:
            self.editConfigRequested.emit(str(path))

    def _view_restored(self):
        path = self.output_combo.currentData()
        if self._last_restore is not None and path:
            self.openRestoredRequested.emit(self._last_restore, str(path))

    def _restore_failed(self, message):
        self.status.setText("Restore failed: " + message)

    def _session_changed(self):
        if self.session.has_started:
            self.status.setText(self.session.status_text)
        self._sync()

    def _log_output(self, message):
        self.log.insertPlainText(message)
        bar = self.log.verticalScrollBar()
        bar.setValue(bar.maximum())

    def stop_training(self):
        if self.session.is_active() and QtWidgets.QMessageBox.question(
            self, "Stop training?", "Request stopping the active LISAI training process?",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            QtWidgets.QMessageBox.No,
        ) == QtWidgets.QMessageBox.Yes:
            self.session.request_stop()


__all__ = ["TrainAndRestoreWidget"]
