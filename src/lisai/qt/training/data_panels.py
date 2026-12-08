"""Host-independent Data and post-training panels for overview-first training.

File/folder dialogs belong to the host. Scientific data operations stay in
``lisai.application``. These panels never edit the training configuration.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from qtpy import QtCore, QtWidgets

from lisai.application import (
    TrainingRecording, create_quick_training_snapshot, list_quick_snapshot_summaries,
    load_quick_training_snapshot, list_usable_training_runs,
    plan_restore_from_run, restore_quick_training,
)
from lisai.qt.dataset_library import DatasetLibraryWidget


class _SnapshotCreateWorker(QtCore.QThread):
    succeeded = QtCore.Signal(object)
    failed = QtCore.Signal(str)

    def __init__(self, settings, inputs, name, data_format):
        super().__init__()
        self.settings = settings
        self.inputs = tuple(inputs)
        self.name = name or None
        self.data_format = data_format

    def run(self):
        try:
            snapshot = create_quick_training_snapshot(
                self.inputs, settings=self.settings, name=self.name,
                data_type="recon", data_format=self.data_format,
            )
            self.succeeded.emit(snapshot)
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class QuickTrainingDataWidget(QtWidgets.QWidget):
    """Choose an existing quick snapshot or create one from supplied recordings.

    ``set_recordings`` supports paths, named arrays, and TrainingRecording
    objects through the application snapshot API. The host supplies the file
    picker via chooseFilesRequested/chooseFolderRequested.
    """

    chooseFilesRequested = QtCore.Signal()
    chooseFolderRequested = QtCore.Signal()
    selectionChanged = QtCore.Signal(object)  # snapshot name or None
    busyChanged = QtCore.Signal(bool)

    def __init__(self, settings, parent=None):
        super().__init__(parent)
        self.settings = settings
        self._inputs = []
        self._recordings_saved = False
        self._selected = None
        self._worker = None
        self._snapshot_descriptions = {}
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        self.mode = QtWidgets.QTabWidget(self)
        layout.addWidget(self.mode)

        existing = QtWidgets.QWidget(self.mode)
        existing_layout = QtWidgets.QVBoxLayout(existing)
        existing_layout.addWidget(QtWidgets.QLabel("Use a previously imported quick snapshot", existing))
        self.snapshot_combo = QtWidgets.QComboBox(existing)
        existing_layout.addWidget(self.snapshot_combo)
        row = QtWidgets.QHBoxLayout()
        self.refresh_button = QtWidgets.QPushButton("Refresh snapshots", existing)
        self.use_button = QtWidgets.QPushButton("Use selected snapshot", existing)
        row.addWidget(self.refresh_button)
        row.addWidget(self.use_button)
        existing_layout.addLayout(row)
        self.snapshot_detail = QtWidgets.QLabel(existing)
        self.snapshot_detail.setWordWrap(True)
        existing_layout.addWidget(self.snapshot_detail)
        self.mode.addTab(existing, "Use existing")

        create = QtWidgets.QWidget(self.mode)
        create_layout = QtWidgets.QVBoxLayout(create)
        create_layout.addWidget(QtWidgets.QLabel(
            "Create an unregistered snapshot from reconstructed images. "
            "The original recordings are preserved.", create))
        files_row = QtWidgets.QHBoxLayout()
        self.files_button = QtWidgets.QPushButton("Add TIFF files…", create)
        self.folder_button = QtWidgets.QPushButton("Add TIFF folder…", create)
        self.remove_button = QtWidgets.QPushButton("Remove selected", create)
        files_row.addWidget(self.files_button)
        files_row.addWidget(self.folder_button)
        files_row.addWidget(self.remove_button)
        files_row.addStretch()
        create_layout.addLayout(files_row)
        self.sources = QtWidgets.QListWidget(create)
        self.sources.setMaximumHeight(155)
        create_layout.addWidget(self.sources)
        form = QtWidgets.QFormLayout()
        self.format_combo = QtWidgets.QComboBox(create)
        self.format_combo.addItem("Timelapse (TYX)", "timelapse")
        self.format_combo.addItem("Single image (YX)", "single")
        self.name_edit = QtWidgets.QLineEdit(create)
        self.name_edit.setPlaceholderText("Automatic unique quick_… name")
        form.addRow("Recording format", self.format_combo)
        form.addRow("Snapshot name (optional)", self.name_edit)
        create_layout.addLayout(form)
        self.create_button = QtWidgets.QPushButton("Create quick snapshot", create)
        create_layout.addWidget(self.create_button)
        create_layout.addWidget(QtWidgets.QLabel(
            "Quick HDN training requires at least two independent recordings.", create))
        self.mode.addTab(create, "Create new")

        self.status = QtWidgets.QLabel("Choose an existing snapshot or create one.", self)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.refresh_button.clicked.connect(self.refresh_snapshots)
        self.snapshot_combo.currentIndexChanged.connect(self._describe_existing)
        self.use_button.clicked.connect(self.use_existing)
        self.files_button.clicked.connect(self.chooseFilesRequested.emit)
        self.folder_button.clicked.connect(self.chooseFolderRequested.emit)
        self.remove_button.clicked.connect(self.remove_selected)
        self.create_button.clicked.connect(self.create_snapshot)
        self.refresh_snapshots()

    @property
    def snapshot_name(self):
        return self._selected

    @property
    def selected_snapshot_name(self):
        return self._selected

    @property
    def selection_description(self):
        return self._snapshot_descriptions.get(self._selected, self._selected or "")

    def is_busy(self):
        return self._worker is not None

    def shutdown(self):
        """Finish an atomic snapshot write before application teardown."""
        if self._worker is not None:
            self._worker.wait()

    def set_recordings(self, recordings, *, data_format=None):
        if self.is_busy():
            raise RuntimeError("Cannot modify recordings during snapshot creation.")
        inputs = list(recordings)
        if data_format is not None:
            index = self.format_combo.findData(data_format)
            if index < 0:
                raise ValueError(f"Unknown recording format: {data_format!r}")
            self.format_combo.setCurrentIndex(index)
        elif inputs and all(isinstance(item, TrainingRecording) for item in inputs):
            axes = {tuple(item.axes) for item in inputs}
            if len(axes) == 1:
                fmt = {("Y", "X"): "single", ("T", "Y", "X"): "timelapse"}.get(next(iter(axes)))
                if fmt:
                    self.format_combo.setCurrentIndex(self.format_combo.findData(fmt))
        self._inputs = inputs
        self._recordings_saved = False
        self.sources.clear()
        for index, item in enumerate(self._inputs, 1):
            if isinstance(item, (str, Path)):
                text = str(Path(item).name)
            elif isinstance(item, TrainingRecording):
                text = f"{item.name} · {np.asarray(item.data).shape} · {''.join(item.axes)}"
            elif isinstance(item, tuple) and len(item) == 2:
                text = f"{item[0]} · {np.asarray(item[1]).shape}"
            else:
                text = getattr(item, "name", f"Recording {index}")
            self.sources.addItem(str(text))
        self.mode.setCurrentIndex(1)
        self._select(None)
        self.status.setText(f"{len(self._inputs)} recordings selected. Create a snapshot to use them.")

    @property
    def has_pending_recordings(self):
        """True when the currently supplied arrays/files are not a selected snapshot."""
        return bool(self._inputs) and not self._recordings_saved

    def add_recordings(self, recordings):
        existing = {Path(p).resolve() for p in self._inputs if isinstance(p, (str, Path))}
        result = list(self._inputs)
        for item in recordings:
            if isinstance(item, (str, Path)):
                path = Path(item).expanduser().resolve()
                if path in existing:
                    continue
                existing.add(path)
                item = path
            result.append(item)
        self.set_recordings(result)

    def remove_selected(self):
        rows = {self.sources.row(item) for item in self.sources.selectedItems()}
        self.set_recordings([x for i, x in enumerate(self._inputs) if i not in rows])

    def _select(self, snapshot):
        if self._selected != snapshot:
            self._selected = snapshot
            self.selectionChanged.emit(snapshot)

    def refresh_snapshots(self):
        previous = self.snapshot_combo.currentData()
        with QtCore.QSignalBlocker(self.snapshot_combo):
            self.snapshot_combo.clear()
            self._snapshot_descriptions.clear()
            try:
                for item in list_quick_snapshot_summaries(self.settings):
                    label = f"{item.name} · {item.recording_count} TIFFs · {item.data_format}"
                    self.snapshot_combo.addItem(label, item.name)
                    self._snapshot_descriptions[item.name] = label
                index = self.snapshot_combo.findData(previous)
                if index >= 0:
                    self.snapshot_combo.setCurrentIndex(index)
            except Exception as exc:
                self.status.setText(f"Cannot list snapshots: {exc}")
        self._describe_existing()

    def _describe_existing(self, *_):
        name = self.snapshot_combo.currentData()
        self.snapshot_detail.setText(
            f"{name} · unprepared recon · retained in the LISAI workspace" if name
            else "No snapshots found. Create one from TIFF recordings.")
        self.use_button.setEnabled(bool(name) and not self.is_busy())

    def use_existing(self):
        name = self.snapshot_combo.currentData()
        if not name or self.is_busy():
            return
        try:
            # Integrity is checked on selection, not on each catalog refresh.
            snapshot = load_quick_training_snapshot(self.settings, name)
            if len(snapshot.recording_paths) < 2:
                raise ValueError("Quick HDN requires at least two separate recordings.")
            self._select(name)
            self.status.setText(f"Selected {name} · {len(snapshot.recording_paths)} recordings.")
        except Exception as exc:
            self.status.setText(f"Cannot use snapshot: {exc}")

    def create_snapshot(self):
        if self.is_busy():
            return
        if len(self._inputs) < 2:
            self.status.setText("Quick HDN requires at least two separate recordings.")
            return
        worker = _SnapshotCreateWorker(
            self.settings, self._inputs, self.name_edit.text().strip(),
            self.format_combo.currentData())
        self._worker = worker
        worker.succeeded.connect(self._created)
        worker.failed.connect(self._create_failed)
        worker.finished.connect(lambda: self._worker_done(worker))
        for control in (self.create_button, self.files_button, self.folder_button,
                        self.remove_button, self.use_button):
            control.setEnabled(False)
        self.status.setText("Copying recordings and creating the snapshot…")
        self.busyChanged.emit(True)
        worker.start()

    def _created(self, snapshot):
        self._recordings_saved = True
        self.refresh_snapshots()
        with QtCore.QSignalBlocker(self.snapshot_combo):
            index = self.snapshot_combo.findData(snapshot.name)
            if index >= 0:
                self.snapshot_combo.setCurrentIndex(index)
        self._select(snapshot.name)
        self.mode.setCurrentIndex(0)
        self._describe_existing()
        self.status.setText(f"Created {snapshot.name} · {len(snapshot.recording_paths)} recordings.")

    def _create_failed(self, message):
        self.status.setText(f"Cannot create snapshot: {message}")

    def _worker_done(self, worker):
        if self._worker is worker:
            self._worker = None
        worker.deleteLater()
        for control in (self.create_button, self.files_button, self.folder_button,
                        self.remove_button, self.use_button):
            control.setEnabled(True)
        self._describe_existing()
        self.busyChanged.emit(False)


class BenchmarkTrainingDataWidget(QtWidgets.QWidget):
    """Session dataset selection and explicit registered-data management."""

    selectionChanged = QtCore.Signal(object)
    busyChanged = QtCore.Signal(bool)

    def __init__(self, settings, parent=None):
        super().__init__(parent)
        self.settings = settings
        self.selection = None
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        # Keep the existing registry browser and its detailed output table.
        self.library = DatasetLibraryWidget(settings, self)
        layout.addWidget(self.library, 1)
        self.status = QtWidgets.QLabel("Browse prepared data or import TIFFs, then prepare them in a separate step.", self)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.library.selectionPicked.connect(self._selected)
        self.library.busyChanged.connect(self.busyChanged.emit)
        self.library.catalogChanged.connect(self._catalog_changed)
        self.library.show_browse()

    def is_busy(self):
        return self.library.is_busy()

    def show_existing(self):
        self.library.show_browse()

    def show_create(self):
        self.library.show_management()

    def refresh(self):
        self.library.refresh()

    def _catalog_changed(self):
        # A previously selected entry may have become stale; do not silently
        # replace it with another output after registration or preprocessing.
        if self.selection is not None:
            from lisai.application import validate_prepared_training_selection
            try:
                validate_prepared_training_selection(self.selection, settings=self.settings)
            except (ValueError, FileNotFoundError, OSError):
                self.selection = None
                self.selectionChanged.emit(None)
                self.status.setText("Selected data changed. Choose a prepared input again.")

    def _selected(self, selection):
        self.selection = selection
        self.status.setText(
            f"Selected {selection.dataset_name} · {selection.input_key}"
            + (f" → {selection.target_key}" if selection.target_key else " · unsupervised")
            + ". Source YAML remains unchanged.")
        self.selectionChanged.emit(selection)


class _RestoreWorker(QtCore.QThread):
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
                settings=self.settings, run_id=self.run_id,
                snapshot_name=self.snapshot_name)
            self.succeeded.emit(restore_quick_training(plan, settings=self.settings))
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class QuickRestorationPanel(QtWidgets.QWidget):
    """Optional post-training action, independent of the training log/controls."""

    resultsReady = QtCore.Signal(object)
    openRestoredRequested = QtCore.Signal(object, str)
    busyChanged = QtCore.Signal(bool)

    def __init__(self, settings, parent=None):
        super().__init__(parent)
        self.settings = settings
        self._snapshot = None
        self._last_result = None
        self._worker = None
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        self.auto_restore = QtWidgets.QCheckBox("Restore selected recordings after training", self)
        self.auto_restore.setChecked(True)
        layout.addWidget(self.auto_restore)
        row = QtWidgets.QHBoxLayout()
        self.run_combo = QtWidgets.QComboBox(self)
        self.refresh_button = QtWidgets.QPushButton("Refresh completed runs", self)
        row.addWidget(self.run_combo, 1)
        row.addWidget(self.refresh_button)
        layout.addLayout(row)
        self.restore_button = QtWidgets.QPushButton("Restore / retry from completed run", self)
        layout.addWidget(self.restore_button)
        outputs = QtWidgets.QHBoxLayout()
        self.output_combo = QtWidgets.QComboBox(self)
        self.view_button = QtWidgets.QPushButton("Open selected result in Inference", self)
        outputs.addWidget(self.output_combo, 1)
        outputs.addWidget(self.view_button)
        layout.addLayout(outputs)
        self.status = QtWidgets.QLabel("Restoration is optional; completed runs remain available.", self)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.refresh_button.clicked.connect(self.refresh_runs)
        self.restore_button.clicked.connect(self.restore)
        self.view_button.clicked.connect(self._view_selected)
        self.refresh_runs()

    @property
    def restore_after_training(self):
        return self.auto_restore.isChecked()

    def is_busy(self):
        return self._worker is not None

    def set_snapshot(self, name):
        if name == self._snapshot:
            return
        self._snapshot = name
        self.refresh_runs()

    def refresh_runs(self):
        prior = self.run_combo.currentData()
        self.run_combo.clear()
        if self._snapshot:
            try:
                for run in list_usable_training_runs(self.settings):
                    if run.get("dataset") == self._snapshot:
                        self.run_combo.addItem(run["label"], run["run_id"])
                index = self.run_combo.findData(prior)
                if index >= 0:
                    self.run_combo.setCurrentIndex(index)
            except Exception as exc:
                self.status.setText(f"Cannot list runs: {exc}")
        self._sync()

    def _sync(self):
        busy = self.is_busy()
        self.restore_button.setEnabled(not busy and bool(self._snapshot) and bool(self.run_combo.currentData()))
        self.view_button.setEnabled(not busy and self._last_result is not None
                                    and bool(self.output_combo.currentData()))

    def training_completed(self, run_id, snapshot_name, *, auto_restore=False):
        self.set_snapshot(snapshot_name)
        self.refresh_runs()
        index = self.run_combo.findData(run_id)
        if index >= 0:
            self.run_combo.setCurrentIndex(index)
        if auto_restore:
            self._start_restore(run_id)

    def restore(self):
        if self.run_combo.currentData():
            self._start_restore(self.run_combo.currentData())

    def _start_restore(self, run_id):
        if self.is_busy() or not self._snapshot:
            return
        worker = _RestoreWorker(self.settings, run_id=run_id, snapshot_name=self._snapshot)
        self._worker = worker
        worker.succeeded.connect(self._restored)
        worker.failed.connect(lambda error: self.status.setText("Restoration failed: " + error))
        worker.finished.connect(lambda: self._done(worker))
        self.status.setText("Restoring with completed model; training is not repeated…")
        self.busyChanged.emit(True)
        self._sync()
        worker.start()

    def _restored(self, result):
        self._last_result = result
        self.output_combo.clear()
        for path in (*result.completed, *result.skipped):
            self.output_combo.addItem(path.name, str(path))
        self.resultsReady.emit(result)
        self.status.setText(
            f"Restored {len(result.completed)} files · existing {len(result.skipped)} · "
            f"failed {len(result.failures)}. Output: {result.plan.output_dir}")
        self._sync()

    def _view_selected(self):
        if self._last_result is not None and self.output_combo.currentData():
            self.openRestoredRequested.emit(self._last_result, self.output_combo.currentData())

    def _done(self, worker):
        if self._worker is worker:
            self._worker = None
        worker.deleteLater()
        self.busyChanged.emit(False)
        self._sync()


__all__ = ["QuickTrainingDataWidget", "BenchmarkTrainingDataWidget", "QuickRestorationPanel"]
