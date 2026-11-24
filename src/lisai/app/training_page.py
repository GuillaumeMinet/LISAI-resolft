"""Standalone overview-first training composition.

The host owns local TIFF pickers and the Jobs navigation. Each workflow owns
independent data and YAML drafts. A single QProcess and TrainingMonitorWidget
serve both workflows; a richer job list is reserved for OV-5.
"""
from __future__ import annotations

from pathlib import Path

from qtpy import QtCore, QtWidgets

from lisai.qt.training.overview import TrainingOverviewWidget
from lisai.qt.training.monitor import TrainingMonitorWidget
from lisai.qt.training_session import get_training_session


class StandaloneTrainingPage(QtWidgets.QWidget):
    resultsReady = QtCore.Signal(object)
    openRestoredRequested = QtCore.Signal(object, str)
    busyChanged = QtCore.Signal(bool)

    def __init__(self, settings, parent=None, *, session=None):
        super().__init__(parent)
        self.settings = settings
        self.session = session or get_training_session()
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)
        self.workflow = QtWidgets.QTabWidget(self)
        layout.addWidget(self.workflow, 1)
        self.quick = TrainingOverviewWidget(
            settings, parent=self.workflow, workflow="quick", session=self.session)
        self.benchmark = TrainingOverviewWidget(
            settings, parent=self.workflow, workflow="benchmark", session=self.session)
        self.workflow.addTab(self.quick, "Train and Restore")
        self.workflow.addTab(self.benchmark, "Develop and Benchmark")

        self.jobs = QtWidgets.QWidget(self.workflow)
        jobs_layout = QtWidgets.QVBoxLayout(self.jobs)
        jobs_layout.addWidget(QtWidgets.QLabel(
            "Local training · one active process at a time. "
            "Queue management and training curves will be added in a later milestone.", self.jobs))
        self.job_state = QtWidgets.QLabel(self.jobs)
        self.job_state.setWordWrap(True)
        jobs_layout.addWidget(self.job_state)
        self.monitor = TrainingMonitorWidget(self.session, self.jobs)
        jobs_layout.addWidget(self.monitor, 1)
        self.clear_job_button = QtWidgets.QPushButton("Clear completed local session", self.jobs)
        self.clear_job_button.clicked.connect(self._clear_finished)
        jobs_layout.addWidget(self.clear_job_button)
        self.workflow.addTab(self.jobs, "Jobs")

        self.quick.chooseFilesRequested.connect(self._choose_files)
        self.quick.chooseFolderRequested.connect(self._choose_folder)
        self.quick.resultsReady.connect(self.resultsReady.emit)
        self.quick.openRestoredRequested.connect(self.openRestoredRequested.emit)
        for overview in (self.quick, self.benchmark):
            overview.busyChanged.connect(self.busyChanged.emit)
            overview.jobsRequested.connect(self.open_jobs)
        self.session.changed.connect(self._session_changed)
        self._session_changed()

    @property
    def editor(self):
        """Legacy compatibility for external consumers of the benchmark editor."""
        return self.benchmark.configuration.editor

    @property
    def configuration_workspaces(self):
        return (self.quick.configuration, self.benchmark.configuration)

    def is_busy(self):
        return self.quick.is_busy() or self.benchmark.is_busy()

    def open_jobs(self):
        self.workflow.setCurrentWidget(self.jobs)

    def _clear_finished(self):
        if not self.session.is_active() and self.session.has_started:
            self.session.reset_for_new_training()

    def _session_changed(self):
        self.clear_job_button.setEnabled(self.session.has_started and not self.session.is_active())
        self.job_state.setText(self.session.status_text)
        self.workflow.setTabText(2, "Jobs (1 running)" if self.session.is_active() else "Jobs")

    def _choose_files(self):
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self, "Choose quick training TIFF recordings", "", "TIFF images (*.tif *.tiff)")
        if paths:
            try:
                self.quick.data_widget.add_recordings([Path(p) for p in paths])
                if self.quick._expanded != "data":
                    self.quick.expand("data")
            except Exception as exc:
                QtWidgets.QMessageBox.warning(self, "Invalid recordings", str(exc))

    def _choose_folder(self):
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Choose quick training TIFF folder")
        if folder:
            try:
                paths = sorted(p for p in Path(folder).iterdir()
                               if p.is_file() and p.suffix.lower() in {".tif", ".tiff"})
                self.quick.data_widget.add_recordings(paths)
                if self.quick._expanded != "data":
                    self.quick.expand("data")
            except Exception as exc:
                QtWidgets.QMessageBox.warning(self, "Invalid recordings", str(exc))


__all__ = ["StandaloneTrainingPage"]
