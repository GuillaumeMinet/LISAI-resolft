"""Standalone composition of two reusable LISAI training experiences.

Only this module owns local TIFF pickers and the main workflow navigation.
Neither training workflow knows anything about the standalone Inference tab.
"""
from __future__ import annotations

from pathlib import Path

from qtpy import QtCore, QtWidgets

from lisai.qt.training.quick_workflow import TrainAndRestoreWidget
from lisai.qt.training.workspace import TrainingWorkspaceWidget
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
        label = QtWidgets.QLabel(
            "Training workflows · Train and Restore uses an existing model configuration; "
            "Develop and Benchmark prepares reusable datasets and experiments.", self)
        label.setWordWrap(True)
        layout.addWidget(label)
        self.workflow = QtWidgets.QTabWidget(self)
        layout.addWidget(self.workflow, 1)
        self.quick = TrainAndRestoreWidget(settings, self.workflow, session=self.session)
        self.benchmark = TrainingWorkspaceWidget(settings, parent=self.workflow, session=self.session)
        self.workflow.addTab(self.quick, "Train and Restore")
        self.workflow.addTab(self.benchmark, "Develop and Benchmark")
        self.quick.chooseFilesRequested.connect(self._choose_files)
        self.quick.chooseFolderRequested.connect(self._choose_folder)
        self.quick.editConfigRequested.connect(self._open_advanced_config)
        self.quick.resultsReady.connect(self.resultsReady.emit)
        self.quick.openRestoredRequested.connect(self.openRestoredRequested.emit)
        self.quick.busyChanged.connect(self.busyChanged.emit)
        self.benchmark.data_page.preparation.busyChanged.connect(self.busyChanged.emit)

    def _open_advanced_config(self, path):
        if self.benchmark.editor.load_path(path):
            self.benchmark.tabs.setCurrentIndex(1)
            self.workflow.setCurrentWidget(self.benchmark)

    @property
    def editor(self):
        """Keep the APP-4 main-window unsaved-YAML protection compatible."""
        return self.benchmark.editor

    def is_busy(self):
        return self.quick.is_busy() or self.benchmark.data_page.preparation.is_busy()

    def _choose_files(self):
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self, "Choose quick training TIFF recordings", "", "TIFF images (*.tif *.tiff)")
        if paths:
            try:
                self.quick.add_recordings([Path(p) for p in paths])
            except Exception as exc:
                QtWidgets.QMessageBox.warning(self, "Invalid recordings", str(exc))

    def _choose_folder(self):
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Choose quick training TIFF folder")
        if folder:
            try:
                paths = sorted(p for p in Path(folder).iterdir()
                               if p.is_file() and p.suffix.lower() in {'.tif', '.tiff'})
                self.quick.add_recordings(paths)
            except Exception as exc:
                QtWidgets.QMessageBox.warning(self, "Invalid recordings", str(exc))


__all__ = ["StandaloneTrainingPage"]
