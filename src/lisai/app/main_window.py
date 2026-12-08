"""Standalone LISAI shell; scientific UI remains in lisai.qt.

A workspace switch reconstructs host-owned widgets instead of mutating the
settings of an active training or inference operation.
"""
from __future__ import annotations

from pathlib import Path

from qtpy import QtCore, QtWidgets

from lisai.application.workspace import create_workspace, validate_workspace
from lisai.config.settings import Settings
from lisai.qt.training_session import get_training_session
from lisai.qt.noise_models import NoiseModelsWorkspace

from .inference_page import StandaloneInferencePage
from .training_page import StandaloneTrainingPage
from .workspace_preferences import remember_workspace_path


def load_app_settings(workspace: str | Path, *, config_root: str | Path | None = None) -> Settings:
    """Explicit workspace selection, independent of developer CLI selection."""
    validated = validate_workspace(workspace)
    if config_root is None:
        return validated
    return Settings.from_workspace(Path(workspace).expanduser().resolve(),
                                   config_root=Path(config_root).expanduser().resolve())


class WorkspaceSelectionDialog(QtWidgets.QDialog):
    """Explicit first-use workspace chooser; never invents a default workspace."""

    def __init__(self, parent=None, *, config_root=None, initial_path="", initial_error=""):
        super().__init__(parent)
        self.setWindowTitle("Select LISAI workspace")
        self.resize(650, 160)
        self.config_root = config_root
        self.settings = None
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(QtWidgets.QLabel(
            "Select an initialized LISAI workspace. This does not change LISAI CLI settings.", self
        ))
        row = QtWidgets.QHBoxLayout()
        self.path_edit = QtWidgets.QLineEdit(self)
        self.path_edit.setPlaceholderText("Absolute path to LISAI workspace")
        self.path_edit.setText(initial_path)
        row.addWidget(self.path_edit, 1)
        browse = QtWidgets.QPushButton("Browse…", self)
        browse.clicked.connect(self._browse)
        row.addWidget(browse)
        layout.addLayout(row)
        self.message = QtWidgets.QLabel(initial_error, self)
        self.message.setWordWrap(True)
        layout.addWidget(self.message)
        actions = QtWidgets.QHBoxLayout()
        create = QtWidgets.QPushButton("Create new workspace…", self)
        create.clicked.connect(self._create)
        actions.addWidget(create)
        actions.addStretch(1)
        cancel = QtWidgets.QPushButton("Cancel", self)
        cancel.clicked.connect(self.reject)
        actions.addWidget(cancel)
        open_button = QtWidgets.QPushButton("Open workspace", self)
        open_button.setDefault(True)
        open_button.clicked.connect(self._accept_path)
        actions.addWidget(open_button)
        layout.addLayout(actions)

    def _browse(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Choose LISAI workspace", self.path_edit.text()
        )
        if path:
            self.path_edit.setText(path)

    def _accept_path(self):
        path = self.path_edit.text().strip()
        if not path:
            self.message.setText("Choose an initialized workspace directory.")
            return
        try:
            self.settings = load_app_settings(path, config_root=self.config_root)
        except Exception as exc:
            self.message.setText(str(exc))
            return
        self.accept()

    def _create(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Choose empty directory for new workspace", self.path_edit.text()
        )
        if not path:
            return
        if QtWidgets.QMessageBox.question(
            self, "Initialize workspace?", f"Initialize a LISAI workspace in {path}?",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            QtWidgets.QMessageBox.No,
        ) != QtWidgets.QMessageBox.Yes:
            return
        try:
            create_workspace(path)
            self.path_edit.setText(path)
            self._accept_path()
        except Exception as exc:
            self.message.setText(str(exc))


class LisaiMainWindow(QtWidgets.QMainWindow):
    """Composes reusable Qt workspaces; no calibration or training computation."""

    def __init__(self, settings: Settings, parent=None, *, config_root=None):
        super().__init__(parent)
        self.settings = settings
        self._explicit_config_root = config_root
        self.session = get_training_session()
        self.setWindowTitle("LISAI")
        self.resize(1450, 900)
        central = QtWidgets.QWidget(self)
        self.setCentralWidget(central)
        layout = QtWidgets.QVBoxLayout(central)
        header = QtWidgets.QHBoxLayout()
        name = QtWidgets.QLabel("LISAI", central)
        font = name.font()
        font.setBold(True)
        font.setPointSize(max(font.pointSize(), 13))
        name.setFont(font)
        header.addWidget(name)
        header.addStretch(1)
        self.workspace_label = QtWidgets.QLabel(central)
        self.workspace_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        header.addWidget(self.workspace_label)
        self.change_button = QtWidgets.QPushButton("Change workspace…", central)
        self.change_button.clicked.connect(self.change_workspace)
        header.addWidget(self.change_button)
        layout.addLayout(header)
        self.tabs = QtWidgets.QTabWidget(central)
        layout.addWidget(self.tabs, 1)
        self.training = StandaloneTrainingPage(settings, parent=self.tabs, session=self.session)
        self.tabs.addTab(self.training, "Training")
        self.inference = StandaloneInferencePage(settings, self.tabs)
        self.tabs.addTab(self.inference, "Inference")
        self.noise_models = NoiseModelsWorkspace(settings, self.tabs)
        self.tabs.addTab(self.noise_models, "Noise Models")
        self._noise_target = None
        self._noise_overview = None
        self._connect_noise_requests()
        self.noise_models.modelUseRequested.connect(self._use_requested_noise_model)
        self.noise_models.modelSaved.connect(self._refresh_noise_choices)
        self.tabs.currentChanged.connect(self._tab_changed)
        self.training.openRestoredRequested.connect(self._display_restored)
        self._refresh_header()

    def _refresh_noise_choices(self, *_):
        for editor in self.training.configuration_workspaces:
            editor.refresh_noise_models()

    def _connect_noise_requests(self):
        # Bind the exact source editor, not the editor in the currently visible
        # workflow.  Quick/Benchmark drafts remain independent while browsing.
        for overview in (self.training.quick, self.training.benchmark):
            editor = overview.configuration
            editor.manageNoiseModelsRequested.connect(
                lambda e=editor, o=overview: self._browse_noise_models(e, o))

    def _browse_noise_models(self, editor, overview):
        self._noise_target = editor
        self._noise_overview = overview
        try:
            task = editor.document.read_field(("experiment", "task", "name"))
            normalized = editor.document.read_field(("normalization", "load_from_noise_model"))
        except (ValueError, TypeError):
            task, normalized = None, None
        self.noise_models.browse_for_configuration(
            "Train and Restore" if overview.workflow == "quick" else "Develop and Benchmark",
            needs_normalization=task == "denoising_hdn" and normalized is not True,
        )
        self.tabs.setCurrentWidget(self.noise_models)

    def _use_requested_noise_model(self, name: str, enable_normalization: bool):
        target, overview = self._noise_target, self._noise_overview
        if target is None or overview is None:
            return  # No requesting editor: direct browsing is read-only.
        if not target.use_noise_model(name, enable_normalization=enable_normalization):
            return
        self._noise_target = None
        self._noise_overview = None
        self.noise_models.clear_request_context()
        overview.show_section("config")
        self.training.workflow.setCurrentWidget(overview)
        self.tabs.setCurrentWidget(self.training)

    def _tab_changed(self, index):
        if self.tabs.widget(index) is self.noise_models:
            self.noise_models.refresh()
        elif self._noise_target is not None:
            # Leaving the browser cancels the pending navigation intention.
            # Re-entering directly must never apply to a stale editor.
            self._noise_target = None
            self._noise_overview = None
            self.noise_models.clear_request_context()

    def _display_restored(self, result, output_path):
        try:
            self.inference.show_restored_pair(result, output_path=output_path)
            self.tabs.setCurrentWidget(self.inference)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Cannot display restored recording", str(exc))

    def _refresh_header(self):
        self.workspace_label.setText(f"Workspace: {self.settings.WORKSPACE_ROOT}")
        self.workspace_label.setToolTip(
            f"Workspace: {self.settings.WORKSPACE_ROOT}\n"
            f"Experiment configs: {self.settings.CONFIGS_ROOT}"
        )

    def _check_transition(self, *, closing: bool) -> bool:
        if self.noise_models.is_busy():
            QtWidgets.QMessageBox.information(
                self, "Noise calibration active",
                "Stop noise calibration or finish the TIFF preview before "
                + ("closing LISAI." if closing else "changing workspaces."),
            )
            return False
        if self.noise_models.has_unsaved_changes and QtWidgets.QMessageBox.question(
            self, "Unsaved noise calibration",
            "The noise-model creation session has unsaved histogram/GMM results. "
            "Discard it and " + ("close LISAI?" if closing else "change workspaces?"),
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            QtWidgets.QMessageBox.No,
        ) != QtWidgets.QMessageBox.Yes:
            return False
        if self.inference.is_busy() or self.training.is_busy():
            QtWidgets.QMessageBox.information(
                self, "Operation active",
                "Finish the active inference, restoration, preprocessing or import operation before "
                + ("closing LISAI." if closing else "changing workspaces."),
            )
            return False
        if self.session.is_active():
            if not closing:
                QtWidgets.QMessageBox.information(
                    self, "Training running",
                    "Stop the active training before changing workspaces. "
                    "Switching between Training and Inference tabs is always safe.",
                )
                return False
            if QtWidgets.QMessageBox.question(
                self, "Training still running",
                "Closing LISAI will stop the local training process. Close anyway?",
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                QtWidgets.QMessageBox.No,
            ) != QtWidgets.QMessageBox.Yes:
                return False
        for editor in self.training.configuration_workspaces:
            if not editor.has_unsaved_changes:
                continue
            decision = QtWidgets.QMessageBox.question(
                self, "Unsaved training configuration",
                "A training workflow has unsaved working changes.\n"
                "Yes = Save as reusable config, No = Discard, Cancel = Stay.",
                (QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No |
                 QtWidgets.QMessageBox.Cancel),
                QtWidgets.QMessageBox.Cancel,
            )
            if decision == QtWidgets.QMessageBox.Cancel:
                return False
            if decision == QtWidgets.QMessageBox.Yes:
                editor.save_as()
                if editor.has_unsaved_changes:
                    return False  # save failed or was cancelled
        return True

    def change_workspace(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Choose LISAI workspace", str(self.settings.WORKSPACE_ROOT)
        )
        if not path or Path(path).resolve() == Path(self.settings.WORKSPACE_ROOT).resolve():
            return
        # Do not discard drafts unless the new workspace has already validated.
        try:
            selected = load_app_settings(path, config_root=self._explicit_config_root)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Invalid LISAI workspace", str(exc))
            return
        if not self._check_transition(closing=False):
            return
        previous_index = self.tabs.currentIndex()
        old_training = self.training
        self._noise_target = None
        self._noise_overview = None
        self.noise_models.clear_request_context()
        self.settings = selected
        self.training = StandaloneTrainingPage(selected, parent=self.tabs, session=self.session)
        self.tabs.removeTab(0)
        self.tabs.insertTab(0, self.training, "Training")
        old_training.deleteLater()
        self.inference.set_settings(selected)
        self.training.openRestoredRequested.connect(self._display_restored)
        self._connect_noise_requests()
        self.noise_models.set_settings(selected, discard_unsaved=True)
        self.tabs.setCurrentIndex(previous_index)
        self._refresh_header()
        # Remember only after validation and a successful workspace transition.
        # Preference failures must not invalidate an otherwise usable workspace.
        try:
            remember_workspace_path(selected.WORKSPACE_ROOT)
        except OSError as exc:
            self.statusBar().showMessage(str(exc), 10000)

    def closeEvent(self, event):
        if self._check_transition(closing=True):
            super().closeEvent(event)
        else:
            event.ignore()


__all__ = ["LisaiMainWindow", "WorkspaceSelectionDialog", "load_app_settings"]
