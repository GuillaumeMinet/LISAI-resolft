"""LISAI Training — experimental ImProcess drop-in analysis tool.

Uses LISAI training, Jobs and noise calibration widgets; not needed by Restore.
Training snapshots are managed by LISAI, not by ImProcess.

LISAI and Qt imports remain lazy for plugin discovery.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from weakref import WeakSet

import numpy as np
from imswitch.improcess.model.analysis_tools import AnalysisTool

PLUGIN_VERSION = '0.1.0'
LISAI_REQUIREMENT = 'lisai[qt,full]>=0.3.0,<0.4'
_HOST_KEY = 'training'


def _require_lisai(*, gui=False):
    """Check release compatibility lazily; never prevent plugin discovery."""
    from importlib.metadata import PackageNotFoundError, version
    from packaging.specifiers import SpecifierSet

    try:
        installed = version("lisai")
    except PackageNotFoundError:
        installed = None
    instruction = (
        f'Install or update LISAI in the ImSwitch2 Python environment: '
        f'python -m pip install "{LISAI_REQUIREMENT}". Restart ImSwitch2 afterwards. '
        'For GPU support, use a compatible CUDA-enabled PyTorch build (https://pytorch.org/get-started/locally/).'
    )
    if installed is None:
        raise RuntimeError(f"LISAI is not installed. {instruction}")
    if installed not in SpecifierSet(">=0.3.0,<0.4"):
        raise RuntimeError(f"Unsupported LISAI version {installed}. {instruction}")
    try:
        from lisai.application.workspace import validate_workspace, create_workspace
        from lisai import predict, HDNPerformanceOptions, HDNOutOfMemoryError
        _ = (validate_workspace, create_workspace, predict, HDNPerformanceOptions, HDNOutOfMemoryError)
        if gui:
            from lisai.application import TrainingRecording
            from lisai.qt.training.controller import TrainingWorkflowController
            from lisai.qt.training.launch import TrainingLaunchWidget
            from lisai.qt.training.data_panels import QuickTrainingDataWidget
            from lisai.qt.training.configuration_workspace import TrainingConfigurationWorkspace
            from lisai.qt.training.jobs import TrainingJobsWidget
            from lisai.qt.noise_models import NoiseModelsWorkspace
            _ = (TrainingRecording, TrainingWorkflowController, TrainingLaunchWidget,
                 QuickTrainingDataWidget, TrainingConfigurationWorkspace, TrainingJobsWidget, NoiseModelsWorkspace)
    except (ImportError, AttributeError, OSError, RuntimeError) as exc:
        label = f"LISAI {installed}" if installed else "LISAI"
        raise RuntimeError(f"{label} is missing the required API or dependencies ({exc}). {instruction}") from exc


# Both drop-ins deliberately carry this small ImProcess-specific adapter. The
# store installs single Python files in isolation, not a Python package. Share
# only live coordination state on QApplication, not imports or UI internals.
_WORKSPACE_STATE_ATTRIBUTE = "_lisai_improcess_workspace_v1"


def _workspace_state():
    try:
        from qtpy import QtWidgets
    except ImportError:
        return None
    app = QtWidgets.QApplication.instance()
    if app is None:
        return None
    state = getattr(app, _WORKSPACE_STATE_ATTRIBUTE, None)
    if state is None:
        state = {"hosts": {}, "panels": WeakSet()}
        setattr(app, _WORKSPACE_STATE_ATTRIBUTE, state)
    return state


def _refresh_workspace_panels(*_):
    state = _workspace_state()
    if state is not None:
        for panel in tuple(state["panels"]):
            try:
                panel._lisai_refresh_workspace()
            except (RuntimeError, ReferenceError):
                pass  # Qt may already have destroyed a previous dock.


def _register_workspace_panel(panel):
    state = _workspace_state()
    if state is None:
        raise RuntimeError("LISAI GUI requires a QApplication.")
    state["panels"].add(panel)


def _host():
    """One coordinator per plugin and QApplication, including dock reopen."""
    from qtpy import QtWidgets
    state = _workspace_state()
    if state is None:
        raise RuntimeError("LISAI GUI requires a QApplication.")
    if _HOST_KEY not in state["hosts"]:
        state["hosts"][_HOST_KEY] = _make_host(QtWidgets.QApplication.instance())
    return state["hosts"][_HOST_KEY]


def _options_path() -> Path:
    """ImProcess's existing per-user settings location; no LISAI import."""
    from imswitch.improcess.model.folder_preferences import options_file_path

    return Path(options_file_path())


def _read_options(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def load_lisai_workspace_path(*, options_path: str | Path | None = None) -> str | None:
    """Read only ImProcess's saved LISAI workspace; never use LISAI_HOME."""
    path = Path(options_path) if options_path is not None else _options_path()
    try:
        options = _read_options(path)
    except FileNotFoundError:
        return None
    section = options.get("lisai", {})
    if not isinstance(section, dict):
        raise ValueError(f"{path}: 'lisai' must be a JSON object")
    workspace = section.get("workspace")
    if workspace is None or workspace == "":
        return None
    if not isinstance(workspace, str):
        raise ValueError(f"{path}: 'lisai.workspace' must be a directory path string")
    return workspace


def save_lisai_workspace(workspace: str | Path, *, options_path: str | Path | None = None) -> Path:
    """Atomically persist a *previously validated* workspace, preserving other options.

    Refuse to overwrite corrupt/unreadable JSON rather than destroy unrelated
    ImProcess preferences. The Browse handler validates before calling this.
    """
    root = Path(workspace).expanduser().resolve()
    if not root.is_absolute():
        raise ValueError("Workspace must be an absolute path")
    target = Path(options_path) if options_path is not None else _options_path()
    try:
        content = _read_options(target)
    except FileNotFoundError:
        content = {}
    section = content.get("lisai", {})
    if not isinstance(section, dict):
        raise ValueError(f"{target}: 'lisai' must be a JSON object")
    content["lisai"] = {**section, "workspace": str(root)}
    state = _workspace_state() if options_path is None else None
    if state is not None:
        for host in tuple(state["hosts"].values()):
            host.check_workspace_change(root)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp_name = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=target.parent,
            prefix=f".{target.name}.", suffix=".tmp", delete=False,
        ) as handle:
            temp_name = handle.name
            json.dump(content, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        os.replace(temp_name, target)
    finally:
        if temp_name is not None and os.path.exists(temp_name):
            os.unlink(temp_name)
    if state is not None:
        for host in tuple(state["hosts"].values()):
            host.workspace_changed(root)
        _refresh_workspace_panels()
    return root


def validate_lisai_workspace(workspace):
    _require_lisai()
    from lisai.application.workspace import validate_workspace
    return validate_workspace(workspace)


def create_lisai_workspace(workspace):
    _require_lisai()
    from lisai.application.workspace import create_workspace
    return create_workspace(workspace)


def _select_or_initialize_lisai_workspace(parent, candidate: str | Path) -> Path | None:
    """Select a valid workspace, or explicitly initialize one at a chosen path.

    No settings change occurs if the user declines or initialization fails.
    A nonempty unrelated directory is never initialized. The initializer adds
    missing files but does not replace existing LISAI configuration or models.
    """
    from qtpy import QtWidgets

    requested = Path(str(candidate).strip()).expanduser()
    if not str(candidate).strip() or not requested.is_absolute():
        raise ValueError("Enter an absolute LISAI workspace directory path.")
    root = requested.resolve()
    _require_lisai(gui=True)
    if root.exists() and not root.is_dir():
        raise ValueError(f"The selected path is not a directory: {root}")

    recognizable = (root / "configs" / "workspace.yml").is_file()
    if root.is_dir() and not recognizable and any(root.iterdir()):
        raise ValueError(
            f"{root} is not empty and does not contain a recognizable LISAI "
            "workspace. Select an existing workspace or an empty directory."
        )

    # Fast path: an existing, fully configured workspace is never touched.
    if recognizable:
        try:
            validate_lisai_workspace(root)
        except ValueError as error:
            # A workspace with its identity config but missing inference files
            # can be completed non-destructively by initialize_workspace.
            problem = str(error)
        else:
            save_lisai_workspace(root)
            return root
        action = "Complete"
        prompt = (
            f"This LISAI workspace is not fully ready:\n{root}\n\n"
            f"{problem}\n\n"
            "Complete its missing workspace files? Existing files and models "
            "will not be overwritten."
        )
    else:
        action = "Create"
        prompt = (
            f"No LISAI workspace was found at:\n{root}\n\n"
            "Create a new LISAI workspace here?"
        )
    response = QtWidgets.QMessageBox.question(
        parent, f"{action} LISAI workspace", prompt,
        QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
        QtWidgets.QMessageBox.No,
    )
    if response != QtWidgets.QMessageBox.Yes:
        return None
    create_lisai_workspace(root)
    save_lisai_workspace(root)
    return root


def _choose_lisai_workspace(parent, initial_path: str = "") -> Path | None:
    """One selector for opening an existing workspace or creating a new one.

    The dialog's path is editable because QFileDialog.getExistingDirectory()
    cannot choose a directory that doesn't exist yet. Browse fills that field
    for an existing directory; users can also type a future directory path.
    """
    from qtpy import QtWidgets

    dialog = QtWidgets.QDialog(parent)
    dialog.setWindowTitle("Select LISAI workspace")
    dialog.resize(540, 150)
    layout = QtWidgets.QVBoxLayout(dialog)
    description = QtWidgets.QLabel(
        "Choose an existing LISAI workspace, or enter the path of a new one.", dialog
    )
    description.setWordWrap(True)
    layout.addWidget(description)
    path_row = QtWidgets.QHBoxLayout()
    path_edit = QtWidgets.QLineEdit(dialog)
    path_edit.setPlaceholderText("Absolute LISAI workspace directory")
    path_edit.setText(initial_path or str(Path.home() / "LISAI"))
    browse = QtWidgets.QPushButton("Browse…", dialog)
    path_row.addWidget(path_edit, 1)
    path_row.addWidget(browse)
    layout.addLayout(path_row)

    buttons = QtWidgets.QDialogButtonBox(
        QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel, parent=dialog
    )
    buttons.button(QtWidgets.QDialogButtonBox.Ok).setText("Use workspace")
    layout.addWidget(buttons)
    selected = {"path": None}

    def _browse():
        candidate = Path(path_edit.text().strip()).expanduser()
        while not candidate.is_dir() and candidate != candidate.parent:
            candidate = candidate.parent
        chosen = QtWidgets.QFileDialog.getExistingDirectory(
            dialog, "Select existing LISAI workspace directory", str(candidate)
        )
        if chosen:
            path_edit.setText(chosen)

    def _accept():
        try:
            path = _select_or_initialize_lisai_workspace(dialog, path_edit.text())
        except Exception as error:
            # Keep the chooser open so a mistyped path can be fixed directly.
            QtWidgets.QMessageBox.warning(dialog, "LISAI workspace", str(error))
            return
        if path is None:  # User declined creation/completion; keep chooser open.
            return
        selected["path"] = path
        dialog.accept()

    browse.clicked.connect(_browse)
    buttons.accepted.connect(_accept)
    buttons.rejected.connect(dialog.reject)
    execute = getattr(dialog, "exec", None) or dialog.exec_
    execute()
    return selected["path"]


def _workspace_row(parent, layout):
    from qtpy import QtWidgets
    row = QtWidgets.QHBoxLayout()
    field = QtWidgets.QLineEdit(parent)
    field.setReadOnly(True)
    field.setPlaceholderText("No LISAI workspace selected")
    choose = QtWidgets.QPushButton("Choose…", parent)
    row.addWidget(field, 1)
    row.addWidget(choose)
    layout.addLayout(row)
    status = QtWidgets.QLabel(parent)
    status.setWordWrap(True)
    layout.addWidget(status)

    def select():
        try:
            _choose_lisai_workspace(parent, field.text())
        except Exception as exc:
            status.setText(str(exc))

    choose.clicked.connect(select)
    return field, status


def _make_host(app):
    from qtpy import QtCore, QtWidgets

    class TrainingHost(QtCore.QObject):
        def __init__(self):
            super().__init__(app)
            self.training_dialog = None
            self.data = self.config = self.noise = self.jobs = None
            self.controller = None
            self.workspace = None
            self.tabs = None
            self.session = None
            self.launch = None
            app.aboutToQuit.connect(self.shutdown)

        def shutdown(self):
            for panel in (self.data, self.noise):
                if panel is not None:
                    panel.shutdown()

        def get_session(self):
            if self.session is None:
                from lisai.qt.training_session import get_training_session
                self.session = get_training_session()
                self.session.changed.connect(_refresh_workspace_panels)
                self.session.changed.connect(self.sync_training)
                self.session.completed.connect(self.training_completed)
            return self.session

        def sync_training(self, *_):
            if self.data is None or self.launch is None:
                return
            active = self.session.is_active()
            self.data.setEnabled(not active)
            self.config.setEnabled(not active)
            self.noise.setEnabled(not active)
            self.launch.refresh()

        def training_completed(self, *_):
            _refresh_workspace_panels()
            if self.jobs is not None:
                self.jobs.refresh_history()

        def check_workspace_change(self, root):
            old = load_lisai_workspace_path()
            if old and Path(old).resolve() == root:
                return
            session = self.session
            if session is not None and session.is_active():
                raise RuntimeError("Stop active training before changing workspace.")
            if self.data is not None and self.data.is_busy():
                raise RuntimeError("Finish snapshot creation before changing workspace.")
            if self.noise is not None and self.noise.is_busy():
                raise RuntimeError("Finish noise calibration before changing workspace.")
            if self.config is not None and self.config.has_unsaved_changes:
                answer = QtWidgets.QMessageBox.question(self.training_dialog,
                    "Unsaved configuration", "Save As before changing workspace? Yes = Save As; No = discard; Cancel = stay.",
                    QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No | QtWidgets.QMessageBox.Cancel,
                    QtWidgets.QMessageBox.Cancel)
                if answer == QtWidgets.QMessageBox.Cancel or (
                        answer == QtWidgets.QMessageBox.Yes and not self.config.save_as()):
                    raise RuntimeError("Workspace change cancelled.")
            if ((self.noise is not None and self.noise.has_unsaved_changes)
                    or (self.data is not None and self.data.has_pending_recordings)):
                if QtWidgets.QMessageBox.question(self.training_dialog,
                        "Unsaved data/calibration", "Discard pending recordings or unsaved calibration results?",
                        QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                        QtWidgets.QMessageBox.No) != QtWidgets.QMessageBox.Yes:
                    raise RuntimeError("Workspace change cancelled.")

        def workspace_changed(self, root):
            if self.workspace is None or self.workspace == root:
                return
            # Only called after transition guards and successful preference save.
            if self.training_dialog is not None:
                self.training_dialog.hide()
                self.training_dialog.deleteLater()
            self.training_dialog = None
            self.data = self.config = self.noise = self.jobs = None
            self.controller = self.tabs = self.launch = None
            self.workspace = root

        def show_training(self, settings, *, noise_only=False):
            from lisai.qt.training.controller import TrainingWorkflowController
            from lisai.qt.training.launch import TrainingLaunchWidget
            from lisai.qt.training.data_panels import QuickTrainingDataWidget
            from lisai.qt.training.configuration_workspace import TrainingConfigurationWorkspace
            from lisai.qt.training.jobs import TrainingJobsWidget
            from lisai.qt.noise_models import NoiseModelsWorkspace
            self.workspace = Path(settings.WORKSPACE_ROOT).resolve()
            if self.training_dialog is None:
                # Top-level, nonmodal, retained by the application-owned host.
                # Closing only hides it; the same session and working copy survive.
                dialog = QtWidgets.QDialog(None)
                dialog.setAttribute(QtCore.Qt.WA_QuitOnClose, False)
                dialog.setWindowTitle("LISAI Training")
                dialog.resize(1080, 780)
                layout = QtWidgets.QVBoxLayout(dialog)
                layout.addWidget(QtWidgets.QLabel(str(settings.WORKSPACE_ROOT), dialog))
                tabs = QtWidgets.QTabWidget(dialog)
                layout.addWidget(tabs, 1)
                session = self.get_session()
                self.data = QuickTrainingDataWidget(settings, tabs)
                self.controller = TrainingWorkflowController(settings, dialog, session=session,
                    is_busy=lambda: self.data.is_busy() or self.noise.is_busy())
                self.config = TrainingConfigurationWorkspace(settings, tabs,
                    dataset_provider=lambda: self.controller.draft.data_selection)
                self.jobs = TrainingJobsWidget(settings, session, tabs)
                self.noise = NoiseModelsWorkspace(settings, tabs)
                launch = TrainingLaunchWidget(self.controller, dialog)
                self.launch = launch
                layout.addWidget(launch)
                tabs.addTab(self.data, "Data")
                tabs.addTab(self.config, "Configuration")
                tabs.addTab(self.jobs, "Jobs")
                tabs.addTab(self.noise, "Noise Models")
                self.data.selectionChanged.connect(self.controller.set_data_selection)
                self.config.documentChanged.connect(self.controller.set_document)
                self.controller.set_document(self.config.document)
                self.controller.set_data_selection(self.data.selected_snapshot_name)
                self.data.chooseFilesRequested.connect(self.choose_files)
                self.data.chooseFolderRequested.connect(self.choose_folder)
                self.data.busyChanged.connect(launch.refresh)
                self.noise.busyChanged.connect(launch.refresh)
                self.noise.modelSaved.connect(lambda *_: self.config.refresh_noise_models())
                self.config.manageNoiseModelsRequested.connect(self.browse_noise)
                self.noise.modelUseRequested.connect(self.use_noise)
                jobs_view, noise_view = self.jobs, self.noise
                launch.jobsRequested.connect(lambda: tabs.setCurrentWidget(jobs_view))

                def tab_changed(*_):
                    if tabs.currentWidget() is jobs_view:
                        jobs_view.refresh_history()
                    if tabs.currentWidget() is not noise_view:
                        noise_view.clear_request_context()

                tabs.currentChanged.connect(tab_changed)
                self.sync_training()
                self.tabs = tabs
                self.training_dialog = dialog
            if noise_only:
                self.noise.clear_request_context()
                self.noise.refresh()
                self.tabs.setCurrentWidget(self.noise)
            self.training_dialog.show()
            self.training_dialog.raise_()
            self.training_dialog.activateWindow()

        def add_results(self, results):
            from lisai.application import TrainingRecording
            if self.get_session().is_active() or self.data.is_busy():
                raise RuntimeError("Finish active training or snapshot creation before adding recordings.")
            recordings = []
            for result in results:
                array = np.asarray(result.data)
                axes = tuple(getattr(result, "axis_labels", None) or ())
                if (getattr(result, "kind", "image") != "image" or axes not in
                        (("Y", "X"), ("T", "Y", "X")) or array.ndim != len(axes)):
                    raise ValueError(f"{result.name}: expected an explicitly labelled YX or TYX image.")
                recordings.append(TrainingRecording(str(result.name), array, axes))
            if len({r.axes for r in recordings}) > 1:
                raise ValueError("Choose either YX images or TYX timelapses, not both.")
            if self.data.has_pending_recordings:
                if QtWidgets.QMessageBox.question(self.training_dialog, "Replace recordings?",
                        "Replace the pending recording selection with the selected ImProcess results?",
                        QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                        QtWidgets.QMessageBox.No) != QtWidgets.QMessageBox.Yes:
                    return
            self.data.set_recordings(recordings)
            self.tabs.setCurrentWidget(self.data)

        def choose_files(self):
            paths, _ = QtWidgets.QFileDialog.getOpenFileNames(self.training_dialog,
                "Select TIFF recordings", "", "TIFF images (*.tif *.tiff)")
            if paths:
                self.data.add_recordings(paths)

        def choose_folder(self):
            folder = QtWidgets.QFileDialog.getExistingDirectory(self.training_dialog, "Select TIFF folder")
            if folder:
                self.data.add_recordings(sorted(p for p in Path(folder).iterdir()
                    if p.is_file() and p.suffix.lower() in {".tif", ".tiff"}))

        def browse_noise(self):
            self.noise.browse_for_configuration("ImProcess training",
                needs_normalization=self.config.noise_model_needs_normalization())
            self.tabs.setCurrentWidget(self.noise)

        def use_noise(self, name, enable_normalization):
            if self.config.use_noise_model(name, enable_normalization=enable_normalization):
                self.noise.clear_request_context()
                self.tabs.setCurrentWidget(self.config)

    return TrainingHost()


def load_selected_workspace_settings():
    """Reconstruct current Settings for an operation; never use global CLI selection."""
    _require_lisai()
    try:
        workspace = load_lisai_workspace_path()
    except (OSError, ValueError) as error:
        raise RuntimeError(f"Could not read saved LISAI workspace preference: {error}") from error
    if not workspace:
        raise RuntimeError("No LISAI workspace selected. Use Choose… in LISAI Restore or LISAI Training.")
    return validate_lisai_workspace(workspace)


class LisaiTrainingTool(AnalysisTool):
    """ImProcess result selection and navigation; all training UI is LISAI-owned."""

    id = "user.lisai-training"
    name = "LISAI Training"
    category = "Deep Learning"

    def make_widget(self, parent):
        from qtpy import QtWidgets

        class TrainingDock(QtWidgets.QWidget):
            def __init__(self, parent):
                super().__init__(parent)
                self.selected_results = []
                self.current_result = None

            def setAvailableResults(self, results, selected=None):
                self.selected_results = [item[1] if isinstance(item, tuple) and len(item) == 2
                                         else item for item in (selected or [])]

            def setCurrentResult(self, result):
                self.current_result = result

        widget = TrainingDock(parent)
        layout = QtWidgets.QVBoxLayout(widget)
        warning = QtWidgets.QLabel("Experimental training integration — use with care.", widget)
        warning.setWordWrap(True)
        layout.addWidget(warning)
        field, status = _workspace_row(widget, layout)
        training_status = QtWidgets.QLabel(widget)
        training_status.setWordWrap(True)
        layout.addWidget(training_status)
        add = QtWidgets.QPushButton("Train on selected results…", widget)
        show = QtWidgets.QPushButton("Show training / Jobs…", widget)
        noise = QtWidgets.QPushButton("Noise Models…", widget)
        for button in (add, show, noise):
            layout.addWidget(button)
        layout.addStretch(1)

        def refresh():
            try:
                field.setText(load_lisai_workspace_path() or "")
                _require_lisai(gui=True)
                settings = load_selected_workspace_settings()
                status.setText("Workspace ready")
                ready = True
            except Exception as exc:
                status.setText(str(exc))
                ready = False
            host = _host()
            session = host.session
            training_status.setText(session.status_text if session is not None and ready
                and session.workspace is not None and Path(session.workspace.WORKSPACE_ROOT).resolve()
                == Path(settings.WORKSPACE_ROOT).resolve() else "No training in this workspace.")
            add.setEnabled(ready and not (session is not None and session.is_active()))
            show.setEnabled(ready)
            noise.setEnabled(ready)

        def open_training(*, add_results=False, noise_only=False):
            try:
                _require_lisai(gui=True)
                host = _host()
                results = list(widget.selected_results)
                if not results and widget.current_result is not None:
                    results = [widget.current_result]
                if add_results and not results:
                    raise ValueError("Select one or more independent image recordings in ImProcess.")
                host.show_training(load_selected_workspace_settings(), noise_only=noise_only)
                if add_results:
                    host.add_results(results)
            except Exception as exc:
                training_status.setText(str(exc))

        add.clicked.connect(lambda: open_training(add_results=True))
        show.clicked.connect(lambda: open_training())
        noise.clicked.connect(lambda: open_training(noise_only=True))
        widget._lisai_refresh_workspace = refresh
        _register_workspace_panel(widget)
        refresh()
        return widget
