"""Reusable overview-first local training setup (Train/Restore or Benchmark).

The overview coordinates existing application preflight and QProcess execution.
Data and configuration are independent working inputs; neither is rewritten by
selection. A process monitor belongs to the enclosing Training host, not here.
"""
from __future__ import annotations

import importlib.util

import yaml
from qtpy import QtCore, QtWidgets

from lisai.application import (
    TrainingSetupDraft, preview_training_draft, revalidate_training_draft,
    submit_training_draft, validate_training_submission, training_command,
    list_usable_training_runs,
)
from lisai.qt.training.configuration_workspace import TrainingConfigurationWorkspace
from lisai.qt.training.data_panels import (
    QuickTrainingDataWidget, BenchmarkTrainingDataWidget, QuickRestorationPanel,
)
from lisai.qt.training_session import get_training_session


def _read_config_summary(document):
    """Display-only parsing: invalid/incomplete YAML must never crash the UI."""
    if document is None or not document.yaml_text.strip():
        return {}
    try:
        obj = yaml.safe_load(document.yaml_text)
        return obj if isinstance(obj, dict) else {}
    except yaml.YAMLError:
        return {}


def _value(mapping, *path, default=None):
    item = mapping
    for key in path:
        if not isinstance(item, dict):
            return default
        item = item.get(key)
    return item if item is not None else default


class _SetupCard(QtWidgets.QFrame):
    """Collapsed summary and expanded editor with explicit Change action."""

    editRequested = QtCore.Signal()

    def __init__(self, title, number, parent=None):
        super().__init__(parent)
        self.setFrameShape(QtWidgets.QFrame.StyledPanel)
        self.setObjectName("trainingSetupCard")
        root = QtWidgets.QVBoxLayout(self)
        heading = QtWidgets.QHBoxLayout()
        self.header = QtWidgets.QLabel(f"{number}  {title}", self)
        font = self.header.font()
        font.setBold(True)
        font.setPointSize(max(font.pointSize(), 10))
        self.header.setFont(font)
        heading.addWidget(self.header)
        heading.addStretch()
        self.toggle = QtWidgets.QPushButton("Edit ▾", self)
        heading.addWidget(self.toggle)
        root.addLayout(heading)
        self.summary = QtWidgets.QLabel("Not selected", self)
        self.summary.setWordWrap(True)
        root.addWidget(self.summary)
        self.content = QtWidgets.QWidget(self)
        self.content_layout = QtWidgets.QVBoxLayout(self.content)
        self.content_layout.setContentsMargins(0, 4, 0, 0)
        root.addWidget(self.content)
        self.content.setVisible(False)
        self.toggle.clicked.connect(self.editRequested.emit)

    def set_expanded(self, expanded):
        self.content.setVisible(bool(expanded))
        self.summary.setVisible(not expanded)
        self.toggle.setText("Done ▴" if expanded else "Edit ▾")


class TrainingOverviewWidget(QtWidgets.QWidget):
    """One workflow, with live Data/Configuration summaries and launch sidebar."""

    chooseFilesRequested = QtCore.Signal()
    chooseFolderRequested = QtCore.Signal()
    resultsReady = QtCore.Signal(object)
    openRestoredRequested = QtCore.Signal(object, str)
    busyChanged = QtCore.Signal(bool)
    jobsRequested = QtCore.Signal()

    def __init__(self, settings, parent=None, *, workflow="quick", session=None):
        super().__init__(parent)
        if workflow not in ("quick", "benchmark"):
            raise ValueError("Unknown overview workflow.")
        self.settings = settings
        self.workflow = workflow
        self.session = session or get_training_session()
        self.draft = TrainingSetupDraft(workflow=workflow)
        self._preview = None
        self._pending_completion = None
        self._expanded = None

        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(6, 6, 6, 6)
        intro = QtWidgets.QLabel(
            "Train on acquired recordings using a quick snapshot." if workflow == "quick" else
            "Choose prepared datasets and compare experiments. Original configurations remain unchanged.", self)
        intro.setWordWrap(True)
        outer.addWidget(intro)
        self.splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal, self)
        self.splitter.setChildrenCollapsible(False)
        outer.addWidget(self.splitter, 1)

        left_scroll = QtWidgets.QScrollArea(self.splitter)
        left_scroll.setWidgetResizable(True)
        left_scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        left_body = QtWidgets.QWidget(left_scroll)
        left = QtWidgets.QVBoxLayout(left_body)
        left.setSpacing(12)
        left_scroll.setWidget(left_body)
        self.data_card = _SetupCard("Data", 1, left_body)
        self.config_card = _SetupCard("Configuration", 2, left_body)
        left.addWidget(self.data_card)
        left.addWidget(self.config_card)

        if workflow == "quick":
            self.data_widget = QuickTrainingDataWidget(settings, self.data_card.content)
            self.restoration = QuickRestorationPanel(settings, left_body)
            self.restoration.resultsReady.connect(self.resultsReady.emit)
            self.restoration.openRestoredRequested.connect(self.openRestoredRequested.emit)
            self.restoration.busyChanged.connect(self.busyChanged.emit)
            self.restoration.busyChanged.connect(self._session_changed)
            self.restoration.auto_restore.toggled.connect(self._restore_changed)
            after = QtWidgets.QGroupBox("After training", left_body)
            after_layout = QtWidgets.QVBoxLayout(after)
            # Keep the common-case view compact. Completed-run restoration and
            # retry controls expand only when requested or results arrive.
            self.auto_restore_checkbox = QtWidgets.QCheckBox(
                "Restore selected recordings after training", after)
            self.auto_restore_checkbox.setChecked(True)
            self.auto_restore_checkbox.toggled.connect(self.restoration.auto_restore.setChecked)
            self.restoration.auto_restore.setVisible(False)
            after_layout.addWidget(self.auto_restore_checkbox)
            self.restoration_toggle = QtWidgets.QPushButton(
                "Manage completed restorations ▾", after)
            self.restoration_toggle.clicked.connect(self._toggle_restoration)
            after_layout.addWidget(self.restoration_toggle)
            after_layout.addWidget(self.restoration)
            self.restoration.setVisible(False)
            self.restoration.resultsReady.connect(lambda _result: self._show_restoration_details(True))
            left.addWidget(after)
            self.data_widget.chooseFilesRequested.connect(self.chooseFilesRequested.emit)
            self.data_widget.chooseFolderRequested.connect(self.chooseFolderRequested.emit)
        else:
            self.data_widget = BenchmarkTrainingDataWidget(settings, self.data_card.content)
            self.restoration = None
            tools = QtWidgets.QGroupBox("Dataset tools", left_body)
            tools_layout = QtWidgets.QHBoxLayout(tools)
            inspect = QtWidgets.QPushButton("Browse registered datasets", tools)
            prepare = QtWidgets.QPushButton("Create / import / prepare…", tools)
            inspect.clicked.connect(lambda: self._open_data(existing=True))
            prepare.clicked.connect(lambda: self._open_data(existing=False))
            tools_layout.addWidget(inspect)
            tools_layout.addWidget(prepare)
            left.addWidget(tools)
        self.data_card.content_layout.addWidget(self.data_widget)
        self.data_widget.selectionChanged.connect(self._data_changed)
        self.data_widget.busyChanged.connect(self.busyChanged.emit)
        self.data_widget.busyChanged.connect(self._session_changed)

        self.configuration = TrainingConfigurationWorkspace(
            settings, self.config_card.content, dataset_provider=self._dataset_provider)
        self.config_card.content_layout.addWidget(self.configuration)
        self.configuration.setMinimumHeight(460)
        self.configuration.documentChanged.connect(self._document_changed)
        self.data_card.editRequested.connect(lambda: self.expand("data"))
        self.config_card.editRequested.connect(lambda: self.expand("config"))
        left.addStretch(1)

        sidebar_scroll = QtWidgets.QScrollArea(self.splitter)
        sidebar_scroll.setWidgetResizable(True)
        sidebar_scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        sidebar_scroll.setMinimumWidth(285)
        sidebar_body = QtWidgets.QWidget(sidebar_scroll)
        sidebar = QtWidgets.QVBoxLayout(sidebar_body)
        sidebar.setSpacing(12)
        sidebar_scroll.setWidget(sidebar_body)
        summary_group = QtWidgets.QGroupBox("Training overview", sidebar_body)
        summary_layout = QtWidgets.QVBoxLayout(summary_group)
        self.overview_data = QtWidgets.QLabel(summary_group)
        self.overview_config = QtWidgets.QLabel(summary_group)
        self.overview_method = QtWidgets.QLabel(summary_group)
        self.overview_details = QtWidgets.QLabel(summary_group)
        for label in (self.overview_data, self.overview_config,
                      self.overview_method, self.overview_details):
            label.setWordWrap(True)
            label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
            summary_layout.addWidget(label)
        buttons = QtWidgets.QHBoxLayout()
        self.change_data_button = QtWidgets.QPushButton("Change data", summary_group)
        self.change_config_button = QtWidgets.QPushButton("Change config", summary_group)
        buttons.addWidget(self.change_data_button)
        buttons.addWidget(self.change_config_button)
        summary_layout.addLayout(buttons)
        sidebar.addWidget(summary_group)

        launch_group = QtWidgets.QGroupBox("Launch training", sidebar_body)
        launch_layout = QtWidgets.QVBoxLayout(launch_group)
        self.validation = QtWidgets.QLabel("Choose data and a configuration.", launch_group)
        self.validation.setWordWrap(True)
        launch_layout.addWidget(self.validation)
        self.preview_text = QtWidgets.QPlainTextEdit(launch_group)
        self.preview_text.setReadOnly(True)
        self.preview_text.setPlaceholderText("Validate to review the effective setup before submitting.")
        self.preview_text.setMinimumHeight(95)
        self.preview_text.setMaximumHeight(155)
        launch_layout.addWidget(self.preview_text)
        self.validate_button = QtWidgets.QPushButton("Validate and preview", launch_group)
        self.start_button = QtWidgets.QPushButton("Start training", launch_group)
        self.start_button.setEnabled(False)
        launch_layout.addWidget(self.validate_button)
        launch_layout.addWidget(self.start_button)
        sidebar.addWidget(launch_group)

        job_group = QtWidgets.QGroupBox("Active jobs", sidebar_body)
        job_layout = QtWidgets.QVBoxLayout(job_group)
        self.job_status = QtWidgets.QLabel(job_group)
        self.job_status.setWordWrap(True)
        job_layout.addWidget(self.job_status)
        self.jobs_button = QtWidgets.QPushButton("View Jobs", job_group)
        job_layout.addWidget(self.jobs_button)
        sidebar.addWidget(job_group)
        sidebar.addStretch(1)
        self.splitter.addWidget(left_scroll)
        self.splitter.addWidget(sidebar_scroll)
        self.splitter.setSizes([860, 315])
        self.splitter.setStretchFactor(0, 1)
        self.splitter.setStretchFactor(1, 0)

        self.change_data_button.clicked.connect(lambda: self.show_section("data"))
        self.change_config_button.clicked.connect(lambda: self.show_section("config"))
        self.validate_button.clicked.connect(self.validate_for_launch)
        self.start_button.clicked.connect(self.start_training)
        self.jobs_button.clicked.connect(self.jobsRequested.emit)
        self.session.changed.connect(self._session_changed)
        self.session.started_new.connect(self._session_changed)
        self.draft.document = self.configuration.document
        if self.restoration is not None:
            self.draft.restore_after_training = self.restoration.restore_after_training
        self._summary()
        self._session_changed()

    @property
    def has_unsaved_changes(self):
        return self.configuration.has_unsaved_changes

    def is_busy(self):
        return self.data_widget.is_busy() or (self.restoration is not None and self.restoration.is_busy())

    def _dataset_provider(self):
        return self.draft.data_selection

    def expand(self, section):
        section = None if section == self._expanded else section
        if section not in (None, "data", "config"):
            raise ValueError("Unknown section")
        self._expanded = section
        self.data_card.set_expanded(section == "data")
        self.config_card.set_expanded(section == "config")

    def show_section(self, section):
        if self._expanded != section:
            self.expand(section)

    def _open_data(self, *, existing):
        self.show_section("data")
        if self.workflow == "benchmark":
            (self.data_widget.show_existing if existing else self.data_widget.show_create)()

    def _show_restoration_details(self, visible):
        if self.restoration is None:
            return
        self.restoration.setVisible(bool(visible))
        self.restoration_toggle.setText(
            "Hide completed restorations ▴" if visible
            else "Manage completed restorations ▾")

    def _toggle_restoration(self):
        self._show_restoration_details(self.restoration.isHidden())

    def _restore_changed(self, enabled):
        self.draft.restore_after_training = enabled
        self._invalidate()

    def _data_changed(self, selection):
        self.draft.data_selection = selection
        if self.restoration is not None:
            self.restoration.set_snapshot(selection)
        self._invalidate()

    def _document_changed(self, document):
        self.draft.document = document
        self._invalidate()

    def _invalidate(self):
        self._preview = None
        self.preview_text.clear()
        self.validation.setText("Setup changed. Validate to preview, or Start to validate and launch.")
        self._summary()
        self._session_changed()

    def _summary(self):
        if self.workflow == "quick":
            data = (f"{self.data_widget.selection_description} · unprepared recon" if self.draft.data_selection
                    else "No quick snapshot selected")
        else:
            selection = self.draft.data_selection
            data = (f"{selection.dataset_name} · {selection.data_type} / {selection.input_key}"
                    + (f" · GT {selection.target_key}" if selection.target_key else " · unsupervised")
                    + f" · {selection.readiness.label}"
                    if selection else "No prepared dataset selected")
        self.data_card.summary.setText(data)
        self.overview_data.setText("DATA\n" + data)
        document = self.configuration.document
        conf = _read_config_summary(document)
        source = document.source_ref or (str(document.save_path) if document.save_path else "Working copy")
        task = _value(conf, "experiment", "task", "name", default="Task not selected")
        epochs = _value(conf, "training", "n_epochs", default="default")
        beta = _value(conf, "experiment", "task", "betaKL")
        noise = _value(conf, "noise_model", "name")
        scale = _value(conf, "experiment", "task", "upsampling_factor")
        temporal = _value(conf, "experiment", "task", "temporal_window")
        ratio = _value(conf, "experiment", "task", "sampling_ratio")
        experiment = _value(conf, "experiment", "exp_name", default="not set")
        method = f"{task} · {epochs} epochs"
        if beta is not None:
            method += f" · βKL {beta}"
        if scale is not None:
            method += f" · {scale}× upsampling"
        if temporal is not None:
            method += f" · window {temporal}"
        if ratio is not None:
            method += f" · ratio {ratio}"
        self.config_card.summary.setText(
            method if conf else "No configuration selected. Browse Saved, Presets, Examples or Templates.")
        self.overview_config.setText("CONFIGURATION\n" + (str(source) if conf else "Not selected"))
        self.overview_method.setText("METHOD\n" + (method if conf else "Not selected"))
        self.overview_details.setText(
            f"Experiment: {experiment}" + (f"\nNoise model: {noise}" if noise else ""))

    def validate_for_launch(self):
        self._preview = None
        self.start_button.setEnabled(False)
        try:
            if self.session.is_active():
                raise RuntimeError("A local training process is already active. See Jobs.")
            if self.is_busy():
                raise RuntimeError("Finish the active import or restoration first.")
            self.draft.document = self.configuration.document
            preview = preview_training_draft(self.draft, settings=self.settings)
            self._preview = preview
            result = preview.result
            if self.workflow == "quick":
                splits = result.split_preview.get("splits", {})
                description = (f"Snapshot: {self.draft.data_selection}\n"
                               + "Split: " + ", ".join(f"{part}={len(splits.get(part, []))}"
                                                  for part in ("train", "val", "test"))
                               + "\n" + "\n".join(result.warnings))
            else:
                description = (
                    f"Dataset: {result.plan.dataset_name}\n"
                    f"Mode: {result.plan.mode} · Experiment: {result.plan.experiment_name}\n"
                    + "\n".join(f"{'.'.join(path)}: {old!r} → {new!r}"
                                for path, old, new in result.field_changes))
            self.preview_text.setPlainText(description)
            self.validation.setText("Setup ready. Review and Start training.")
        except Exception as exc:
            self.validation.setText(f"Cannot launch: {type(exc).__name__}: {exc}")
            self.preview_text.clear()
        self._session_changed()
        return self._preview is not None

    def _can_attempt_launch(self):
        return (bool(self.configuration.document.yaml_text.strip())
                and (self.workflow == "benchmark" or bool(self.draft.data_selection)))

    def start_training(self):
        if self.is_busy() or self.session.is_active():
            return
        # Fast path: selecting existing data and an existing config is enough
        # to Start. Preflight still runs before a submission is created.
        if self._preview is None and not self.validate_for_launch():
            return
        try:
            # Always revalidate the draft, files and source provenance immediately
            # before creating the immutable submission; no queue job is created.
            preview = self._preview
            revalidate_training_draft(self.draft, preview, settings=self.settings)
            if self.workflow == "quick":
                confirm = (f"Train HDN on snapshot {self.draft.data_selection!r}?\n"
                           "The original configuration will not be modified.")
            else:
                plan = preview.result.plan
                confirm = (f"{plan.mode}: {plan.experiment_name} using {plan.dataset_name}?\n"
                           "The effective YAML will be frozen as a submission snapshot.")
            if QtWidgets.QMessageBox.question(
                self, "Confirm training", confirm,
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                QtWidgets.QMessageBox.No,
            ) != QtWidgets.QMessageBox.Yes:
                return
            for dependency in ("torch", "h5py", "tensorboard"):
                if importlib.util.find_spec(dependency) is None:
                    raise RuntimeError(f"Training needs {dependency!r}; install LISAI [full].")
            submission = submit_training_draft(self.draft, preview, settings=self.settings)
            plan = validate_training_submission(submission, settings=self.settings)
            command = training_command(self.settings, plan)
            run_ids_before = {run["run_id"] for run in list_usable_training_runs(self.settings)}
            snapshot_name = self.draft.data_selection if self.workflow == "quick" else None
            auto_restore = self.draft.restore_after_training if self.workflow == "quick" else False
            callback = ((lambda run_id, name=snapshot_name, auto=auto_restore:
                         self._quick_finished(run_id, name, auto)) if self.workflow == "quick" else None)
            self.session.start(
                settings=self.settings, plan=plan, command=command,
                run_ids_before=run_ids_before, run_dir=plan.run_dir,
                on_completed=callback, workflow_origin=self.workflow,
            )
            self._preview = None
            self.validation.setText(
                f"Submitted {submission.submission_id}. Open Jobs for logs and process controls.")
            self.preview_text.clear()
            self.jobsRequested.emit()
        except Exception as exc:
            self.validation.setText(f"Cannot start: {type(exc).__name__}: {exc}")
        self._session_changed()

    def _quick_finished(self, run_id, snapshot, restore):
        if run_id and self.restoration is not None:
            self.restoration.training_completed(run_id, snapshot, auto_restore=restore)

    def _session_changed(self):
        active = self.session.is_active()
        self.start_button.setEnabled(not active and not self.is_busy()
                                     and (self._preview is not None or self._can_attempt_launch()))
        self.validate_button.setEnabled(not active and not self.is_busy())
        self.data_widget.setEnabled(not active and not self.is_busy())
        self.configuration.setEnabled(not active and not self.is_busy())
        if self.restoration is not None:
            self.restoration.setEnabled(not active and not self.restoration.is_busy())
        self.job_status.setText(self.session.status_text if self.session.has_started
                                else "No local training job running.")


__all__ = ["TrainingOverviewWidget"]
