"""Reusable training execution page, independent of any specific task."""
from __future__ import annotations

from qtpy import QtCore, QtWidgets


class TrainingExecutionWidget(QtWidgets.QWidget):
    """Visible validation/start/monitor controls; the coordinator owns preflight."""

    validateRequested = QtCore.Signal()
    startRequested = QtCore.Signal()
    resetRequested = QtCore.Signal()
    saveSetupRequested = QtCore.Signal()

    def __init__(self, session, monitor, parent=None):
        super().__init__(parent)
        main = QtWidgets.QVBoxLayout(self)
        intro = QtWidgets.QLabel(
            "Review the selected dataset and current configuration edits. Start training "
            "freezes this setup internally; saving a reusable YAML is optional.", self)
        intro.setWordWrap(True)
        main.addWidget(intro)
        self.summary = QtWidgets.QLabel("Choose data and an existing configuration or draft.", self)
        self.summary.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        self.summary.setWordWrap(True)
        self.summary.setFrameShape(QtWidgets.QFrame.StyledPanel)
        self.summary.setMargin(10)
        main.addWidget(self.summary)
        self.message = QtWidgets.QLabel("Open or create a configuration in Configuration.", self)
        self.message.setWordWrap(True)
        main.addWidget(self.message)
        self.preview = QtWidgets.QPlainTextEdit(self)
        self.preview.setReadOnly(True)
        self.preview.setPlaceholderText("Validate to preview the effective dataset, GT, parameters and warnings.")
        self.preview.setMinimumHeight(95)
        self.preview.setMaximumHeight(210)
        main.addWidget(self.preview)
        self.job_state = QtWidgets.QLabel("Local job: idle", self)
        self.job_state.setWordWrap(True)
        main.addWidget(self.job_state)
        buttons = QtWidgets.QHBoxLayout()
        self.validate_button = QtWidgets.QPushButton("Validate and preview", self)
        self.start_button = QtWidgets.QPushButton("Start training", self)
        self.save_setup_button = QtWidgets.QPushButton("Save setup as…", self)
        self.reset_button = QtWidgets.QPushButton("Clear finished session", self)
        self.start_button.setEnabled(False)
        for button in (self.validate_button, self.start_button, self.save_setup_button, self.reset_button):
            buttons.addWidget(button)
        main.addLayout(buttons)
        self.validate_button.clicked.connect(self.validateRequested.emit)
        self.start_button.clicked.connect(self.startRequested.emit)
        self.reset_button.clicked.connect(self.resetRequested.emit)
        self.save_setup_button.clicked.connect(self.saveSetupRequested.emit)
        main.addWidget(monitor, 1)
        self.session = session

    def set_document_summary(self, *, source, experiment, dataset, task, mode, dirty):
        lines = [f"Configuration: {source or '(unsaved draft)'}",
                 f"Experiment: {experiment or '(unset)'}  ·  Dataset: {dataset or '(unset)'}",
                 f"Task: {task or '(unset)'}  ·  Mode: {mode or '(unset)'}"]
        if dirty:
            lines.append("Unsaved working edits will be included in the submitted training setup.")
        self.summary.setText("\n".join(lines))

    def set_setup_preview(self, preview):
        if preview is None:
            self.preview.clear()
            return
        lines = [
            f"Mode: {preview.plan.mode} | Dataset: {preview.plan.dataset_name}",
            f"Experiment: {preview.plan.experiment_name}",
            "Selected data:" if preview.selection is not None else
            "Data from the base YAML (no separate dataset selection):",
        ]
        if preview.selection is not None:
            sel = preview.selection
            lines.extend((
                f"  {sel.data_type} / {sel.input_key} | GT: {sel.target_key or 'None'}",
                f"  Input: {sel.input or '(prepared root)'} | Target: "
                f"{sel.target if sel.target is not None else 'None'}",
                f"  Source: {sel.data_subfolder} | {sel.readiness.label}",
            ))
        import yaml
        effective = yaml.safe_load(preview.yaml_text)
        training = effective.get("training", {})
        task = effective.get("experiment", {}).get("task", {})
        lines.append(f"Training: {training.get('n_epochs', 'default')} epochs")
        if isinstance(task, dict) and task.get("betaKL") is not None:
            lines.append(f"HDN βKL: {task['betaKL']}")
        lines.append("Effective data overrides:")
        lines.extend(f"  {'.'.join(path)}: {old!r} → {new!r}"
                     for path, old, new in preview.field_changes)
        if not preview.field_changes:
            lines.append("  None")
        lines.extend(f"Warning: {message}" for message in preview.warnings)
        lines.append("No reusable YAML will be modified by Start training.")
        self.preview.setPlainText("\n".join(lines))

    def set_job_snapshot(self, snapshot):
        # Do not invent a percentage: local QProcess has no structured epoch
        # progress. A later runner backend may provide a real value.
        progress = (" · progress {:.0%}".format(snapshot.progress)
                    if snapshot.progress is not None else "")
        self.job_state.setText(f"Local job: {snapshot.status}{progress} · {snapshot.message}")


__all__ = ["TrainingExecutionWidget"]
