"""Embeddable scientific parameter editor and dialog for LISAI training YAML.

A small curated set of controls uses the *real* Pydantic JSON Schema for hints,
field types and choices. Raw YAML remains available for the complete config.
Round-trip edits preserve comments and unrelated fields via optional ruamel.yaml.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from qtpy import QtCore, QtWidgets

from lisai.application import TrainingConfigDocument, list_user_training_configs
from lisai.application.schema_editor import (
    TASK_LABELS, training_editor_fields, main_training_editor_fields, update_yaml_field,
)
from lisai.qt.config_sources import TrainingConfigSourceWidget


def _document(text: str) -> dict:
    doc = yaml.safe_load(text)
    if not isinstance(doc, dict):
        raise ValueError("Training YAML must be a mapping.")
    return doc


def _read_path(document: dict, path: tuple[str, ...]) -> Any:
    node: Any = document
    for part in path:
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node



class ScientificFieldsWidget(QtWidgets.QWidget):
    """Task-aware scientific fields; independent of any host application."""

    fieldEdited = QtCore.Signal(object, object)
    manageNoiseModelsRequested = QtCore.Signal()

    def __init__(self, settings, parent=None, *, main_only=False):
        super().__init__(parent)
        self.settings = settings
        self.main_only = bool(main_only)
        self._loading = False
        outer = QtWidgets.QVBoxLayout(self)
        header = QtWidgets.QLabel("Main training parameters" if self.main_only else "Scientific experiment parameters")
        font = header.font()
        font.setBold(True)
        header.setFont(font)
        outer.addWidget(header)
        self.task_label = QtWidgets.QLabel()
        outer.addWidget(self.task_label)
        # Only the parameter groups scroll; the task heading and guidance stay visible.
        self.scroll_area = QtWidgets.QScrollArea(self)
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.scroll_area.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.scroll_area.setMinimumHeight(140)
        self.fields_container = QtWidgets.QWidget(self.scroll_area)
        self.fields_layout = QtWidgets.QVBoxLayout(self.fields_container)
        self.fields_layout.setSizeConstraint(QtWidgets.QLayout.SetMinimumSize)
        self.fields_layout.setContentsMargins(0, 0, 6, 0)
        self.fields_layout.addStretch(1)
        self.scroll_area.setWidget(self.fields_container)
        outer.addWidget(self.scroll_area, 1)
        hint = QtWidgets.QLabel(
            ("Common task-specific settings. All other fields are available in Advanced or Raw YAML."
             if self.main_only else
             "Only common scientific and training fields are shown. "
             "Use Raw YAML for all other parameters or to change the task. "
             "A task change may also require compatible model/data settings.")
        )
        hint.setWordWrap(True)
        outer.addWidget(hint)

    def _clear(self):
        while self.fields_layout.count():
            item = self.fields_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self.fields_layout.addStretch(1)

    def load_text(self, text: str):
        self._loading = True
        try:
            document = _document(text)
            task = _read_path(document, ("experiment", "task", "name")) or "custom"
            self.task_label.setText(f"Task: {TASK_LABELS.get(task, task)}")
            self._clear()
            groups = (main_training_editor_fields if self.main_only else training_editor_fields)(
                self.settings, str(task))
            for group_name, fields in groups.items():
                group = QtWidgets.QGroupBox(group_name, self)
                form = QtWidgets.QFormLayout(group)
                form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapLongRows)
                form.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)
                for field in fields:
                    value = _read_path(document, field.path)
                    if field.path == ("noise_model", "name"):
                        from lisai.application import list_hdn_noise_models
                        control = QtWidgets.QComboBox(group)
                        control.setEditable(True)
                        control.addItem("", "")
                        for noise_name in list_hdn_noise_models(self.settings):
                            control.addItem(noise_name, noise_name)
                        if value not in (None, "") and control.findText(str(value)) < 0:
                            control.addItem(str(value), str(value))
                        control.setCurrentText(str(value) if value is not None else "")
                        control.activated.connect(
                            lambda _index, c=control, path=field.path: self._edit(path, c.currentText()))
                        control.lineEdit().editingFinished.connect(
                            lambda c=control, path=field.path: self._edit(path, c.currentText()))
                    elif field.field_type == "boolean" or isinstance(value, bool):
                        control = QtWidgets.QCheckBox(group)
                        control.setChecked(bool(value if value is not None else field.default))
                        control.toggled.connect(lambda checked, path=field.path: self._edit(path, checked))
                    elif field.choices:
                        control = QtWidgets.QComboBox(group)
                        for choice in field.choices:
                            control.addItem(str(choice), choice)
                        index = control.findData(value)
                        if index >= 0:
                            control.setCurrentIndex(index)
                        control.currentIndexChanged.connect(
                            lambda _index, c=control, path=field.path: self._edit(path, c.currentData()))
                    elif field.field_type == "integer" or (isinstance(value, int) and not isinstance(value, bool)):
                        control = QtWidgets.QSpinBox(group)
                        control.setRange(-2_147_483_647, 2_147_483_647)
                        control.setValue(int(value if value is not None else (field.default or 0)))
                        control.valueChanged.connect(lambda n, path=field.path: self._edit(path, n))
                    elif field.field_type == "number" or isinstance(value, float):
                        control = QtWidgets.QDoubleSpinBox(group)
                        control.setRange(-1e12, 1e12)
                        control.setDecimals(9)
                        control.setSingleStep(0.1 if field.path[-1] == "betaKL" else 0.0001)
                        control.setValue(float(value if value is not None else (field.default or 0)))
                        control.valueChanged.connect(lambda n, path=field.path: self._edit(path, n))
                    else:
                        control = QtWidgets.QLineEdit(group)
                        control.setText("" if value is None else str(value))
                        control.editingFinished.connect(
                            lambda c=control, path=field.path: self._edit(path, c.text()))
                    control.setToolTip(field.description or ".".join(field.path))
                    main_labels = {
                        ("experiment", "exp_name"): "Experiment name",
                        ("training", "n_epochs"): "Epochs",
                        ("experiment", "task", "betaKL"): "βKL",
                        ("noise_model", "name"): "Noise model",
                        ("experiment", "task", "upsampling_factor"): "Upsampling factor",
                        ("experiment", "task", "temporal_window"): "Temporal window",
                        ("experiment", "task", "sampling_ratio"): "Sampling ratio",
                    }
                    label_text = (main_labels.get(field.path, field.title.replace("BetaKL", "βKL"))
                                  if self.main_only else field.title.replace("BetaKL", "βKL"))
                    if value is None and field.default is not None:
                        label_text += " (default)"
                    label = QtWidgets.QLabel(label_text, group)
                    label.setToolTip(field.description + (
                        "\nThis value is not explicit in the YAML; the schema default is shown."
                        if value is None and field.default is not None else ""))
                    if field.path == ("noise_model", "name"):
                        row_widget = QtWidgets.QWidget(group)
                        row_layout = QtWidgets.QHBoxLayout(row_widget)
                        row_layout.setContentsMargins(0, 0, 0, 0)
                        row_layout.addWidget(control, 1)
                        manage = QtWidgets.QPushButton("Manage…", row_widget)
                        manage.setToolTip("Open the standalone Noise Models workspace and return to this configuration.")
                        manage.clicked.connect(
                            lambda _checked=False: self.manageNoiseModelsRequested.emit())
                        row_layout.addWidget(manage)
                        control = row_widget
                    form.addRow(label, control)
                self.fields_layout.insertWidget(self.fields_layout.count() - 1, group)
        finally:
            self._loading = False

    def _edit(self, path, value):
        if not self._loading:
            self.fieldEdited.emit(path, value)


class TrainingConfigEditorWidget(QtWidgets.QWidget):
    """Two views over ONE application-owned configuration document.

    All text/source/dirty/revision state belongs to TrainingConfigDocument.
    QPlainTextEdit is an editable view, not a competing configuration model.
    """

    closeRequested = QtCore.Signal()
    configSaved = QtCore.Signal(object)
    configOpened = QtCore.Signal(object)
    draftCreated = QtCore.Signal(object)
    manageNoiseModelsRequested = QtCore.Signal()
    documentChanged = QtCore.Signal(object)

    def __init__(self, settings, parent=None, *, on_saved=None, initial=None, embedded=False,
                 workspace_mode=False):
        super().__init__(parent)
        self.settings = settings
        self.on_saved = on_saved
        self.workspace_mode = bool(workspace_mode)
        self.document = TrainingConfigDocument.from_text("")
        self.dataset_selection_provider = None
        self.session_validator = None  # optional host-owned effective-setup validation
        layout = QtWidgets.QVBoxLayout(self)
        intro = QtWidgets.QLabel(
            "Edit scientific parameters first, or use Raw YAML for full control. "
            "Packaged presets are read-only; saving a reusable YAML is optional.")
        intro.setVisible(not self.workspace_mode)
        layout.addWidget(intro)
        self.source_creator = TrainingConfigSourceWidget(
            settings, self, dataset_provider=lambda: (
                self.dataset_selection_provider() if self.dataset_selection_provider is not None else None))
        self.source_creator.draftReady.connect(self._catalog_draft)
        self.source_creator.setVisible(not self.workspace_mode)
        layout.addWidget(self.source_creator)
        self.selector = QtWidgets.QComboBox(self)
        self.selector.setVisible(not self.workspace_mode)
        layout.addWidget(self.selector)
        self.tabs = QtWidgets.QTabWidget(self)
        self.main = ScientificFieldsWidget(settings, self, main_only=True) if self.workspace_mode else None
        if self.main is not None:
            self.main.manageNoiseModelsRequested.connect(self.manageNoiseModelsRequested.emit)
            self.tabs.addTab(self.main, "Main parameters")
        self.guided = ScientificFieldsWidget(settings, self)
        self.guided.manageNoiseModelsRequested.connect(self.manageNoiseModelsRequested.emit)
        self.tabs.addTab(self.guided, "Advanced" if self.workspace_mode else "Experiment parameters")
        self.raw = QtWidgets.QPlainTextEdit(self)
        no_wrap = (QtWidgets.QPlainTextEdit.LineWrapMode.NoWrap
                   if hasattr(QtWidgets.QPlainTextEdit, "LineWrapMode") else QtWidgets.QPlainTextEdit.NoWrap)
        self.raw.setLineWrapMode(no_wrap)
        self.tabs.addTab(self.raw, "Raw YAML" if self.workspace_mode else "Raw YAML (all parameters)")
        layout.addWidget(self.tabs, 1)
        self.status = QtWidgets.QLabel("Select a configuration.")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        buttons = QtWidgets.QHBoxLayout()
        refresh = QtWidgets.QPushButton("Refresh")
        open_button = QtWidgets.QPushButton("Open")
        self.reload_button = QtWidgets.QPushButton("Reload guided fields")
        validate = QtWidgets.QPushButton("Validate current setup" if embedded else "Validate")
        save = QtWidgets.QPushButton("Save base YAML…")
        save_as = QtWidgets.QPushButton("Save base as…")
        close = QtWidgets.QPushButton("Close")
        close.setVisible(not embedded)
        for button in (refresh, open_button, self.reload_button, validate, save, save_as, close):
            buttons.addWidget(button)
        layout.addLayout(buttons)
        if self.workspace_mode:
            for button in (refresh, open_button, self.reload_button, validate, save, save_as, close):
                button.setVisible(False)
        refresh.clicked.connect(self.refresh)
        open_button.clicked.connect(self.open_selected)
        self.reload_button.clicked.connect(self.reload_guided)
        self.guided.fieldEdited.connect(self._edited_field)
        if self.main is not None:
            self.main.fieldEdited.connect(self._edited_field)
        self.raw.textChanged.connect(self._raw_changed)
        self.tabs.currentChanged.connect(self._tab_changed)
        validate.clicked.connect(self.validate)
        save.clicked.connect(lambda: self.save(as_new=False))
        save_as.clicked.connect(lambda: self.save(as_new=True))
        close.clicked.connect(self.closeRequested.emit)
        self.refresh(initial)
        if self.selector.count() and not self.workspace_mode:
            self.open_selected()

    @property
    def current_path(self) -> Path | None:
        return self.document.save_path

    @property
    def clean_text(self) -> str:
        """R3-compatible read-only view; document owns the saved text."""
        return self.document.saved_text or ""

    @property
    def has_unsaved_changes(self) -> bool:
        return self.document.dirty

    def _raw_changed(self):
        content = self.raw.toPlainText()
        if content != self.document.yaml_text:
            self.document.replace_text(content)
            self.documentChanged.emit(self.document)

    def refresh(self, selected=None):
        previous = selected if isinstance(selected, (str, Path)) else self.selector.currentData()
        self.selector.clear()
        for name, path in list_user_training_configs(self.settings):
            self.selector.addItem(name, str(path))
        if previous:
            for index in range(self.selector.count()):
                if self.selector.itemData(index) == str(previous):
                    self.selector.setCurrentIndex(index)
                    break

    def _confirm_discard(self):
        if not self.document.dirty or (self.document.save_path is None and not self.document.yaml_text.strip()):
            return True
        return (QtWidgets.QMessageBox.question(
            self, "Discard edits?", "Discard unsaved configuration changes?",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            QtWidgets.QMessageBox.No) == QtWidgets.QMessageBox.Yes)

    def set_document(self, document: TrainingConfigDocument, *, confirm_discard=True) -> bool:
        """Display an existing/draft document without copying its authoritative state."""
        if confirm_discard and not self._confirm_discard():
            return False
        self.document = document
        with QtCore.QSignalBlocker(self.raw):
            self.raw.setPlainText(self.document.yaml_text)
        self.refresh(self.document.save_path)
        self.status.setText(str(self.current_path) if self.current_path else
                            f"Unsaved {self.document.source_kind} configuration — Save As to create a file.")
        # Loading invalid raw YAML must leave a visible parsing error instead
        # of replacing it with a generic source-path status message.
        self.reload_guided()
        self.configOpened.emit(self.current_path)
        self.documentChanged.emit(self.document)
        return True

    def load_path(self, value, *, confirm_discard=True) -> bool:
        """Open one user-owned YAML; never modify the selected file on read."""
        try:
            candidate = TrainingConfigDocument.open(self.settings, value)
            return self.set_document(candidate, confirm_discard=confirm_discard)
        except Exception as error:
            self.status.setText(f"Open failed: {error}")
            return False

    def _catalog_draft(self, document, warnings):
        if self.set_document(document):
            message = f"New unsaved {document.source_kind} draft. Validate and preview before training."
            if warnings:
                message += " " + " ".join(warnings)
            self.status.setText(message)
            self.draftCreated.emit(document)

    def refresh_document_view(self):
        """Refresh both editor views after the document was edited elsewhere."""
        with QtCore.QSignalBlocker(self.raw):
            self.raw.setPlainText(self.document.yaml_text)
        self.reload_guided()
        self.configOpened.emit(self.current_path)
        self.documentChanged.emit(self.document)

    def load_source(self, source_ref: str, *, confirm_discard=True) -> bool:
        """Load a built-in preset/example/template as an unsaved draft."""
        try:
            candidate = TrainingConfigDocument.from_source(self.settings, source_ref)
            return self.set_document(candidate, confirm_discard=confirm_discard)
        except Exception as error:
            self.status.setText(f"Open failed: {error}")
            return False

    def open_selected(self):
        value = self.selector.currentData()
        if value:
            self.load_path(value)

    def reload_guided(self):
        try:
            self.guided.load_text(self.document.yaml_text)
            self.guided.setEnabled(True)
            if self.main is not None:
                self.main.load_text(self.document.yaml_text)
                self.main.setEnabled(True)
        except Exception as error:
            self.guided._clear()
            self.guided.task_label.setText("Guided fields unavailable until YAML syntax is corrected.")
            self.guided.setEnabled(False)
            if self.main is not None:
                self.main._clear()
                self.main.task_label.setText("Correct YAML syntax in Raw YAML to display Main parameters.")
                self.main.setEnabled(False)
            self.status.setText(f"Cannot show guided fields: {error}. Raw YAML remains editable.")

    def _tab_changed(self, index):
        if index == 0 or (self.workspace_mode and index == 1):
            self.reload_guided()

    def _edited_field(self, path, value):
        try:
            self.document.update_field(tuple(path), value)
            self.raw.setPlainText(self.document.yaml_text)
            # The document was already updated before QPlainTextEdit changed;
            # _raw_changed therefore sees identical text and emits nothing.
            self.documentChanged.emit(self.document)
            self.status.setText(f"Edited {'.'.join(path)} — validate and preview before training.")
        except Exception as error:
            self.status.setText(f"Guided edit failed: {error}. Use Raw YAML instead.")
            self.reload_guided()

    def validate(self) -> bool:
        if self.session_validator is not None:
            # In an embedded Training workspace the selected dataset may differ
            # from the base YAML. Validate the composed setup, not the base.
            return bool(self.session_validator())
        try:
            resolved = self.document.validate_for_training(self.settings)
            self.status.setText(f"Trainable {resolved.experiment.mode} configuration: "
                                f"{resolved.experiment.exp_name}")
            return True
        except Exception as error:
            self.status.setText(f"Not trainable: {type(error).__name__}: {error}")
            return False

    def save(self, *, as_new: bool) -> None:
        try:
            warnings = self.document.validate_for_save(self.settings)
        except Exception as error:
            self.status.setText(f"Cannot save invalid YAML: {type(error).__name__}: {error}")
            return
        if as_new or self.current_path is None:
            target = self.current_path
            proposal = f"{target.stem}_copy.yml" if target is not None else "new_experiment.yml"
            value, ok = QtWidgets.QInputDialog.getText(
                self, "Save training YAML as…", "Path relative to configs/training:", text=proposal)
            if not ok or not value.strip():
                return
            destination = value.strip()
            operation = lambda: self.document.save_as(self.settings, destination)
        else:
            if self.document.dirty and QtWidgets.QMessageBox.question(
                self, "Overwrite training YAML?",
                f"Save edits to {self.current_path.name}? Save As creates a separate copy.",
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                QtWidgets.QMessageBox.No) != QtWidgets.QMessageBox.Yes:
                return
            operation = lambda: self.document.save(self.settings)
        try:
            path = operation()
            # Document canonicalizes the on-disk newline after a successful save.
            if self.raw.toPlainText() != self.document.yaml_text:
                with QtCore.QSignalBlocker(self.raw):
                    self.raw.setPlainText(self.document.yaml_text)
            self.refresh(str(path))
            suffix = " (draft saved; not ready for training)" if warnings else ""
            self.status.setText(f"Saved: {path}{suffix}" +
                                (". " + "; ".join(warnings) if warnings else ""))
            self.configSaved.emit(path)
            self.documentChanged.emit(self.document)
            if self.on_saved is not None:
                self.on_saved(path)
        except Exception as error:
            self.status.setText(f"Save failed: {type(error).__name__}: {error}")


class TrainingConfigEditorDialog(QtWidgets.QDialog):
    """Small host-independent wrapper around the embeddable editor widget."""

    def __init__(self, settings, parent=None, *, on_saved=None, initial=None):
        super().__init__(parent)
        self.setWindowTitle("LISAI — Training configurations")
        self.resize(900, 750)
        layout = QtWidgets.QVBoxLayout(self)
        self.editor = TrainingConfigEditorWidget(settings, self, on_saved=on_saved, initial=initial)
        self.editor.closeRequested.connect(self.accept)
        layout.addWidget(self.editor)


def show_training_config_editor(parent, settings, *, on_saved=None, initial=None):
    dialog = TrainingConfigEditorDialog(settings, parent, on_saved=on_saved, initial=initial)
    if hasattr(dialog, "exec"):
        dialog.exec()
    else:
        dialog.exec_()
    return dialog


__all__ = [
    "ScientificFieldsWidget", "TrainingConfigEditorWidget", "TrainingConfigEditorDialog",
    "show_training_config_editor", "update_yaml_field",
]
