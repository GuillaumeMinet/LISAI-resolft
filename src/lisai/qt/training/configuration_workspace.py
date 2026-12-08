"""Reusable overview-style training configuration browser and working editor.

This widget is not a training launcher and has no host/ImProcess dependencies.
Saved files and packaged sources are *starting points*: editing happens through
one TrainingConfigDocument, and Save As is always optional.
"""
from __future__ import annotations

from pathlib import Path

from qtpy import QtCore, QtWidgets

from lisai.application import (
    TrainingConfigDocument, create_document_from_source, list_config_sources,
    open_existing_document,
)
from lisai.application.schema_editor import TASK_LABELS
from lisai.qt.config_editor import TrainingConfigEditorWidget


_KINDS = (("Saved", "local"), ("Presets", "preset"),
          ("Examples", "example"), ("Templates", "template"))


class TrainingConfigurationWorkspace(QtWidgets.QWidget):
    """Two-pane source browser and Main/Advanced/Raw editor, one working copy.

    Instantiate separately per training workflow. The host owns its data
    selection, validation, submission and optional after-training behavior.
    ``documentChanged`` exposes the existing application-owned document to
    update an overview; it does not duplicate or serialize that state.
    """

    documentChanged = QtCore.Signal(object)
    sourceChanged = QtCore.Signal(object)
    manageNoiseModelsRequested = QtCore.Signal()
    configSaved = QtCore.Signal(object)

    def __init__(self, settings, parent=None, *, document=None,
                 dataset_provider=None, experiment_provider=None):
        super().__init__(parent)
        self.settings = settings
        self.dataset_provider = dataset_provider
        self.experiment_provider = experiment_provider
        self._kind = "local"
        self._source_key: tuple[str, str] | None = None
        self._baseline_text = ""
        self._entries = []
        self._source_buttons = {}

        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        self.editor_page = QtWidgets.QWidget(self)
        root.addWidget(self.editor_page, 1)
        wrapper = QtWidgets.QVBoxLayout(self.editor_page)
        wrapper.setContentsMargins(0, 0, 0, 0)
        self.splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal, self.editor_page)
        self.splitter.setChildrenCollapsible(False)
        wrapper.addWidget(self.splitter, 1)

        browser = QtWidgets.QGroupBox("Configuration browser", self.splitter)
        browser.setMinimumWidth(210)
        browser.setMaximumWidth(360)
        self.browser = browser
        controls = QtWidgets.QVBoxLayout(browser)
        subtitle = QtWidgets.QLabel("Choose a starting point", browser)
        subtitle.setStyleSheet("color: palette(mid);")
        controls.addWidget(subtitle)
        source_row = QtWidgets.QHBoxLayout()
        source_row.setSpacing(2)
        self.kind_group = QtWidgets.QButtonGroup(self)
        self.kind_group.setExclusive(True)
        for label, kind in _KINDS:
            button = QtWidgets.QToolButton(browser)
            button.setText(label)
            button.setCheckable(True)
            button.setToolTip(f"Browse {label.lower()} training configurations")
            button.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
            self.kind_group.addButton(button)
            self._source_buttons[kind] = button
            source_row.addWidget(button)
            button.clicked.connect(lambda checked=False, k=kind: self.set_source_kind(k))
        self._source_buttons["local"].setChecked(True)
        controls.addLayout(source_row)
        controls.addWidget(QtWidgets.QLabel("Filter by task", browser))
        self.task_filter = QtWidgets.QComboBox(browser)
        self.task_filter.addItem("All tasks", "all")
        self.task_filter.addItem("Denoising", "denoising")
        self.task_filter.addItem("Upsampling", "upsamp")
        for name, label in TASK_LABELS.items():
            if name != "custom":
                self.task_filter.addItem(label, name)
        controls.addWidget(self.task_filter)
        self.source_caption = QtWidgets.QLabel("Saved configurations", browser)
        font = self.source_caption.font()
        font.setBold(True)
        self.source_caption.setFont(font)
        controls.addWidget(self.source_caption)
        self.source_list = QtWidgets.QListWidget(browser)
        self.source_list.setMinimumHeight(260)
        self.source_list.setAlternatingRowColors(True)
        self.source_list.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.source_list.setToolTip("Click an entry to open a working copy; it does not modify the source.")
        controls.addWidget(self.source_list, 1)
        self.browser_hint = QtWidgets.QLabel(
            "Presets and templates create unsaved working copies. "
            "Choose another source without changing the saved YAML.", browser)
        self.browser_hint.setWordWrap(True)
        controls.addWidget(self.browser_hint)
        self.refresh_button = QtWidgets.QPushButton("Refresh sources", browser)
        controls.addWidget(self.refresh_button)
        self.splitter.addWidget(browser)

        right = QtWidgets.QWidget(self.splitter)
        self.editor_panel = right
        right_layout = QtWidgets.QVBoxLayout(right)
        right_layout.setContentsMargins(4, 0, 0, 0)
        head = QtWidgets.QHBoxLayout()
        source_info = QtWidgets.QVBoxLayout()
        self.title_label = QtWidgets.QLabel("No configuration selected", right)
        bold = self.title_label.font()
        bold.setBold(True)
        self.title_label.setFont(bold)
        source_info.addWidget(self.title_label)
        self.source_label = QtWidgets.QLabel("Choose a saved configuration or create a draft.", right)
        self.source_label.setWordWrap(True)
        source_info.addWidget(self.source_label)
        head.addLayout(source_info, 1)
        self.dirty_label = QtWidgets.QLabel("", right)
        head.addWidget(self.dirty_label)
        right_layout.addLayout(head)
        self.editor = TrainingConfigEditorWidget(
            settings, right, embedded=True, workspace_mode=True)
        right_layout.addWidget(self.editor, 1)
        footer = QtWidgets.QHBoxLayout()
        self.footnote = QtWidgets.QLabel("Changes belong to this training session.", right)
        self.footnote.setWordWrap(True)
        footer.addWidget(self.footnote, 1)
        self.reset_button = QtWidgets.QPushButton("Reset", right)
        self.save_as_button = QtWidgets.QPushButton("Save as…", right)
        footer.addWidget(self.reset_button)
        footer.addWidget(self.save_as_button)
        right_layout.addLayout(footer)
        self.splitter.addWidget(right)
        self.splitter.setSizes([245, 690])
        self.splitter.setStretchFactor(0, 0)
        self.splitter.setStretchFactor(1, 1)
        tools_row = QtWidgets.QHBoxLayout()
        self.tools_button = QtWidgets.QPushButton("Tools · Noise Models…", self.editor_page)
        tools_row.addWidget(self.tools_button)
        tools_row.addWidget(QtWidgets.QLabel("No user configuration is overwritten by training.", self.editor_page), 1)
        wrapper.addLayout(tools_row)
        self.tools_button.clicked.connect(self.open_noise_models)

        self.editor.manageNoiseModelsRequested.connect(self.open_noise_models)
        self.task_filter.currentIndexChanged.connect(self.refresh_sources)
        self.source_list.itemClicked.connect(self._item_selected)
        self.source_list.itemActivated.connect(self._item_selected)
        self.refresh_button.clicked.connect(self.refresh_sources)
        self.editor.documentChanged.connect(self._document_changed)
        self.editor.configSaved.connect(self._saved)
        self.reset_button.clicked.connect(self.reset_source)
        self.save_as_button.clicked.connect(lambda: self.editor.save(as_new=True))

        # A new workspace starts empty instead of silently choosing a random
        # user's YAML. Hosts may pass an independent workflow document.
        if document is not None:
            self.set_document(document, confirm_discard=False)
        else:
            self._document_changed(self.editor.document)
        self.refresh_sources()

    @property
    def document(self) -> TrainingConfigDocument:
        return self.editor.document

    @property
    def has_unsaved_changes(self) -> bool:
        return bool(self.document.yaml_text.strip()) and self.document.dirty

    def save_as(self) -> bool:
        """Offer Save As using the existing editor; return whether edits are saved."""
        self.editor.save(as_new=True)
        return not self.has_unsaved_changes

    def refresh_noise_models(self):
        """Refresh guided choices without replacing the working YAML."""
        self.editor.reload_guided()

    def noise_model_needs_normalization(self) -> bool:
        try:
            return (self.document.read_field(("experiment", "task", "name")) == "denoising_hdn"
                    and self.document.read_field(("normalization", "load_from_noise_model")) is not True)
        except (ValueError, TypeError):
            return False

    def set_source_kind(self, kind: str) -> None:
        if kind not in {name for _, name in _KINDS}:
            raise ValueError(f"Unknown configuration source kind: {kind}")
        self._kind = kind
        self._source_buttons[kind].setChecked(True)
        self.refresh_sources()

    def _task_matches(self, entry) -> bool:
        task = self.task_filter.currentData()
        if task == "all":
            return True
        name = entry.task or ""
        if task == "denoising":
            return name.startswith("denoising_")
        if task == "upsamp":
            return name.startswith("upsamp_")
        return name == task

    def refresh_sources(self, *_):
        self._entries = [e for e in list_config_sources(self.settings, kind=self._kind)
                         if self._task_matches(e)]
        self.source_caption.setText(dict((k, n) for n, k in _KINDS)[self._kind] + " configurations")
        with QtCore.QSignalBlocker(self.source_list):
            self.source_list.clear()
            selected = -1
            for i, entry in enumerate(self._entries):
                # The path is already a readable, unique configuration label.
                # Repeating a display name above it wastes vertical space.
                item = QtWidgets.QListWidgetItem(entry.relative_path)
                item.setData(QtCore.Qt.UserRole, (entry.kind, entry.relative_path))
                item.setToolTip(entry.description or entry.relative_path)
                item.setSizeHint(QtCore.QSize(200, 30))
                self.source_list.addItem(item)
                if self._source_key == (entry.kind, entry.relative_path):
                    selected = i
            if selected >= 0:
                self.source_list.setCurrentRow(selected)
        self.browser_hint.setText(
            ("Choose an existing YAML to edit a working copy; the file is not modified until explicitly saved."
             if self._kind == "local" else
             "Choosing a packaged source creates an unsaved working copy. Complete placeholders before training."))

    def _selected_dataset_name(self) -> str | None:
        value = self.dataset_provider() if self.dataset_provider is not None else None
        if value is None:
            return None
        if isinstance(value, str):
            return value or None
        return getattr(value, "dataset_name", None) or getattr(value, "name", None)

    def _item_selected(self, item):
        index = self.source_list.row(item)
        if index < 0 or index >= len(self._entries):
            return
        entry = self._entries[index]
        key = (entry.kind, entry.relative_path)
        if key == self._source_key:
            return
        try:
            if entry.kind == "local":
                document = open_existing_document(self.settings, entry.path)
                warnings = []
            else:
                experiment = (self.experiment_provider() if self.experiment_provider is not None
                              else f"{Path(entry.relative_path).stem}_run")
                document, warnings = create_document_from_source(
                    self.settings, entry.relative_path,
                    dataset_selection=self._selected_dataset_name(),
                    experiment_name=experiment or None)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Cannot open configuration", str(exc))
            self.refresh_sources()
            return
        if not self.set_document(document, confirm_discard=True):
            self.refresh_sources()
            return
        self._source_key = key
        self._baseline_text = document.yaml_text
        self.refresh_sources()
        if warnings:
            self.editor.status.setText(" ".join(warnings))
        self.sourceChanged.emit(document)

    def _confirm_replace(self) -> bool:
        if not self.document.yaml_text.strip() or self.document.yaml_text == self._baseline_text:
            return True
        return (QtWidgets.QMessageBox.question(
            self, "Replace working configuration?",
            "Discard unsaved changes to this working configuration? "
            "The saved source will not be modified.",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            QtWidgets.QMessageBox.No) == QtWidgets.QMessageBox.Yes)

    def set_document(self, document: TrainingConfigDocument, *, confirm_discard=True) -> bool:
        if not isinstance(document, TrainingConfigDocument):
            raise TypeError("document must be TrainingConfigDocument")
        if confirm_discard and not self._confirm_replace():
            return False
        self._source_key = None
        if document.save_path is not None:
            self._kind = "local"
            self._source_buttons["local"].setChecked(True)
            try:
                reference = document.save_path.resolve().relative_to(
                    Path(self.settings.TRAINING_CONFIG_DIR).resolve()).as_posix()
                self._source_key = ("local", reference)
            except ValueError:
                pass
        elif document.source_kind in {"preset", "example", "template"} and document.source_ref:
            self._kind = document.source_kind
            self._source_buttons[self._kind].setChecked(True)
            self._source_key = (document.source_kind, document.source_ref)
        self._baseline_text = (document.saved_text if document.save_path is not None
                               and document.saved_text is not None else document.yaml_text)
        if not self.editor.set_document(document, confirm_discard=False):
            return False
        self._document_changed(document)
        self.refresh_sources()
        return True

    def _document_changed(self, document):
        title = "Working configuration"
        if not document.yaml_text.strip():
            self.title_label.setText("Choose a configuration")
            self.source_label.setText("Browse saved configurations or choose a preset, example or template.")
            self.dirty_label.clear()
            self.reset_button.setEnabled(False)
            self.save_as_button.setEnabled(False)
            self.documentChanged.emit(document)
            return
        self.save_as_button.setEnabled(True)
        if document.source_ref:
            title = Path(document.source_ref).stem.replace("_", " ")
        elif document.save_path:
            title = document.save_path.stem.replace("_", " ")
        self.title_label.setText(title)
        self.source_label.setText(
            f"Source: {document.source_ref or 'New working copy'} · "
            f"{'Modified working copy' if document.yaml_text != self._baseline_text else 'Session working copy'}")
        self.dirty_label.setText("Edited" if document.yaml_text != self._baseline_text else "Loaded")
        self.reset_button.setEnabled(bool(self._baseline_text))
        self.documentChanged.emit(document)

    def _saved(self, path):
        # The newly saved user YAML is now the reset baseline. Save As does not
        # rewrite the packaged or previously selected source.
        self._baseline_text = self.document.yaml_text
        self._source_key = None
        self._document_changed(self.document)
        self.configSaved.emit(path)
        self.refresh_sources()

    def reset_source(self):
        if not self._baseline_text:
            return
        if not self._confirm_replace():
            return
        document = self.document
        # Retain the original source reference, but return to the exact working
        # copy created from that source. Only an explicit Save As writes files.
        doc = TrainingConfigDocument(
            self._baseline_text, source_kind=document.source_kind,
            source_ref=document.source_ref,
            save_path=document.save_path, saved_text=document.saved_text,
            saved_revision=document.saved_revision,
        )
        self.editor.set_document(doc, confirm_discard=False)

    def open_noise_models(self):
        """Ask the owning host to open the shared Noise Models workspace."""
        self.manageNoiseModelsRequested.emit()

    def use_noise_model(self, name: str, *, enable_normalization: bool = False) -> bool:
        """Update only this workflow's working copy; the host owns navigation."""
        try:
            if self.document.read_field(("experiment", "task", "name")) != "denoising_hdn":
                raise ValueError("Select an HDN configuration before choosing a noise model.")
            self.document.update_field(("noise_model", "name"), name)
            if enable_normalization:
                self.document.update_field(("normalization", "load_from_noise_model"), True)
            self.editor.refresh_document_view()
            self.editor.status.setText(f"Selected noise model {name!r}.")
            return True
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Cannot select noise model", str(exc))
            return False


__all__ = ["TrainingConfigurationWorkspace"]
