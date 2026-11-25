"""Reusable Dataset Library and compact session-selection controls.

Browse/select never edits training YAML or registry. Registration and
preprocessing are explicit actions in the separate Import / Prepare view.
"""
from __future__ import annotations

from qtpy import QtCore, QtWidgets

from lisai.application import (
    list_prepared_inputs, list_registered_sources, list_training_datasets,
    select_prepared_training_data, validate_prepared_training_selection,
    prepared_pair_compatibility_warnings,
)
from lisai.qt.training.preprocessing import DatasetPreparationWidget


class DatasetSelectorWidget(QtWidgets.QWidget):
    """Compact, host-embeddable current-session dataset selection."""

    browseRequested = QtCore.Signal()
    selectionChanged = QtCore.Signal(object)

    def __init__(self, settings, parent=None):
        super().__init__(parent)
        self.settings = settings
        self.selection = None
        layout = QtWidgets.QVBoxLayout(self)
        self.summary = QtWidgets.QLabel("No prepared dataset selected for this training session.", self)
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        button = QtWidgets.QPushButton("Browse datasets / choose input and GT…", self)
        button.clicked.connect(lambda *_: self.browseRequested.emit())
        layout.addWidget(button)
        layout.addStretch(1)

    @property
    def selected_dataset_name(self):
        return self.selection.dataset_name if self.selection is not None else None

    def set_selection(self, selection):
        if selection is not None:
            validate_prepared_training_selection(selection, settings=self.settings)
        self.selection = selection
        if selection is None:
            self.summary.setText("No prepared dataset selected for this training session.")
        else:
            target = f" · GT: {selection.target_key}" if selection.target_key else " · Unsupervised"
            self.summary.setText(
                f"Dataset: {selection.dataset_name} [{selection.data_type}]\n"
                f"Input: {selection.input_key}{target}\n"
                f"{selection.readiness.label} · This selection does not change saved YAML."
            )
        self.selectionChanged.emit(selection)


class DatasetLibraryWidget(QtWidgets.QWidget):
    """Browse registered sources and prepared outputs, or manage them explicitly.

    ``selectionPicked`` publishes an immutable selection. The hosting app
    decides whether and when to combine it with an effective training setup.
    """

    selectionPicked = QtCore.Signal(object)
    catalogChanged = QtCore.Signal()
    busyChanged = QtCore.Signal(bool)

    def __init__(self, settings, parent=None):
        super().__init__(parent)
        self.settings = settings
        self._busy = False
        self._selection = None
        self._inspected_dataset = None
        layout = QtWidgets.QVBoxLayout(self)
        self.views = QtWidgets.QTabWidget(self)
        layout.addWidget(self.views, 1)

        browse = QtWidgets.QWidget(self.views)
        browse_layout = QtWidgets.QVBoxLayout(browse)
        top = QtWidgets.QHBoxLayout()
        self.dataset_combo = QtWidgets.QComboBox(browse)
        self.dataset_combo.setMinimumWidth(230)
        self.refresh_button = QtWidgets.QPushButton("Refresh", browse)
        top.addWidget(QtWidgets.QLabel("Registered dataset:", browse))
        top.addWidget(self.dataset_combo, 1)
        top.addWidget(self.refresh_button)
        browse_layout.addLayout(top)

        self.sources = QtWidgets.QLabel(browse)
        self.sources.setWordWrap(True)
        browse_layout.addWidget(self.sources)
        browse_layout.addWidget(QtWidgets.QLabel("Prepared representations (double-click or select for details):", browse))
        self.table = QtWidgets.QTableWidget(0, 8, browse)
        self.table.setHorizontalHeaderLabels([
            "Type / key", "Path", "Role", "Format", "Train", "Val", "Test", "Preparation"
        ])
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setStretchLastSection(True)
        browse_layout.addWidget(self.table, 1)
        self.details = QtWidgets.QPlainTextEdit(browse)
        self.details.setReadOnly(True)
        self.details.setMaximumHeight(100)
        self.details.setPlaceholderText("Select an output to see its split status.")
        browse_layout.addWidget(self.details)

        fields = QtWidgets.QFormLayout()
        self.input_combo = QtWidgets.QComboBox(browse)
        self.target_combo = QtWidgets.QComboBox(browse)
        fields.addRow("Prepared input:", self.input_combo)
        fields.addRow("Prepared GT (optional):", self.target_combo)
        browse_layout.addLayout(fields)
        self.compatibility_warning = QtWidgets.QLabel(browse)
        self.compatibility_warning.setWordWrap(True)
        self.compatibility_warning.setVisible(False)
        browse_layout.addWidget(self.compatibility_warning)
        self.selection_status = QtWidgets.QLabel(browse)
        self.selection_status.setWordWrap(True)
        browse_layout.addWidget(self.selection_status)
        buttons = QtWidgets.QHBoxLayout()
        self.choose_button = QtWidgets.QPushButton("Use for this training session", browse)
        buttons.addStretch()
        buttons.addWidget(self.choose_button)
        browse_layout.addLayout(buttons)
        self.views.addTab(browse, "Browse prepared datasets")

        # Reuse the existing preprocessing engine/UI, but remove its legacy apply-to-YAML path.
        self.preparation = DatasetPreparationWidget(settings, self.views, management_only=True)
        self.views.addTab(self.preparation, "Import / prepare data")
        self.dataset_combo.currentIndexChanged.connect(self._refresh_dataset)
        self.refresh_button.clicked.connect(self.refresh)
        self.input_combo.currentIndexChanged.connect(self._input_changed)
        self.target_combo.currentIndexChanged.connect(self._pair_changed)
        self.choose_button.clicked.connect(self.choose)
        self.table.itemSelectionChanged.connect(self._show_row_details)
        self.preparation.catalogChanged.connect(self._catalog_changed)
        self.preparation.busyChanged.connect(self._busy_changed)
        self.preparation.usePreparedRequested.connect(self._browse_prepared_dataset)
        self.refresh()

    @property
    def dataset_name(self) -> str | None:
        return self.dataset_combo.currentData() or None

    def is_busy(self):
        return self._busy or self.preparation.is_busy()

    def show_browse(self):
        self.views.setCurrentIndex(0)

    def show_management(self, *, dataset_name=None):
        """New imports open first; explicit dataset arguments open preparation."""
        self.views.setCurrentIndex(1)
        if dataset_name:
            self.preparation.show_prepare(dataset_name)
        else:
            self.preparation.show_import()

    def _browse_prepared_dataset(self, name):
        self.refresh()
        self.show_browse()
        index = self.dataset_combo.findData(name)
        if index >= 0:
            self.dataset_combo.setCurrentIndex(index)
            self._refresh_dataset()

    def _busy_changed(self, busy):
        self._busy = bool(busy)
        self.dataset_combo.setEnabled(not busy)
        self.choose_button.setEnabled(not busy and self.input_combo.currentData() is not None)
        self.busyChanged.emit(bool(busy))

    def _catalog_changed(self):
        self.refresh()
        self.catalogChanged.emit()

    def refresh(self):
        previous = self.dataset_name
        with QtCore.QSignalBlocker(self.dataset_combo):
            self.dataset_combo.clear()
            for entry in list_training_datasets(self.settings):
                self.dataset_combo.addItem(entry.name, entry.name)
            if previous:
                index = self.dataset_combo.findData(previous)
                if index >= 0:
                    self.dataset_combo.setCurrentIndex(index)
        self._refresh_dataset()

    def _refresh_dataset(self, *_):
        dataset = self.dataset_name
        same_dataset = dataset == self._inspected_dataset
        selected_input = self.input_combo.currentData() if same_dataset else None
        selected_target = self.target_combo.currentData() if same_dataset else None
        self._inspected_dataset = dataset
        self.table.setRowCount(0)
        self.details.clear()
        self.sources.clear()
        self._options = {}
        if dataset:
            try:
                registered = list_registered_sources(self.settings, dataset)
                self.sources.setText(
                    "Original sources (not prepared): " + (", ".join(
                        f"{item.data_type}: {item.n_files} TIFFs ({item.data_format})"
                        for item in registered) or "None declared")
                )
                options = list_prepared_inputs(self.settings, dataset)
            except (ValueError, FileNotFoundError, OSError) as exc:
                self.selection_status.setText(f"Cannot inspect dataset: {exc}")
                options = ()
            for opt in options:
                key = (opt.data_type, opt.output_key)
                self._options[key] = opt
                row = self.table.rowCount()
                self.table.insertRow(row)
                labels = (f"{opt.data_type} / {opt.output_key}", opt.output_path or "(root)",
                          opt.role, opt.data_format, str(opt.train_count), str(opt.val_count),
                          str(opt.test_count), opt.readiness.label)
                for col, label in enumerate(labels):
                    item = QtWidgets.QTableWidgetItem(label)
                    item.setToolTip("\n".join(opt.warnings) or "Train and validation TIFF files found")
                    self.table.setItem(row, col, item)
                self.table.item(row, 0).setData(QtCore.Qt.UserRole, key)
        else:
            self.sources.setText("No registered datasets. Use Import / prepare data to add one.")
        with QtCore.QSignalBlocker(self.input_combo), QtCore.QSignalBlocker(self.target_combo):
            self.input_combo.clear()
            self.target_combo.clear()
            self.target_combo.addItem("None — unsupervised", None)
            for key, opt in self._options.items():
                if not opt.ready_for_training:
                    continue
                label = f"{opt.data_type} / {opt.output_key} ({opt.readiness.label})"
                if opt.role == "inp":
                    self.input_combo.addItem(label, key)
                if opt.role == "gt":
                    self.target_combo.addItem(label, key)
            for combo, wanted in ((self.input_combo, selected_input),
                                  (self.target_combo, selected_target)):
                idx = combo.findData(wanted)
                if idx >= 0:
                    combo.setCurrentIndex(idx)
        self._input_changed()

    def _input_changed(self, *_):
        input_key = self.input_combo.currentData()
        # Only targets from the same data type may be paired.
        for index in range(self.target_combo.count()):
            target = self.target_combo.itemData(index)
            enabled = target is None or (input_key is not None and target[0] == input_key[0])
            model = self.target_combo.model()
            item = model.item(index) if hasattr(model, "item") else None
            if item is not None:
                item.setEnabled(enabled)
        target = self.target_combo.currentData()
        if target is not None and (input_key is None or target[0] != input_key[0]):
            self.target_combo.setCurrentIndex(0)
        self.choose_button.setEnabled(not self.is_busy() and input_key is not None)
        self.selection_status.setText("Choose a preprocessed input, optionally a matching GT.")
        self._pair_changed()

    def _pair_changed(self, *_):
        source = self.input_combo.currentData()
        target = self.target_combo.currentData()
        warnings = ()
        if source is not None and target is not None and source[0] == target[0]:
            inp_opt = self._options.get(source)
            gt_opt = self._options.get(target)
            if inp_opt is not None and gt_opt is not None:
                warnings = prepared_pair_compatibility_warnings(inp_opt, gt_opt)
        self.compatibility_warning.setText("\n".join(f"Warning: {w}" for w in warnings))
        self.compatibility_warning.setVisible(bool(warnings))

    def _show_row_details(self):
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return
        key = self.table.item(rows[0].row(), 0).data(QtCore.Qt.UserRole)
        opt = self._options.get(key)
        if opt is not None:
            self.details.setPlainText(
                f"{opt.data_type}/{opt.output_key} · {opt.readiness.label}\n"
                + ("\n".join(opt.warnings) or "Train and validation TIFFs found.")
            )

    def choose(self):
        source = self.input_combo.currentData()
        target = self.target_combo.currentData()
        if source is None or self.is_busy():
            return
        try:
            if target is not None and source[0] != target[0]:
                raise ValueError("GT must come from the same data type as the input.")
            selection = select_prepared_training_data(
                self.settings, self.dataset_name, data_type=source[0],
                input_key=source[1], target_key=target[1] if target else None,
            )
        except Exception as exc:
            self.selection_status.setText(f"Cannot select prepared data: {exc}")
            return
        self._selection = selection
        self.selection_status.setText(
            f"Selected {selection.dataset_name} · {source[1]}"
            + (f" → {target[1]}" if target else " (unsupervised)")
            + ". No training YAML was changed."
            + (" See compatibility warning above." if any(
                "compatibility" in message.lower() for message in selection.warnings) else "")
        )
        self.selectionPicked.emit(selection)


__all__ = ["DatasetLibraryWidget", "DatasetSelectorWidget"]
