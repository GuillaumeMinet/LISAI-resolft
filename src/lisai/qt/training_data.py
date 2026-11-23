"""Reusable registered-dataset selection and benchmark preparation controls.

No training configuration is created here. A dataset candidate is never written
into a loaded YAML without an explicit review/Apply action.
"""
from __future__ import annotations

from qtpy import QtCore, QtWidgets

from lisai.application.datasets import (
    apply_dataset_change, list_training_datasets, preview_dataset_change,
)


class TrainingDataWidget(QtWidgets.QWidget):
    """Reusable Data section, valid for HDN, CARE and upsampling workflows."""

    datasetSelected = QtCore.Signal(str)
    documentUpdated = QtCore.Signal()

    def __init__(self, settings, recordings=(), parent=None):
        super().__init__(parent)
        self.settings = settings
        # `recordings` remains accepted for older embedders; benchmark data is
        # now registered via DatasetPreparationWidget, never via legacy import.
        self.document = None
        main = QtWidgets.QVBoxLayout(self)
        explanation = QtWidgets.QLabel(
            "Browse registered datasets or prepare benchmark data. "
            "Train and Restore uses separate unregistered quick snapshots.")
        explanation.setWordWrap(True)
        main.addWidget(explanation)
        self.pages = QtWidgets.QTabWidget(self)
        main.addWidget(self.pages, 1)
        self._build_existing()
        from lisai.qt.training.preprocessing import DatasetPreparationWidget
        self.preparation = DatasetPreparationWidget(settings, self.pages)
        self.preparation.documentUpdated.connect(self.documentUpdated.emit)
        self.preparation.catalogChanged.connect(self.refresh)
        self.pages.insertTab(1, self.preparation, "Benchmark preparation")
        self.status = QtWidgets.QLabel(self)
        self.status.setWordWrap(True)
        main.addWidget(self.status)
        self.refresh()

    def _build_existing(self):
        page = QtWidgets.QWidget(self)
        layout = QtWidgets.QVBoxLayout(page)
        row = QtWidgets.QHBoxLayout()
        self.dataset_combo = QtWidgets.QComboBox(page)
        self.refresh_button = QtWidgets.QPushButton("Refresh", page)
        row.addWidget(self.dataset_combo, 1)
        row.addWidget(self.refresh_button)
        layout.addLayout(row)
        self.data_type_combo = QtWidgets.QComboBox(page)
        form = QtWidgets.QFormLayout()
        form.addRow("Data type:", self.data_type_combo)
        layout.addLayout(form)
        self.details = QtWidgets.QLabel(page)
        self.details.setWordWrap(True)
        layout.addWidget(self.details)
        self.effective = QtWidgets.QLabel(page)
        self.effective.setWordWrap(True)
        layout.addWidget(self.effective)
        self.apply_button = QtWidgets.QPushButton("Apply selected dataset to configuration…", page)
        layout.addWidget(self.apply_button)
        layout.addStretch(1)
        self.pages.addTab(page, "Existing datasets")
        self.refresh_button.clicked.connect(self.refresh)
        self.dataset_combo.currentIndexChanged.connect(self._select_entry)
        self.data_type_combo.currentIndexChanged.connect(self._candidate_changed)
        self.apply_button.clicked.connect(self.apply_to_document)

    @property
    def selected_dataset_name(self) -> str | None:
        return self.dataset_combo.currentData() or None

    @property
    def selected_data_type(self) -> str | None:
        return self.data_type_combo.currentData() or None

    def set_document(self, document):
        self.document = document
        effective = document.read_field(("data", "dataset_name")) if document.yaml_text.strip() else None
        if effective:
            index = self.dataset_combo.findData(str(effective))
            if index >= 0:
                self.dataset_combo.setCurrentIndex(index)
        self.effective.setText(
            f"Configuration dataset: {effective or '(not defined)'}"
            " — selection is not applied automatically."
        )
        self.apply_button.setEnabled(document is not None)

    def refresh(self):
        previous = self.selected_dataset_name
        self.entries = {entry.name: entry for entry in list_training_datasets(self.settings)}
        with QtCore.QSignalBlocker(self.dataset_combo):
            self.dataset_combo.clear()
            for item in self.entries.values():
                self.dataset_combo.addItem(item.name, item.name)
            index = self.dataset_combo.findData(previous)
            if index >= 0:
                self.dataset_combo.setCurrentIndex(index)
        self._select_entry()

    def _select_entry(self, *_):
        entry = self.entries.get(self.selected_dataset_name)
        with QtCore.QSignalBlocker(self.data_type_combo):
            self.data_type_combo.clear()
            if entry is not None:
                for name in entry.data_types:
                    self.data_type_combo.addItem(name, name)
        if entry is None:
            self.details.setText("No training datasets registered.")
        else:
            self.details.setText(
                f"Format: {entry.data_format or 'unspecified'} · "
                f"Data types: {', '.join(entry.data_types) or 'unspecified'} · "
                f"Roles: {', '.join(entry.available_roles) or 'unspecified'}\n"
                f"{entry.description or ''}")
        self._candidate_changed()

    def _candidate_changed(self, *_):
        if self.selected_dataset_name:
            self.datasetSelected.emit(self.selected_dataset_name)

    def apply_to_document(self):
        if self.document is None or not self.selected_dataset_name:
            self.status.setText("Open or create a training configuration first.")
            return
        try:
            preview = preview_dataset_change(
                self.document, self.settings, self.selected_dataset_name,
                data_type=self.selected_data_type,
            )
            changes = "\n".join(f"{'.'.join(path)}: {old!r} → {new!r}"
                                for path, old, new in preview.changes)
            warning = "\n".join(preview.warnings)
            if not preview.changes:
                self.status.setText("The configuration already uses these dataset fields.")
                return
            reply = QtWidgets.QMessageBox.question(
                self, "Apply dataset to YAML?",
                f"Only the following fields will change:\n{changes}\n\n{warning}\n\nApply?",
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                QtWidgets.QMessageBox.No,
            )
            if reply != QtWidgets.QMessageBox.Yes:
                return
            apply_dataset_change(self.document, preview)
            self.set_document(self.document)
            self.documentUpdated.emit()
            self.status.setText("Dataset fields updated in the unsaved configuration. Validate and save.")
        except Exception as exc:
            self.status.setText(f"Cannot apply dataset: {type(exc).__name__}: {exc}")



__all__ = ["TrainingDataWidget"]
