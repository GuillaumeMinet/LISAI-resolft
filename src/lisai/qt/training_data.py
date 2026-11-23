"""Session-owned dataset selection and reusable Dataset Library entry point.

Selection does not edit a training YAML or create a registry entry. UX-5 will
combine this explicit data selection with a base config at launch time.
"""
from __future__ import annotations

from qtpy import QtCore, QtWidgets

from lisai.qt.dataset_library import DatasetLibraryWidget, DatasetSelectorWidget


class TrainingDataWidget(QtWidgets.QWidget):
    """Embeddable Data section for managed benchmark training."""

    datasetSelected = QtCore.Signal(str)
    selectionChanged = QtCore.Signal(object)
    documentUpdated = QtCore.Signal()  # legacy signal; no YAML mutation in UX-4

    def __init__(self, settings, recordings=(), parent=None):
        super().__init__(parent)
        self.settings = settings
        self.recordings = tuple(recordings)  # legacy constructor compatibility
        self.document = None
        layout = QtWidgets.QVBoxLayout(self)
        hint = QtWidgets.QLabel(
            "Choose prepared data for this training session, or inspect and manage "
            "registered datasets in the Dataset Library. Saved training YAML is not changed.", self)
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self.pages = QtWidgets.QTabWidget(self)
        layout.addWidget(self.pages, 1)
        self.selector = DatasetSelectorWidget(settings, self.pages)
        self.pages.addTab(self.selector, "Choose dataset")
        self.library = DatasetLibraryWidget(settings, self.pages)
        self.pages.addTab(self.library, "Dataset Library")
        self.preparation = self.library.preparation  # reusable management worker/lifecycle
        self.status = QtWidgets.QLabel(self)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.selector.browseRequested.connect(self.open_library)
        self.selector.selectionChanged.connect(self._selection_changed)
        self.library.selectionPicked.connect(self._use_selection)

    @property
    def selected_dataset_name(self):
        return self.selector.selected_dataset_name

    @property
    def selection(self):
        return self.selector.selection

    def set_document(self, document):
        """Legacy host compatibility; dataset selection never edits the document."""
        self.document = document

    def refresh(self):
        self.library.refresh()

    def open_library(self):
        self.library.show_browse()
        self.pages.setCurrentWidget(self.library)

    def _use_selection(self, selection):
        try:
            self.selector.set_selection(selection)
        except (RuntimeError, ValueError) as exc:
            self.status.setText(f"Dataset changed during inspection: {exc}")
            return
        self.pages.setCurrentWidget(self.selector)
        self.status.setText(
            "Prepared dataset selected. The current saved-YAML training launcher "
            "will use the YAML dataset until the UX-5 session launch is available."
        )

    def _selection_changed(self, selection):
        self.selectionChanged.emit(selection)
        if selection is not None:
            self.datasetSelected.emit(selection.dataset_name)


__all__ = ["TrainingDataWidget"]
