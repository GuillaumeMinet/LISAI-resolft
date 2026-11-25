"""Host-neutral existing noise-model browser; does not load or fit models."""
from __future__ import annotations

import json
from pathlib import Path

from qtpy import QtCore, QtGui, QtWidgets

from lisai.application.noise_models import list_noise_model_entries


# Kept independent of the standalone app: this widget is also embedded by
# the ImProcess plugin, which may supply a different Qt application theme.


class NoiseModelsPanel(QtWidgets.QWidget):
    """Browse actual workspace models, with optional context-sensitive selection.

    ``show_back`` and ``selection_enabled`` preserve the compatibility widget
    while allowing this pane to be embedded in the shared Noise Models tab.
    """

    modelSelected = QtCore.Signal(str)
    backRequested = QtCore.Signal()

    def __init__(self, settings, parent=None, *, show_back=True, selection_enabled=True):
        super().__init__(parent)
        self.settings = settings
        self._selection_enabled = bool(selection_enabled)
        main = QtWidgets.QVBoxLayout(self)
        header = QtWidgets.QHBoxLayout()
        self.back_button = QtWidgets.QPushButton("← Back to training", self)
        self.back_button.setVisible(show_back)
        self.back_button.clicked.connect(self.backRequested.emit)
        header.addWidget(self.back_button)
        heading = QtWidgets.QLabel("Existing noise models", self)
        font = heading.font()
        font.setBold(True)
        heading.setFont(font)
        header.addWidget(heading)
        header.addStretch(1)
        self.refresh_button = QtWidgets.QPushButton("Refresh", self)
        self.refresh_button.clicked.connect(self.refresh)
        header.addWidget(self.refresh_button)
        main.addLayout(header)
        explanation = QtWidgets.QLabel(
            "Files available means only that expected files exist; it does not verify "
            "whether calibration matches your microscope or acquisition.", self)
        explanation.setWordWrap(True)
        main.addWidget(explanation)
        columns = QtWidgets.QSplitter(QtCore.Qt.Horizontal, self)
        columns.setChildrenCollapsible(False)
        self.list = QtWidgets.QListWidget(columns)
        self.list.setMinimumWidth(190)
        columns.addWidget(self.list)
        right = QtWidgets.QWidget(columns)
        right_layout = QtWidgets.QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        # Vertically resize the *whole* diagnostics area against model info,
        # without introducing a divider between the two graphs themselves.
        self.details_splitter = QtWidgets.QSplitter(QtCore.Qt.Vertical, right)
        self.details_splitter.setChildrenCollapsible(False)
        self.details = QtWidgets.QPlainTextEdit(self.details_splitter)
        self.details.setReadOnly(True)
        self.details.setPlaceholderText("Select a noise model to inspect its files.")
        self.details.setMinimumHeight(75)
        self.details_splitter.addWidget(self.details)
        from lisai.qt.noise_models.diagnostics import NoiseDiagnosticsViewer
        self.plot_preview = NoiseDiagnosticsViewer(self.details_splitter)
        self.details_splitter.addWidget(self.plot_preview)
        self.details_splitter.setStretchFactor(0, 1)
        self.details_splitter.setStretchFactor(1, 3)
        self.details_splitter.setSizes([140, 460])
        right_layout.addWidget(self.details_splitter, 1)
        columns.addWidget(right)
        columns.setSizes([300, 650])
        main.addWidget(columns, 1)
        self.use_button = QtWidgets.QPushButton("Use selected model in HDN configuration", self)
        self.use_button.clicked.connect(self._use)
        main.addWidget(self.use_button)
        self.list.currentItemChanged.connect(self._show_details)
        self.entries = {}
        self.set_selection_enabled(selection_enabled)
        self.refresh()

    def set_selection_enabled(self, enabled: bool) -> None:
        self._selection_enabled = bool(enabled)
        self.use_button.setVisible(self._selection_enabled)
        self._show_details()

    def set_settings(self, settings) -> None:
        self.settings = settings
        self.refresh()

    def refresh(self):
        selected = self.list.currentItem()
        previous = selected.data(QtCore.Qt.UserRole) if selected is not None else None
        self.entries = {entry.name: entry for entry in list_noise_model_entries(self.settings)}
        with QtCore.QSignalBlocker(self.list):
            self.list.clear()
            for name, entry in self.entries.items():
                status = "Files available" if entry.usable else "Missing files"
                item = QtWidgets.QListWidgetItem(f"{name}  ·  {status}", self.list)
                item.setData(QtCore.Qt.UserRole, name)
            if self.list.count():
                index = next((i for i in range(self.list.count())
                              if self.list.item(i).data(QtCore.Qt.UserRole) == previous), 0)
                self.list.setCurrentRow(index)
        self._show_details()

    @property
    def selected_name(self) -> str | None:
        item = self.list.currentItem()
        return item.data(QtCore.Qt.UserRole) if item is not None else None

    def _show_details(self, *_):
        entry = self.entries.get(self.selected_name)
        if entry is None:
            self.details.setPlainText("No noise-model directories were found in this workspace.")
            self.plot_preview.set_model_directory(None)
            self.use_button.setEnabled(False)
            return
        metadata = entry.directory / "calibration.json"
        metadata_text = "Legacy model: no calibration.json (not required)."
        if metadata.is_file():
            try:
                obj = json.loads(metadata.read_text(encoding="utf-8"))
                if isinstance(obj, dict):
                    version = obj.get("schema_version", "not specified")
                    metadata_text = f"Calibration metadata: schema {version}\n" + json.dumps(
                        obj, indent=2, ensure_ascii=False)
                else:
                    metadata_text = "Calibration metadata is not a JSON object."
            except (OSError, UnicodeError, ValueError) as exc:
                metadata_text = f"Calibration metadata unreadable: {exc} (GMM files are unaffected)"
        self.details.setPlainText(
            f"Name: {entry.name}\nFolder: {entry.directory}\n\n"
            f"GMM model: {entry.model_path}\n  {'found' if entry.model_present else 'MISSING'}\n\n"
            f"Normalization: {entry.normalization_path}\n  "
            f"{'found' if entry.normalization_present else 'MISSING'}\n\n"
            f"File check: {'complete' if entry.usable else 'missing required files'}\n\n"
            f"{metadata_text}")
        self.plot_preview.set_model_directory(entry.directory)
        self.use_button.setEnabled(self._selection_enabled and entry.usable)

    def _use(self):
        entry = self.entries.get(self.selected_name)
        if self._selection_enabled and entry is not None and entry.usable:
            self.modelSelected.emit(entry.name)


__all__ = ["NoiseModelsPanel"]
