"""Reusable noise-model workspace and compact-section creation base.

The NM-2 creation subclass implements TIFF loading and histogram generation;
GMM fitting and model publication remain separately staged for NM-3.
"""
from __future__ import annotations

import json

from qtpy import QtCore, QtWidgets

from lisai.application.noise_calibration import (
    create_legacy_metadata, legacy_metadata_preview,
)

from lisai.qt.noise_models_panel import NoiseModelsPanel
from lisai.qt.training.compact_section import CompactSection


class NoiseModelCreationShell(QtWidgets.QWidget):
    """Three exclusive compact sections and a truthful step-specific viewer."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._step = 0
        layout = QtWidgets.QHBoxLayout(self)
        self.splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal, self)
        self.splitter.setChildrenCollapsible(False)
        layout.addWidget(self.splitter, 1)
        left_scroll = QtWidgets.QScrollArea(self.splitter)
        left_scroll.setWidgetResizable(True)
        left_scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        left_scroll.setMinimumWidth(280)
        left_content = QtWidgets.QWidget(left_scroll)
        left = QtWidgets.QVBoxLayout(left_content)
        left_scroll.setWidget(left_content)
        self.sections = (
            CompactSection("Load data", 1, left_content),
            CompactSection("Create histogram", 2, left_content),
            CompactSection("Fit GMM", 3, left_content),
        )
        descriptions = (
            "Choose reference and noisy TIFF files/folders, then review each pair. "
            "Loading and pairing controls will be added in the next implementation step.",
            "Normalization, cropping, clipping and histogram bins will be available here. "
            "Export histogram… will be an optional action in this section only.",
            "Fitting parameters, live process output and Save as new noise model… "
            "will be available after the calibration backend is connected.",
        )
        for index, (section, description) in enumerate(zip(self.sections, descriptions)):
            left.addWidget(section)
            section.set_summary(("No data loaded", "No histogram", "Not fitted")[index])
            label = QtWidgets.QLabel(description, section.content)
            label.setWordWrap(True)
            section.content_layout.addWidget(label)
            section.editRequested.connect(lambda i=index: self.show_step(i))
        left.addStretch(1)
        self.splitter.addWidget(left_scroll)

        viewer = QtWidgets.QGroupBox("Contextual viewer", self.splitter)
        viewer_layout = QtWidgets.QVBoxLayout(viewer)
        self.viewer_stack = QtWidgets.QStackedWidget(viewer)
        titles = (
            "Data preview",
            "Histogram preview",
            "GMM fitting",
        )
        messages = (
            "No calibration data loaded. Once available, inspect actual reference and noisy image pairs here.",
            "No histogram created. The computed signal/observation histogram will be shown here.",
            "No GMM fitted. This area will show real fitting logs and saved diagnostics.",
        )
        for title, message in zip(titles, messages):
            page = QtWidgets.QWidget(self.viewer_stack)
            column = QtWidgets.QVBoxLayout(page)
            heading = QtWidgets.QLabel(title, page)
            bold = heading.font()
            bold.setBold(True)
            heading.setFont(bold)
            column.addWidget(heading)
            text = QtWidgets.QLabel(message, page)
            text.setAlignment(QtCore.Qt.AlignCenter)
            text.setWordWrap(True)
            column.addWidget(text, 1)
            self.viewer_stack.addWidget(page)
        viewer_layout.addWidget(self.viewer_stack)
        self.splitter.addWidget(viewer)
        self.splitter.setSizes([430, 730])
        self.show_step(0)

    def show_step(self, index: int) -> None:
        if index not in range(len(self.sections)):
            raise ValueError("Unknown noise-calibration step")
        self._step = index
        for i, section in enumerate(self.sections):
            section.set_expanded(i == index)
        self.viewer_stack.setCurrentIndex(index)


class NoiseModelsWorkspace(QtWidgets.QWidget):
    """Two modes: existing model browser and new calibration shell.

    The host supplies a request context; this component never reads or edits a
    training document and never navigates a top-level standalone tab itself.
    """

    modelUseRequested = QtCore.Signal(str, bool)  # name, explicitly enable model normalization
    returnRequested = QtCore.Signal()
    modelSaved = QtCore.Signal(str)
    busyChanged = QtCore.Signal(bool)

    def __init__(self, settings, parent=None):
        super().__init__(parent)
        self.settings = settings
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(5, 5, 5, 5)
        self.mode_tabs = QtWidgets.QTabWidget(self)
        root.addWidget(self.mode_tabs, 1)
        browse = QtWidgets.QWidget(self.mode_tabs)
        browse_layout = QtWidgets.QVBoxLayout(browse)
        browse_layout.setContentsMargins(0, 0, 0, 0)
        self.browser = NoiseModelsPanel(settings, browse, show_back=False, selection_enabled=False)
        browse_layout.addWidget(self.browser, 1)
        self.legacy_metadata_button = QtWidgets.QPushButton("Generate metadata from legacy info…", browse)
        self.legacy_metadata_button.clicked.connect(self._generate_legacy_metadata)
        browse_layout.addWidget(self.legacy_metadata_button)
        self.browser.list.currentItemChanged.connect(self._update_legacy_button)
        self._update_legacy_button()
        self.request_banner = QtWidgets.QLabel("", browse)
        self.request_banner.setWordWrap(True)
        self.request_banner.setVisible(False)
        browse_layout.addWidget(self.request_banner)
        self.use_normalization = QtWidgets.QCheckBox("Use noise-model normalization", browse)
        self.use_normalization.setToolTip(
            "Explicitly enable normalization.load_from_noise_model in the requesting training working copy.")
        self.use_normalization.setVisible(False)
        browse_layout.addWidget(self.use_normalization)
        self.browser.modelSelected.connect(self._apply_requested_model)
        self.mode_tabs.addTab(browse, "Browse models")
        # Local import preserves the lightweight creation-shell class for
        # compatibility and avoids a module import cycle.
        from .creation import NoiseModelCreator
        self.creator = NoiseModelCreator(self.mode_tabs)
        self.creator.settings = settings
        self.creator.modelSaved.connect(self._model_saved)
        self.creator.busyChanged.connect(self.busyChanged)
        self.mode_tabs.addTab(self.creator, "Create new model")
        self.clear_request_context()

    def _update_legacy_button(self, *_):
        entry = self.browser.entries.get(self.browser.selected_name)
        self.legacy_metadata_button.setEnabled(bool(
            entry and (entry.directory / "info.txt").is_file()
            and not (entry.directory / "calibration.json").exists()
        ))

    def _generate_legacy_metadata(self):
        entry = self.browser.entries.get(self.browser.selected_name)
        if entry is None:
            return
        try:
            metadata = legacy_metadata_preview(entry.directory)
        except (OSError, UnicodeError, ValueError) as exc:
            QtWidgets.QMessageBox.warning(self, "Cannot read legacy metadata", str(exc))
            return
        if not metadata.get("recovered"):
            QtWidgets.QMessageBox.information(
                self, "No metadata recovered", "info.txt contains no recognized metadata fields."
            )
            return
        dialog = QtWidgets.QMessageBox(self)
        dialog.setWindowTitle("Generate legacy metadata?")
        dialog.setText("Only fields recoverable from info.txt will be saved; GMM parameters remain unchanged.")
        dialog.setDetailedText(json.dumps(metadata, indent=2))
        dialog.setStandardButtons(QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No)
        dialog.setDefaultButton(QtWidgets.QMessageBox.No)
        if dialog.exec_() != QtWidgets.QMessageBox.Yes:
            return
        try:
            create_legacy_metadata(entry.directory)
        except (OSError, ValueError) as exc:
            QtWidgets.QMessageBox.warning(self, "Cannot generate metadata", str(exc))
            return
        self.browser.refresh()
        self._update_legacy_button()

    def _model_saved(self, name: str):
        self.browser.refresh()
        for index in range(self.browser.list.count()):
            item = self.browser.list.item(index)
            if item.data(QtCore.Qt.UserRole) == name:
                self.browser.list.setCurrentRow(index)
                break
        self.mode_tabs.setCurrentIndex(0)
        self._update_legacy_button()
        self.modelSaved.emit(name)

    def clear_request_context(self) -> None:
        self._request_label = None
        self.request_banner.clear()
        self.request_banner.setVisible(False)
        self.use_normalization.setVisible(False)
        self.use_normalization.setChecked(False)
        self.browser.set_selection_enabled(False)

    def browse_for_configuration(self, label: str, *, needs_normalization: bool) -> None:
        """Show the browser as a request from one identified training editor."""
        self._request_label = label
        self.mode_tabs.setCurrentIndex(0)
        self.browser.refresh()
        self.browser.set_selection_enabled(True)
        self.browser.use_button.setText("Use in configuration")
        self.request_banner.setText(f"Choosing for {label}. Only this working configuration will be changed.")
        self.request_banner.setVisible(True)
        self.use_normalization.setChecked(False)
        self.use_normalization.setVisible(needs_normalization)
        if needs_normalization:
            self.use_normalization.setToolTip(
                "Recommended for HDN. Check to explicitly enable the selected model's normalization; "
                "leaving this unchecked does not prevent training.")

    def _apply_requested_model(self, name: str) -> None:
        if self._request_label is not None:
            self.modelUseRequested.emit(name, not self.use_normalization.isHidden()
                                        and self.use_normalization.isChecked())

    def shutdown(self):
        self.creator.shutdown()

    def refresh(self):
        self.browser.refresh()
        self._update_legacy_button()

    def is_busy(self):
        return self.creator.is_busy() or self.creator.preview_busy()

    @property
    def has_unsaved_changes(self):
        return self.creator.has_unsaved_results

    def set_settings(self, settings, *, discard_unsaved=False) -> None:
        if self.has_unsaved_changes and not discard_unsaved:
            raise RuntimeError("Save or explicitly discard the current noise calibration first.")
        # Reject an unsafe transition before changing the browser's workspace.
        self.creator.discard_session()
        self.creator.settings = settings
        self.settings = settings
        self.browser.set_settings(settings)
        self.clear_request_context()


__all__ = ["NoiseModelsWorkspace", "NoiseModelCreationShell"]
