"""Reusable benchmark dataset preparation and prepared-output selection.

This Qt view exposes dataset registration, the existing PreprocessRun engine,
and explicit, revision-protected edits to TrainingConfigDocument.
No source selection or preprocessing occurs implicitly when opening a dataset.
"""
from __future__ import annotations

from pathlib import Path

import yaml
from qtpy import QtCore, QtWidgets

from lisai.application import (
    apply_prepared_dataset_change, list_dataset_preparation_candidates,
    list_prepared_inputs, list_preprocess_config_sources,
    list_preprocess_pipelines, list_registered_sources, list_training_datasets,
    preview_prepared_dataset_change, preview_preprocessing,
    register_training_dataset_source, run_preprocessing,
)


class _SourceImportWorker(QtCore.QThread):
    succeeded = QtCore.Signal(object)
    failed = QtCore.Signal(str)

    def __init__(self, settings, *, dataset_name, data_type, data_format, inputs):
        super().__init__()
        self.settings, self.dataset_name = settings, dataset_name
        self.data_type, self.data_format = data_type, data_format
        self.inputs = tuple(inputs) if inputs else None

    def run(self):
        try:
            source = register_training_dataset_source(
                settings=self.settings, dataset_name=self.dataset_name,
                data_type=self.data_type, data_format=self.data_format, inputs=self.inputs,
            )
            self.succeeded.emit(source)
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class _PreprocessWorker(QtCore.QThread):
    succeeded = QtCore.Signal(object)
    failed = QtCore.Signal(str)

    def __init__(self, settings, preview, *, overwrite):
        super().__init__()
        self.settings, self.preview = settings, preview
        self.overwrite = overwrite

    def run(self):
        try:
            result = run_preprocessing(
                self.preview, settings=self.settings, overwrite=self.overwrite,
                approved_output_dir=self.preview.output_root if self.overwrite else None,
            )
            self.succeeded.emit(result)
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class DatasetPreparationWidget(QtWidgets.QWidget):
    """Embeddable source → preprocess → select prepared data workflow.

    ``document_provider`` returns the *existing* TrainingConfigDocument, which
    is never silently replaced. No independent training-config editor lives here.
    """
    documentUpdated = QtCore.Signal()
    catalogChanged = QtCore.Signal()
    busyChanged = QtCore.Signal(bool)
    usePreparedRequested = QtCore.Signal(str)  # browse prepared outputs, do not auto-select

    def __init__(self, settings, parent=None, *, document_provider=None, management_only=False):
        super().__init__(parent)
        self.settings = settings
        self.document_provider = document_provider
        self.management_only = bool(management_only)
        self._source_worker = None
        self._process_worker = None
        self._preview = None
        self._files: list[Path] = []
        self._loading = False
        self._last_imported_name = None
        self._last_prepared_name = None
        self._candidate_sources = {}
        self._candidate_lookup = {}
        self._known_dataset_names = set()
        layout = QtWidgets.QVBoxLayout(self)
        intro = ("Import source TIFFs as a new dataset, then prepare them for training. "
                 "Reprocessing existing data is a separate advanced action."
                 if self.management_only else
                 "Develop and Benchmark · Register sources, preprocess with a saved/reviewed "
                 "pipeline, then deliberately bind prepared data to the training YAML.")
        intro_label = QtWidgets.QLabel(intro, self)
        intro_label.setWordWrap(True)
        layout.addWidget(intro_label)
        dataset_row = QtWidgets.QHBoxLayout()
        self.dataset_combo = QtWidgets.QComboBox(self)
        self.dataset_combo.setEditable(True)
        self.dataset_combo.setInsertPolicy(QtWidgets.QComboBox.NoInsert)
        self.dataset_combo.setMinimumWidth(210)
        self.dataset_refresh = QtWidgets.QPushButton("Refresh datasets", self)
        if self.management_only:
            self.dataset_refresh.setVisible(False)  # Refresh belongs to Prepare, not new import.
        dataset_row.addWidget(QtWidgets.QLabel("Dataset:", self))
        dataset_row.addWidget(self.dataset_combo, 1)
        dataset_row.addWidget(self.dataset_refresh)
        if self.management_only:
            # Import names are intentionally *not* populated from the registry.
            # This prevents a previously prepared dataset being the default import target.
            self.dataset_combo.lineEdit().setPlaceholderText("New dataset name")
            dataset_row.itemAt(0).widget().setText("New dataset:")
        else:
            layout.addLayout(dataset_row)

        self.sections = QtWidgets.QTabWidget(self)
        layout.addWidget(self.sections, 1)
        self._build_sources()
        self._build_preprocess()
        self._build_prepared()
        if self.management_only:
            # Selection belongs to DatasetLibraryWidget; management never edits training YAML.
            self.sections.removeTab(2)
            self.sections.setTabText(0, "1 · Import data")
            self.sections.setTabText(1, "2 · Prepare data")
            self._sources_layout.insertLayout(0, dataset_row)
            self._build_management_navigation()
        self.status = QtWidgets.QLabel(
            "Enter a new dataset name and add source TIFFs to begin." if self.management_only
            else "Select an existing dataset or register source recordings.", self)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.dataset_refresh.clicked.connect(self.refresh)
        self.dataset_combo.currentTextChanged.connect(self._dataset_changed)
        if self.management_only:
            self.sections.currentChanged.connect(self._management_page_changed)
            self.prepare_dataset_combo.currentIndexChanged.connect(self._prepare_dataset_changed)
            self.prepare_type_combo.currentIndexChanged.connect(self._prepare_type_changed)
            self.reprocess_check.toggled.connect(self.refresh_preparation_candidates)
        self.refresh()

    @property
    def dataset_name(self):
        if self.management_only and self.sections.currentIndex() == 1:
            return self.prepare_dataset_combo.currentData() or ""
        return self.dataset_combo.currentText().strip()

    def _active_source(self):
        """Return the registered source chosen for the prepare step, if any."""
        if not self.management_only:
            return None
        return self._candidate_sources.get((self.prepare_dataset_combo.currentData(),
                                            self.prepare_type_combo.currentData()))

    def is_busy(self):
        return self._source_worker is not None or self._process_worker is not None

    def _build_sources(self):
        page = QtWidgets.QWidget(self)
        form = QtWidgets.QVBoxLayout(page)
        self._sources_layout = form
        self.source_details = QtWidgets.QLabel(page)
        self.source_details.setWordWrap(True)
        form.addWidget(self.source_details)
        row = QtWidgets.QHBoxLayout()
        self.data_type = QtWidgets.QLineEdit("recon", page)
        self.data_format = QtWidgets.QComboBox(page)
        self.data_format.addItem("Timelapse TYX", "timelapse")
        self.data_format.addItem("Single image YX", "single")
        row.addWidget(QtWidgets.QLabel("Data type:", page))
        row.addWidget(self.data_type)
        row.addWidget(QtWidgets.QLabel("Format:", page))
        row.addWidget(self.data_format)
        form.addLayout(row)
        self.file_list = QtWidgets.QListWidget(page)
        self.file_list.setMaximumHeight(135)
        form.addWidget(self.file_list)
        buttons = QtWidgets.QHBoxLayout()
        add = QtWidgets.QPushButton("Add TIFF files…", page)
        folder = QtWidgets.QPushButton("Add TIFF folder…", page)
        remove = QtWidgets.QPushButton("Remove selected", page)
        for button in (add, folder, remove):
            buttons.addWidget(button)
        buttons.addStretch()
        form.addLayout(buttons)
        add.clicked.connect(self._choose_files)
        folder.clicked.connect(self._choose_folder)
        remove.clicked.connect(self._remove_files)
        self.import_button = QtWidgets.QPushButton(
            "Import and register data" if self.management_only else
            "Register source (copy selected files; or use existing dump folder)", page)
        form.addWidget(self.import_button)
        self.import_button.clicked.connect(self.register_source)
        if self.management_only:
            # Keep registration of an existing dump directory and adding another
            # source to a registered dataset accessible, but not the default path.
            self.existing_dump_check = QtWidgets.QCheckBox(
                "Use TIFFs already in this dataset's dump folder (advanced)", page)
            self.existing_dump_check.toggled.connect(self._sync)
            form.insertWidget(form.indexOf(self.import_button), self.existing_dump_check)
            self.add_existing_check = QtWidgets.QCheckBox(
                "Add a new source type to a registered dataset (advanced)", page)
            self.add_existing_check.toggled.connect(self._import_mode_changed)
            form.insertWidget(form.indexOf(self.existing_dump_check), self.add_existing_check)
            self.prepare_next_button = QtWidgets.QPushButton("Prepare this dataset →", page)
            self.prepare_next_button.setVisible(False)
            self.prepare_next_button.clicked.connect(self.prepare_last_import)
            form.addWidget(self.prepare_next_button)
            self.import_another_button = QtWidgets.QPushButton("Import another dataset", page)
            self.import_another_button.setVisible(False)
            self.import_another_button.clicked.connect(self.reset_import)
            form.addWidget(self.import_another_button)
            self.dataset_combo.currentTextChanged.connect(self._sync)
            self.data_type.textChanged.connect(self._sync)
            self.file_list.model().rowsInserted.connect(self._sync)
            self.file_list.model().rowsRemoved.connect(self._sync)
            self.add_existing_check.toggled.connect(self._sync)
        form.addStretch(1)
        self.sections.addTab(page, "1 · Sources")

    def _build_preprocess(self):
        page = QtWidgets.QWidget(self)
        layout = QtWidgets.QVBoxLayout(page)
        self._preprocess_layout = layout
        row = QtWidgets.QHBoxLayout()
        self.pipeline_combo = QtWidgets.QComboBox(page)
        for item in list_preprocess_pipelines():
            self.pipeline_combo.addItem(item.name, item.name)
        self.config_combo = QtWidgets.QComboBox(page)
        row.addWidget(QtWidgets.QLabel("Pipeline:", page))
        row.addWidget(self.pipeline_combo)
        row.addWidget(QtWidgets.QLabel("YAML:", page))
        row.addWidget(self.config_combo, 1)
        self.load_config_button = QtWidgets.QPushButton("Load YAML", page)
        row.addWidget(self.load_config_button)
        layout.addLayout(row)
        self.pipeline_combo.currentIndexChanged.connect(self._pipeline_changed)
        self.load_config_button.clicked.connect(self.load_selected_config)
        self.save_config_button = QtWidgets.QPushButton("Save YAML As…", page)
        row.addWidget(self.save_config_button)
        self.save_config_button.clicked.connect(self.save_config_as)
        self.preprocess_yaml = QtWidgets.QPlainTextEdit(page)
        self.preprocess_yaml.setPlaceholderText("Select a packaged template or saved preprocessing YAML, then edit as needed.")
        self.preprocess_yaml.setMinimumHeight(155)
        layout.addWidget(self.preprocess_yaml, 1)
        self.preprocess_yaml.textChanged.connect(self._yaml_changed)
        options = QtWidgets.QHBoxLayout()
        self.split_combo = QtWidgets.QComboBox(page)
        for name in ("random", "manual", "reuse"):
            self.split_combo.addItem(name.title(), name)
        self.enable_split = QtWidgets.QCheckBox("Enable train/val/test splitting", page)
        self.enable_split.setChecked(True)
        options.addWidget(self.enable_split)
        options.addWidget(QtWidgets.QLabel("Mode:", page))
        options.addWidget(self.split_combo)
        options.addStretch(1)
        layout.addLayout(options)
        self.enable_split.toggled.connect(self._edit_split)
        self.split_combo.currentIndexChanged.connect(self._edit_split)
        hint = QtWidgets.QLabel(
            "Manual assignments and reused manifests are configured in the YAML above. "
            "The YAML is the single source of truth for preprocessing settings.", page)
        hint.setWordWrap(True)
        layout.addWidget(hint)
        actions = QtWidgets.QHBoxLayout()
        self.preview_button = QtWidgets.QPushButton("Validate and preview", page)
        self.execute_button = QtWidgets.QPushButton("Run preprocessing…", page)
        actions.addWidget(self.preview_button)
        actions.addWidget(self.execute_button)
        actions.addStretch(1)
        layout.addLayout(actions)
        self.preprocess_preview = QtWidgets.QPlainTextEdit(page)
        self.preprocess_preview.setReadOnly(True)
        self.preprocess_preview.setMaximumHeight(125)
        layout.addWidget(self.preprocess_preview)
        self.preview_button.clicked.connect(self.preview)
        self.execute_button.clicked.connect(self.execute)
        self.sections.addTab(page, "2 · Preprocess")
        self._refresh_config_sources()

    def _build_management_navigation(self):
        """Put dataset selection inside each step, never above the workflow."""
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Imported dataset:", self))
        self.prepare_dataset_combo = QtWidgets.QComboBox(self)
        self.prepare_dataset_combo.setMinimumWidth(205)
        row.addWidget(self.prepare_dataset_combo, 1)
        self.prepare_refresh = QtWidgets.QPushButton("Refresh", self)
        self.prepare_refresh.clicked.connect(self.refresh_preparation_candidates)
        row.addWidget(self.prepare_refresh)
        self._preprocess_layout.insertLayout(0, row)

        source_row = QtWidgets.QHBoxLayout()
        source_row.addWidget(QtWidgets.QLabel("Source type:", self))
        self.prepare_type_combo = QtWidgets.QComboBox(self)
        source_row.addWidget(self.prepare_type_combo, 1)
        self.prepare_source_details = QtWidgets.QLabel(self)
        self.prepare_source_details.setWordWrap(True)
        self._preprocess_layout.insertWidget(1, self.prepare_source_details)
        self._preprocess_layout.insertLayout(1, source_row)

        self.reprocess_check = QtWidgets.QCheckBox(
            "Reprocess already prepared datasets (advanced)", self)
        self.reprocess_check.setToolTip(
            "Include prepared datasets. An existing output can only be replaced after "
            "preflight and exact-path overwrite confirmation.")
        self._preprocess_layout.insertWidget(3, self.reprocess_check)
        self.use_prepared_button = QtWidgets.QPushButton(
            "Use prepared data for training →", self)
        self.use_prepared_button.setVisible(False)
        self.use_prepared_button.clicked.connect(self._use_prepared)
        self._preprocess_layout.addWidget(self.use_prepared_button)

    def _import_mode_changed(self, enabled):
        # Only the advanced mode exposes registered names as import targets.
        # Turning it off returns to an empty *new* dataset name.
        previous = self.dataset_combo.currentText().strip()
        with QtCore.QSignalBlocker(self.dataset_combo):
            self.dataset_combo.clear()
            if enabled:
                self.dataset_combo.addItems(sorted(self._known_dataset_names))
                if previous:
                    self.dataset_combo.setCurrentText(previous)
            else:
                self.dataset_combo.setCurrentText(
                    previous if previous not in self._known_dataset_names else "")
        self._sync()

    def reset_import(self):
        if self.is_busy():
            return
        self._last_imported_name = None
        self.dataset_combo.setCurrentText("")
        self._files.clear()
        self.file_list.clear()
        self.data_type.setText("recon")
        self.existing_dump_check.setChecked(False)
        self.add_existing_check.setChecked(False)
        self.prepare_next_button.setVisible(False)
        self.import_another_button.setVisible(False)
        self.sections.setCurrentIndex(0)
        self.status.setText("Enter a new dataset name and choose source TIFFs.")
        self._sync()

    def show_import(self):
        if self.management_only:
            self.sections.setCurrentIndex(0)
            if self._last_imported_name is not None:
                self.reset_import()

    def prepare_last_import(self):
        if self.management_only and self._last_imported_name:
            self.show_prepare(self._last_imported_name)

    def show_prepare(self, dataset_name=None):
        """Prepare an imported source; existing prepared data needs opt-in."""
        if not self.management_only:
            if dataset_name:
                self.dataset_combo.setCurrentText(dataset_name)
            self.sections.setCurrentIndex(1)
            return
        if dataset_name:
            all_candidates = list_dataset_preparation_candidates(self.settings, include_prepared=True)
            candidate = next((c for c in all_candidates if c.name == dataset_name), None)
            if candidate is not None:
                # An explicit new import returns to the safe, pending-only view.
                self.reprocess_check.setChecked(not candidate.needs_preparation)
            # Never carry an unrelated YAML draft silently into a new dataset.
            text = self.preprocess_yaml.toPlainText().strip()
            if text:
                try:
                    old_name = (yaml.safe_load(text) or {}).get("dataset_name")
                except (yaml.YAMLError, AttributeError):
                    old_name = None
                if old_name != dataset_name:
                    if QtWidgets.QMessageBox.question(
                        self, "Replace preprocessing draft?",
                        "The current preprocessing YAML belongs to another dataset or is invalid. "
                        "Replace this unsaved draft with a template for the selected dataset?",
                        QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                        QtWidgets.QMessageBox.No,
                    ) != QtWidgets.QMessageBox.Yes:
                        return
                    self.preprocess_yaml.clear()
        self.sections.setCurrentIndex(1)
        self.refresh_preparation_candidates(preferred=dataset_name)
        if self.dataset_name and not self.preprocess_yaml.toPlainText().strip():
            self.load_selected_config()

    def _management_page_changed(self, *_):
        self._invalidate_preview()
        if self.sections.currentIndex() == 1:
            self.refresh_preparation_candidates()
        self._sync()

    def refresh_preparation_candidates(self, *_, preferred=None):
        if not self.management_only or self.is_busy():
            return
        previous = preferred or self.prepare_dataset_combo.currentData()
        candidates = list_dataset_preparation_candidates(
            self.settings, include_prepared=self.reprocess_check.isChecked())
        self._candidate_lookup = {candidate.name: candidate for candidate in candidates}
        self._known_dataset_names = {
            entry.name for entry in list_training_datasets(self.settings)
        }
        self._candidate_sources = {
            (candidate.name, source.data_type): source
            for candidate in candidates for source in candidate.sources
        }
        with QtCore.QSignalBlocker(self.prepare_dataset_combo):
            self.prepare_dataset_combo.clear()
            for candidate in candidates:
                pending = ", ".join(candidate.pending_types)
                marker = (f"Needs preparation: {pending}" if candidate.needs_preparation
                          else "Already prepared")
                self.prepare_dataset_combo.addItem(f"{candidate.name} · {marker}", candidate.name)
            index = self.prepare_dataset_combo.findData(previous)
            if index >= 0:
                self.prepare_dataset_combo.setCurrentIndex(index)
            elif not candidates:
                self.prepare_dataset_combo.setCurrentIndex(-1)
        self._prepare_dataset_changed()

    def _prepare_dataset_changed(self, *_):
        if not self.management_only:
            return
        selected = self.prepare_dataset_combo.currentData()
        previous = self.prepare_type_combo.currentData()
        with QtCore.QSignalBlocker(self.prepare_type_combo):
            self.prepare_type_combo.clear()
            for (dataset, kind), source in sorted(self._candidate_sources.items()):
                if dataset != selected:
                    continue
                # In default mode only pending source types are candidates.
                if not self.reprocess_check.isChecked():
                    candidate = self._candidate_lookup.get(dataset)
                    if candidate is None or kind not in candidate.pending_types:
                        continue
                self.prepare_type_combo.addItem(
                    f"{kind} · {source.n_files} TIFFs · {source.data_format}", kind)
            index = self.prepare_type_combo.findData(previous)
            if index >= 0:
                self.prepare_type_combo.setCurrentIndex(index)
        self._prepare_type_changed()

    def _prepare_type_changed(self, *_):
        if not self.management_only:
            return
        source = self._active_source()
        self._invalidate_preview()
        if source is None:
            self.prepare_source_details.setText(
                "No imported source requires preparation. Import new TIFFs, or enable "
                "advanced reprocessing to inspect already prepared datasets.")
            self.pipeline_combo.setEnabled(False)
        else:
            self.prepare_source_details.setText(
                f"Source: {source.relative_root} · {source.n_files} TIFFs "
                f"· {source.axes}. Choose a compatible pipeline, then Load YAML to configure it.")
            self.pipeline_combo.setEnabled(True)
        self._compatible_pipelines()
        if source is not None and self.pipeline_combo.count() == 0:
            self.prepare_source_details.setText(
                f"{source.data_type} · {source.data_format}: no available preprocessing "
                "pipeline supports this source. A compatible pipeline is required.")
        self._sync()

    def _compatible_pipelines(self):
        if not self.management_only:
            return
        source = self._active_source()
        previous = self.pipeline_combo.currentData()
        with QtCore.QSignalBlocker(self.pipeline_combo):
            self.pipeline_combo.clear()
            if source is not None:
                compatible = [pipeline for pipeline in list_preprocess_pipelines()
                              if source.data_type in pipeline.data_types
                              and source.data_format in pipeline.formats]
                preferred = {"single": "single_recon", "timelapse": "recon_timelapse_simple"}
                compatible.sort(key=lambda x: (x.name != preferred.get(source.data_format), x.name))
                for pipeline in compatible:
                    self.pipeline_combo.addItem(pipeline.name, pipeline.name)
            idx = self.pipeline_combo.findData(previous)
            if idx >= 0:
                self.pipeline_combo.setCurrentIndex(idx)
        self.pipeline_combo.setEnabled(bool(source) and self.pipeline_combo.count() > 0)
        self._pipeline_changed()

    def _use_prepared(self):
        if self._last_prepared_name and not self.is_busy():
            self.usePreparedRequested.emit(self._last_prepared_name)

    def _build_prepared(self):
        page = QtWidgets.QWidget(self)
        layout = QtWidgets.QVBoxLayout(page)
        row = QtWidgets.QHBoxLayout()
        refresh = QtWidgets.QPushButton("Inspect prepared outputs", page)
        refresh.clicked.connect(self.refresh_prepared)
        row.addWidget(refresh)
        row.addStretch(1)
        layout.addLayout(row)
        self.options_table = QtWidgets.QTableWidget(0, 6, page)
        self.options_table.setHorizontalHeaderLabels(
            ["Type / key", "Role", "Train", "Val", "Test", "Preparation"])
        self.options_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.options_table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.options_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.options_table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.options_table, 1)
        form = QtWidgets.QFormLayout()
        self.input_combo = QtWidgets.QComboBox(page)
        self.target_combo = QtWidgets.QComboBox(page)
        form.addRow("Prepared input", self.input_combo)
        form.addRow("Prepared target (optional)", self.target_combo)
        layout.addLayout(form)
        self.apply_button = QtWidgets.QPushButton("Preview and apply to current training YAML…", page)
        self.apply_button.clicked.connect(self.apply_prepared)
        layout.addWidget(self.apply_button)
        self.sections.addTab(page, "3 · Prepared outputs")

    def _refresh_config_sources(self):
        previous = self.config_combo.currentData()
        self.config_combo.clear()
        for source in list_preprocess_config_sources(self.settings):
            self.config_combo.addItem(source.name, str(source.path))
        index = self.config_combo.findData(previous)
        if index >= 0:
            self.config_combo.setCurrentIndex(index)

    def _pipeline_changed(self, *_):
        pipeline = self.pipeline_combo.currentData()
        if pipeline is None:
            return
        # Match the complete pipeline name, not a substring: single_recon
        # must not select the paired_single_recon template.
        for i in range(self.config_combo.count()):
            if Path(self.config_combo.itemText(i)).stem == pipeline:
                self.config_combo.setCurrentIndex(i)
                break

    def load_selected_config(self):
        path = self.config_combo.currentData()
        if not path:
            self.status.setText("No preprocessing YAML selected.")
            return
        try:
            cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
            if not isinstance(cfg, dict):
                raise ValueError("Preprocessing YAML must be a mapping.")
            # Copy from a template into the editable buffer, never modify packaged YAML.
            cfg['dataset_name'] = self.dataset_name or cfg.get('dataset_name')
            if self.management_only:
                source = self._active_source()
                if source is None:
                    raise ValueError("Choose an imported dataset and source type first.")
                cfg['data_type'] = source.data_type
                cfg['fmt'] = source.data_format
            else:
                cfg['data_type'] = self.data_type.text().strip() or cfg.get('data_type', 'recon')
            cfg['usage'] = 'training'
            if cfg.get('split', {}).get('enabled') is False:
                cfg.setdefault('split', {})['enabled'] = True
            self.preprocess_yaml.setPlainText(yaml.safe_dump(cfg, sort_keys=False))
            self.pipeline_combo.setCurrentIndex(max(0, self.pipeline_combo.findData(cfg.get('pipeline'))))
            self.status.setText("Editable preprocessing draft loaded. No source YAML was modified.")
        except Exception as exc:
            self.status.setText(f"Cannot load preprocessing config: {exc}")

    def save_config_as(self):
        """Persist only a successfully previewed, unchanged preprocessing YAML."""
        preview = self._preview
        if preview is None:
            self.status.setText("Validate the preprocessing YAML before saving it.")
            return
        root = Path(self.settings.PREPROCESS_CONFIG_DIR).resolve()
        name, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save reusable preprocessing YAML", str(root / f"{preview.pipeline}_{preview.dataset_name}.yml"),
            "YAML (*.yml *.yaml)")
        if not name:
            return
        target = Path(name).expanduser().resolve()
        if not target.is_relative_to(root) or target.suffix.lower() not in {'.yml', '.yaml'}:
            self.status.setText("Save preprocessing configs inside the writable workspace config directory.")
            return
        if target.exists():
            self.status.setText("File already exists. Choose a new name; this action never overwrites YAML.")
            return
        try:
            # Preflight locks the YAML text via the textChanged invalidation.
            root.mkdir(parents=True, exist_ok=True)
            with target.open('x', encoding='utf-8') as stream:
                stream.write(self.preprocess_yaml.toPlainText().rstrip() + '\n')
            self._refresh_config_sources()
            index = self.config_combo.findData(str(target))
            if index >= 0:
                self.config_combo.setCurrentIndex(index)
            self.status.setText(f"Preprocessing YAML saved: {target}")
        except Exception as exc:
            self.status.setText(f"Cannot save YAML: {exc}")

    def _yaml_changed(self):
        self._invalidate_preview()
        try:
            cfg = yaml.safe_load(self.preprocess_yaml.toPlainText())
            if not isinstance(cfg, dict):
                return
            split = cfg.get('split') or {}
            with QtCore.QSignalBlocker(self.enable_split), QtCore.QSignalBlocker(self.split_combo):
                self.enable_split.setChecked(bool(split.get('enabled', False)))
                index = self.split_combo.findData(split.get('mode', 'random'))
                if index >= 0:
                    self.split_combo.setCurrentIndex(index)
        except yaml.YAMLError:
            pass  # syntax error is reported by preprocessing preflight

    def _edit_split(self, *_):
        try:
            cfg = yaml.safe_load(self.preprocess_yaml.toPlainText())
            if not isinstance(cfg, dict):
                return
            split = cfg.setdefault('split', {})
            split['enabled'] = self.enable_split.isChecked()
            split['mode'] = self.split_combo.currentData()
            with QtCore.QSignalBlocker(self.preprocess_yaml):
                self.preprocess_yaml.setPlainText(yaml.safe_dump(cfg, sort_keys=False))
            self._invalidate_preview()
        except yaml.YAMLError:
            self.status.setText("Invalid YAML: fix syntax before editing split options.")

    def _invalidate_preview(self, *_):
        self._preview = None
        self.preprocess_preview.clear()
        self._sync()

    def _choose_files(self):
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self, "Choose benchmark TIFF recordings", "", "TIFF (*.tif *.tiff)")
        self.add_files(paths)

    def _choose_folder(self):
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, "Choose TIFF folder")
        if folder:
            self.add_files(p for p in sorted(Path(folder).iterdir())
                           if p.suffix.lower() in {".tif", ".tiff"})

    def add_files(self, inputs):
        if self.is_busy():
            return
        for value in inputs:
            path = Path(value).expanduser().resolve()
            if path.is_file() and path.suffix.lower() in {'.tif', '.tiff'} and path not in self._files:
                self._files.append(path)
        self.file_list.clear()
        self.file_list.addItems([str(file) for file in self._files])

    def _remove_files(self):
        unwanted = {item.text() for item in self.file_list.selectedItems()}
        self._files = [file for file in self._files if str(file) not in unwanted]
        self.file_list.clear()
        self.file_list.addItems([str(file) for file in self._files])

    def register_source(self):
        if self.is_busy():
            return
        if self.management_only and self.sections.currentIndex() != 0:
            return
        dataset = self.dataset_name
        kind = self.data_type.text().strip()
        if not dataset or not kind:
            self.status.setText("Enter a dataset name and source data type.")
            return
        if self.management_only:
            known = {entry.name for entry in list_training_datasets(self.settings)}
            if dataset in known and not self.add_existing_check.isChecked():
                self.status.setText(
                    "Dataset already exists. Use Prepare data, or explicitly enable "
                    "advanced source registration to add a different source type.")
                return
            if not self._files and not self.existing_dump_check.isChecked():
                self.status.setText("Choose TIFFs or explicitly select the existing dump-folder option.")
                return
        if QtWidgets.QMessageBox.question(
            self, "Register benchmark source",
            f"Register source {kind!r} for dataset {dataset!r}? "
            + (f"Copy {len(self._files)} source TIFFs into LISAI." if self._files else
               "Register the existing dump folder without copying files."),
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No, QtWidgets.QMessageBox.No,
        ) != QtWidgets.QMessageBox.Yes:
            return
        worker = _SourceImportWorker(
            self.settings, dataset_name=dataset, data_type=kind,
            data_format=self.data_format.currentData(), inputs=self._files)
        self._source_worker = worker
        worker.succeeded.connect(self._source_registered)
        worker.failed.connect(self._operation_failed)
        worker.finished.connect(lambda: self._worker_done('_source_worker', worker))
        self.status.setText("Importing and registering source recordings…")
        self.busyChanged.emit(True)
        self._sync()
        worker.start()

    def _source_registered(self, result):
        self._last_imported_name = result.dataset_name
        self.catalogChanged.emit()
        self.refresh()
        if self.management_only:
            self.source_details.setText(
                f"Registered: {result.relative_root} · {result.n_files} original TIFFs "
                f"· {result.data_format}.")
            self.prepare_next_button.setVisible(True)
            self.import_another_button.setVisible(True)
            self.status.setText(
                f"Imported {result.n_files} recordings into {result.dataset_name}/{result.data_type}. "
                "Next: Prepare this dataset (no preprocessing has been run).")
        else:
            self.status.setText(
                f"Registered {result.dataset_name}/{result.data_type}: {result.n_files} recordings.")

    def _worker_done(self, attribute, worker):
        if getattr(self, attribute) is worker:
            setattr(self, attribute, None)
        worker.deleteLater()
        self.busyChanged.emit(self.is_busy())
        self._sync()

    def _operation_failed(self, message):
        self.status.setText(message)

    def refresh(self):
        if self.management_only:
            # A new import must never inherit the first registered dataset.
            self.refresh_preparation_candidates()
            if self.sections.currentIndex() == 0:
                self._dataset_changed()
            self._sync()
            return
        previous = self.dataset_name
        self.dataset_combo.blockSignals(True)
        self.dataset_combo.clear()
        for entry in list_training_datasets(self.settings):
            self.dataset_combo.addItem(entry.name)
        if previous:
            self.dataset_combo.setCurrentText(previous)
        self.dataset_combo.blockSignals(False)
        self.refresh_sources()
        self.refresh_prepared()

    def _dataset_changed(self, *_):
        if self.management_only:
            if self.sections.currentIndex() != 0:
                return
            self.prepare_next_button.setVisible(
                self.dataset_combo.currentText().strip() == self._last_imported_name)
            self._invalidate_preview()
            self.source_details.setText(
                "New source TIFFs are copied into dump/<data type>/ when registered. "
                "Registration does not preprocess or split the data.")
            self._sync()
            return
        self._invalidate_preview()
        self.refresh_sources()
        self.refresh_prepared()
        self._sync()

    def refresh_sources(self):
        dataset = self.dataset_name
        if not dataset:
            self.source_details.setText("Register a source to create a managed dataset.")
            return
        try:
            entries = list_registered_sources(self.settings, dataset)
            self.source_details.setText('\n'.join(
                f"{entry.data_type} · {entry.relative_root} · {entry.n_files} TIFFs · {entry.data_format}"
                for entry in entries) or "Registered dataset has no sources. Import TIFFs or register an existing dump folder.")
        except (ValueError, FileNotFoundError):
            self.source_details.setText("New dataset — register a source to create the registry entry.")

    def preview(self):
        try:
            if self.management_only:
                source = self._active_source()
                if source is None:
                    raise ValueError("Select imported source data to prepare first.")
                if not self.pipeline_combo.currentData():
                    raise ValueError("No preprocessing pipeline supports this source type/format.")
            text = self.preprocess_yaml.toPlainText().strip()
            cfg = yaml.safe_load(text)
            if not isinstance(cfg, dict):
                raise ValueError("Load or edit a preprocessing YAML first.")
            if cfg.get('dataset_name') != self.dataset_name:
                raise ValueError("Preprocessing YAML dataset_name differs from selected dataset. Review YAML.")
            if self.management_only:
                if cfg.get('data_type') != source.data_type or cfg.get('fmt') != source.data_format:
                    raise ValueError("Preprocessing YAML source type/format differs from the imported source. Reload YAML.")
                if cfg.get('pipeline') != self.pipeline_combo.currentData():
                    raise ValueError("Preprocessing YAML pipeline differs from the selected pipeline. Reload YAML.")
                if not self.reprocess_check.isChecked():
                    prepared = list_prepared_inputs(self.settings, self.dataset_name,
                                                    data_type=source.data_type)
                    if any(item.role == "inp" and item.ready_for_training for item in prepared):
                        raise ValueError("This source is already prepared. Enable advanced reprocessing explicitly.")
            candidate = preview_preprocessing(cfg, settings=self.settings)
            self._preview = candidate
            self.preprocess_preview.setPlainText(
                f"Dataset: {candidate.dataset_name} · Pipeline: {candidate.pipeline}\n"
                f"Source items: {candidate.source_items}\n"
                f"Splitting: {candidate.split_mode or 'disabled'}\n"
                f"Output folder: {candidate.output_root}\n"
                + '\n'.join(f"{key}: {path or '(root)'} [{role}]" for key,path,role in candidate.output_paths)
                + '\n' + '\n'.join(candidate.warnings))
            self.status.setText("Preprocessing validated. Review output paths and split before execution.")
        except Exception as exc:
            self._invalidate_preview()
            self.status.setText(f"Preprocessing preflight failed: {type(exc).__name__}: {exc}")
        self._sync()

    def execute(self):
        candidate = self._preview
        if candidate is None or self.is_busy():
            return
        overwrite = False
        if candidate.existing_output:
            answer, ok = QtWidgets.QInputDialog.getText(
                self, "Confirm destructive preprocessing overwrite",
                "Existing outputs will be deleted and regenerated. Type the FULL output directory exactly:\n"
                + str(candidate.output_root))
            if not ok or answer != str(candidate.output_root):
                self.status.setText("Overwrite cancelled; existing outputs were not modified.")
                return
            overwrite = True
        elif QtWidgets.QMessageBox.question(
            self, "Run preprocessing?",
            f"Generate prepared outputs in {candidate.output_root}?",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No, QtWidgets.QMessageBox.No,
        ) != QtWidgets.QMessageBox.Yes:
            return
        worker = _PreprocessWorker(self.settings, candidate, overwrite=overwrite)
        self._process_worker = worker
        worker.succeeded.connect(self._preprocess_succeeded)
        worker.failed.connect(self._operation_failed)
        worker.finished.connect(lambda: self._worker_done('_process_worker', worker))
        self._processing_dataset_name = candidate.dataset_name
        if self.management_only:
            self._last_prepared_name = None
            self.use_prepared_button.setVisible(False)
        self._invalidate_preview()
        self.status.setText("Preprocessing in progress (input and output folders are locked in this window)…")
        self.busyChanged.emit(True)
        self._sync()
        worker.start()

    def _preprocess_succeeded(self, result):
        self.status.setText(f"Preprocessing completed: {result}")
        self._last_prepared_name = getattr(self, "_processing_dataset_name", None)
        self.catalogChanged.emit()
        if self.management_only:
            if self._last_prepared_name:
                options = list_prepared_inputs(self.settings, self._last_prepared_name)
                ready = any(option.role == 'inp' and option.ready_for_training
                            for option in options)
                self.use_prepared_button.setVisible(ready)
                self.status.setText(
                    f"Preprocessing completed for {self._last_prepared_name}. "
                    + ("Prepared input is available; select it in Dataset Library."
                       if ready else "No ready input yet; inspect train/val outputs and split settings."))
        else:
            self.refresh_prepared()
            self.sections.setCurrentIndex(2)

    def refresh_prepared(self):
        self.options_table.setRowCount(0)
        self.input_combo.clear()
        self.target_combo.clear()
        self.target_combo.addItem("None — unsupervised", None)
        dataset = self.dataset_name
        if not dataset:
            return
        try:
            entries = list_prepared_inputs(self.settings, dataset)
        except (ValueError, FileNotFoundError):
            return
        for item in entries:
            row = self.options_table.rowCount()
            self.options_table.insertRow(row)
            labels = (f"{item.data_type} / {item.output_key}", item.role,
                      str(item.train_count), str(item.val_count), str(item.test_count),
                      item.readiness.label)
            for col, label in enumerate(labels):
                cell = QtWidgets.QTableWidgetItem(label)
                cell.setToolTip('\n'.join(item.warnings) or 'Train and validation TIFFs found')
                self.options_table.setItem(row, col, cell)
            key = (item.data_type, item.output_key)
            if item.ready_for_training and item.role == 'inp':
                self.input_combo.addItem(f"{item.data_type} / {item.output_key}", key)
            if item.ready_for_training and item.role == 'gt':
                self.target_combo.addItem(f"{item.data_type} / {item.output_key}", key)
        if not entries:
            self.status.setText("No prepared representations: register sources, then run preprocessing.")
        self._sync()

    def apply_prepared(self):
        source = self.input_combo.currentData()
        target = self.target_combo.currentData()
        if source is None:
            self.status.setText("No preprocessed input selected. Check train/val folders above.")
            return
        if target is not None and source[0] != target[0]:
            self.status.setText("Input and target must belong to the same data type and preprocessing run.")
            return
        if self.document_provider is None:
            self.status.setText("Open a training YAML in the Configuration tab first.")
            return
        document = self.document_provider()
        try:
            preview = preview_prepared_dataset_change(
                document, self.settings, self.dataset_name,
                data_type=source[0], input_key=source[1], target_key=target[1] if target else None,
            )
            changes = '\n'.join(
                f"{'.'.join(path)}: {old!r} → {new!r}" for path, old, new in preview.changes)
            if QtWidgets.QMessageBox.question(
                self, "Apply prepared dataset to training YAML?",
                f"Review exact fields:\n{changes or '(already configured)'}\n\n"
                + '\n'.join(preview.warnings) + '\n\nApply to unsaved YAML editor?',
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No, QtWidgets.QMessageBox.No,
            ) != QtWidgets.QMessageBox.Yes:
                return
            apply_prepared_dataset_change(document, preview, settings=self.settings)
            self.documentUpdated.emit()
            self.status.setText("Prepared selection applied to the unsaved training YAML; validate and save.")
        except Exception as exc:
            self.status.setText(f"Cannot apply prepared selection: {type(exc).__name__}: {exc}")

    def _sync(self, *_):
        busy = self.is_busy()
        if self.management_only:
            new_name = self.dataset_combo.currentText().strip()
            name_ok = (bool(new_name)
                       and (self.add_existing_check.isChecked()
                            or new_name not in self._known_dataset_names))
            inputs_ok = bool(self._files) or self.existing_dump_check.isChecked()
            self.import_button.setEnabled(not busy and name_ok and inputs_ok
                                          and bool(self.data_type.text().strip()))
            self.prepare_next_button.setEnabled(not busy and bool(self._last_imported_name))
            self.import_another_button.setEnabled(not busy)
            self.prepare_dataset_combo.setEnabled(not busy)
            self.prepare_type_combo.setEnabled(not busy and bool(self.prepare_dataset_combo.currentData()))
            self.prepare_refresh.setEnabled(not busy)
            self.reprocess_check.setEnabled(not busy)
            self.use_prepared_button.setEnabled(not busy and bool(self._last_prepared_name))
        else:
            self.import_button.setEnabled(not busy)
        self.preview_button.setEnabled(
            not busy and (not self.management_only or
                          (self._active_source() is not None and self.pipeline_combo.count() > 0)))
        self.execute_button.setEnabled(not busy and self._preview is not None)
        self.apply_button.setEnabled(not busy and self.input_combo.currentData() is not None)
        self.dataset_combo.setEnabled(not busy)
        self.sections.setEnabled(not busy)


__all__ = ['DatasetPreparationWidget']
