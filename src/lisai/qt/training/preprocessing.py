"""Reusable benchmark dataset preparation and prepared-output selection.

This is a Qt view of WF-3: dataset registration, the existing PreprocessRun
engine and explicit, revision-protected edits to TrainingConfigDocument.
No source selection or preprocessing occurs implicitly when opening a dataset.
"""
from __future__ import annotations

from pathlib import Path

import yaml
from qtpy import QtCore, QtWidgets

from lisai.application import (
    apply_prepared_dataset_change, list_prepared_inputs, list_preprocess_config_sources,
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
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(QtWidgets.QLabel(
            ("Dataset management · Register source recordings or run an explicitly reviewed "
             "preprocessing pipeline." if self.management_only else
             "Develop and Benchmark · Register sources, preprocess with a saved/reviewed "
             "pipeline, then deliberately bind prepared data to the training YAML."), self))
        dataset_row = QtWidgets.QHBoxLayout()
        self.dataset_combo = QtWidgets.QComboBox(self)
        self.dataset_combo.setEditable(True)
        self.dataset_combo.setInsertPolicy(QtWidgets.QComboBox.NoInsert)
        self.dataset_combo.setMinimumWidth(210)
        self.dataset_refresh = QtWidgets.QPushButton("Refresh datasets", self)
        dataset_row.addWidget(QtWidgets.QLabel("Dataset:", self))
        dataset_row.addWidget(self.dataset_combo, 1)
        dataset_row.addWidget(self.dataset_refresh)
        layout.addLayout(dataset_row)

        self.sections = QtWidgets.QTabWidget(self)
        layout.addWidget(self.sections, 1)
        self._build_sources()
        self._build_preprocess()
        self._build_prepared()
        if self.management_only:
            # Selection belongs to DatasetLibraryWidget; management never edits training YAML.
            self.sections.removeTab(2)
        self.status = QtWidgets.QLabel("Select an existing dataset or register source recordings.", self)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.dataset_refresh.clicked.connect(self.refresh)
        self.dataset_combo.currentTextChanged.connect(self._dataset_changed)
        self.refresh()

    @property
    def dataset_name(self):
        return self.dataset_combo.currentText().strip()

    def is_busy(self):
        return self._source_worker is not None or self._process_worker is not None

    def _build_sources(self):
        page = QtWidgets.QWidget(self)
        form = QtWidgets.QVBoxLayout(page)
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
            "Register source (copy selected files; or use existing dump folder)", page)
        form.addWidget(self.import_button)
        self.import_button.clicked.connect(self.register_source)
        form.addStretch(1)
        self.sections.addTab(page, "1 · Sources")

    def _build_preprocess(self):
        page = QtWidgets.QWidget(self)
        layout = QtWidgets.QVBoxLayout(page)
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
            ["Type / key", "Role", "Train", "Val", "Test", "Readiness"])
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
        for i in range(self.config_combo.count()):
            if str(pipeline) in self.config_combo.itemText(i):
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
        dataset = self.dataset_name
        kind = self.data_type.text().strip()
        if not dataset or not kind:
            self.status.setText("Choose a dataset name and data type.")
            return
        if QtWidgets.QMessageBox.question(
            self, "Register benchmark source",
            f"Register source {kind!r} for dataset {dataset!r}? "
            + (f"Copy {len(self._files)} source TIFFs into LISAI." if self._files else
               "Use the already populated dump folder; no files will be copied."),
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
        self.status.setText(f"Registered {result.dataset_name}/{result.data_type}: {result.n_files} recordings.")
        self.catalogChanged.emit()
        self.refresh()

    def _worker_done(self, attribute, worker):
        if getattr(self, attribute) is worker:
            setattr(self, attribute, None)
        worker.deleteLater()
        self.busyChanged.emit(self.is_busy())
        self._sync()

    def _operation_failed(self, message):
        self.status.setText(message)

    def refresh(self):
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
        self._invalidate_preview()
        self.refresh_sources()
        self.refresh_prepared()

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
            text = self.preprocess_yaml.toPlainText().strip()
            cfg = yaml.safe_load(text)
            if not isinstance(cfg, dict):
                raise ValueError("Load or edit a preprocessing YAML first.")
            if cfg.get('dataset_name') != self.dataset_name:
                raise ValueError("Preprocessing YAML dataset_name differs from selected dataset. Review YAML.")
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
        self._invalidate_preview()
        self.status.setText("Preprocessing in progress (input and output folders are locked in this window)…")
        self.busyChanged.emit(True)
        self._sync()
        worker.start()

    def _preprocess_succeeded(self, result):
        self.status.setText(f"Preprocessing completed: {result}")
        self.catalogChanged.emit()
        self.refresh_prepared()
        if not self.management_only:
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
                cell.setToolTip('\n'.join(item.warnings) or 'Modern preprocessing manifest verified')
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
            self.status.setText("No training-ready input. Inspect readiness details (including legacy data) above.")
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

    def _sync(self):
        busy = self.is_busy()
        self.import_button.setEnabled(not busy)
        self.preview_button.setEnabled(not busy)
        self.execute_button.setEnabled(not busy and self._preview is not None)
        self.apply_button.setEnabled(not busy and self.input_combo.currentData() is not None)
        self.dataset_combo.setEnabled(not busy)
        self.sections.setEnabled(not busy)


__all__ = ['DatasetPreparationWidget']
