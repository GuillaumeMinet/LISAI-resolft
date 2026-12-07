"""Shared Jobs workspace, backed only by real local session and saved runs.

One TrainingMonitorWidget owns all live log subscriptions, Stop and Force Stop.
Historical runs use on-disk logs, when present, never an illustrative history.
"""
from __future__ import annotations

from qtpy import QtCore, QtGui, QtWidgets

from lisai.application.jobs import LocalTrainingJobs
from lisai.application.job_artifacts import discover_active_run_dir
from lisai.application.runs import RunFilters
from lisai.runs.schema import RUN_STATUSES
from lisai.qt.training.monitor import TrainingMonitorWidget
from lisai.qt.training.curves import TrainingCurvesWidget
from lisai.qt.training.validation_images_v3 import ValidationImagesWidget


class TrainingJobsWidget(QtWidgets.QWidget):
    """Jobs page shared by both overview-first workflows."""

    def __init__(self, settings, session, parent=None, *, provider=None):
        super().__init__(parent)
        self.settings = settings
        self.session = session
        self.provider = provider or LocalTrainingJobs(settings, session)
        self._live_curves_dir = None
        self.setObjectName("trainingJobsPage")
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        head = QtWidgets.QHBoxLayout()
        heading = QtWidgets.QVBoxLayout()
        title = QtWidgets.QLabel("Jobs", self)
        title.setObjectName("trainingPageTitle")
        heading.addWidget(title)
        desc = QtWidgets.QLabel(
            "One place to monitor training started from either workflow.", self)
        desc.setObjectName("trainingPageSubtitle")
        heading.addWidget(desc)
        head.addLayout(heading, 1)
        self.backend_label = QtWidgets.QLabel("Local TrainingSession", self)
        self.backend_label.setObjectName("trainingPill")
        head.addWidget(self.backend_label)
        self.details_button = QtWidgets.QPushButton("Execution details…", self)
        self.details_button.clicked.connect(self._execution_details)
        head.addWidget(self.details_button)
        root.addLayout(head)

        self.splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal, self)
        self.splitter.setChildrenCollapsible(False)
        root.addWidget(self.splitter, 1)
        left = QtWidgets.QFrame(self.splitter)
        left.setObjectName("jobsListCard")
        left.setFrameShape(QtWidgets.QFrame.StyledPanel)
        left.setMinimumWidth(240)
        left.setMaximumWidth(380)
        left_layout = QtWidgets.QVBoxLayout(left)
        left_title = QtWidgets.QLabel("Training jobs", left)
        left_title.setObjectName("jobsPanelTitle")
        left_layout.addWidget(left_title)
        # Compact filters: search + dataset + status + recent limit. The active
        # local session stays visible regardless of history filters.
        filters = QtWidgets.QGroupBox("Filter runs", left)
        filter_layout = QtWidgets.QVBoxLayout(filters)
        filter_layout.setSpacing(5)
        self.search_edit = QtWidgets.QLineEdit(filters)
        self.search_edit.setObjectName("jobSearchEdit")
        self.search_edit.setPlaceholderText("Search experiment or run ID…")
        self.search_edit.setAccessibleName("Search saved training runs")
        filter_layout.addWidget(self.search_edit)
        self.dataset_filter = QtWidgets.QComboBox(filters)
        self.dataset_filter.setObjectName("jobDatasetFilter")
        self.dataset_filter.setAccessibleName("Filter saved runs by dataset")
        filter_layout.addWidget(self.dataset_filter)
        opts = QtWidgets.QHBoxLayout()
        self.status_filter = QtWidgets.QComboBox(filters)
        self.status_filter.setObjectName("jobStatusFilter")
        self.status_filter.setAccessibleName("Filter saved runs by status")
        self.status_filter.addItem("All statuses", None)
        for code in RUN_STATUSES:
            self.status_filter.addItem(code.replace("_", " ").capitalize(), code)
        opts.addWidget(self.status_filter, 2)
        self.recent_filter = QtWidgets.QComboBox(filters)
        self.recent_filter.setObjectName("jobRecentFilter")
        self.recent_filter.setAccessibleName("Number of recent saved runs")
        for label, limit in (("Recent 25", 25), ("Recent 100", 100), ("All", None)):
            self.recent_filter.addItem(label, limit)
        opts.addWidget(self.recent_filter, 1)
        filter_layout.addLayout(opts)
        left_layout.addWidget(filters)
        self.job_list = QtWidgets.QListWidget(left)
        self.job_list.setObjectName("trainingJobList")
        self.job_list.setSpacing(3)
        self.job_list.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        left_layout.addWidget(self.job_list, 1)
        self.catalog_message = QtWidgets.QLabel(
            "Browse recorded training runs, including failed and stopped. "
            "The active local session is always shown; the queue is separate.", left)
        self.catalog_message.setObjectName("trainingHint")
        self.catalog_message.setWordWrap(True)
        left_layout.addWidget(self.catalog_message)
        refresh = QtWidgets.QPushButton("Refresh runs", left)
        refresh.clicked.connect(self.refresh_history)
        left_layout.addWidget(refresh)
        self.splitter.addWidget(left)

        detail_frame = QtWidgets.QFrame(self.splitter)
        detail_frame.setObjectName("jobsDetailCard")
        detail_frame.setFrameShape(QtWidgets.QFrame.StyledPanel)
        detail = QtWidgets.QVBoxLayout(detail_frame)
        title_line = QtWidgets.QHBoxLayout()
        info = QtWidgets.QVBoxLayout()
        self.title = QtWidgets.QLabel("No training jobs", detail_frame)
        self.title.setObjectName("jobsPanelTitle")
        info.addWidget(self.title)
        self.subtitle = QtWidgets.QLabel("Start training from either workflow.", detail_frame)
        self.subtitle.setObjectName("trainingHint")
        self.subtitle.setWordWrap(True)
        info.addWidget(self.subtitle)
        title_line.addLayout(info, 1)
        self.status = QtWidgets.QLabel("Idle", detail_frame)
        self.status.setObjectName("trainingPill")
        title_line.addWidget(self.status)
        detail.addLayout(title_line)

        attributes = QtWidgets.QHBoxLayout()
        self.dataset = self._metric(attributes, "DATASET")
        self.run = self._metric(attributes, "RUN")
        self.config = self._metric(attributes, "MODEL / CONFIG")
        detail.addLayout(attributes)
        self.message = QtWidgets.QLabel("", detail_frame)
        self.message.setWordWrap(True)
        self.message.setObjectName("trainingHint")
        detail.addWidget(self.message)

        actions = QtWidgets.QHBoxLayout()
        self.folder_button = QtWidgets.QPushButton("Open run folder", detail_frame)
        self.clear_button = QtWidgets.QPushButton("Clear finished session", detail_frame)
        actions.addWidget(self.folder_button)
        actions.addWidget(self.clear_button)
        actions.addStretch(1)
        detail.addLayout(actions)
        self.folder_button.clicked.connect(self._open_folder)
        self.clear_button.clicked.connect(self._clear_finished)

        self.tabs = QtWidgets.QTabWidget(detail_frame)
        self.tabs.setObjectName("trainingJobDetailTabs")
        detail.addWidget(self.tabs, 1)
        log_page = QtWidgets.QWidget(self.tabs)
        log_layout = QtWidgets.QVBoxLayout(log_page)
        log_layout.setContentsMargins(0, 10, 0, 0)
        self.monitor = TrainingMonitorWidget(session, log_page)
        # The Jobs page has one global Open Run Folder control. The monitor
        # remains the sole authority for Stop / Force Stop confirmation.
        self.monitor.folder_button.hide()
        self.monitor.setTitle("")
        log_layout.addWidget(self.monitor, 1)
        self.historical_log = QtWidgets.QPlainTextEdit(log_page)
        self.historical_log.setReadOnly(True)
        self.historical_log.setObjectName("trainingJobLog")
        log_layout.addWidget(self.historical_log, 1)
        self.tabs.addTab(log_page, "Log")
        self.curves = TrainingCurvesWidget(settings, self.tabs)
        self.curves_tab = self.tabs.addTab(self.curves, "Curves")
        self.validation = ValidationImagesWidget(settings, self.tabs)
        self.validation_tab = self.tabs.addTab(self.validation, "Validation images")
        self.tabs.currentChanged.connect(self._detail_tab_changed)
        self.curves_timer = QtCore.QTimer(self)
        self.curves_timer.setInterval(3000)
        self.curves_timer.timeout.connect(self._refresh_active_curves)
        self.curves_timer.start()
        self.validation_timer = QtCore.QTimer(self)
        self.validation_timer.setInterval(3000)
        self.validation_timer.timeout.connect(self._refresh_active_validation)
        self.validation_timer.start()
        self.tabs.addTab(self._future_panel(
            "Queue", "The current backend runs one local process. A queue provider "
            "is not connected, and no queue entries are created by Start."),
            "Queue · future")
        self.splitter.addWidget(detail_frame)
        self.splitter.setSizes([280, 860])
        self.splitter.setStretchFactor(0, 0)
        self.splitter.setStretchFactor(1, 1)

        self.job_list.currentItemChanged.connect(self._selected)
        self.search_edit.textChanged.connect(self._filter_changed)
        self.dataset_filter.currentIndexChanged.connect(self._filter_changed)
        self.status_filter.currentIndexChanged.connect(self._filter_changed)
        self.recent_filter.currentIndexChanged.connect(self._filter_changed)
        self.session.started_new.connect(self._session_started)
        self.session.changed.connect(self._session_changed)
        self.session.completed.connect(self._completed)
        self.provider.refresh()
        self._sync_datasets()
        self.refresh()

    @staticmethod
    def _metric(row, caption):
        column = QtWidgets.QVBoxLayout()
        label = QtWidgets.QLabel(caption)
        label.setObjectName("trainingMetricLabel")
        value = QtWidgets.QLabel("—")
        value.setObjectName("trainingMetricValue")
        value.setWordWrap(True)
        value.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        column.addWidget(label)
        column.addWidget(value)
        row.addLayout(column, 1)
        return value

    @staticmethod
    def _future_panel(name, explanation):
        panel = QtWidgets.QFrame()
        layout = QtWidgets.QVBoxLayout(panel)
        layout.addStretch()
        heading = QtWidgets.QLabel(name, panel)
        heading.setAlignment(QtCore.Qt.AlignCenter)
        layout.addWidget(heading)
        note = QtWidgets.QLabel(explanation, panel)
        note.setWordWrap(True)
        note.setAlignment(QtCore.Qt.AlignCenter)
        note.setObjectName("trainingHint")
        layout.addWidget(note)
        layout.addStretch()
        return panel

    def _sync_datasets(self):
        previous = self.dataset_filter.currentData()
        self.dataset_filter.blockSignals(True)
        self.dataset_filter.clear()
        self.dataset_filter.addItem("All datasets", None)
        for name in self.provider.available_datasets:
            self.dataset_filter.addItem(name, name)
        idx = self.dataset_filter.findData(previous)
        self.dataset_filter.setCurrentIndex(idx if idx >= 0 else 0)
        self.dataset_filter.blockSignals(False)

    def _filter_changed(self, *_):
        self.provider.set_filters(RunFilters(
            text=self.search_edit.text(), dataset=self.dataset_filter.currentData(),
            status=self.status_filter.currentData(), recent=self.recent_filter.currentData(),
        ))
        self.refresh()

    def refresh_history(self):
        self.provider.refresh()
        self._sync_datasets()
        self.refresh()

    def refresh(self):
        prior = self.job_list.currentItem().data(QtCore.Qt.UserRole) if self.job_list.currentItem() else None
        if prior is None:
            prior = "local" if self.session.has_started else None
        self.job_list.blockSignals(True)
        self.job_list.clear()
        selected_row = 0
        for index, job in enumerate(self.provider.jobs()):
            display = (job.display_status or job.status).capitalize()
            label = f"{job.label}\n{display} · {job.dataset or 'No dataset'}"
            item = QtWidgets.QListWidgetItem(label)
            item.setData(QtCore.Qt.UserRole, job.key)
            item.setToolTip(job.message or str(job.run_dir or ""))
            self.job_list.addItem(item)
            if job.key == prior:
                selected_row = index
        if self.job_list.count():
            self.job_list.setCurrentRow(selected_row)
            self.provider.select(self.job_list.currentItem().data(QtCore.Qt.UserRole))
        self.job_list.blockSignals(False)
        invalid_count = self.provider.invalid_metadata_count
        shown = sum(not job.is_local for job in self.provider.jobs())
        note = f"Showing {shown} of {self.provider.history_total} recorded runs."
        if invalid_count:
            note += f" Skipped {invalid_count} unreadable metadata file(s)."
        self.catalog_message.setText(self.provider.catalog_error or note)
        self._render_selected()

    def _selected(self, current, _previous):
        if current is not None:
            self.provider.select(current.data(QtCore.Qt.UserRole))
        self._render_selected()

    def _render_selected(self):
        job = self.provider.selected_job()
        if job is None:
            self.title.setText("No training jobs")
            self.subtitle.setText("No runs match these filters." if
                                  self.provider.history_total else
                                  "Start training from either workflow.")
            self.status.setText("Idle")
            self.message.setText(self.provider.catalog_error or "")
            for widget in (self.dataset, self.run, self.config):
                widget.setText("—")
            self.folder_button.setEnabled(False)
            self.clear_button.setEnabled(False)
            self.monitor.hide()
            self.historical_log.hide()
            self.curves.set_run(None)
            self.validation.set_run(None)
            return
        self.title.setText(job.label)
        self.subtitle.setText(f"{job.workflow or 'Local training'} · "
                              f"{job.mode or 'training'}")
        self.status.setText((job.display_status or job.status).capitalize())
        self.status.setProperty("jobStatus", job.status)
        self.status.style().unpolish(self.status)
        self.status.style().polish(self.status)
        self.dataset.setText(job.dataset or "—")
        self.run.setText(job.run_id or (str(job.run_dir) if job.run_dir else "Pending run discovery"))
        self.run.setToolTip(str(job.run_dir or ""))
        self.config.setText(job.config or "Saved run")
        self.message.setText(job.message)
        self.folder_button.setEnabled(self.provider.open_run_folder(job) is not None)
        self.clear_button.setEnabled(job.is_local and self.session.has_started
                                     and not self.session.is_active())
        self.monitor.setVisible(job.is_local)
        self.historical_log.setVisible(not job.is_local)
        # Curves are read from the selected job's run artifacts, never from
        # the working training editor or subprocess log.
        self.curves.set_run(self._job_curves_dir(job),
                            running=job.is_local and self.session.is_active())
        self.validation.set_run(self._job_curves_dir(job),
                                running=job.is_local and self.session.is_active())
        if not job.is_local:
            try:
                log = self.provider.log(job)
                self.historical_log.setPlainText(log if log is not None else
                                                 "Log not available for this saved run.")
            except (OSError, UnicodeError) as exc:
                self.historical_log.setPlainText(f"Could not read saved log: {exc}")

    def _job_curves_dir(self, job):
        if job.run_dir is not None:
            return job.run_dir
        if not job.is_local:
            return None
        # Preserve the last known folder for stopped/failed local sessions.
        if self._live_curves_dir is not None:
            return self._live_curves_dir
        if not self.session.is_active():
            return None
        plan = self.session.plan
        if plan is None:
            return None
        self._live_curves_dir = discover_active_run_dir(
            paths=self.curves.paths,
            dataset_name=getattr(plan, "dataset_name", None),
            experiment_name=getattr(plan, "experiment_name", None),
            models_subfolder=getattr(plan, "models_subfolder", None),
            existing_run_ids=getattr(self.session, "run_ids_before", ()),
            launched_at=getattr(self.session, "started_at", None),
        )
        return self._live_curves_dir

    def _detail_tab_changed(self, tab_index):
        if tab_index == self.curves_tab:
            self.curves.refresh(force=True)
        elif tab_index == self.validation_tab:
            self.validation.refresh(force=True)

    def _refresh_active_curves(self):
        if self.tabs.currentIndex() != self.curves_tab or not self.session.is_active():
            return
        selected = self.provider.selected_job()
        if selected is not None and selected.is_local:
            self.curves.set_run(self._job_curves_dir(selected), running=True)

    def _refresh_active_validation(self):
        if self.tabs.currentIndex() != self.validation_tab or not self.session.is_active():
            return
        selected = self.provider.selected_job()
        if selected is not None and selected.is_local:
            self.validation.set_run(self._job_curves_dir(selected), running=True)

    def _session_started(self):
        self._live_curves_dir = None
        self.provider._selected = "local"
        self.refresh()

    def _session_changed(self):
        # The log is updated only by the monitor's one log_appended subscription.
        # Refresh labels/status without scanning the run catalog or duplicating log.
        self.refresh()

    def _completed(self, _run_id):
        self.refresh_history()

    def _clear_finished(self):
        job = self.provider.selected_job()
        if job is None or not job.is_local or self.session.is_active():
            return
        self.session.reset_for_new_training()
        self.refresh_history()

    def _open_folder(self):
        job = self.provider.selected_job()
        if job is None:
            return
        folder = self.provider.open_run_folder(job)
        if folder is not None:
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(folder)))

    def _execution_details(self):
        QtWidgets.QMessageBox.information(
            self, "Local training backend",
            "LISAI uses one QProcess TrainingSession shared by both training workflows.\n"
            "Start freezes the effective YAML in submitted_configs; it does not create "
            "a scheduler queue job. Saved training history (including failed and "
            "stopped runs) is queried from the workspace metadata.")


__all__ = ["TrainingJobsWidget"]
