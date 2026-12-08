"""Small optional launch view for a host-composed TrainingWorkflowController."""
from qtpy import QtCore, QtWidgets


class TrainingLaunchWidget(QtWidgets.QWidget):
    jobsRequested = QtCore.Signal()

    def __init__(self, controller, parent=None):
        super().__init__(parent)
        self.controller = controller
        layout = QtWidgets.QVBoxLayout(self)
        self._status = QtWidgets.QLabel("Choose data and configuration.", self)
        self._status.setWordWrap(True)
        layout.addWidget(self._status)
        self._preview = QtWidgets.QPlainTextEdit(self)
        self._preview.setReadOnly(True)
        self._preview.setMaximumHeight(150)
        layout.addWidget(self._preview)
        row = QtWidgets.QHBoxLayout()
        self._validate = QtWidgets.QPushButton("Validate", self)
        self._start = QtWidgets.QPushButton("Start training", self)
        jobs = QtWidgets.QPushButton("View Jobs", self)
        for button in (self._validate, self._start, jobs):
            row.addWidget(button)
        layout.addLayout(row)
        self._validate.clicked.connect(self.validate)
        self._start.clicked.connect(self.start_training)
        jobs.clicked.connect(self.jobsRequested.emit)
        controller.changed.connect(self.refresh)
        self.refresh()

    def refresh(self, *_):
        enabled = self.controller.can_attempt_launch()
        self._validate.setEnabled(enabled)
        self._start.setEnabled(enabled)
        if self.controller.preview is None and self._preview.toPlainText():
            self._preview.clear()
            self._status.setText("Setup changed. Validate or Start training.")

    def validate(self):
        try:
            preview = self.controller.validate()
            self._preview.setPlainText(preview.effective_yaml)
            self._status.setText("Validated. " + "\n".join(preview.result.warnings))
            return preview
        except Exception as exc:
            self._status.setText(f"Cannot validate: {exc}")
            self._preview.clear()
            return None

    def start_training(self):
        preview = self.controller.preview or self.validate()
        if preview is None:
            return
        try:
            text = self.controller.confirmation_text(preview)
            if QtWidgets.QMessageBox.question(self, "Confirm training", text,
                    QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                    QtWidgets.QMessageBox.No) != QtWidgets.QMessageBox.Yes:
                return
            submission = self.controller.launch(preview)
            self._status.setText(f"Submitted {submission.submission_id}.")
            self.jobsRequested.emit()
        except Exception as exc:
            self._status.setText(f"Cannot start: {exc}")
