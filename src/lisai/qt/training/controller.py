"""Layout-free coordination of one local training draft and shared session."""
from __future__ import annotations

import importlib.util

from qtpy import QtCore

from lisai.application import (
    TrainingSetupDraft,
    list_usable_training_runs,
    preview_training_draft,
    revalidate_training_draft,
    submit_training_draft,
    training_command,
    validate_training_submission,
)
from lisai.qt.training_session import get_training_session


class TrainingWorkflowController(QtCore.QObject):
    """One workspace-bound draft. Hosts own layout and confirmation dialogs.

    Call set_data_selection/set_document on panel signals. Validate before
    displaying confirmation_text, then pass that exact preview to launch.
    The application-owned session, not this controller, owns the subprocess.
    """

    changed = QtCore.Signal()
    submitted = QtCore.Signal(object)

    def __init__(self, settings, parent=None, *, workflow="quick", session=None,
                 is_busy=None):
        super().__init__(parent)
        self.settings = settings
        self.session = session if session is not None else get_training_session()
        self.draft = TrainingSetupDraft(workflow=workflow)
        self.preview = None
        self._is_busy = is_busy or (lambda: False)
        self.session.changed.connect(self.changed)

    def invalidate(self):
        self.preview = None
        self.changed.emit()

    def set_data_selection(self, selection):
        self.draft.data_selection = selection
        self.invalidate()

    def set_document(self, document):
        self.draft.document = document
        self.invalidate()

    def set_restore_after_training(self, enabled):
        self.draft.restore_after_training = bool(enabled)
        self.invalidate()

    def can_attempt_launch(self):
        return (not self.session.is_active() and not self._is_busy()
                and self.draft.document is not None
                and bool(self.draft.document.yaml_text.strip())
                and (self.draft.workflow == "benchmark" or bool(self.draft.data_selection)))

    def _ensure_idle(self):
        if self.session.is_active():
            raise RuntimeError("A local training process is already active. See Jobs.")
        if self._is_busy():
            raise RuntimeError("Finish the active import or restoration first.")

    def validate(self):
        self.preview = None
        try:
            self._ensure_idle()
            self.preview = preview_training_draft(self.draft, settings=self.settings)
        finally:
            self.changed.emit()
        return self.preview

    def confirmation_text(self, preview):
        self._ensure_idle()
        revalidate_training_draft(self.draft, preview, settings=self.settings)
        if self.draft.workflow == "quick":
            text = (f"Train HDN on snapshot {self.draft.data_selection!r}?\n"
                    "The original configuration will not be modified.")
        else:
            plan = preview.result.plan
            text = (f"{plan.mode}: {plan.experiment_name} using {plan.dataset_name}?\n"
                    "The effective YAML will be frozen as a submission snapshot.")
        if preview.result.warnings:
            text += "\n\nAdvisory warnings:\n" + "\n".join(
                f"- {message}" for message in preview.result.warnings)
        return text

    def launch(self, preview, *, on_completed=None):
        """Freeze and start the exact confirmed draft; recheck after confirmation."""
        self._ensure_idle()
        revalidate_training_draft(self.draft, preview, settings=self.settings)
        for dependency in ("torch", "h5py", "tensorboard"):
            if importlib.util.find_spec(dependency) is None:
                raise RuntimeError(f"Training needs {dependency!r}; install LISAI [full].")
        submission = submit_training_draft(self.draft, preview, settings=self.settings)
        plan = validate_training_submission(submission, settings=self.settings)
        command = training_command(self.settings, plan)
        run_ids_before = {run["run_id"] for run in list_usable_training_runs(self.settings)}
        self.session.start(settings=self.settings, plan=plan, command=command,
                           run_ids_before=run_ids_before, run_dir=plan.run_dir,
                           on_completed=on_completed, workflow_origin=self.draft.workflow)
        self.preview = None
        self.submitted.emit(submission)
        self.changed.emit()
        return submission
