"""Workflow-specific working configurations and safe, previewed submissions.

The draft is a small application-layer state holder, not a competing config
schema. ``TrainingConfigDocument.yaml_text`` remains the single authoring buffer;
prepared-data selections and quick-snapshot identities are held separately.
Neither preview nor selection modifies a reusable YAML or adds a queue job.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .config_document import TrainingConfigDocument
from .prepared_data import PreparedTrainingSelection
from .train_restore import (
    QuickTrainingPreflight, QuickTrainingRequest,
    preview_quick_training, validate_quick_training_preflight,
)
from .training_setup import (
    EffectiveTrainingSetup, compose_training_setup, revalidate_training_setup,
)
from .submissions import TrainingSubmission, prepare_training_submission


Workflow = Literal["quick", "benchmark"]


@dataclass
class TrainingSetupDraft:
    """One workflow's independent unsaved working session.

    ``data_selection`` is a snapshot name for quick workflows and a validated
    PreparedTrainingSelection for benchmark workflows. The config source path
    (if any) is provenance, not an implicit destination for writes.
    """

    workflow: Workflow
    document: TrainingConfigDocument | None = None
    data_selection: str | PreparedTrainingSelection | None = None
    restore_after_training: bool = False
    experiment_name: str | None = None
    split_seed: int | None = None

    def __post_init__(self) -> None:
        if self.workflow not in ("quick", "benchmark"):
            raise ValueError("Unknown training workflow.")
        self._check_selection()

    def _check_selection(self) -> None:
        if self.workflow == "quick":
            if self.data_selection is not None and (not isinstance(self.data_selection, str)
                                                    or not self.data_selection.strip()):
                raise TypeError("Quick selection must be a snapshot name.")
        elif self.data_selection is not None and not isinstance(self.data_selection, PreparedTrainingSelection):
            raise TypeError("Benchmark selection must be a PreparedTrainingSelection.")

    @property
    def revision(self) -> str:
        """Cheap invalidation token: never reads TIFFs or modifies disk."""
        self._check_selection()
        document = self.document
        if document is None:
            doc_parts = (None,)
        else:
            doc_parts = (document.yaml_text, document.source_kind, document.source_ref,
                         str(document.save_path), document.saved_revision)
        parts = (self.workflow, doc_parts, repr(self.data_selection),
                 self.restore_after_training, self.experiment_name, self.split_seed)
        return hashlib.sha256(repr(parts).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class TrainingDraftPreview:
    """Validated derived setup, tied to a particular working-draft revision."""

    revision: str
    workflow: Workflow
    result: QuickTrainingPreflight | EffectiveTrainingSetup

    @property
    def effective_yaml(self) -> str:
        if self.workflow == "quick":
            import yaml
            return yaml.safe_dump(self.result.effective_config, sort_keys=False, allow_unicode=True)
        return self.result.yaml_text


def _source_path(draft: TrainingSetupDraft, *, settings) -> Path | None:
    document = draft.document
    if document is None or document.save_path is None:
        return None
    # Existing documents must still refer to the same saved bytes. In-memory
    # edits are permitted, but external changes require deliberate reload.
    from .config_editor import managed_training_config_path

    path = managed_training_config_path(settings, document.save_path)
    if not path.is_file():
        raise FileNotFoundError("Source training YAML disappeared. Reload or Save As.")
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != document.saved_revision:
        raise RuntimeError("Source training YAML changed on disk. Reload or Save As.")
    return path


def preview_training_draft(draft: TrainingSetupDraft, *, settings) -> TrainingDraftPreview:
    if draft.document is None or not draft.document.yaml_text.strip():
        raise ValueError("Choose an existing configuration or create a working draft first.")
    source = _source_path(draft, settings=settings)
    if draft.workflow == "quick":
        if not isinstance(draft.data_selection, str) or not draft.data_selection:
            raise ValueError("Select or create a quick snapshot first.")
        result = preview_quick_training(QuickTrainingRequest(
            snapshot_name=draft.data_selection,
            source_config=source,
            source_ref=draft.document.source_ref,
            config_text=draft.document.yaml_text,
            experiment_name=draft.experiment_name,
            split_seed=draft.split_seed,
            restore_after_training=draft.restore_after_training,
        ), settings=settings)
    else:
        draft._check_selection()
        result = compose_training_setup(
            settings=settings, config_text=draft.document.yaml_text,
            selection=draft.data_selection,
        )
    return TrainingDraftPreview(draft.revision, draft.workflow, result)


def revalidate_training_draft(
    draft: TrainingSetupDraft, preview: TrainingDraftPreview, *, settings,
) -> str:
    """Reject stale drafts and external files before creating submission files."""
    if draft.workflow != preview.workflow or draft.revision != preview.revision:
        raise RuntimeError("Training setup changed since preview; validate again.")
    _source_path(draft, settings=settings)
    if preview.workflow == "quick":
        return validate_quick_training_preflight(
            preview.result, settings=settings, config_text=draft.document.yaml_text,
        )
    current = revalidate_training_setup(
        preview.result, settings=settings, config_text=draft.document.yaml_text,
        selection=draft.data_selection,
    )
    return current.yaml_text


def submit_training_draft(
    draft: TrainingSetupDraft, preview: TrainingDraftPreview, *, settings,
) -> TrainingSubmission:
    """Freeze a reviewed session into the existing runner-compatible store.

    This does not start a process, create a queue job, or alter user-authored
    configurations. External data must still be checked at execution time.
    """
    yaml_text = revalidate_training_draft(draft, preview, settings=settings)
    return prepare_training_submission(
        settings=settings, config_text=yaml_text,
        source_config=_source_path(draft, settings=settings),
    )


__all__ = [
    "TrainingSetupDraft", "TrainingDraftPreview", "preview_training_draft",
    "revalidate_training_draft", "submit_training_draft",
]
