"""Compose a one-off training setup without modifying a saved YAML.

A benchmark dataset selection is session state, not an edit to the reusable
training configuration.  Only the effective YAML produced here is submitted to
training.  Full LISAI validation and mode preflight still run on that YAML.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from .config_document import TrainingConfigDocument
from .config_editor import validate_training_yaml_authoring, validate_training_yaml_text
from .prepared_data import PreparedTrainingSelection, validate_prepared_training_selection
from .noise_models import noise_model_normalization_warning
from .training import SavedTrainingPlan, _plan_from_resolved_training_config


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class EffectiveTrainingSetup:
    """Validated session preview; neither a saved config nor a queue job."""
    yaml_text: str
    base_revision: str
    selection: PreparedTrainingSelection | None
    field_changes: tuple[tuple[tuple[str, ...], Any, Any], ...]
    warnings: tuple[str, ...]
    plan: SavedTrainingPlan

    @property
    def effective_revision(self) -> str:
        return _digest(self.yaml_text)


def compose_training_setup(
    *, settings, config_text: str,
    selection: PreparedTrainingSelection | None = None,
) -> EffectiveTrainingSetup:
    """Apply the explicit data selection to a private YAML copy and preflight it.

    The base YAML's model, task, experiment and training parameters are never
    changed.  A GT selection cannot implicitly switch a task's supervised mode.
    """
    if not isinstance(config_text, str) or not config_text.strip():
        raise ValueError("Choose an existing training configuration or create a draft first.")
    placeholders = validate_training_yaml_authoring(config_text)
    if placeholders:
        raise ValueError("Training configuration contains placeholders: " + "; ".join(placeholders))
    try:
        body = yaml.safe_load(config_text)
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid training YAML syntax: {exc}") from exc
    if not isinstance(body, dict) or not isinstance(body.get("data"), dict):
        raise ValueError("Training YAML must contain a data mapping.")

    doc = TrainingConfigDocument.from_text(config_text)
    changes: list[tuple[tuple[str, ...], Any, Any]] = []
    warnings: tuple[str, ...] = ()
    if selection is not None:
        validate_prepared_training_selection(selection, settings=settings)
        task = body.get("experiment", {}).get("task", {})
        task = task if isinstance(task, dict) else {}
        task_name = str(task.get("name", ""))
        supervised = (bool(task.get("supervised", False)) if task_name == "denoising_hdn"
                      else task_name in {"denoising_care", "denoising_unetrcan"}
                      or bool(body["data"].get("paired", False)))
        if supervised and selection.target_key is None:
            raise ValueError("This supervised training configuration requires an explicit GT selection.")
        if not supervised and selection.target_key is not None:
            raise ValueError("The selected configuration is unsupervised; remove the GT selection or choose a supervised configuration.")

        for section, values in selection.training_fields().items():
            for field, value in values.items():
                path = (section, field)
                before = doc.read_field(path)
                if before != value:
                    doc.update_field(path, value)
                    changes.append((path, before, value))
        # Prevent deprecated aliases from restoring stale paths after applying
        # the canonical data.input/data.target overlay.
        for alias in ("inp", "gt"):
            if alias in body["data"]:
                path = ("data", alias)
                previous = doc.read_field(path)
                if previous is not None:
                    doc.update_field(path, None)
                    changes.append((path, previous, None))
        warnings = selection.warnings

    advisory = noise_model_normalization_warning(doc.yaml_text)
    if advisory:
        warnings = (*warnings, advisory)

    resolved = validate_training_yaml_text(doc.yaml_text, settings)
    preflight_path = Path(settings.TRAINING_CONFIG_DIR) / "_training_setup_preview.yml"
    plan = _plan_from_resolved_training_config(
        resolved, settings=settings, config_path=preflight_path,
    )
    return EffectiveTrainingSetup(
        yaml_text=doc.yaml_text, base_revision=_digest(config_text),
        selection=selection, field_changes=tuple(changes), warnings=warnings,
        plan=plan,
    )


def revalidate_training_setup(
    preview: EffectiveTrainingSetup, *, settings, config_text: str,
    selection: PreparedTrainingSelection | None,
) -> EffectiveTrainingSetup:
    """Refuse stale editor/selection state before publishing a submission."""
    if _digest(config_text) != preview.base_revision or selection != preview.selection:
        raise RuntimeError("Dataset or training parameters changed since preview; validate again.")
    current = compose_training_setup(settings=settings, config_text=config_text,
                                     selection=selection)
    if (current.effective_revision != preview.effective_revision
            or current.plan.mode != preview.plan.mode
            or current.plan.dataset_name != preview.plan.dataset_name):
        raise RuntimeError("Effective training setup changed since preview; validate again.")
    return current


__all__ = ["EffectiveTrainingSetup", "compose_training_setup", "revalidate_training_setup"]
