"""Reusable, toolkit-independent application services.

Importing this module does not import Qt or ImProcess. Computation stays in
existing LISAI backend APIs; these helpers provide discovery and orchestration.
"""

from .catalogs import (
    find_new_completed_run,
    get_installed_model_card,
    get_installed_model_names,
    list_hdn_noise_models,
    list_reusable_training_datasets,
    list_usable_training_runs,
)
from .config_editor import (
    list_user_training_configs,
    managed_training_config_path,
    save_training_yaml_text,
    validate_training_yaml_text,
    validate_training_yaml_authoring,
)
from .config_document import TrainingConfigDocument
from .configs import (list_config_sources, open_existing_document, create_document_from_source)
from .datasets import (TrainingRecording, TrainingDatasetEntry, DatasetPreparationCandidate,
                       list_dataset_preparation_candidates, DatasetChangePreview,
                       list_training_datasets, training_recording_sources,
                       preview_dataset_change, apply_dataset_change)
from .training_setup import (EffectiveTrainingSetup, compose_training_setup, revalidate_training_setup)
from .setup_drafts import (TrainingSetupDraft, TrainingDraftPreview,
                           preview_training_draft, revalidate_training_draft, submit_training_draft)
from .submissions import (TrainingSubmission, prepare_training_submission,
                          validate_training_submission, load_training_submission)
from .training import (
    SavedTrainingPlan,
    plan_for_saved_training_config,
    plan_for_training_config,
    training_command,
    quick_hdn_training_command,
    quick_hdn_training_document,
)
from .quick_snapshots import (QuickTrainingSnapshot, QuickSnapshotSummary, list_quick_snapshot_summaries,
                              create_quick_training_snapshot,
                              load_quick_training_snapshot, list_quick_training_snapshots)
from .train_restore import (QuickTrainingRequest, QuickTrainingPreflight, RestorePlan, RestoreResult,
                            preview_quick_training, commit_quick_training, validate_quick_training_preflight,
                            plan_restore_from_run, restore_quick_training)
from .dataset_sources import (RegisteredSource, register_training_dataset_source,
                              list_registered_sources)
from .preprocessing import (PreprocessPipelineOption, PreprocessConfigSource,
                            PreprocessingPreflight, list_preprocess_pipelines,
                            list_preprocess_config_sources, preview_preprocessing,
                            run_preprocessing)
from .prepared_data import (PreparedInputOption, PreparedReadiness, PreparedDatasetChangePreview,
                            PreparedTrainingSelection, select_prepared_training_data,
                            prepared_pair_compatibility_warnings,
                            validate_prepared_training_selection,
                            list_prepared_inputs, preview_prepared_dataset_change,
                            apply_prepared_dataset_change)
from .workspace import create_workspace, validate_workspace
from .noise_models import (NoiseModelEntry, list_noise_model_entries,
                           noise_model_normalization_warning)
from .runs import RunFilters, RunQueryResult, RunSummary, list_runs
from .jobs import TrainingLaunchRequest, JobSnapshot
from .inference import InferenceSelection, resolve_inference_selection
from .inference_io import (InferenceProvenance, TiffInputInfo, load_inference_tiff,
                           save_prediction_tiff)

__all__ = [
    "EffectiveTrainingSetup", "compose_training_setup", "revalidate_training_setup",
    "TrainingSetupDraft", "TrainingDraftPreview", "preview_training_draft",
    "revalidate_training_draft", "submit_training_draft",
    "TrainingSubmission", "prepare_training_submission", "validate_training_submission", "load_training_submission",
    "RegisteredSource", "register_training_dataset_source", "list_registered_sources",
    "PreprocessPipelineOption", "PreprocessConfigSource", "PreprocessingPreflight",
    "list_preprocess_pipelines", "list_preprocess_config_sources",
    "preview_preprocessing", "run_preprocessing",
    "PreparedInputOption", "PreparedReadiness", "PreparedDatasetChangePreview", "list_prepared_inputs",
    "PreparedTrainingSelection", "select_prepared_training_data", "validate_prepared_training_selection",
    "prepared_pair_compatibility_warnings",
    "preview_prepared_dataset_change", "apply_prepared_dataset_change",
    "create_workspace", "validate_workspace",
    "QuickTrainingRequest", "QuickTrainingPreflight", "RestorePlan", "RestoreResult",
    "preview_quick_training", "commit_quick_training", "validate_quick_training_preflight", "plan_restore_from_run",
    "restore_quick_training",
    "QuickTrainingSnapshot", "QuickSnapshotSummary", "list_quick_snapshot_summaries",
    "create_quick_training_snapshot",
    "load_quick_training_snapshot", "list_quick_training_snapshots",
    "find_new_completed_run", "get_installed_model_card", "get_installed_model_names",
    "list_hdn_noise_models", "list_reusable_training_datasets", "list_usable_training_runs",
    "list_user_training_configs", "managed_training_config_path", "save_training_yaml_text",
    "validate_training_yaml_text", "validate_training_yaml_authoring", "TrainingConfigDocument",
    "list_config_sources", "open_existing_document", "create_document_from_source",
    "TrainingRecording", "TrainingDatasetEntry", "DatasetPreparationCandidate",
    "list_dataset_preparation_candidates", "DatasetChangePreview",
    "list_training_datasets", "training_recording_sources",
    "preview_dataset_change", "apply_dataset_change",
    "SavedTrainingPlan", "plan_for_saved_training_config",
    "quick_hdn_training_command", "quick_hdn_training_document", "plan_for_training_config",
    "training_command", "NoiseModelEntry", "list_noise_model_entries", "noise_model_normalization_warning",
    "TrainingLaunchRequest", "JobSnapshot",
    "RunFilters", "RunQueryResult", "RunSummary", "list_runs",
    "InferenceSelection", "resolve_inference_selection", "InferenceProvenance",
    "TiffInputInfo", "load_inference_tiff", "save_prediction_tiff",
]
