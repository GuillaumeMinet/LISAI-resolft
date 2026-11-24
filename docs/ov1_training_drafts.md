# OV-1 — Working training setup drafts

`lisai.application.TrainingSetupDraft` is an application-layer holder for one workflow's editable YAML document and data selection. It owns **no new configuration schema** and never writes a reusable YAML. Maintain two independent instances (quick and benchmark) in a host.

```python
from lisai.application import (
    TrainingConfigDocument, TrainingSetupDraft,
    preview_training_draft, submit_training_draft,
)

# One unsaved working copy of an existing user configuration.
document = TrainingConfigDocument.open(settings, "hdn.yml")
draft = TrainingSetupDraft("quick", document, "quick_20261123_001",
                           restore_after_training=True)
document.update_field(("training", "n_epochs"), 200)
preview = preview_training_draft(draft, settings=settings)
submission = submit_training_draft(draft, preview, settings=settings)
# submission.config_path is a frozen YAML, not a queued job.
```

Quick `QuickTrainingRequest` now accepts either `source_config` (the original WF-2 API), `config_text`, or both. When both are supplied the text is **authoritative** and the file is *provenance*; both revisions are checked before submission. Without a file, preset/template drafts are supported; an optional `source_ref` records the packaged source identity without requiring it to exist as a writable file. The quick run's normal saved configuration includes `authored_config_sha256`, while keeping the historical `source_config_sha256` for file-backed runs. Restoring old runs still uses `snapshot_manifest_sha256` and the existing provenance marker.

`TrainingSetupDraft` carries only a snapshot name or `PreparedTrainingSelection`, not edited dataset YAML. `TrainingDraftPreview` binds to its current revision. Validation rejects changed YAML, changed data selection, stale source files, or modified snapshot data. Submission uses UX-3's `prepare_training_submission`; no queue record, training process, or `_quick` YAML is created.

The exact Quick HDN scientific constraints remain: fresh unsupervised LVAE, calibrated noise model, two independent recordings, and file-level splitting. The general benchmark workflow continues through `compose_training_setup()`.
