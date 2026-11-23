# UX-5 — Training sessions and immutable submissions

## What changed

The standalone LISAI Training tab is **session-centered**, with two workflows:

- **Develop and Benchmark:** **Data** → **Configuration** → **Training**. Select
  prepared input and optional GT independently of YAML. Load a reusable config
  or create a draft; edit scientific settings in Guided/Raw YAML. **Validate and
  preview** the effective setup and **Start training** without saving the base.
  **Save setup as…** is a separate optional action.
- **Train and Restore:** keep the >=2-recording Quick HDN rule, stable quick
  snapshot, preview, existing model config, and restoration retry. Newly started
  quick runs use the same submission snapshot store; existing WF-2 `_quick`
  config API/files and completed runs remain usable.

## Backend composition

```python
from lisai.application import (
    compose_training_setup, revalidate_training_setup,
    prepare_training_submission, validate_training_submission,
    training_command,
)

preview = compose_training_setup(
    settings=settings,
    config_text=editor.document.yaml_text,
    selection=dataset_selection,  # may be None for a config-owned input
)
# preview.yaml_text is an independent effective YAML, not a mutation of editor.
# The selected dataset wins for data/routing keys; scientific parameters remain.
latest = revalidate_training_setup(
    preview, settings=settings,
    config_text=editor.document.yaml_text,
    selection=dataset_selection,
)
submission = prepare_training_submission(
    settings=settings, config_text=latest.yaml_text,
    source_config=editor.current_path,  # optional provenance only
)
plan = validate_training_submission(submission, settings=settings)
command = training_command(settings, plan)
# Start with the existing Qt TrainingSession or another host-managed executor.
```

`compose_training_setup` uses the existing YAML editor/update functions and
LISAI's full resolver. It guards supervised/unsupervised input/GT compatibility
and run mode restrictions; it does not change task/model modes automatically.
The validated selection has a revision token to reject stale registry/manifest/
file state. The GUI also guards external modification of its source YAML.

## Three configuration artifacts

| Artifact | Purpose |
| --- | --- |
| Reusable YAML under `configs/training/` | User-owned, editable, optional. Never overwritten by Start. |
| Snapshot under `.lisai/queue/submitted_configs/` | Unique, frozen submission; retains configuration hash and source provenance. |
| Resolved config saved with the training run | Existing engine-owned execution record. |

The queue root follows `LISAI_QUEUE_ROOT` if set. A snapshot is **not a queue
job**, and no `queued/` record is created by Start. The existing
`lisai_runner queue submit` uses the same underlying snapshot writer; a future
`enqueue_submission` adapter can reference a previously frozen snapshot.

### Save setup vs Save base YAML

The editor's **Save base YAML** acts on its current reusable document. The
Training stage's **Save setup as…** creates a *new* reusable YAML with the
chosen dataset and all working edits. The latter never changes the editor's
base document or a source file. The schema hint is rebased to its destination.

## Compatibility and explicit limitations

- Existing CLI training (file-based), runner submissions, run IDs and saved run
  configs remain unchanged.
- Continue/retrain still require the existing run-origin constraints and an
  explicit GUI confirmation. Overwrite=true is refused as before.
- No migration is introduced for older prepared data: valid older layouts are
  **Ready — legacy**, while valid modern outputs are **Verified**.
- Quick HDN still requires at least two independent files. No splitting of a
  single timelapse is implemented.
- GPU and interactive Windows Qt validation remain separate from the tests that
  can run in a headless environment without Qt installed.

## Test commands

```powershell
python -m pytest -q tests/application/test_ux5_training_setup.py
$env:QT_QPA_PLATFORM = 'offscreen'
python -m pytest -q tests/qt/test_ux5_training_session.py tests/qt/test_wf4_workflows.py
```
