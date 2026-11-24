# Immutable training submission snapshots

A **submission** freezes a validated training YAML; it is **not** a queue job.
The public application service supports unsaved YAML text and saved YAML files:

```python
from lisai.application import prepare_training_submission, validate_training_submission

submission = prepare_training_submission(
    settings=settings,
    config_text=effective_yaml,        # or config_path=path
    source_config=original_yaml_path,  # optional provenance
)
plan = validate_training_submission(submission, settings=settings)
# The standalone passes the plan to its shared TrainingSession/QProcess.
```

The snapshot is retained under the active runner queue root, normally
`<workspace>/.lisai/queue/submitted_configs/`, or `LISAI_QUEUE_ROOT` if set.
A companion `.submission.json` records the workspace, source reference and
SHA-256 of the frozen YAML. Neither a queue job nor a run is created.

The same low-level `lisai.infra.training_snapshots.write_training_config_snapshot`
now handles `lisai_runner queue submit` and `queue submit-sweep`. The CLI still
records its source config and creates queue records as before. Later, a queue
adapter may accept an already-frozen submission instead of copying YAML again.

The saved run's `config_train.yaml` remains the resolved execution artifact.
The submission snapshot covers **configuration bytes only**, not the dataset
or calibrated noise-model content. Those inputs must still be validated before
execution. Immediate submissions are retained; queue cleanup continues to own
only snapshots attached to its queue jobs.

No training-engine or `TrainingConfig` model changes are introduced.

## Immediate training from the standalone application

The standalone Training workspace and Train and Restore now call
`prepare_training_submission(config_text=...)` after composing a validated
working setup. The returned `config_path` is used with the existing
`training_command()` and Qt `TrainingSession`. This *does not* create a
`QueueJob`; a future queue adapter can reference the same frozen file.
The older file-backed `commit_quick_training()` API remains for compatibility with
previously generated `_quick` configs, but new Qt quick launches use the
shared snapshot store.

## Three configuration artifacts and provenance

| Artifact | Role |
| --- | --- |
| Reusable user-owned YAML under `configs/training/` | Optional editable starting point, never overwritten by Start. |
| Unique immutable `.lisai/queue/submitted_configs/` YAML | Frozen, validated effective submission (with source reference and SHA-256). |
| Saved run's resolved `config_train.yaml` | Engine-owned record of what executed. |

The frozen YAML covers the **configuration bytes**; it does not independently
freeze all image content or calibration files. Their integrity/compatibility is
checked separately. A source-file edit or stale selected prepared data/snapshot
invalidates the previously reviewed preview. The queue runner can create jobs
from submissions, but the standalone's immediate Start does not enqueue a job.
