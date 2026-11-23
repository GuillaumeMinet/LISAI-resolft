# UX-3 — Shared training submission snapshots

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
# UX-5 will pass this plan to the current TrainingSession/QProcess.
```

The snapshot is retained under the active runner queue root, normally
`<workspace>/.lisai/queue/submitted_configs/`, or `LISAI_QUEUE_ROOT` if set.
A companion `.submission.json` records the workspace, source reference and
SHA-256 of the frozen YAML. Neither a queue job nor a run is created.

The same low-level `lisai.infra.training_snapshots.write_training_config_snapshot`
now handles `lisai_runner queue submit` and `queue submit-sweep`. The CLI still
records its source config and creates queue records as before. Later, a queue
adapter may accept an already-frozen submission instead of copying YAML again.

The saved run's `config_train.yml` remains the resolved execution artifact.
The submission snapshot covers **configuration bytes only**, not the dataset
or calibrated noise-model content. Those inputs must still be validated before
execution. Immediate submissions are retained; queue cleanup continues to own
only snapshots attached to its queue jobs.

No training-engine or `TrainingConfig` model changes are introduced.
