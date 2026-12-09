# Developer verification and regression tests

Run commands from an editable checkout after installing `python -m pip install -e ".[dev]"`
and checking `python -m pip check`. Qt-dependent tests need an installed Qt binding and an offscreen
platform if running headless.

```powershell
python -m pytest -q
$env:QT_QPA_PLATFORM = 'offscreen'
python -m pytest -q tests/qt
Remove-Item Env:QT_QPA_PLATFORM
python -m pytest --collect-only -q
```

The `tests/qt/test_legacy_training_widgets.py` and
`tests/qt/test_training_workflow_compatibility.py` files intentionally cover
still-supported compatibility widgets rather than the current standalone
layout. New standalone acceptance checks belong under descriptive test names
such as `test_training_overview.py`, `test_training_jobs_widget.py` and
`test_standalone_app.py`.

Before shipping, verify: an installed wheel outside the source checkout can
load package presets; a workspace can be explicitly initialized and selected;
existing workspace files survive update; developer `local.yml` overrides stay
separate from user workspace configuration; the queue worker receives the
correct workspace/config roots; no Qt import is required for CLI or core
application services. On Windows, additionally exercise the GUI with the
expected Qt binding and a real GPU model as needed.

Current manual GUI checklist: [Standalone app](../standalone_app.md) and
[Standalone training](../standalone_training.md). Queue/run identity work
not yet implemented is tracked in [Queue/run linking](queue_run_identity.md).
