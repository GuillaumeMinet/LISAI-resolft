# Reusable Qt widgets and host integration

The reusable widgets in `lisai.qt` are separate from the standalone
`lisai.app` shell and have no ImProcess dependency. They receive explicit
workspace `Settings`. Core scientific services live in `lisai.application`
without importing Qt. Only a standalone GUI should install LISAI's optional
application-wide QDarkStyle stylesheet.

## Current training building blocks

| Component | Role |
| --- | --- |
| `lisai.qt.training.overview.TrainingOverviewWidget` | Overview cards, summaries, preflight and launch UI |
| `lisai.qt.training.data_panels.QuickTrainingDataWidget` | Unregistered snapshot selection/import; host file-picker signals |
| `lisai.qt.training.data_panels.BenchmarkTrainingDataWidget` | Reusable registered data inspection/preparation |
| `lisai.qt.training.data_panels.QuickRestorationPanel` | Completed-run restoration/retry and prediction handoff |
| `lisai.qt.training.configuration_workspace.TrainingConfigurationWorkspace` | Saved/preset/example/template browser and working YAML editor |
| `lisai.qt.training.jobs.TrainingJobsWidget` | Shared local Jobs view and one monitor |
| `lisai.qt.training.compact_section.CompactSection` | Collapsed summary / expanded native QGroupBox; no global theme |
| `lisai.qt.training_session.TrainingSession` | QProcess execution and real lifecycle/log signals |

For example, a host may instantiate one configuration workspace per
training workflow (separate working documents):

```python
from lisai.qt.training.configuration_workspace import TrainingConfigurationWorkspace

quick_config = TrainingConfigurationWorkspace(settings)
benchmark_config = TrainingConfigurationWorkspace(settings)
quick_config.documentChanged.connect(on_quick_change)
benchmark_config.documentChanged.connect(on_benchmark_change)
```

The browser uses `TrainingConfigDocument`, `list_config_sources()` and the
scientific schema-backed field editor. Main, Advanced and Raw YAML are *views
of one document*. A host must not rewrite the source config merely because
the user chooses a prepared dataset. Compose data into an effective YAML for
submission using the application services instead.

### Existing compatibility widget

`lisai.qt.training.workspace.TrainingWorkspaceWidget(settings, recordings=())`
remains importable for hosts that use its **Data / Configuration / Training**
three-stage UI. The older `TrainingPanel`, `TrainingDialog`,
`TrainingMonitorWidget` and `show_training_dialog` exports remain supported
where present. **These are not the default standalone training layout.**
The old widget's editing and process-lifecycle tests are retained as
compatibility coverage until the public API is deliberately deprecated.
Avoid creating duplicate monitors when a host uses the newer Jobs workspace.

## Noise Models workspace

`lisai.qt.noise_models.NoiseModelsWorkspace(settings)` provides a reusable
Browse/Create workspace. Browse uses the existing `NoiseModelsPanel` to list
saved calibration files and display metadata/available diagnostic PNGs.
Create mode provides three compact sections (Load data / Create histogram /
Fit GMM), real paired-TIFF/histogram previews, a local QProcess worker for
histogram generation and GMM fitting, and explicit, transactional model saving.
The active creation session is unsaved until Save; interactive diagnostic
plots are a separate enhancement. Hosts can embed the workspace directly
without installing an application-wide theme.

The Qt workspace emits `modelUseRequested(name, enable_normalization)` only
when a host sets an explicit selection context. It never edits a training
configuration itself. The embedding host is responsible for remembering which
training editor requested the model, applying that selection to the correct
in-memory document, and returning to its workflow. Direct browsing is
read-only. No embedded Qt widget installs a global theme.

## Inference building blocks

`InferenceControlsWidget` exposes `inference_selection()` and change/model
management signals, `ModelManagerWidget` emits installed/changed model events,
and `ImageComparisonWidget` shows input/prediction arrays without reading TIFFs.
See [Inference controls](inference_controls_qt.md) and
[Image comparison](image_comparison_qt.md) for sample usage and their typed
contracts. A host owns file dialogs, thread execution, completion/stop safety,
prediction invalidation and result presentation.

## Standalone shell and embedding boundaries

`lisai.app.training_page.StandaloneTrainingPage` owns the quick file/folder
pickers, workflow/Jobs composition and Inference handoff.
`lisai.app.inference_page` owns standalone TIFF dialogs, inference worker and
Save behavior. Neither is required to embed `lisai.qt` widgets in another app.

Do not create a second YAML schema, split planner, prediction implementation,
queue job, or QDarkStyle installation inside an embeddable widget. The
standalone uses one `TrainingSession` for the two training workflows; submitted
YAML snapshots are independent of the queue runner.

## Testing

```powershell
$env:QT_QPA_PLATFORM = 'offscreen'
python -m pytest -q tests/qt/test_training_workflow_compatibility.py tests/qt/test_legacy_training_widgets.py
python -m pytest -q tests/qt/test_configuration_workspace.py tests/qt/test_inference_controls.py tests/qt/test_image_comparison.py
Remove-Item Env:QT_QPA_PLATFORM
```

A real Qt binding, pyqtgraph and PySide6/PyQt-compatible installation are
required for GUI tests; importing the scientific package without Qt must
remain supported.

### Noise-model diagnostic viewers (NM-4)

`lisai.qt.noise_models.diagnostics.NoiseDiagnosticsViewer` is independent of
`lisai.app` and of ImProcess. It accepts in-memory `Histogram.npy`-format
arrays with optional `GMM.npz` parameter dictionaries via `set_arrays`, or an
existing model folder via `set_model_directory`. The widget uses pyqtgraph
from the `lisai[qt]` extras, follows the host's Qt palette, and never saves
or fits anything. Missing interactive artifacts fall back to saved PNG/SVG
plots. `lisai.qt.noise_models.image_view.ArrayImageView` is a separate
reusable TIFF-preview widget with independent contrast and wheel zoom.
The underlying CPU-only probability evaluation is
`lisai.application.noise_diagnostics` and has no Qt dependency.
