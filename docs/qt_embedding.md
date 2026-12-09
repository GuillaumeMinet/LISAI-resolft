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

`InferenceControlsWidget` provides one complete collapsible inference panel (model selection, quality parameters and speed optimization). HDN controls are integrated and shown only for HDN models. Hosts supply their own workspace, input and execution. Use `allow_individual_samples=False` for hosts that cannot publish samples. `set_running(True)` starts diagnostic feedback; `set_diagnostics(plan=..., timing=..., memory=..., plan_details=..., memory_details=...)` updates only supplied display fields, without changing inference options. `set_running(False)` leaves the last diagnostics intact.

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

## Host-composable workflow contract (IP-1)

All imports below are optional Qt imports. The host provides a `QApplication`,
its own Qt binding (install `lisai[qt,full]`), an explicit workspace `Settings`,
and layout/navigation. No global stylesheet, `lisai.app` imports, panel registry,
or host-specific result types are required. All widget operations and signal
connections belong on the GUI thread. Do not construct widgets in inference
workers. The training controller owns a draft, not a view or process.

| Public component / constructor | Inputs and state | Signals / actions | Workspace transition |
| --- | --- | --- | --- |
| `qt.inference.InferenceControlsWidget(settings, parent=None, *, allow_individual_samples=True)` | `get_values()`, partial `set_values(dict)`, `select_model(name, source=...)`, `selected_model_is_hdn()`, `inference_selection()`, `set_running(bool)`, `set_diagnostics(...)` | `selectionChanged()`, `optionsChanged()`, `manageModelsRequested()`, `refresh_catalog()` | `set_settings(settings)` clears model identity, retains other overrides; host blocks switching while its runner is active. |
| `qt.inference.HDNInferenceOptionsWidget(parent=None)` (compatibility; not needed with the shared panel) | `get_values()`, partial `set_values(dict)`, `set_hdn_available(bool)`; sample count 0 inherits model setting, legacy batch 0 maps to 1 | `optionsChanged()` | No workspace binding; host controls applicability via selected model metadata. Inactive state exports neutral options. |
| `qt.model_manager.ModelManagerWidget(settings, parent=None)` | `selected_model_name()`, `is_installed(name)`, `is_busy()` | `modelsChanged()`, `modelInstalled(name)`, `backRequested()`, `refresh_local()`, `refresh_online()`, `cancel_action()` | `set_settings(settings)` only when idle; `shutdown()` cancels download/waits for active install. |
| `qt.training.data_panels.QuickTrainingDataWidget(settings, parent=None)` | `set_recordings(recordings, data_format=None)`, `add_recordings(recordings)`, `selected_snapshot_name`, `selection_description`, `has_pending_recordings`, `is_busy()` | `selectionChanged(name_or_None)`, `busyChanged(bool)`, `chooseFilesRequested()`, `chooseFolderRequested()`, `create_snapshot()`, `refresh_snapshots()` | Reconstruct when idle; ask before losing pending recordings; `shutdown()` waits for atomic snapshot write. |
| `qt.training.data_panels.BenchmarkTrainingDataWidget(settings, parent=None)` | prepared selection provided via signal; `is_busy()` | `selectionChanged(selection)`, `busyChanged(bool)`, `refresh()`, `show_existing()`, `show_create()` | Reconstruct when idle. |
| `qt.training.configuration_workspace.TrainingConfigurationWorkspace(settings, parent=None, *, document=None, dataset_provider=None, experiment_provider=None)` | `document`, `set_document(document, confirm_discard=True)`, `has_unsaved_changes`, `save_as()`, `noise_model_needs_normalization()`, `use_noise_model(name, enable_normalization=False)` | `documentChanged(document)`, `sourceChanged(source)`, `configSaved(path)`, `manageNoiseModelsRequested()`, `refresh_sources()`, `refresh_noise_models()` | Reconstruct after resolving Save As / Discard / Cancel; do not overwrite a working document when a noise model is saved. |
| `qt.training.controller.TrainingWorkflowController(settings, parent=None, *, workflow='quick', session=None, is_busy=None)` | `draft`, `preview`, `set_data_selection(selection)`, `set_document(document)`, `set_restore_after_training(bool)`, `can_attempt_launch()` | `changed()`, `submitted(submission)`; `validate()`, `confirmation_text(preview)`, `launch(preview, on_completed=None)` | Reconstruct along with workspace-bound draft only when session and host workers are idle. |
| `qt.training.launch.TrainingLaunchWidget(controller, parent=None)` | Displays the controller's validation/confirmation UI; no subprocess of its own | `jobsRequested()`, `refresh()`, `validate()`, `start_training()` | Reconstruct with controller; optional, hosts may provide their own buttons/dialogs. |
| `qt.training.jobs.TrainingJobsWidget(settings, session, parent=None, *, provider=None)` | `session` (one application-owned instance), optional provider | `refresh_history()`, `refresh()`; owns Stop/Force Stop, logs, curves and validation views | Reconstruct when idle, reuse the same session. |
| `qt.noise_models.NoiseModelsWorkspace(settings, parent=None)` | `is_busy()`, `has_unsaved_changes`, `browse_for_configuration(label, needs_normalization=...)`, `clear_request_context()` | `modelSaved(name)`, `busyChanged(bool)`, `modelUseRequested(name, enable_normalization)`, `refresh()`, `shutdown()` | `set_settings(settings, discard_unsaved=False)` rejects unsaved results unless explicitly discarded and rejects active computation/preview. |
| `qt.training.data_panels.QuickRestorationPanel(settings, parent=None)` | `set_snapshot(name)`, `restore_after_training`, `is_busy()` | `resultsReady(result)`, `openRestoredRequested(result, path)`, `busyChanged(bool)`, `training_completed(run_id, snapshot_name, auto_restore=False)`, `refresh_runs()`, `restore()` | Optional standalone-style restoration; reconstruct only when idle. ImProcess keeps its own prediction/publication pipeline. |
| `qt.training_session.get_training_session()` | `is_active()`, `snapshot()`, status and workspace state | `changed()`, `started_new()`, `log_appended(text)`, `completed(run_id)`, `request_stop(force=False)` | Application-owned; do not create a new session when a dock closes. No workspace transition during active training. |

`TrainingWorkflowController.validate()` returns a revision-bound application
preview. Present `confirmation_text(preview)` and on explicit approval call
`launch(preview)`. Launch revalidates the draft and source files after the
confirmation, freezes a submission, and starts the shared session. A host may
call `validate()` on Start without a preceding manual validation. Validation
and submission do not modify reusable YAML or create a queue job. Use the same
controller for the standalone and any embedding host. Do not copy its launch
sequence into a plugin.

For example, the following creates independent panels; the caller decides
whether they are tabs, splitters, dock widgets or separate windows:

```python
from lisai.application import TrainingRecording
from lisai.qt.training.controller import TrainingWorkflowController
from lisai.qt.training.launch import TrainingLaunchWidget
from lisai.qt.training.data_panels import QuickTrainingDataWidget
from lisai.qt.training.configuration_workspace import TrainingConfigurationWorkspace
from lisai.qt.training.jobs import TrainingJobsWidget
from lisai.qt.training_session import get_training_session
from lisai.qt.noise_models import NoiseModelsWorkspace

session = get_training_session()
data = QuickTrainingDataWidget(settings)
noise = NoiseModelsWorkspace(settings)
controller = TrainingWorkflowController(
    settings, session=session, is_busy=lambda: data.is_busy() or noise.is_busy(),
)
config = TrainingConfigurationWorkspace(
    settings, dataset_provider=lambda: controller.draft.data_selection,
)
jobs = TrainingJobsWidget(settings, session)
launch = TrainingLaunchWidget(controller)
data.selectionChanged.connect(controller.set_data_selection)
config.documentChanged.connect(controller.set_document)
controller.set_document(config.document)
noise.modelSaved.connect(lambda _: config.refresh_noise_models())
data.busyChanged.connect(launch.refresh)
noise.busyChanged.connect(launch.refresh)
data.set_recordings([
    TrainingRecording('recording_a', array_a, ('T', 'Y', 'X')),
    TrainingRecording('recording_b', array_b, ('T', 'Y', 'X')),
])
# data.create_snapshot() is the user's explicit Create action.
# Layout, file-pickers, noise request routing and Jobs navigation are host-owned.
```

The `TrainingRecording` list is the actual selected input list; each `data`
array remains a whole recording. Arrays must be stable until snapshot creation
completes. LISAI validates the declared axes, chooses safe filenames and writes
an unregistered snapshot transactionally; the host does not export TIFFs or
register a training dataset. Mixed YX/TYX, ZYX and incompatible shapes are
rejected. Legacy path and named-array inputs remain supported.

For HDN inference, the HDN widget exports `hdn_num_samples`,
`publish_hdn_samples`, `hdn_performance_mode`, `hdn_precision`, `hdn_batch_size`.
These are presentation values, not a second model config. Hosts pass sample
count through `ApplyInferenceOverrides.lvae_num_samples`, publication intent
through `predict(return_samples=...)`, and execution choices through
`HDNPerformanceOptions` (`legacy` pins FP32/batch 1). The host retains its own
runner and output adapter. Never automatically retry a typed HDN OOM error.

### Ownership and transitions

Keep session and long-lived controller/drafts in an application-owned host
object. Hide model/training windows on close while work is active; a dock can
be rebuilt without starting another process or losing the draft. Only destroy
workspace-bound views when their workers are idle. Before changing workspace,
validate the candidate, block active inference/training/import/calibration or
model installation, offer Save As/Discard/Cancel for dirty configurations,
and ask before discarding pending recordings/calibration. On application exit,
call component `shutdown()` methods where present (not on mere hide) and let
`TrainingSession` perform its own cooperative stop / force-stop fallback.
An uncancellable transactional write/install must complete before teardown.

`tests/qt/test_host_composition.py` exercises this composition with offscreen
Qt; the normal standalone tests cover its use of the same controller. The
headless tests exercise typed-recording snapshots and import boundaries.

The inference panel includes a compute-device availability indicator. Hosts can
call `refresh_compute_status()` to refresh it; it does not change device policy
or modify the environment. The full CUDA computation check is available via
`lisai.diagnostics.check_environment()` or the `lisai doctor` command.
