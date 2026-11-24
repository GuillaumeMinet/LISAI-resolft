# Overview-first LISAI Training — OV-3 / OV-4

## Baseline and purpose

Apply `LISAI_OV_3.patch` and `LISAI_OV_4.patch`, in that order, **after OV-2**.
The approved `LISAI_Overview_First_Training_UX_Mock.html` is the target. OV-3
extracts host-independent data/restore controls; OV-4 puts them in the two
training overviews. OV-5 adds a shared Jobs list and real local-session monitoring.
The optional OV-5 ImSwitch-style patch adds QDarkStyle and compact native Qt
sections without requiring the discarded OV-6 visual redesign.

## Native standalone app

Launch with `python -m lisai.app --workspace <path>` on a machine with the
optional Qt/pyqtgraph dependencies and a Qt binding installed.

The top-level app retains **Training** and **Inference**. Training now has
**Train and Restore**, **Develop and Benchmark**, and a shared **Jobs**
tab. Both workflows open collapsed, with a **Data** summary, a
**Configuration** summary and a persistent right-hand **Training overview**
containing validation, Start training and View Jobs. Only one section expands
at a time; the Data and Configuration selections remain independent.

### Train and Restore

- Expand Data > **Use existing** to select a previously created quick snapshot.
  Snapshot use performs a full integrity check; merely listing snapshots does
  not hash every recording.
- Expand Data > **Create new** to add TIFFs or a folder using the standalone
  host's file picker. Pick recording format (TYX/YX) and optionally a snapshot
  name, then explicitly **Create quick snapshot**. Inputs are copied, retained,
  and **not registered** in the dataset registry.
- Expand Configuration to browse Saved / Presets / Examples / Templates and
  edit Main / Advanced / Raw YAML. This edits a **working document**, not the
  original source file. The task filter is available in the browser.
- The compact **After training** panel keeps Auto restore visible and expands
  completed-run controls on request. It can restore using a completed run,
  retry a partial restoration or open a saved prediction in Inference.
  Automatic restoration is selected by a checkbox, not a separate training
  implementation.
- Validate before Start: unsupervised HDN/LVAE, a calibrated noise model and
  **at least two separate recordings** remain required. Other tasks can be
  inspected in the editor but are **not** secretly enabled for quick training.

### Develop and Benchmark

- Expand Data to browse registered datasets and choose prepared input and
  optionally GT. The existing Dataset Library shows representations and split
  counts, and keeps Create / import / prepare in a separate management view.
- The chosen data never rewrites the saved training YAML; it is composed into
  the effective config only when validating/submitting.
- Configuration has the same shared editor as Train and Restore, but **its
  working document is independent**.

### Submission and jobs

Both workflows invoke OV-1's `preview_training_draft()` and
`submit_training_draft()`, which use UX-3's immutable submission snapshots.
Start automatically runs preflight if the user has not clicked Validate;
Validate remains available for an explicit preview. The source YAML is not
saved or overwritten at Start. Each preview is bound to
its YAML, selected data and source revision and is revalidated at submission.

For OV-5, a single `TrainingJobsWidget` owns the one `TrainingMonitorWidget`
and subscribes to one `TrainingSession`: real live logs, Stop, Force Stop and
Open run folder, plus actual persisted completed runs where available. No
queue submission or fabricated curves are shown. The local session still
executes at most one job.

## Component map

| Component | Responsibility |
| --- | --- |
| `lisai.qt.training.data_panels.QuickTrainingDataWidget` | Quick snapshot browse / create; host file chooser signals |
| `...BenchmarkTrainingDataWidget` | Registered dataset inspect/select/prepare via existing Dataset Library |
| `...QuickRestorationPanel` | Completed-run restore/retry and prediction handoff, no job log |
| `lisai.qt.training.configuration_workspace.TrainingConfigurationWorkspace` | Source browser and unsaved scientific editor, one document |
| `lisai.qt.training.overview.TrainingOverviewWidget` | Collapsed sections, live summary, validation and submission |
| `lisai.app.training_page.StandaloneTrainingPage` | Host TIFF dialogs, two workflows, shared Jobs tab |
| `lisai.qt.training.compact_section.CompactSection` | Compact collapsed summary / native expanded group, host-theme neutral |
| `lisai.app.theme.install_standalone_theme` | QDarkStyle integration at standalone application boundary only |

All reusable `lisai.qt` components remain independent of ImProcess and the
standalone app; scientific operations stay in `lisai.application`.

## Verification

Run focused checks (with Qt in the environment for offscreen tests):

```powershell
pytest tests/application/test_ov34_qt_boundaries.py
pytest tests/qt/test_ov34_overview.py
python -m lisai.app --workspace E:/lisai
```

On Windows, verify the two-editor independence, one-expanded-section behavior,
source YAML preservation, benchmark input/GT selection, file import and quick
snapshot creation, quick launch preflight, Stop/Force Stop in Jobs, restoration
and Inference handoff, and workspace-switch unsaved-draft prompts for **both**
workflows. Verify at a 1450×900 window first. For the ImSwitch-style OV-5 replacement, use
`scripts/capture_ov5_imswitch_style.py` and `docs/ov5_imswitch_style.md`
for detailed screenshot and platform checks.
