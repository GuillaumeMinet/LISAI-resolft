# Standalone LISAI application

The optional, native Qt application offers **Training**, **Inference** and **Noise Models**.
It runs independently of ImSwitch/ImProcess and shares LISAI's scientific
training, inference, dataset and model-management services.

## Install and launch

In a dedicated Python environment, install the standalone extra:

```powershell
python -m pip install "lisai[app]"
lisai-app
# Or choose an initialized workspace for this launch:
lisai-app --workspace E:/lisai
```

For GPU acceleration, install compatible CUDA-enabled PyTorch first; see the
[installation guide](installation.md). Developers may instead run
`python -m pip install -e ".[app]"` from the checkout. The module invocation
`python -m lisai.app` remains supported. `--config-root PATH` is an optional
explicit experiment-config directory override. An existing workspace can be
chosen or created from the GUI.

### Remembered workspace

Without `--workspace`, the GUI first tries the **last successfully opened
workspace**, stored per user via `QSettings("LISAI", "Standalone")` at
`workspace/last_opened`. If it has moved or become invalid, the chooser shows
the previous path and its validation error instead of silently selecting a
different workspace. Changing workspace from inside LISAI updates the saved
default. Passing `--workspace` overrides it for that *one launch* without
changing the remembered preference.

This GUI preference is separate from `LISAI_HOME`, CLI workspace selection,
Python `Settings`, and source-checkout developer `local.yml`. The application
does not rewrite those settings when a GUI workspace is selected. Changing a
workspace or exiting respects unsaved training documents and active
training/inference/model operations.

## Training

Training contains **Train and Restore**, **Develop and Benchmark** and
**Jobs**. The two setup pages have independently editable Data and
Configuration sections with a persistent right-hand launch summary, while
Jobs owns the single live training monitor and metadata-backed run history,
including failed and stopped runs, with search, dataset, status and recent filters.
The default UI is **not** the older Data → Configuration → Training
three-stage widget. See [Standalone training](standalone_training.md).

## Inference

Open one unambiguous **YX** or explicitly labeled **TYX** TIFF. Select an
installed promoted model or a saved training run, adjust inference options,
and run `lisai.predict(..., return_info=True)` in a Qt worker. The viewer
shows original and prediction side by side; results can be saved from the
already computed array via the atomic TIFF saver with alignment and provenance
metadata. No intermediate TIFF is needed for NumPy inference. Source-frame
indices (including dropped or black-output edges for temporal models) are
reported rather than pretending predictions exist for all source frames.

The integrated Model Manager opens within Inference and does not discard the
chosen input when returning. A change in model, options, or workspace
invalidates a previously computed prediction. The reusable widgets are:

- `InferenceControlsWidget`: model/run/options selection, not a viewer.
- `ImageComparisonWidget`: grayscale input/prediction visualization, not a
  model loader.
- `ModelManagerWidget`: local models and online catalog/install operations.
- `InferenceWorker`: Qt execution of public `lisai.predict()`.
- `lisai.app.inference_page`: standalone Open / Run / Save and result handoff.

Input axes are deliberately conservative; this is not a general Z/channel
selector. Model prediction is not cancellable with a fake progress percentage.
The viewer does not invent a spatial alignment transform. See
[Inference services](inference_services.md),
[Reusable inference controls](inference_controls_qt.md) and
[Image comparison](image_comparison_qt.md).

## ImSwitch-style appearance

Only the standalone launcher calls `lisai.app.theme.install_standalone_theme()`.
It installs optional **QDarkStyle** (included in `lisai[app]`), giving native Qt
controls the ImSwitch dark appearance. The training setup uses compact
collapsed disclosure rows (small text chevron + selected value) and a
native `QGroupBox` when expanded, inspired by ImSwitch2's MoNaLISA
`CompactSection`. Expanding/collapsing keeps the same child Qt widgets and
unsaved documents alive. Saved configuration browser entries show relative
paths, with details on hover.

Reusable `lisai.qt` widgets must **inherit their embedding host's stylesheet**.
In particular, an ImProcess/ImSwitch host should *not* call
`install_standalone_theme()`.

## Screenshots and manual checks

```powershell
$env:QT_QPA_PLATFORM = 'offscreen'
python -m pytest -q tests/qt/test_compact_sections_and_theme.py tests/qt/test_gui_workspace_persistence_and_refinements.py
python scripts/capture_standalone_gui.py --workspace E:/lisai --out qt_screenshots
Remove-Item Env:QT_QPA_PLATFORM
python -m lisai.app
```

Inspect the actual Qt windows at 1500×900, 1200×800, and Windows HiDPI
scaling; font metrics and dropdown/scroll behavior depend on the binding and
platform. Screenshot capture does **not** verify neural-network execution.
Manual checks should include workspace recall and invalid-path fallback,
unsaved-document warnings, live Jobs Stop/Force Stop, and TIFF→prediction→save
on a suitable training/inference environment.
