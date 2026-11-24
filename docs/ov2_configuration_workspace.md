# OV-2 — Shared configuration browser and editor

`lisai.qt.training.configuration_workspace.TrainingConfigurationWorkspace` is a standalone, host-independent `QWidget`. It contains a configuration **browser** at left and a shared working YAML **editor** at right. It is not a training launcher, a separate YAML model, or an ImProcess-specific panel.

```python
from lisai.qt.training.configuration_workspace import TrainingConfigurationWorkspace

# Instantiate one per workflow. Each has its own independent YAML document.
quick_config = TrainingConfigurationWorkspace(settings)
benchmark_config = TrainingConfigurationWorkspace(settings)
quick_config.documentChanged.connect(on_quick_document_changed)
benchmark_config.documentChanged.connect(on_benchmark_document_changed)
```

Use the same underlying `TrainingConfigDocument`, catalog and schema field generators as the existing Qt training editor. The UI offers **Saved / Presets / Examples / Templates** with a task filter; source browsing never edits source files. A preset/template is created as an unsaved working copy. Selecting a new source prompts when the current working text differs from its starting point. Switching a task filter does not replace the working document.

The editor has three views over that *one* document:

- **Main parameters** — curated schema-backed task fields (HDN βKL/noise model, upsampling factor/temporal window, epochs and experiment name as applicable); no dataset routing fields
- **Advanced** — the full scientific grouped editor with its own scrolling area
- **Raw YAML** — complete text, including invalid intermediate edits until corrected

`Reset` restores the last loaded source working text, while **Save as…** creates an explicit reusable YAML and preserves preset/template schema-header rebasing. The Noise Models tool opens as an internal full-width page; selecting a model updates the same document and returns to the same editor/workflow.

## Test independently

On Windows, with `lisai[qt]` and a Qt binding installed:

```powershell
python scripts/lisai_training_configuration_qt_demo.py E:/lisai
```

This is intentionally **not wired into the app's two existing training workflows yet**; OV-3 and OV-4 will compose the new Data selectors and overview around the shared editor. The current `TrainingConfigEditorWidget` keeps its original API/layout when `workspace_mode=False`, preserving existing Training UI until integration.
