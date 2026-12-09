# Changelog

## 0.3.0 — First PyPI release (planned)

- Package LISAI for pip installation, with a standalone Qt application, optional
  feature extras, a `lisai-app` launcher and `lisai doctor` environment diagnostics.
- Expose reusable inference and training interfaces for external hosts; provide
  independent ImProcess Restore and experimental Training plugins.
- Improve HDN inference with caching, precision and batching controls, progress
  reporting, stochastic samples and GPU memory diagnostics.
- Provide workspace-aware configuration, model management, training workflows
  and noise-model calibration in the standalone application.
- Simplify scientific dependencies and regression tests; preserve publication
  scripts and historical environments in `publication/`.

## Archived publication version

The original publication code is archived at
[Zenodo (22924956)](https://doi.org/10.5281/zenodo.22924956), Git tag
`v.0.2.0`, commit `b5e2b6e`. See [publication reproducibility](publication/README.md).
