# Noise Models workspace

Standalone LISAI provides a third top-level **Noise Models** tab alongside
Training and Inference. The widgets are under `lisai.qt`, have no ImProcess
imports and inherit the host Qt theme.

## Browse models

The left pane lists models under the selected workspace's `noise_models/`
folder. The right pane shows paths, availability of the saved GMM and
normalization files, optional `calibration.json` metadata, and the saved
`GMM_plot.png` when present. Calibration metadata and diagnostic plots are
optional for older models. Browsing does not load a network, fit a model or
assess scientific quality. Private hidden/staging directories are excluded.

**Training → Configuration → Tools · Noise Models…** opens Browse mode with
an explicit requesting editor. **Use in configuration** updates only that
working YAML and returns to its expanded Configuration section. A direct
visit to Noise Models does not enable the selection action. If
`normalization.load_from_noise_model` is disabled for an HDN configuration,
there is a separate explicit **Use noise-model normalization** option. A
non-blocking advisory appears in Training overview, validation and Start
confirmation unless enabled. Neither selecting nor inspecting a model
modifies the saved source YAML.

## Create new model

The creation mode uses three mutually exclusive compact sections and a
persistent right-hand contextual viewer:

1. **Load data** — preview of paired reference and noisy TIFFs (NM-2).
2. **Create histogram** — normalization and histogram parameters; optional
   **Export histogram…** inside this step only (NM-2).
3. **Fit GMM** — fitting progress and explicit **Save as new noise model…**
   after successful fit (NM-3).

The initial NM-1 implementation contains the native Qt layout and truthful
empty viewer states. **It does not yet load data, create histograms, fit GMMs
or write a new calibration.** Later steps will keep intermediate results in
the unsaved creation session and use private scratch files only as needed for
subprocess exchange. No partial calibration is registered or published.
Interactive histogram/GMM diagnostic views are planned for NM-4.

The existing [Python calibration API](noise_model_calibration.md) continues
to create complete models independently of the new GUI.
