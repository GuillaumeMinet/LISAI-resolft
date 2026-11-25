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

1. **Load data** — review and preview paired reference and noisy TIFFs.
2. **Create histogram** — normalization and histogram parameters; optional
   **Export histogram…** inside this step only.
3. **Fit GMM** — fitting progress and explicit **Save as new noise model…**
   after successful fit (NM-3).

The current implementation loads and previews real TIFF pairs, creates
histograms and holds their results in the unsaved creation session. **It does
not yet fit GMMs or save a new calibration** (NM-3). Subprocess scratch files
are used only for computation and transport. No partial calibration is
registered or published. Interactive histogram/GMM diagnostics will be
expanded in NM-4.

The existing [Python calibration API](noise_model_calibration.md) continues
to create complete models independently of the new GUI.

### Load data and create a histogram (NM-2)

Select a **reference (high-SNR)** TIFF and a **noisy observation** TIFF,
or two folders containing TIFFs. Both images in a pair must have matching
`YX` or `NYX` dimensions. A source TIFF stack contributes corresponding
frames. Source registration in the LISAI dataset registry is not required.

Click **Review correspondences** and inspect the reference/observation table.
Three pairing modes are available:

- **Exact match:** case-insensitive matching of relative filenames without
  their `.tif`/`.tiff` suffix. A pair of explicitly chosen single files is
  accepted regardless of filename.
- **Partial match:** use shared filename identifier tokens while excluding
  common role tokens (`ref`, `gt`, `noisy`, etc.). Nonunique identifiers are
  left unmatched until manually resolved; all observations remain available
  in each editable row.
- **Name sorting:** naturally sort both file lists and propose corresponding
  positions. Inspect each proposed row; missing observations remain unpaired.

Only explicitly accepted correspondences are loaded. Reusing one observation
for two references is rejected, but unmatched extra files do not block a
calibration when at least one valid pair remains.

**Step 1** shows the selected real TIFF pair, with pair/frame navigation,
independent image contrast and wheel zoom. Decoding is off the GUI thread.

**Step 2** exposes the established HDN histogram parameters:
`norm_sig_to_obs`, `normalize_everything`, `clip`, optional center crop and
`histogram_bins`. Clicking **Create histogram** launches the same numerical
pipeline in a separate local Python process. The process communicates only
through a private temporary directory, which is cleaned up when it ends;
its result is retained in the current unsaved GUI session. Real log messages
and the computed two-dimensional histogram are shown in the contextual viewer.
If computation fails, its error is reported without creating a model.

**Export histogram… (optional)** appears only in the expanded histogram step
after a current result exists. It saves a user-chosen `.npy` file in the
same three-channel format as `Histogram.npy`; it never registers a noise model
and is not necessary for GMM fitting. Changes to pairing or histogram
parameters mark previously computed results **outdated**, requiring a new
histogram before export/fitting. Exiting or switching workspaces with an
unsaved histogram requires confirmation; active operations block transitions.

**GMM fitting and Save as new noise model remain NM-3.** NM-2 neither creates
`GMM.npz`, `calibration.json`, nor a persistent noise-model folder.
