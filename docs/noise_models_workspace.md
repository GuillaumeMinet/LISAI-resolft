# Noise Models workspace

Standalone LISAI provides a third top-level **Noise Models** tab alongside
Training and Inference. The widgets are under `lisai.qt`, have no ImProcess
imports and inherit the host Qt theme.

## Browse models

The left pane lists models under the selected workspace's `noise_models/`
folder. The right pane shows paths, availability of the saved GMM and
normalization files, optional `calibration.json` metadata, and interactive
histogram/GMM diagnostics when `Histogram.npy` and `GMM.npz` are available.
If a legacy model cannot supply interactive data, its saved `GMM_plot.png`
(or `GMM_plot.svg` where QtSvg is available) remains a fallback. Calibration metadata and diagnostic plots are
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
3. **Fit GMM** — device and GMM parameters, authentic subprocess logs,
   Stop/Force stop, and explicit **Save as new noise model…** after a successful fit.

The application loads real TIFF pairs, creates histograms and fits the original
HDN GMM, while keeping results in the current unsaved session. Subprocess
scratch files are used only for computation/transport and cleaned up best-effort.
No partial calibration is registered or published. Steps 2 and 3 now reuse the
same interactive conditional-histogram/GMM diagnostic widget used by Browse:
click a histogram signal row or choose a signal-bin index to inspect the
empirical observation probability density, overlaid with the HDN GMM
likelihood after fitting. The comparison evaluates the existing trained model
on CPU without refitting or changing calibration artifacts. Blank/empty signal
bins are identified without inventing measurements. Optional PNG/SVG plots
remain separately available for external use or legacy fallback.

The existing [Python calibration API](noise_model_calibration.md) continues
to create complete models independently of the new GUI.

### Load data and create a histogram

Select one or several **reference (high-SNR)** TIFFs and **noisy observation**
TIFFs (multi-select in **Files…**), or folders containing TIFFs. The file
field shows a count for multiple selections; hovering lists the paths. Both images in a pair must have matching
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

The review table has two columns (reference and editable observation); mouse
wheel scrolling does not change a correspondence unless its dropdown is open.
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
and the computed two-dimensional conditional histogram are shown in the
contextual viewer, with the conditional histogram and selected-bin density
side by side in equal-width, square-ish plot areas without a divider
between them. A vertical Qt splitter on the containing page adjusts the
height of the complete diagnostic area relative to model details (Browse)
or execution logs (Histogram and GMM creation). The signal-bin selector
sits below the shared plot row, keeping both graphs vertically aligned.
The histogram retains
equal X/Y data scaling, while the density curve uses independent axes.
If computation fails, its error is reported without creating a model.

**Export histogram… (optional)** appears only in the expanded histogram step
after a current result exists. It saves a user-chosen `.npy` file in the
same three-channel format as `Histogram.npy`; it never registers a noise model
and is not necessary for GMM fitting. Changes to pairing or histogram
parameters mark previously computed results **outdated**, requiring a new
histogram before export/fitting. Exiting or switching workspaces with an
unsaved histogram requires confirmation; active operations block transitions.

### Fit GMM and save explicitly

**Step 3** remains disabled until a current histogram exists. Select the Gaussian
component count, polynomial coefficient count, fitting epochs, batch size,
learning rate, minimum sigma, optional diagnostic plots, and device
(`auto`, `cpu`, `cuda`). **Fit GMM** reloads the accepted reference/observation
TIFFs and uses the same normalization/preparation as Step 2. Errors from missing
or incompatible source files are reported rather than hidden. There is no
requirement to register the TIFFs in a dataset.

A local `QProcess` runs the existing GMM optimizer and shows authentic stdout
loss updates. **Stop** requests termination; **Force stop** is available after
the stop request. Intermediate weights live only in a private scratch folder,
not inside `noise_models/`. The fit viewer plots only epoch/loss values actually emitted by the fitter
and shows its original stdout log. After completion it switches to interactive
empirical-versus-fitted probability distributions; no percent-complete or
scientific metrics are fabricated. A successful fit is **unsaved** and appears only in
the current creation session, even when a diagnostic plot was generated.

**Save as new noise model…** requires a completed, current fit. It previews the
resolved destination name. Name conflicts are rejected by default; users can
opt into **Append a numeric suffix**. Saving publishes a complete folder
transactionally with `GMM.npz`, `norm_prm.json`, `Histogram.npy`, `info.txt`,
`calibration.json` (`schema_version: 1`), and optional `GMM_plot.png/svg`.
Failed saves do not discard the session. Successful saves refresh Browse mode
and select the newly saved model. The standard HDN artifact layout remains
unchanged. Changing source pairs or histogram parameters invalidates both
histogram and fit; changing fit parameters invalidates the fit only.

Existing models without `calibration.json` remain usable. Browse mode offers
an optional **Generate metadata from legacy info…** action which previews and
copies only recoverable `info.txt` fields to `calibration.json`, without
modifying any fitted weights or normalization data.

No noise model is automatically saved after histogram computation or GMM
fitting. **Export histogram…** remains a convenience action in Step 2, not
part of the required calibration workflow.
