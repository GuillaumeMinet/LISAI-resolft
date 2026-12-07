# Jobs validation images: volumes and temporal context (JV-3)

The Jobs **Validation images** tab keeps its **Patch** `QSpinBox`, saved-epoch slider, **Follow latest**, and three `ImageViewer2D` canvases. A contextual second slider appears only when the selected patch has multiple axial slices or input frames/channels:

- **3D U-Net:** `Z slice` selects a common axial index in Input / Prediction / Ground truth. The default is the central slice.
- **Multi-frame context:** `Input context frame` changes only Input; the Prediction and Ground truth remain the model's target frame. The default is the central context frame. Temporal classification comes from the **saved run configuration**, not a guess based on a dimension of length >1.
- **Multichannel input/output without a temporal task:** use the neutral `Channel` label rather than calling channels time frames.

TIFFs written by new runs use explicit logical axes: prediction `TYX` or `TZYX`, volumetric Input / GT `ZYX`, input context `CYX`. For multichannel 3D tensors, the callback retains the established first-channel behavior. `T` in prediction always counts saved **training-validation snapshots**, *not* depth or input context. The existing `patchNN_prediction_epochs.json` sidecar remains the epoch index and now also stores full logical axes/shapes (including singleton axes that ImageJ may squeeze).

The artifact reader opens only the TIFF header for patch inspection and decodes only one 2D TIFF page when browsing. The widget caches at most six selected YX planes, not entire prediction stacks. Live refresh checks the selected patch's prediction and epoch sidecar files; an interrupted or locked TIFF is a viewer-level message, never a training error.

Legacy runs without explicit axes are interpreted using the saved run's `model.architecture` and temporal-task settings, when available. Ambiguous `TYX` input files are **not silently treated as a snapshot stack**: the viewer explains that saved configuration is needed. Older runs without epoch sidecars show snapshot indices rather than guessed epoch numbers.

No change to the validation loss, data sampling, number of saved patches, or prediction stack file names. TIFF replacement remains atomic, and the callback still rewrites the growing prediction stack at each saving interval. The old JV-2 widget remains importable for compatibility; Jobs uses the JV-3 axis-aware widget.
