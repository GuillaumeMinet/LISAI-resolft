# Prepared dataset discovery (filesystem-based)

The Dataset Library uses a single per-output distinction: **Preprocessed** or
**Not preprocessed**. An output is preprocessed when its declared directory
contains nonempty `train/` and `val/` folders with TIFFs (`.tif` or `.tiff`).
`test/` is optional. Root-level outputs (`path: ""`) are supported.

The registry declares each output path, stream role and data format. A
preprocessed output is selectable as a training input or target when its role
and format are supported. Preprocessing log status, manifest contents,
recorded filenames, dataset identity, and TIFF image headers are **not**
inspected during discovery. Old datasets require no migration.

Image decoding, shape/axes validation and task compatibility occur in the
existing training path. When explicitly selecting paired input and GT, LISAI
still checks matching TIFF filenames across train/val/test splits.

The library never rewrites existing datasets or preprocessing metadata. The
selected TIFF inventory and registry revision are checked again at submission
to detect stale selections. Changes to preprocessing logs alone do not affect
readiness.
