# Prepared dataset compatibility (UX-2)

LISAI can train from prepared datasets created before the current preprocessing
manifest format. **No dataset migration or metadata rewrite is performed.**
Inspection reads the existing registry and the TIFF headers under the declared
`preprocess/<data_type>/` output paths.

### Readiness status

- **Verified** — the registered output has nonempty train and validation TIFF
  folders, compatible metadata and readable TIFFs, and a matching modern
  successful preprocessing manifest.
- **Ready — legacy** — the registered output has the same usable physical
  layout and metadata but no matching modern manifest because the log is
  absent or uses an older, unrecognized structure. This is eligible for
  training **with a provenance warning**; it is not the same as a verified
  preprocessing run.
- **Incomplete** — missing or empty train/validation output, unsupported data
  format, invalid TIFF dimensions/axes, unsafe symlinks, or a present modern
  manifest that failed, was interrupted, or does not match the files. This
  output cannot be selected for training.

Test data is optional; if absent it produces a warning rather than blocking
training. When input and GT are selected, their split filenames must match;
equal file counts alone are insufficient. An incompatible pair is rejected at
training-data selection even when each stream is individually ready.

Older registries containing `structure` and `defaults` but no modern `outputs`
can be inspected. LISAI infers input and target roles only from the explicit
registry defaults; ambiguous or undeclared roles remain unselectable.

### Safety and limitations

- Inspection does not write a preprocess log, adoption manifest, registry
  entry, or TIFF. It does not rerun preprocessing.
- A missing log does not prove that the underlying data is scientifically
  comparable to another dataset. This is why the label is **Ready — legacy**,
  not **Verified**.
- Modern failed and inconsistent logs **never** silently become legacy-ready.
- TIFF headers are checked, not full pixel contents. This catches corrupted
  headers and incompatible dimensions, but does not prove that every pixel is
  valid or that preprocessing parameters were correctly applied.
- The existing full training preflight and Pydantic validation still apply.

In the **Develop and Benchmark → Data → Benchmark preparation → Prepared
outputs** view, hover a status cell to see the exact diagnostics. Both
**Verified** and **Ready — legacy** inputs may be selected.
