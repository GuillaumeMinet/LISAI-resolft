# ImProcess plugins changelog

Plugin versions are independent of LISAI package versions and the Restore
workflow parameter schema version. These entries are release candidates, not
claims of publication in the online store.

## LISAI Restore — 1.0.0 (release candidate)

- Split restoration from the former combined Restore/Training drop-in.
- Retain the shared collapsible inference UX.
- Add lazy LISAI compatibility/dependency diagnostics and installation guidance.
- Preserve processor ID `lisai.restore`, parameter schema v6, inference execution,
  output provenance, HDN samples, cancellation and confirmed OOM retry.
- Share workspace preferences and transition guards with optional Training.

Target LISAI: `>=0.3.0,<0.4` with the `qt` extra. Store version subject to
live-manifest verification.

## LISAI Training — 0.1.0 (experimental)

- Extract the existing modeless training, Jobs and noise calibration integration
  into a separate optional drop-in; retain `user.lisai-training`.
- Keep LISAI-owned snapshots, shared session and training workflow controller.
- Add an experimental warning and dependency/compatibility diagnostics.
- Coordinate workspace transitions with Restore when both are installed.

Target LISAI: `>=0.3.0,<0.4` with the `qt,full` extras. Not part of the default
Restore release; real-host integration remains experimental.
