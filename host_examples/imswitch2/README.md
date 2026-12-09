# LISAI in ImSwitch2 / ImProcess

This directory is the source of truth for the ImProcess drop-in plugins. Each
Python file is independently installable; neither imports the other. The
[ImProcess plugin store](https://github.com/Imswitch2/Improcess-plugins) is the
release distribution channel, not a second development copy.

| Plugin | Version | Status | LISAI requirement |
| --- | --- | --- | --- |
| `lisai_restore.py` | 1.0.0 | Release candidate | `lisai[qt]>=0.3.0,<0.4` |
| `lisai_training.py` | 0.1.0 | Experimental, optional | `lisai[qt,full]>=0.3.0,<0.4` |

Both require an ImSwitch2 version with the corresponding ImProcess host
contracts (Restore: Processor, progress/cancellation and multi-output results;
Training: AnalysisTool and result-selection follower). The exact minimum
ImSwitch2 release must be confirmed on the target host before store publication.

## Installation

Use the **same Python environment as ImSwitch2**. Do not install a second Qt
binding; ImSwitch2 already provides one. Keep its compatible PyTorch/CUDA
installation. The following pip commands are the intended public installation
instructions after LISAI 0.3.0 is published:

```bash
# Restore only
python -m pip install "lisai[qt]>=0.3.0,<0.4"
# Optional training (includes scientific/training dependencies)
python -m pip install "lisai[qt,full]>=0.3.0,<0.4"
```

Before installing in an existing environment, run `python -m pip install
--dry-run "lisai[qt]>=0.3.0,<0.4"` and inspect the proposed changes. Do not
upgrade or replace a working CUDA PyTorch installation unnecessarily. If GPU
support is missing, follow the [official PyTorch instructions](https://pytorch.org/get-started/locally/)
for the appropriate build, preferably in a tested copy of the host environment.
After installation, run `python -m pip check` and `lisai doctor --require-cuda`.
See the [installation guide](../../docs/installation.md) for more details.

For local development, install the checkout into the ImSwitch2 environment:

```bash
python -m pip install -e ".[qt]"
# Or, to test experimental Training too:
python -m pip install -e ".[qt,full]"
```

For local testing, copy `lisai_restore.py` into ImProcess's user plugin directory
(`improcess_plugins` under its user files root). Copy `lisai_training.py` only if
wanted. Restart ImSwitch2. Once published, use the online plugin store instead
of manual copying. When upgrading from the old combined drop-in, replace it
rather than leaving both copies installed; otherwise duplicate IDs may occur.
Restart after plugin upgrades, particularly when a model manager or training
window has already been opened.

## LISAI Restore

Open the **LISAI restore** processor under Restoration, choose or create a LISAI
workspace, then select an installed model or a completed run/checkpoint. The
model manager can download promoted models. Inference settings are shared with
the standalone LISAI application. ImProcess retains its Run/Cancel workflow,
output axes and scales, provenance, GPU diagnostics, optional HDN samples and
confirmed OOM retry. Existing inference workflows retain processor ID
`lisai.restore` and parameter schema version 6.

## LISAI Training — experimental

The optional **LISAI Training** analysis tool opens a modeless window for data,
configuration, Jobs and noise calibration. Selected YX images or whole TYX
recordings are passed in memory to LISAI, which creates and owns snapshots.
The window can be hidden without stopping a training job. Training requires
more dependencies and a newer host AnalysisTool interface; it is not required
for restoration, and its real-host integration is not yet validated. The
existing tool ID `user.lisai-training` is retained.

Both plugins read the same `lisai.workspace` in ImProcess's
`improcess_options.json`. When both are loaded, their application-owned
coordinators refresh each other's docks and prevent workspace switching during
active work or without confirmation of unsaved changes. This is intentionally
a small host-specific adapter duplicated in the two standalone files, since the
store downloads one file per plugin. No ImSwitch imports enter the LISAI package.

## Publishing and version tracking

Develop and test here first. Maintain `PLUGIN_VERSION`, the requirement and
[CHANGELOG.md](CHANGELOG.md) for each plugin independently. The initial candidate
versions above are provisional until checked against the live store manifest;
Restore's store version must increase relative to the existing published entry.

After the supported LISAI wheel is published:

1. Copy the exact tested `lisai_restore.py` to its existing path in the
   `Imswitch2/Improcess-plugins` repository. Retain the existing store entry ID
   so users receive an update rather than a duplicate installation.
2. Update that entry's `version`, `description` (including pip instructions),
   and verified `min_improcess_version` in `index.json`.
3. Keep Training out of the default public release for now. If publishing it
   separately for experimental testing, give it its own store entry/file and
   clearly mark it experimental; never bundle it back into Restore.
4. Commit both file and manifest together. Record the release and the LISAI
   compatibility range in the changelog.

The store downloads Python files only; users must install LISAI themselves.
These examples are outside `src/` and are not installed as part of the LISAI
wheel.

## Validation

From the LISAI checkout: `python -m pytest tests/hosts/test_imswitch2_plugins.py`.
These tests use explicit host stubs. Before release, test real Qt docks, model
installation, inference on YX/TYX data, cancellation, OOM retry, HDF5 samples,
legacy workflow replay, and (if using Training) selection, Stop/Force Stop,
close/reopen, and shared workspace guards with both plugins installed.
