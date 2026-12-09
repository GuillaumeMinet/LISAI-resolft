# Installation and GPU setup

LISAI is available as a Python package; no source checkout is needed for use.

| Install command (with `python -m pip install`) | Features |
| --- | --- |
| `lisai` | Python API, inference, CLI, workspace and model management |
| `"lisai[qt]"` | Embeddable Qt widgets; host provides its Qt binding |
| `"lisai[full]"` | Scientific training, preprocessing and evaluation |
| `"lisai[app]"` | Complete standalone app (Qt, full scientific extras, PySide6 and QDarkStyle) |
| `"lisai[dev]"` | Standalone app plus development, test and build tools |

## Standalone

Create a dedicated environment with Python 3.10 or later. For example:

```bash
python -m venv .venv
```

Activate it (`.venv\Scripts\Activate.ps1` in Windows PowerShell, or
`source .venv/bin/activate` on Linux/macOS). For NVIDIA GPU acceleration,
install the appropriate PyTorch build **before** LISAI as described below.

```bash
python -m pip install "lisai[app]"
lisai doctor
lisai-app
```

The app lets you open or create a workspace and download promoted models.

## GPU acceleration (NVIDIA CUDA)

LISAI depends on PyTorch, not a specific CUDA version. Pip alone does not
select a PyTorch build based on the GPU. Use the
[official PyTorch installation selector](https://pytorch.org/get-started/locally/)
to choose a compatible PyTorch build for your OS, Python and NVIDIA driver.
Standard PyTorch binary wheels include or install their CUDA runtime libraries;
a separate CUDA Toolkit is normally not needed for LISAI inference. A compatible
NVIDIA driver is required. Do not assume the CUDA version reported by
`nvidia-smi` is the runtime bundled with PyTorch.

1. Install the selected PyTorch distribution in the target environment.
2. Install LISAI using the appropriate extra above.
3. Run `python -m pip check` and `lisai doctor --require-cuda`.

The doctor command reports package/Python versions, the PyTorch CUDA runtime,
GPU availability and a tiny real CUDA convolution test. A nonzero exit status
means the compute check failed, or CUDA was requested but unavailable. Without
`--require-cuda`, a usable CPU installation is allowed. CUDA detection is not a
guarantee of adequate GPU memory, model compatibility or performance. LISAI's
auto-device policy uses CUDA when available and CPU otherwise; the shared
inference panel displays that availability without executing a model.

## Existing ImSwitch2 / ImProcess environment

Use the existing host environment and keep a working compatible PyTorch and Qt
installation. Do not install the standalone `app` extra into this environment.
Activate the host environment, then inspect the proposed installation before
making changes:

```bash
python -m pip install --dry-run "lisai[qt]>=0.2.0,<0.3"
python -m pip install "lisai[qt]>=0.2.0,<0.3"
python -m pip check
lisai doctor --require-cuda
```

Only run the actual install after reviewing the preview. Pip normally reuses
satisfying installed dependencies, but can change others to resolve conflicts.
For a sensitive acquisition environment, first test in a copy of that
environment or use constraints protecting critical installed versions. Avoid
`--upgrade` and replacing PyTorch unless necessary. If a working CUDA build
is not installed, follow the official PyTorch instructions in a tested copy of
the host environment. Restart ImSwitch2 after installation.

See the [ImProcess host examples](../host_examples/imswitch2/README.md).
The plugin does not automatically install dependencies or modify drivers.

## Development

From the repository, install `python -m pip install -e ".[dev]"`.
For an existing Conda environment, inspect the dependencies first and preserve
its compatible PyTorch build. The supplied Conda environment files are examples,
not universal GPU compatibility guarantees. See [developer testing](development/testing.md).
