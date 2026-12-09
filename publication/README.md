# Publication reproducibility

This directory collects the analysis code associated with *Time-lapse RESOLFT
nanoscopy empowered by deep learning*. It is separate from the maintained LISAI
package. For normal use or development, follow the [installation guide](../docs/installation.md)
instead; `pyproject.toml` defines the current package dependencies.

## Archived publication version

For reproducing the results of the [published article](https://doi.org/10.1038/s41467-026-78580-z), use the original archived code rather than the latest LISAI release.

| Resource | Reference |
| --- | --- |
| Archived source code | [Zenodo: 10.5281/zenodo.22924956](https://doi.org/10.5281/zenodo.22924956) |
| Git release tag | [`v.0.2.0`](https://github.com/GuillaumeMinet/LISAI-resolft/releases/tag/v.0.2.0) |
| Git commit | [`b5e2b6e`](https://github.com/GuillaumeMinet/LISAI-resolft/commit/b5e2b6e15139964e2fb2b38a2b4b24d240c4c553) |
| Datasets and trained models | [Zenodo: 10.5281/zenodo.22877255](https://doi.org/10.5281/zenodo.22877255) |

Download the code archive from Zenodo, or check out the publication commit in a separate clone:

```bash
git clone https://github.com/GuillaumeMinet/LISAI-resolft.git LISAI-publication
cd LISAI-publication
git checkout --detach b5e2b6e15139964e2fb2b38a2b4b24d240c4c553
```

Follow the README and file layout of that revision. The instructions below refer to the reorganized publication resources in the **current** checkout, not the original archive. The historical Git tag is a publication reference; the version number of a later pip package does not identify that archived source snapshot.

## Contents

- `environment/`: the original CPU and CUDA Conda environment definitions,
  preserved unchanged as historical research resources.
- `figures/`: scripts used for manuscript and supplementary figure analysis.
- `utils/`: plotting, metrics and evaluation-selection helpers used by the scripts.
- `saved_figures/`: generated outputs (not tracked by Git).

Example datasets and trained models are available from the
[accompanying Zenodo repository](https://doi.org/10.5281/zenodo.22877255).
See the [main README](../README.md) for the download commands, workspace setup
and evaluation workflows. Some figure scripts expect additional data, specific
run names or local paths; inspect their settings before executing them.

## Historical environments

The YAML files are kept for reference and are **not** maintained installation
recipes for the current LISAI release. They are not fully version-pinned and
therefore do not guarantee exact reconstruction of the original environment.
In particular, the CUDA file specifies PyTorch CUDA 12.1 and Python 3.10.
Use a separate research environment and the publication-associated code revision
when exact reproducibility is needed.

From the repository root, the original Conda setup can be attempted with one of:

```bash
conda env create -f publication/environment/environment.cpu.yml
conda activate lisai-cpu
```

or:

```bash
conda env create -f publication/environment/environment.cuda.yml
conda activate lisai-cuda
```

The original YAML files do not declare FRC. For analyses using the original
FRC 0.1.1 implementation, retain that version and a compatible NumPy 1.x
installation in the research environment. For example:

```bash
python -m pip install "frc==0.1.1" "numpy<2"
python -m pip check
```

The maintained `lisai[metrics]` extra installs FRC 0.2.0 or newer; it is not a
replacement for the historical analysis environment unless numerical
compatibility has been verified. No publication-specific dependencies are
required for normal LISAI installation. The figure scripts add the repository
root and `src/` to their import path; any additional dependencies required by
the selected code revision must be available in the research environment.

## Generate figures

Select and configure the LISAI workspace and prepare the necessary datasets,
trained runs and evaluation outputs. Review the parameters at the top of the
chosen script (dataset, run names, input/output paths and plotting options).
For example, from the repository root:

```bash
python publication/figures/Metrics_vs_Sampling_Vim_fig3e.py
```

The shared figure-output helper writes to `publication/saved_figures/`. Existing
outputs in `graphs/saved_graphs/` are not moved automatically; copy any local
outputs you want to retain. The relocation does not change scientific analysis
or figure parameters.
