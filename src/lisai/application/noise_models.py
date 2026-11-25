"""Small workspace-bound noise-model catalog for application and Qt clients.

A matching GMM/normalization file pair is *discovered*, not scientifically
validated. Validation/building remain the responsibility of the existing
noise-model APIs, and are not silently performed by the browser.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import yaml


@dataclass(frozen=True)
class NoiseModelEntry:
    name: str
    directory: Path
    model_path: Path
    normalization_path: Path
    model_present: bool
    normalization_present: bool

    @property
    def usable(self) -> bool:
        """Both expected resources exist; does *not* imply calibrated validity."""
        return self.model_present and self.normalization_present


def list_noise_model_entries(settings) -> list[NoiseModelEntry]:
    """List models from the selected workspace, including incomplete folders."""
    from lisai.infra.paths import Paths

    paths = Paths(settings)
    parent = paths.noise_model_dir(noiseModel_name="_lisai_probe_").parent
    if not parent.is_dir():
        return []
    found = []
    for folder in sorted(parent.iterdir(), key=lambda p: p.name.casefold()):
        # Private calibration scratch, staging and backups are never models.
        if (not folder.is_dir() or folder.is_symlink()
                or folder.name.startswith(".")
                or folder.name.startswith("_lisai_scratch")):
            continue
        name = folder.name
        model = paths.noise_model_path(noiseModel_name=name)
        norm = paths.noise_model_norm_prm_path(noiseModel_name=name)
        found.append(NoiseModelEntry(
            name=name, directory=folder, model_path=model, normalization_path=norm,
            model_present=model.is_file(), normalization_present=norm.is_file(),
        ))
    return found


NORMALIZATION_ADVISORY = (
    "HDN uses a noise model but normalization.load_from_noise_model is not enabled. "
    "Consider using the normalization saved with the model."
)


def noise_model_normalization_warning(config: Mapping | str | None) -> str | None:
    """Advisory for HDN working YAML; never rejects or changes a configuration.

    Invalid/incomplete YAML is handled by the normal authoring validator; this
    inexpensive helper must not turn such cases into a second validation gate.
    """
    if isinstance(config, str):
        try:
            config = yaml.safe_load(config)
        except yaml.YAMLError:
            return None
    if not isinstance(config, Mapping):
        return None
    experiment = config.get("experiment")
    task = experiment.get("task") if isinstance(experiment, Mapping) else None
    task_name = task.get("name") if isinstance(task, Mapping) else task
    if task_name != "denoising_hdn":
        return None
    noise = config.get("noise_model")
    noise_name = noise.get("name") if isinstance(noise, Mapping) else noise
    if not isinstance(noise_name, str) or not noise_name.strip():
        return None
    normalization = config.get("normalization")
    if isinstance(normalization, Mapping) and normalization.get("load_from_noise_model") is True:
        return None
    return NORMALIZATION_ADVISORY


__all__ = ["NoiseModelEntry", "list_noise_model_entries", "noise_model_normalization_warning"]
