"""Lightweight noise-model catalog and HDN normalization advisory contracts."""
from __future__ import annotations

from pathlib import Path

from lisai.application.noise_models import (
    list_noise_model_entries, noise_model_normalization_warning,
)
from lisai.application.workspace import create_workspace
from lisai.infra.paths import Paths


def _config(*, name="camera", task="denoising_hdn", normalized=False):
    return {
        "experiment": {"task": {"name": task}},
        "noise_model": {"name": name},
        "normalization": {"load_from_noise_model": normalized},
    }


def test_normalization_advisory_is_only_for_hdn_with_selected_model():
    assert noise_model_normalization_warning(_config())
    assert "load_from_noise_model" in noise_model_normalization_warning(_config())
    assert noise_model_normalization_warning(_config(normalized=True)) is None
    assert noise_model_normalization_warning(_config(task="denoising_care")) is None
    assert noise_model_normalization_warning(_config(name="")) is None
    assert noise_model_normalization_warning("experiment: [bad") is None
    assert noise_model_normalization_warning("normalization: {}") is None
    assert noise_model_normalization_warning("experiment:\n  task:\n    name: denoising_hdn\nnoise_model:\n  name: camera\n")


def test_noise_model_catalog_excludes_private_scratch_and_keeps_legacy(tmp_path):
    settings = create_workspace(tmp_path / "ws")
    base = Paths(settings).noise_model_dir(noiseModel_name="camera").parent
    for folder in ("camera", ".staging-failure", ".backup-001", "_lisai_scratch_stale"):
        root = base / folder
        root.mkdir(parents=True)
        (root / "GMM.npz").write_bytes(b"mock")
        (root / "norm_prm.json").write_text("{}", encoding="utf-8")
    result = list_noise_model_entries(settings)
    assert [entry.name for entry in result] == ["camera"]
    assert result[0].usable
    assert not (base / "camera" / "calibration.json").exists()


def test_normalization_advisory_leaves_authored_mapping_unchanged():
    body = _config()
    before = repr(body)
    assert noise_model_normalization_warning(body)
    assert repr(body) == before
