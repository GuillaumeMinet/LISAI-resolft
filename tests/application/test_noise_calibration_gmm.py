"""Explicit, no-auto-save GMM calibration and legacy compatibility contracts."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import tifffile

from lisai.application.noise_calibration import (
    GMMOptions, HistogramOptions, ImagePair, create_histogram,
    create_legacy_metadata, fit_session_gmm, legacy_metadata_preview,
    read_fitted_gmm, save_session_noise_model,
)
from lisai.application.noise_models import list_noise_model_entries
from lisai.application.workspace import create_workspace


def _session(tmp_path):
    rng = np.random.default_rng(91)
    signal = rng.normal(7, 2.0, size=(2, 18, 20)).astype(np.float32)
    observation = signal + rng.normal(0, 1.5, size=signal.shape).astype(np.float32)
    ref, noisy = tmp_path / "ref.tif", tmp_path / "noisy.tif"
    tifffile.imwrite(ref, signal)
    tifffile.imwrite(noisy, observation)
    pairs = (ImagePair(ref, noisy),)
    hist_opts = HistogramOptions(histogram_bins=14, clip=None)
    histogram = create_histogram(pairs, options=hist_opts)
    fit_opts = GMMOptions(gmm_n_gaussian=1, gmm_n_coeff=2, gmm_n_epochs=2,
                          gmm_batch_size=256, save_gmm_plot=False)
    return pairs, hist_opts, histogram, fit_opts


def test_fit_private_scratch_then_explicit_publish_and_collision(tmp_path):
    pairs, hist_opts, histogram, fit_opts = _session(tmp_path)
    settings = create_workspace(tmp_path / "workspace")
    assert list_noise_model_entries(settings) == []
    scratch = tmp_path / "scratch"
    details = asdict(histogram)
    details.pop("histogram")
    fitted = fit_session_gmm(pairs, histogram_options=hist_opts,
                             histogram=histogram.histogram, histogram_metadata=details,
                             options=fit_opts, scratch_dir=scratch, device="cpu")
    assert (scratch / "GMM.npz").is_file()
    assert not list_noise_model_entries(settings)  # fit never publishes
    assert set(fitted.parameters) == {"trained_weight", "min_signal", "max_signal", "min_sigma"}
    for key in fitted.parameters:
        np.testing.assert_array_equal(fitted.parameters[key], read_fitted_gmm(scratch).parameters[key])
    kwargs = dict(settings=settings, name="new_noise", pairs=pairs, pairing_strategy="exact",
                  histogram_options=hist_opts, histogram_result=histogram,
                  fit_options=fit_opts, fitted=fitted)
    directory = save_session_noise_model(**kwargs)
    assert directory.name == "new_noise"
    for filename in ("Histogram.npy", "GMM.npz", "norm_prm.json", "info.txt", "calibration.json"):
        assert (directory / filename).is_file()
    with np.load(directory / "GMM.npz") as data:
        assert set(fitted.parameters) == set(data.files)
        # Verify the canonical archive can be reconstructed by the HDN model.
        from lisai.lib.hdn.gaussianMixtureNoiseModel import GaussianMixtureNoiseModel
        import torch
        loaded = GaussianMixtureNoiseModel(
            params={key: data[key] for key in data.files}, device=torch.device("cpu")
        )
        assert loaded.n_gaussian == 1
        assert loaded.n_coeff == 2
    assert json.loads((directory / "calibration.json").read_text())["schema_version"] == 1
    with pytest.raises(FileExistsError):
        save_session_noise_model(**kwargs)
    second = save_session_noise_model(**kwargs, numbered=True)
    assert second.name == "new_noise_0"
    assert {e.name for e in list_noise_model_entries(settings)} == {"new_noise", "new_noise_0"}


def test_stale_histogram_source_rejected_and_no_model_published(tmp_path):
    pairs, hist_opts, histogram, fit_opts = _session(tmp_path)
    details = asdict(histogram)
    details.pop("histogram")
    image = tifffile.imread(pairs[0].reference)
    image[0, 0, 0] += 1000
    tifffile.imwrite(pairs[0].reference, image)
    with pytest.raises(ValueError, match="changed"):
        fit_session_gmm(pairs, histogram_options=hist_opts,
                        histogram=histogram.histogram, histogram_metadata=details,
                        options=fit_opts, scratch_dir=tmp_path / "scratch", device="cpu")


def test_worker_process_fit_retains_only_scratch_outputs(tmp_path):
    pairs, histogram_options, hist, options = _session(tmp_path)
    root = tmp_path / "scratch"
    root.mkdir()
    np.save(root / "histogram.npy", hist.histogram)
    details = asdict(hist)
    details.pop("histogram")
    (root / "histogram_result.json").write_text(json.dumps(details))
    request = {"schema_version": 1, "operation": "gmm_fit", "device": "cpu",
               "pairs": [{"reference": str(p.reference), "observation": str(p.observation)} for p in pairs],
               "options": asdict(histogram_options), "gmm_options": asdict(options)}
    request_file = root / "request.json"
    request_file.write_text(json.dumps(request))
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2] / "src")
    result = subprocess.run([sys.executable, "-u", "-m", "lisai.application.noise_calibration_worker",
                             str(request_file), str(root)], capture_output=True, text=True,
                            env=env, timeout=75)
    assert result.returncode == 0, result.stderr
    assert "GMM fitting completed; result is unsaved" in result.stdout
    assert (root / "GMM.npz").is_file()
    assert not (root / "calibration.json").exists()


def test_legacy_metadata_is_opt_in_and_only_recovers_known_values(tmp_path):
    directory = tmp_path / "legacy"
    directory.mkdir()
    (directory / "info.txt").write_text("Noise Model Info\nDataset: vim\n"
                                               "Clip: -3\nNormalized everything: True\n"
                                               "Histogram bins: 256\nUnrecognized: mystery\n")
    metadata = legacy_metadata_preview(directory)
    assert metadata["recovered"]["dataset"] == "vim"
    assert metadata["recovered"]["normalize_everything"] is True
    assert "Unrecognized" not in metadata["recovered"]
    assert not (directory / "calibration.json").exists()
    path = create_legacy_metadata(directory)
    assert json.loads(path.read_text()) == metadata
    with pytest.raises(FileExistsError):
        create_legacy_metadata(directory)


def test_failed_publish_leaves_no_model_or_staging_dir(tmp_path, monkeypatch):
    pairs, hist_opts, hist, fit_opts = _session(tmp_path)
    settings = create_workspace(tmp_path / "workspace")
    scratch = tmp_path / "scratch"
    details = asdict(hist)
    details.pop("histogram")
    fitted = fit_session_gmm(pairs, histogram_options=hist_opts,
                             histogram=hist.histogram, histogram_metadata=details,
                             options=fit_opts, scratch_dir=scratch, device="cpu")
    from lisai.data.noise_model import io

    def fail_save(*a, **k):
        raise OSError("simulated artifact save failure")

    monkeypatch.setattr(io, "save_norm_prm", fail_save)
    with pytest.raises(OSError, match="simulated"):
        save_session_noise_model(settings=settings, name="failed_model", pairs=pairs,
                                 pairing_strategy="exact", histogram_options=hist_opts,
                                 histogram_result=hist, fit_options=fit_opts, fitted=fitted)
    assert not list_noise_model_entries(settings)
    folder = settings.WORKSPACE_ROOT / "noise_models"
    assert not list(folder.glob(".failed_model.staging-*"))
