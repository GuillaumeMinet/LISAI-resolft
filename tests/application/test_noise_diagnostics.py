"""NM-4: diagnostics must reproduce the existing HDN histogram/GMM math."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from lisai.application.noise_diagnostics import (
    gmm_likelihood_curve, interpret_histogram, load_saved_diagnostics, parse_gmm_loss_line,
)
from lisai.lib.hdn.histNoiseModel import createHistogram
from lisai.lib.hdn.gaussianMixtureNoiseModel import GaussianMixtureNoiseModel


def sample_histogram():
    rng = np.random.default_rng(73)
    reference = rng.normal(7, 1.7, size=(3, 25, 27))
    observation = reference + rng.normal(0, 1, size=reference.shape)
    return createHistogram(24, float(reference.min()), float(reference.max()), observation, reference)


def test_canonical_signal_row_observation_column_and_density():
    hist = sample_histogram()
    data = interpret_histogram(hist)
    assert data.bins == 24
    assert data.min_signal == pytest.approx(np.min(hist[1]))
    assert data.max_signal == pytest.approx(np.max(hist[2]))
    assert data.bin_centers[0] == pytest.approx(data.min_signal + data.bin_width / 2)
    for index in (0, 6, 23):
        np.testing.assert_allclose(data.empirical_density(index), hist[0, index, :] / data.bin_width)
        assert data.signal_at(index) == pytest.approx(data.bin_centers[index])
    before = hist.copy()
    data.empirical_density(5)
    np.testing.assert_array_equal(hist, before)  # inspection is read-only


def test_histogram_validation_is_artifact_validation_not_scientific_preflight():
    hist = sample_histogram()
    with pytest.raises(ValueError, match="shape"):
        interpret_histogram(np.zeros((2, 4, 4)))
    with pytest.raises(ValueError, match="boundaries"):
        interpret_histogram(np.zeros((3, 8, 8)))
    with pytest.raises(ValueError, match="probabilities"):
        bad = hist.copy()
        bad[0, 0, 0] = -0.1
        interpret_histogram(bad)
    with pytest.raises(IndexError):
        interpret_histogram(hist).empirical_density(24)


def test_likelihood_curve_exact_existing_hdn_model_no_refit():
    hist = sample_histogram()
    data = interpret_histogram(hist)
    model = GaussianMixtureNoiseModel(min_signal=data.min_signal, max_signal=data.max_signal,
                                     n_gaussian=2, n_coeff=2, weight=None,
                                     device=torch.device('cpu'), min_sigma=.5)
    params = {'trained_weight': model.weight.detach().numpy().copy(),
              'min_signal': np.array([data.min_signal]),
              'max_signal': np.array([data.max_signal]),
              'min_sigma': np.array(.5)}
    x = data.bin_centers
    signal = data.signal_at(10)
    calculated = gmm_likelihood_curve(params, x, signal)
    loaded = GaussianMixtureNoiseModel(params=params, device=torch.device('cpu'))
    with torch.no_grad():
        expected = loaded.likelihood(torch.tensor(x, dtype=torch.float32),
                                     torch.tensor(signal, dtype=torch.float32)).numpy()
    np.testing.assert_allclose(calculated, expected, rtol=1e-6)
    assert calculated.shape == (24,)
    assert np.all(np.isfinite(calculated))
    with pytest.raises(ValueError, match="missing"):
        gmm_likelihood_curve({}, x, signal)


def test_legacy_saved_arrays_load_without_calibration_json(tmp_path):
    hist = sample_histogram()
    np.save(tmp_path / 'Histogram.npy', hist)
    assert load_saved_diagnostics(tmp_path)[1] is None
    params = dict(trained_weight=np.ones((3, 2), dtype='float32'),
                  min_signal=np.array([1.]), max_signal=np.array([20.]),
                  min_sigma=np.array(1.))
    np.savez(tmp_path / 'GMM.npz', **params)
    loaded, fitted = load_saved_diagnostics(tmp_path)
    assert loaded.bins == 24
    assert set(fitted) == set(params)
    for key in fitted:
        np.testing.assert_array_equal(fitted[key], params[key])
    assert not (tmp_path / 'calibration.json').exists()


def test_progress_only_parses_real_trainer_epoch_loss_lines():
    assert parse_gmm_loss_line("0 4.9531") == (0, 4.9531)
    assert parse_gmm_loss_line("100 -2.3e-5") == (100, -2.3e-5)
    for value in ("Fitting 200 epochs on cpu", "100", "100 NaN", "100 inf",
                  "GMM fitting completed", "epoch 5 loss 0.5"):
        assert parse_gmm_loss_line(value) is None
