"""Read-only signal/observation diagnostics for HDN noise models.

Keep conditional-histogram orientation and bin-density units identical to
``lisai.lib.hdn.utils.plotProbabilityDistribution``.  This module has no Qt,
Matplotlib, workspace, or GUI-host dependency.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math
import re
from typing import Mapping

import numpy as np


@dataclass(frozen=True)
class ConditionalHistogram:
    """Histogram[0] is P(observation bin | signal bin), row-normalized."""

    probabilities: np.ndarray
    min_signal: float
    max_signal: float

    @property
    def bins(self) -> int:
        return self.probabilities.shape[0]

    @property
    def bin_width(self) -> float:
        return (self.max_signal - self.min_signal) / self.bins

    @property
    def bin_centers(self) -> np.ndarray:
        return self.min_signal + (np.arange(self.bins) + 0.5) * self.bin_width

    def signal_at(self, index: int) -> float:
        if not 0 <= index < self.bins:
            raise IndexError(f"Signal bin {index} is outside 0..{self.bins - 1}")
        return float(self.bin_centers[index])

    def empirical_density(self, index: int) -> np.ndarray:
        self.signal_at(index)
        return np.asarray(self.probabilities[index], dtype=np.float64) / self.bin_width


def interpret_histogram(histogram: np.ndarray) -> ConditionalHistogram:
    """Use the canonical saved bin edges; no synthetic range or model metadata.

    A legacy calibration may lack calibration.json; Histogram.npy alone is
    sufficient because planes 1 and 2 encode the bin boundaries.
    """
    array = np.asarray(histogram)
    if array.ndim != 3 or array.shape[0] != 3 or array.shape[1] < 2 or array.shape[1] != array.shape[2]:
        raise ValueError("Histogram.npy must have shape (3, bins, bins)")
    lo = float(np.min(array[1]))
    hi = float(np.max(array[2]))
    if not np.isfinite([lo, hi]).all() or hi <= lo:
        raise ValueError("Histogram bin boundaries are unavailable or invalid")
    probabilities = np.asarray(array[0], dtype=np.float64)
    if not np.isfinite(probabilities).all() or np.any(probabilities < 0):
        raise ValueError("Histogram probabilities are invalid")
    return ConditionalHistogram(probabilities=probabilities, min_signal=lo, max_signal=hi)


def gmm_likelihood_curve(model_parameters: Mapping[str, np.ndarray],
                         observation_values: np.ndarray, signal_value: float) -> np.ndarray:
    """Evaluate the *existing* HDN GMM likelihood at a selected signal value.

    No refit and no interpolation of cached plotting results; evaluation runs
    on CPU independently of the device on which the GMM was trained.
    """
    import torch
    from lisai.lib.hdn.gaussianMixtureNoiseModel import GaussianMixtureNoiseModel

    required = ("trained_weight", "min_signal", "max_signal", "min_sigma")
    missing = [key for key in required if key not in model_parameters]
    if missing:
        raise ValueError(f"GMM parameters missing: {', '.join(missing)}")
    model = GaussianMixtureNoiseModel(params=dict(model_parameters), device=torch.device("cpu"))
    with torch.no_grad():
        observations = torch.as_tensor(np.asarray(observation_values, dtype=np.float32))
        signal = torch.tensor(float(signal_value), dtype=torch.float32)
        curve = model.likelihood(observations, signal).detach().cpu().numpy()
    if not np.isfinite(curve).all():
        raise ValueError("GMM returned non-finite likelihoods")
    return np.asarray(curve, dtype=np.float64)


def load_saved_diagnostics(directory: Path) -> tuple[ConditionalHistogram, dict[str, np.ndarray] | None]:
    """Read available scientific arrays from a saved model, without mutating it."""
    directory = Path(directory)
    histogram = np.load(directory / "Histogram.npy", allow_pickle=False)
    hist = interpret_histogram(histogram)
    model_path = directory / "GMM.npz"
    params = None
    if model_path.is_file():
        with np.load(model_path, allow_pickle=False) as archive:
            params = {key: np.array(archive[key], copy=True) for key in archive.files}
    return hist, params


_GMM_LOSS_LINE = re.compile(r"\s*(\d+)\s+([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)\s*")


def parse_gmm_loss_line(line: str) -> tuple[int, float] | None:
    """Read an actual ``epoch loss`` line from the legacy trainer's stdout.

    Never estimate or synthesize epochs, losses, or completion percentage.
    """
    match = _GMM_LOSS_LINE.fullmatch(line)
    if not match:
        return None
    epoch, loss = int(match.group(1)), float(match.group(2))
    return (epoch, loss) if math.isfinite(loss) else None


__all__ = ["ConditionalHistogram", "interpret_histogram", "gmm_likelihood_curve", "load_saved_diagnostics", "parse_gmm_loss_line"]
