"""Real calibration worker cancellation must not publish a partial model."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import tifffile

from lisai.application.noise_calibration import (
    GMMOptions, HistogramOptions, ImagePair, create_histogram,
)
from lisai.infra.cancellation import (
    CANCEL_FILE_ENV, is_cancel_acknowledged, request_cancel,
)


def test_gmm_worker_honors_stop_after_fitting_starts(tmp_path):
    rng = np.random.default_rng(24)
    ref = rng.normal(5, 1.2, (2, 12, 14)).astype(np.float32)
    noisy = ref + rng.normal(0, 0.5, ref.shape).astype(np.float32)
    ref_path, obs_path = tmp_path / "ref.tif", tmp_path / "obs.tif"
    tifffile.imwrite(ref_path, ref, photometric="minisblack")
    tifffile.imwrite(obs_path, noisy, photometric="minisblack")
    pairs = (ImagePair(ref_path, obs_path),)
    histogram_opts = HistogramOptions(histogram_bins=12, clip=None)
    hist = create_histogram(pairs, options=histogram_opts)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    np.save(scratch / "histogram.npy", hist.histogram)
    details = asdict(hist)
    details.pop("histogram")
    (scratch / "histogram_result.json").write_text(json.dumps(details))
    request = {
        "schema_version": 1, "operation": "gmm_fit", "device": "cpu",
        "pairs": [{"reference": str(ref_path), "observation": str(obs_path)}],
        "options": asdict(histogram_opts),
        "gmm_options": asdict(GMMOptions(
            gmm_n_gaussian=1, gmm_n_coeff=2, gmm_n_epochs=10000,
            gmm_batch_size=128, save_gmm_plot=False,
        )),
    }
    request_file = scratch / "request.json"
    request_file.write_text(json.dumps(request))
    marker = scratch / "stop.request"
    env = os.environ.copy()
    env[CANCEL_FILE_ENV] = str(marker)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2] / "src")
    output = []
    proc = subprocess.Popen(
        [sys.executable, "-u", "-m", "lisai.application.noise_calibration_worker",
         str(request_file), str(scratch)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        env=env, bufsize=1,
    )
    try:
        for line in proc.stdout:
            output.append(line)
            if "Fitting 10000 epochs" in line:
                request_cancel(marker)
                break
        remainder, _ = proc.communicate(timeout=45)
        output.append(remainder)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)
    transcript = "".join(output)
    assert "Fitting 10000 epochs" in transcript, transcript
    assert proc.returncode == 130, transcript
    assert "Calibration stopped by user request" in transcript
    assert is_cancel_acknowledged(marker)
    assert not (scratch / "calibration.json").exists()
