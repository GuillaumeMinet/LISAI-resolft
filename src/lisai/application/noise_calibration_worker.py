"""Isolated histogram worker for Qt/QProcess and other Python hosts.

Usage: ``python -m lisai.application.noise_calibration_worker request.json scratch_dir``.
This only writes transport files in the caller's private scratch directory; it
never writes to a noise-model root or publishes a calibration.
"""
from __future__ import annotations

import json
import sys
import traceback
from dataclasses import asdict
from pathlib import Path

import numpy as np

from lisai.infra.cancellation import check_cancelled

from lisai.application.noise_calibration import (
    HistogramOptions, ImagePair, create_histogram, GMMOptions, fit_session_gmm,
)


def run_request(request_file: Path, scratch_dir: Path) -> None:
    check_cancelled()
    request = json.loads(request_file.read_text(encoding="utf-8"))
    if request.get("schema_version") != 1 or request.get("operation") not in ("histogram", "gmm_fit"):
        raise ValueError("Unsupported calibration worker request")
    pairs = tuple(ImagePair(Path(item["reference"]), Path(item["observation"]))
                  for item in request["pairs"])
    options = HistogramOptions(**request["options"])
    if request["operation"] == "gmm_fit":
        print(f"Reloading {len(pairs)} accepted TIFF pairs for fitting", flush=True)
        histogram = np.load(scratch_dir / "histogram.npy", allow_pickle=False)
        details = json.loads((scratch_dir / "histogram_result.json").read_text(encoding="utf-8"))
        fit_session_gmm(
            pairs, histogram_options=options, histogram=histogram,
            histogram_metadata=details, options=GMMOptions(**request["gmm_options"]),
            scratch_dir=scratch_dir, device=request.get("device", "auto"),
        )
        return
    print(f"Loading {len(pairs)} accepted TIFF pairs", flush=True)
    result = create_histogram(pairs, options=options)
    scratch_dir.mkdir(parents=True, exist_ok=True)
    np.save(scratch_dir / "histogram.npy", result.histogram)
    details = asdict(result)
    details.pop("histogram")
    (scratch_dir / "histogram_result.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    print(f"Histogram created: {result.histogram.shape[1]} bins, "
          f"{result.frame_count} image pairs", flush=True)


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 2:
        print("Usage: noise_calibration_worker request.json scratch_dir", file=sys.stderr)
        return 2
    try:
        run_request(Path(args[0]), Path(args[1]))
        return 0
    except KeyboardInterrupt:
        print("Calibration stopped by user request.", flush=True)
        return 130
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
