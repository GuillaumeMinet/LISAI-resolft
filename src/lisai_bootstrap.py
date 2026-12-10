"""Console bootstrap and diagnostics independent of the LISAI scientific imports.

The `lisai doctor` console command must remain usable even when importing
PyTorch or another scientific dependency would prevent importing `lisai`.
Other CLI commands are delegated unchanged to the regular LISAI CLI.
"""
from __future__ import annotations

import importlib.metadata as metadata
import platform
import sys
from dataclasses import asdict, dataclass


def default_inference_device() -> str:
    """Select the available PyTorch backend for restoration."""
    import torch

    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


@dataclass(frozen=True)
class ComputeStatus:
    """Auto-device availability, not a guarantee of successful model inference."""

    device: str
    detail: str
    torch_version: str | None = None
    cuda_runtime: str | None = None
    gpu_name: str | None = None
    cuda_test: str = "not run"
    mps_test: str = "not run"

    @property
    def summary(self) -> str:
        if self.device == "cuda":
            return f"CUDA — {self.gpu_name or 'GPU detected'}"
        if self.device == "mps":
            return "MPS — Apple GPU"
        if self.device == "cpu":
            return "CPU — no supported GPU detected"
        return "Compute device unavailable"


def check_compute(*, test_cuda: bool = False, test_mps: bool = False) -> ComputeStatus:
    """Inspect the same backend availability used by predict(device='auto').

    The optional test allocates only tiny tensors on the selected accelerator,
    runs a convolution and synchronizes. It does not change the default device,
    install dependencies, clear the host allocator, or select a workspace.
    """
    try:
        import torch
    except Exception as exc:
        return ComputeStatus("error", f"Cannot import PyTorch: {exc}")
    version = str(torch.__version__)
    runtime = torch.version.cuda
    name = None
    device = "unknown"
    try:
        device = default_inference_device()
        if device == "cpu":
            detail = ("PyTorch is not a CUDA build." if runtime is None else
                      "CUDA is unavailable to PyTorch; check the NVIDIA driver and GPU visibility.")
            return ComputeStatus("cpu", detail, version, runtime)
        test = test_cuda if device == "cuda" else test_mps
        if test:
            if device == "cuda":
                name = torch.cuda.get_device_name()
            with torch.no_grad():
                image = torch.ones((1, 1, 8, 8), device=device, dtype=torch.float32)
                kernel = torch.ones((1, 1, 3, 3), device=device, dtype=torch.float32)
                output = torch.nn.functional.conv2d(image, kernel)
                if device == "cuda":
                    torch.cuda.synchronize()
                else:
                    torch.mps.synchronize()
                if not bool((output == 9).all().item()):
                    raise RuntimeError(f"Unexpected {device.upper()} convolution result")
        detail = (f"{device.upper()} computation passed." if test else
                  f"{device.upper()} detected. Run lisai doctor to verify computation.")
        return ComputeStatus(device, detail, version, runtime, name,
                             "passed" if device == "cuda" and test else "not run",
                             "passed" if device == "mps" and test else "not run")
    except Exception as exc:
        return ComputeStatus("error", f"{device.upper()} check failed: {type(exc).__name__}: {exc}",
                             version, runtime, name,
                             "failed" if device == "cuda" and test_cuda else "not run",
                             "failed" if device == "mps" and test_mps else "not run")


def _version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def check_environment(*, test_cuda: bool = True, test_mps: bool = True) -> dict:
    """Return portable diagnostics, including installed (not imported) Qt bindings."""
    return {
        "lisai": _version("lisai"),
        "python": platform.python_version(),
        "executable": sys.executable,
        "platform": platform.platform(),
        "compute": asdict(check_compute(test_cuda=test_cuda, test_mps=test_mps)),
        "qt_packages": {name: _version(name) for name in
                        ("QtPy", "PySide6", "PyQt6", "PySide2", "PyQt5")},
    }


def run_doctor(*, require_cuda: bool = False) -> int:
    """Print diagnostics and fail if the compute check failed or CUDA is required."""
    import json

    report = check_environment()
    print(json.dumps(report, indent=2))
    compute = report["compute"]
    if compute["device"] not in ("cuda", "mps"):
        print("GPU setup: https://pytorch.org/get-started/locally/ (install compatible PyTorch first).")
    if compute["device"] == "error" or (require_cuda and compute["device"] != "cuda"):
        return 1
    return 0


def add_doctor_arguments(parser):
    parser.add_argument("--require-cuda", action="store_true",
                        help="Fail if CUDA cannot execute a test computation.")


def main(argv=None) -> int:
    """Handle doctor before importing LISAI; delegate all other commands."""
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "doctor":
        import argparse

        parser = argparse.ArgumentParser(prog="lisai doctor", description=
                                         "Inspect Python, PyTorch and CUDA without a workspace.")
        add_doctor_arguments(parser)
        return run_doctor(require_cuda=parser.parse_args(args[1:]).require_cuda)
    from lisai.cli import main as lisai_main

    return lisai_main(args)
