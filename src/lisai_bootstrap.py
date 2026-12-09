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


@dataclass(frozen=True)
class ComputeStatus:
    """Auto-device availability, not a guarantee of successful model inference."""

    device: str
    detail: str
    torch_version: str | None = None
    cuda_runtime: str | None = None
    gpu_name: str | None = None
    cuda_test: str = "not run"

    @property
    def summary(self) -> str:
        if self.device == "cuda":
            return f"CUDA — {self.gpu_name or 'GPU detected'}"
        if self.device == "cpu":
            return "CPU — CUDA unavailable"
        return "Compute device unavailable"


def check_compute(*, test_cuda: bool = False) -> ComputeStatus:
    """Inspect the same CUDA availability used by predict(device='auto').

    The optional test allocates only tiny tensors on the current CUDA device,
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
    try:
        if not torch.cuda.is_available():
            detail = ("PyTorch is not a CUDA build." if runtime is None else
                      "CUDA is unavailable to PyTorch; check the NVIDIA driver and GPU visibility.")
            return ComputeStatus("cpu", detail, version, runtime)
        if test_cuda:
            name = torch.cuda.get_device_name()
            with torch.no_grad():
                image = torch.ones((1, 1, 8, 8), device="cuda", dtype=torch.float32)
                kernel = torch.ones((1, 1, 3, 3), device="cuda", dtype=torch.float32)
                output = torch.nn.functional.conv2d(image, kernel)
                torch.cuda.synchronize()
                if not bool((output == 9).all().item()):
                    raise RuntimeError("Unexpected CUDA convolution result")
        return ComputeStatus("cuda", "CUDA computation passed." if test_cuda else
                             "CUDA detected; computation not tested. Run lisai doctor to verify.",
                             version, runtime, name, "passed" if test_cuda else "not run")
    except Exception as exc:
        return ComputeStatus("error", f"CUDA check failed: {type(exc).__name__}: {exc}",
                             version, runtime, name, "failed" if test_cuda else "not run")


def _version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def check_environment(*, test_cuda: bool = True) -> dict:
    """Return portable diagnostics, including installed (not imported) Qt bindings."""
    return {
        "lisai": _version("lisai"),
        "python": platform.python_version(),
        "executable": sys.executable,
        "platform": platform.platform(),
        "compute": asdict(check_compute(test_cuda=test_cuda)),
        "qt_packages": {name: _version(name) for name in
                        ("QtPy", "PySide6", "PyQt6", "PySide2", "PyQt5")},
    }


def run_doctor(*, require_cuda: bool = False) -> int:
    """Print diagnostics and fail if the compute check failed or CUDA is required."""
    import json

    report = check_environment()
    print(json.dumps(report, indent=2))
    compute = report["compute"]
    if compute["device"] != "cuda":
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
