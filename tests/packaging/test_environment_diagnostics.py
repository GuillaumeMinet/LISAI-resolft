import pytest
import torch

from lisai import diagnostics


def test_cpu_status_and_doctor(monkeypatch, capsys):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(torch.backends.mps, 'is_available', lambda: False)
    status = diagnostics.check_compute(test_cuda=True)
    assert status.device == 'cpu' and status.cuda_test == 'not run'
    assert diagnostics.run_doctor() == 0
    assert diagnostics.run_doctor(require_cuda=True) == 1
    assert 'pytorch.org/get-started' in capsys.readouterr().out


def test_cuda_status_does_not_execute_kernel(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    def fail(*args, **kwargs):
        pytest.fail('Availability check must not allocate a test tensor or initialize a CUDA device')
    monkeypatch.setattr(torch.cuda, 'get_device_name', fail)
    monkeypatch.setattr(torch, 'ones', fail)
    status = diagnostics.check_compute()
    assert status.device == 'cuda' and status.gpu_name is None
    assert status.cuda_test == 'not run'


def test_cuda_probe_computation_and_failure(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'get_device_name', lambda: 'Test GPU')
    calls = []
    real_ones = torch.ones
    def fake_ones(*args, **kwargs):
        calls.append(kwargs.pop('device'))
        return real_ones(*args, **kwargs)
    monkeypatch.setattr(torch, 'ones', fake_ones)
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: calls.append('sync'))
    assert diagnostics.check_compute(test_cuda=True).cuda_test == 'passed'
    assert calls == ['cuda', 'cuda', 'sync']
    def fail():
        raise RuntimeError('unsupported CUDA kernel')
    monkeypatch.setattr(torch.cuda, 'synchronize', fail)
    status = diagnostics.check_compute(test_cuda=True)
    assert status.device == 'error' and status.cuda_test == 'failed'
    assert 'unsupported CUDA kernel' in status.detail


def test_doctor_does_not_resolve_workspace(monkeypatch, capsys):
    from lisai import cli
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    def fail(*args, **kwargs):
        pytest.fail('doctor must not resolve the workspace')
    monkeypatch.setattr(cli, 'resolve_cli_locations', fail)
    assert cli.main(['doctor']) == 0
    assert 'compute' in capsys.readouterr().out


def test_console_doctor_survives_broken_torch_import(tmp_path):
    import os
    import subprocess
    import sys
    from pathlib import Path

    script = """
import importlib.abc
import sys
class BlockTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'torch':
            raise ImportError('simulated broken torch installation')
sys.meta_path.insert(0, BlockTorch())
from lisai_bootstrap import main
assert main(['doctor']) == 1
assert 'lisai' not in sys.modules
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2] / "src")
    result = subprocess.run([sys.executable, "-c", script], cwd=tmp_path,
                            env=env, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert "simulated broken torch installation" in result.stdout


@pytest.mark.parametrize("cuda,mps,device", [
    (True, True, "cuda"), (False, True, "mps"), (False, False, "cpu"),
])
def test_auto_inference_matches_diagnostics(monkeypatch, cuda, mps, device):
    from lisai.evaluation.runtime import _default_device

    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    assert _default_device().type == diagnostics.check_compute().device == device


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires an Apple GPU")
def test_mps_doctor_convolution():
    status = diagnostics.check_compute(test_mps=True)
    assert status.device == "mps" and status.mps_test == "passed"
