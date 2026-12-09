"""Headless adapter tests with explicit ImProcess contract stubs (not a real Qt host)."""
import builtins
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[2] / "host_examples" / "imswitch2"


@pytest.fixture
def load_plugin(monkeypatch):
    modules = {}
    for name in ('imswitch', 'imswitch.improcess', 'imswitch.improcess.model',
                 'imswitch.improcess.model.result', 'imswitch.improcess.model.analysis_tools',
                 'imswitch.improcess.processors', 'imswitch.improcess.processors.base',
                 'imswitch.improcess.processors.execution', 'imswitch.imcommon',
                 'imswitch.imcommon.model'):
        module = modules[name] = ModuleType(name)
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)
        if '.' in name:
            parent, child = name.rsplit('.', 1)
            setattr(modules[parent], child, module)

    class Result:
        def __init__(self, name, data, axis_labels, **kwargs):
            self.name, self.data, self.axis_labels = name, data, axis_labels
            self.__dict__.update(kwargs)

    modules['imswitch.improcess.model.result'].ProcessingResult = Result
    modules['imswitch.improcess.model.analysis_tools'].AnalysisTool = type('AnalysisTool', (), {})
    base = modules['imswitch.improcess.processors.base']
    base.Processor = type('Processor', (), {})
    base.ProcessorOutput = lambda results, keys: SimpleNamespace(results=results, keys=keys)
    modules['imswitch.imcommon.model'].checkpoint = lambda: None
    modules['imswitch.improcess.processors.execution'].report_progress = lambda event: None
    def load(name):
        # Match the actual ImProcess loader: each plugin is an isolated module.
        spec = importlib.util.spec_from_file_location(f'improcess_user_plugin_{name}', ROOT / f'{name}.py')
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, module)
        spec.loader.exec_module(module)
        return module
    return load


@pytest.fixture
def plugin(load_plugin):
    return load_plugin('lisai_restore')


def test_workflow_migration(plugin):
    p = plugin.LisaiRestoreProcessor()
    assert p.params_version == 6
    old = p.migrate_params({'pad_edges': True}, 1)
    assert old['temporal_edge_mode'] == 'black_input'
    assert old['normalization_mode'] == '' and old['tiling_size'] == ''
    assert old['hdn_performance_mode'] == 'legacy'
    assert old['hdn_batch_size'] == 1 and not old['publish_hdn_samples']
    assert p.default_params()['normalization_mode'] == 'image'
    assert p.default_params()['tiling_size'] == 'off'


def test_workspace_preference_preserves_other_settings(plugin, tmp_path):
    path = tmp_path / 'improcess_options.json'
    path.write_text(json.dumps({'another': {'option': True}}))
    workspace = tmp_path / 'workspace'
    plugin.save_lisai_workspace(workspace, options_path=path)
    assert json.loads(path.read_text())['another'] == {'option': True}
    assert plugin.load_lisai_workspace_path(options_path=path) == str(workspace.resolve())


def test_apply_retains_host_cancellation_and_sample_provenance(plugin, monkeypatch, tmp_path):
    import lisai
    from lisai.application import create_workspace
    from lisai.evaluation.inference.results import ArrayPrediction, PredictionInfo
    import lisai.promoted_models.package as package
    settings = create_workspace(tmp_path / 'ws')
    monkeypatch.setattr(plugin, 'load_selected_workspace_settings', lambda: settings)
    monkeypatch.setattr(plugin, 'get_installed_model_names', lambda _: ['model'])
    monkeypatch.setattr(package, 'load_promoted_model', lambda *a, **k: SimpleNamespace(
        saved_run=SimpleNamespace(context_length=None, is_lvae=True, upsampling_factor=2)))
    calls = []
    def predict(model, stack, **kwargs):
        calls.append((model, stack, kwargs))
        arr = np.ones((3, 12, 16), dtype=np.float32)
        return ArrayPrediction(arr, np.stack((arr, arr * 2)), PredictionInfo((0, 1, 2)))
    monkeypatch.setattr(lisai, 'predict', predict)
    source = plugin.ProcessingResult('cell', np.ones((3, 6, 8)), ['T', 'Y', 'X'],
        axis_scales=[1, 0.06, 0.06], scale_unit='um')
    processor = plugin.LisaiRestoreProcessor()
    params = {**processor.default_params(), 'model_name': 'model', 'publish_hdn_samples': True}
    output = processor.apply(source, params)
    pred, draws = output.results
    assert output.keys == ['prediction', 'hdn_samples']
    assert pred.axis_labels == ['T', 'Y', 'X']
    assert pred.axis_scales == [1, 0.03, 0.03]
    assert draws.axis_labels == ['S', 'T', 'Y', 'X']
    assert draws.supported_formats == ('hdf5',)
    assert pred._extra()['lisai_source_frame_indices'] == [0, 1, 2]
    assert calls[0][2]['return_samples'] is True
    assert calls[0][2]['cancel_check'] is sys.modules['imswitch.imcommon.model'].checkpoint
    assert calls[0][2]['on_progress'] is sys.modules['imswitch.improcess.processors.execution'].report_progress


def test_oom_retry_only_failed_inputs(plugin):
    from lisai import HDNOutOfMemoryError
    from lisai.hdn_performance import InferencePlan
    ok, failed, unrelated = object(), object(), object()
    plan = InferencePlan('cuda:0', 'fp16', True, 8, 1, None, (512, 512), 'auto', '')
    error = HDNOutOfMemoryError(plan, RuntimeError('OOM'))
    inputs, suggestion = plugin._oom_retry_candidates(
        ((ok, failed), {}, '/workspace'),
        [(failed, SimpleNamespace(exception=error)), (unrelated, SimpleNamespace(exception=error))])
    assert inputs == [failed] and suggestion == 512


@pytest.mark.parametrize("name, expected, absent", [
    ("lisai_restore", "LisaiRestoreProcessor", "LisaiTrainingTool"),
    ("lisai_training", "LisaiTrainingTool", "LisaiRestoreProcessor"),
])
def test_isolated_discovery_without_lisai_or_other_plugin(load_plugin, monkeypatch, name, expected, absent):
    original_import = builtins.__import__

    def guarded(module, *args, **kwargs):
        if module.split('.')[0] in {"lisai", "qtpy", "lisai_restore", "lisai_training"}:
            raise AssertionError(f"Unexpected discovery-time dependency: {module}")
        if name == "lisai_restore" and module.endswith("analysis_tools"):
            raise AssertionError("Restore must not depend on AnalysisTool")
        return original_import(module, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    mod = load_plugin(name)
    assert hasattr(mod, expected) and not hasattr(mod, absent)
    assert mod.PLUGIN_VERSION and mod.LISAI_REQUIREMENT.startswith("lisai[")


@pytest.mark.parametrize("name", ["lisai_restore", "lisai_training"])
def test_dependency_diagnostics(load_plugin, monkeypatch, name):
    mod = load_plugin(name)
    def absent_distribution(_):
        raise importlib.metadata.PackageNotFoundError("lisai")
    monkeypatch.setattr(importlib.metadata, "version", absent_distribution)
    with pytest.raises(RuntimeError, match="LISAI is not installed"):
        mod._require_lisai()
    monkeypatch.setattr(importlib.metadata, "version", lambda _: "0.0.1")
    with pytest.raises(RuntimeError, match="Unsupported LISAI version") as error:
        mod._require_lisai()
    assert mod.LISAI_REQUIREMENT in str(error.value)
    monkeypatch.setattr(importlib.metadata, "version", lambda _: "0.1.0")
    with pytest.raises(RuntimeError, match="Unsupported LISAI version"):
        mod._require_lisai()
    monkeypatch.setattr(importlib.metadata, "version", lambda _: "0.2.0")
    mod._require_lisai()
    original_import = builtins.__import__

    def missing(module, *args, **kwargs):
        if module.startswith("lisai"):
            raise ModuleNotFoundError("LISAI missing")
        return original_import(module, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", missing)
    with pytest.raises(RuntimeError, match="python -m pip install") as error:
        mod._require_lisai()
    assert mod.LISAI_REQUIREMENT in str(error.value)


@pytest.fixture
def qt_host_stub(monkeypatch):
    """Test the actual host coordination methods without rendering Qt widgets."""
    app = SimpleNamespace(aboutToQuit=SimpleNamespace(connect=lambda callback: None))
    qt = ModuleType("qtpy")
    qt.QtCore = SimpleNamespace(QObject=type("QObject", (), {"__init__": lambda self, parent: None}))
    qt.QtWidgets = SimpleNamespace(QApplication=SimpleNamespace(instance=lambda: app))
    monkeypatch.setitem(sys.modules, "qtpy", qt)
    return app


def test_shared_workspace_guards_and_refresh(load_plugin, qt_host_stub, monkeypatch, tmp_path):
    restore = load_plugin('lisai_restore')
    training = load_plugin('lisai_training')
    options = tmp_path / 'improcess_options.json'
    for mod in (restore, training):
        monkeypatch.setattr(mod, '_options_path', lambda: options)
    a, b = tmp_path / 'a', tmp_path / 'b'
    restore.save_lisai_workspace(a)
    rhost, thost = restore._host(), training._host()
    assert rhost is restore._host() and thost is training._host()
    assert restore._workspace_state() is training._workspace_state()
    assert training.load_lisai_workspace_path() == str(a)

    class Panel:
        _lisai_running = False
        refreshes = 0
        def _lisai_refresh_workspace(self):
            self.refreshes += 1
    rp, tp = Panel(), Panel()
    restore._register_workspace_panel(rp)
    training._register_workspace_panel(tp)

    rp._lisai_running = True
    with pytest.raises(RuntimeError, match="active inference"):
        training.save_lisai_workspace(b)
    rp._lisai_running = False
    thost.session = SimpleNamespace(is_active=lambda: True)
    with pytest.raises(RuntimeError, match="active training"):
        restore.save_lisai_workspace(b)
    thost.session = None
    rhost.model_manager = SimpleNamespace(is_busy=lambda: True)
    with pytest.raises(RuntimeError, match="model operation"):
        training.save_lisai_workspace(b)
    rhost.model_manager = None
    thost.data = SimpleNamespace(is_busy=lambda: True)
    with pytest.raises(RuntimeError, match="snapshot creation"):
        restore.save_lisai_workspace(b)
    thost.data = None
    assert restore.load_lisai_workspace_path() == str(a)
    assert rp.refreshes == tp.refreshes == 0
    restore.save_lisai_workspace(b)
    assert training.load_lisai_workspace_path() == str(b)
    assert rp.refreshes == tp.refreshes == 1
    training._refresh_workspace_panels()  # e.g. completed training/model update
    assert rp.refreshes == tp.refreshes == 2
