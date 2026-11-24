"""Training workflow Qt smoke tests; run with QT_QPA_PLATFORM=offscreen and a Qt binding."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
import tifffile
import yaml

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
try:
    from qtpy import QtWidgets
    import pyqtgraph  # noqa
except (ImportError, RuntimeError):
    pytest.skip('Qt + pyqtgraph unavailable', allow_module_level=True)

from lisai.application import (
    create_workspace, list_quick_training_snapshots, list_user_training_configs,
    register_training_dataset_source, list_prepared_inputs,
)
from lisai.app.main_window import LisaiMainWindow
from lisai.qt.training.quick_workflow import TrainAndRestoreWidget
from lisai.qt.training.preprocessing import DatasetPreparationWidget
from lisai.qt.training_session import get_training_session
from lisai.application.config_document import TrainingConfigDocument
from lisai.infra.paths import Paths


@pytest.fixture(scope='module')
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def settings(tmp_path):
    return create_workspace(tmp_path / 'wf4-workspace')


def _known_hdn_config(settings):
    noise = Paths(settings).noise_model_dir(noiseModel_name='calibrated')
    noise.mkdir(parents=True, exist_ok=True)
    np.savez(noise / 'GMM.npz', min_signal=[0.0], max_signal=[255.0],
             trained_weight=np.zeros((3, 2)), min_sigma=[1.0])
    (noise / 'norm_prm.json').write_text(json.dumps({'clip': 0, 'normalize_data': False}))
    template = Path(__file__).resolve().parents[2] / 'src/lisai/resources/configs/training/presets/denoising_hdn_unsup.yml'
    cfg = yaml.safe_load(template.read_text(encoding='utf-8'))
    cfg.pop('metadata')
    cfg['noise_model']['name'] = 'calibrated'
    cfg['data'].update(patch_size=32, val_patch_size=32)
    cfg['experiment']['exp_name'] = 'wf4_quick'
    config = settings.TRAINING_CONFIG_DIR / 'my_unsup_hdn.yml'
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
    return config


def _drain(app, worker):
    assert worker.wait(15000), 'Quick training worker did not finish'
    for _ in range(12):
        app.processEvents()


def test_two_workflows_share_session_and_preserve_state(app, settings):
    main = LisaiMainWindow(settings)
    quick = main.training.quick
    benchmark = main.training.benchmark
    assert main.tabs.count() == 2
    assert quick.session is benchmark.session is main.session
    assert benchmark.data_widget.library.preparation.document_provider is None
    assert benchmark.data_widget.library.views.currentIndex() == 0
    benchmark.expand("config")
    quick.data_widget.set_recordings([('cell_01.tif', np.ones((3, 72, 72), np.uint16)),
                          ('cell_02.tif', np.ones((3, 72, 72), np.uint16))])
    main.training.workflow.setCurrentIndex(1)
    main.training.workflow.setCurrentIndex(0)
    assert quick.data_widget.sources.count() == 2
    assert benchmark._expanded == "config"
    main.close()


def test_quick_preflight_and_config_commit(app, settings, monkeypatch):
    _known_hdn_config(settings)
    quick = TrainAndRestoreWidget(settings, session=get_training_session())
    quick.data_widget.set_recordings([('first.tif', np.ones((3, 72, 80), np.uint16)),
                          ('second.tif', np.ones((3, 72, 80), np.uint16) * 2)])
    quick.refresh_configs()
    assert quick.config_combo.count() >= 1
    assert not quick.train_button.isEnabled()
    quick.prepare()
    worker = quick._prepare_worker
    _drain(app, worker)
    assert quick._preview is not None, quick.status.text()
    assert quick.train_button.isEnabled()
    assert 'train=1, val=1, test=0' in quick.preview_text.toPlainText()
    assert len(list_quick_training_snapshots(settings)) == 1
    from lisai.data.dataset_registry import load_dataset_registry
    assert not load_dataset_registry(Paths(settings).dataset_registry_path())
    calls = []
    monkeypatch.setattr(QtWidgets.QMessageBox, 'question', lambda *a, **kw: QtWidgets.QMessageBox.Yes)
    monkeypatch.setattr(quick.session, 'start', lambda **kw: calls.append(kw))
    quick.start_training()
    assert len(calls) == 1
    assert calls[0]['plan'].config_path.is_file()
    assert calls[0]['plan'].config_path.parent.name == 'submitted_configs'
    assert calls[0]['plan'].dataset_name.startswith('quick_')
    assert len(list_user_training_configs(settings)) == 1
    quick.close()


def test_benchmark_preprocess_preview_and_prepared_selection(app, settings, monkeypatch):
    register_training_dataset_source(
        settings=settings, dataset_name='benchmark', data_format='single',
        inputs=[(f'cell_{i}.tif', np.ones((14, 14), np.uint16) * (i + 1)) for i in range(5)])
    from lisai.application import run_preprocessing, preview_preprocessing
    cfg = {'dataset_name': 'benchmark', 'pipeline': 'single_recon',
           'data_type': 'recon', 'fmt': 'single', 'pipeline_cfg': {},
           'split': {'enabled': True, 'mode': 'manual', 'manual':
                     {'val': ['cell_3.tif'], 'test': ['cell_4.tif']}}}
    prep = run_preprocessing(preview_preprocessing(cfg, settings=settings), settings=settings)
    assert list_prepared_inputs(settings, 'benchmark')[0].ready_for_training
    template = Path(__file__).resolve().parents[2] / 'src/lisai/resources/configs/training/presets/denoising_hdn_unsup.yml'
    body = yaml.safe_load(template.read_text(encoding='utf-8'))
    body.pop('metadata')
    document = TrainingConfigDocument.from_text(yaml.safe_dump(body))
    original = document.yaml_text
    panel = DatasetPreparationWidget(settings, document_provider=lambda: document)
    panel.dataset_combo.setCurrentText('benchmark')
    panel.refresh_prepared()
    assert panel.input_combo.count() == 1
    assert panel.options_table.item(0, 5).text() == 'Preprocessed'
    monkeypatch.setattr(QtWidgets.QMessageBox, 'question', lambda *a, **kw: QtWidgets.QMessageBox.Yes)
    changes = []
    panel.documentUpdated.connect(lambda: changes.append(True))
    panel.apply_prepared()
    assert changes
    assert document.yaml_text != original
    assert document.read_field(('data','prep_before')) is True
    assert document.read_field(('data','dataset_name')) == 'benchmark'
    panel.close()
