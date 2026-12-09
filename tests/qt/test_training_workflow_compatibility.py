"""Training workflow Qt smoke tests; run with QT_QPA_PLATFORM=offscreen and a Qt binding."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
import yaml

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
try:
    from qtpy import QtWidgets
    import pyqtgraph  # noqa
except (ImportError, RuntimeError):
    pytest.skip('Qt + pyqtgraph unavailable', allow_module_level=True)

from lisai.application import (
    create_workspace,
    list_quick_training_snapshots,
    list_user_training_configs,
)
from lisai.qt.training.quick_workflow import TrainAndRestoreWidget
from lisai.qt.training_session import get_training_session
from lisai.infra.paths import Paths


@pytest.fixture(scope='module')
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def settings(tmp_path):
    return create_workspace(tmp_path / 'legacy-quick-workspace')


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
