"""Benchmark preprocessing prepared output readiness and explicit YAML binding."""
from pathlib import Path

import numpy as np
import pytest
import yaml
import tifffile

from lisai.application import (
    PreparedReadiness, TrainingConfigDocument, apply_prepared_dataset_change, create_workspace,
    list_prepared_inputs, preview_prepared_dataset_change,
    preview_preprocessing, register_training_dataset_source, run_preprocessing,
)
from lisai.infra.paths import Paths
from lisai.data.dataset_registry import load_dataset_registry, save_dataset_registry


@pytest.fixture
def prepared(tmp_path):
    settings = create_workspace(tmp_path / "workspace")
    register_training_dataset_source(
        settings=settings, dataset_name="benchmark", data_format="single",
        inputs=[(f"img_{i}.tif", np.ones((16, 16), np.uint16) * (i + 1)) for i in range(4)],
    )
    config = {"dataset_name": "benchmark", "pipeline": "single_recon",
              "data_type": "recon", "fmt": "single", "pipeline_cfg": {},
              "split": {"enabled": True, "mode": "manual",
                        "manual": {"val": ["img_2.tif"], "test": ["img_3.tif"]}}}
    run_preprocessing(preview_preprocessing(config, settings=settings), settings=settings)
    return settings


def _document(settings, preset="denoising_hdn_unsup"):
    return TrainingConfigDocument.from_source(settings, f"presets/{preset}.yml")


def test_root_output_binding_is_explicit_and_retains_science(prepared):
    settings = prepared
    option, = list_prepared_inputs(settings, "benchmark")
    assert option.output_key == "main" and option.output_path == ""
    assert (option.train_count, option.val_count, option.test_count) == (2, 1, 1)
    assert option.readiness == PreparedReadiness.PREPROCESSED and option.ready_for_training
    doc = _document(settings)
    original = doc.yaml_text
    preview = preview_prepared_dataset_change(doc, settings, "benchmark",
                                               data_type="recon", input_key="main")
    assert doc.yaml_text == original
    assert (('data', 'input'), 'replace_me_input', '') in preview.changes
    apply_prepared_dataset_change(doc, preview, settings=settings)
    assert doc.read_field(('data', 'input')) == ''
    assert doc.read_field(('routing', 'data_subfolder')) == 'preprocess/recon'
    assert doc.read_field(('data', 'dataset_name')) == 'benchmark'
    assert doc.read_field(('data', 'prep_before')) is True
    assert doc.read_field(('data', 'already_split')) is True
    assert doc.read_field(('experiment', 'task', 'betaKL')) == 0.5
    with pytest.raises(RuntimeError, match='changed since preview'):
        apply_prepared_dataset_change(doc, preview, settings=settings)


def test_missing_val_makes_output_not_preprocessed(prepared):
    settings = prepared
    paths = Paths(settings)
    root = paths.dataset_preprocess_dir(dataset_name="benchmark", data_type="recon")
    doc = _document(settings)
    preview = preview_prepared_dataset_change(doc, settings, "benchmark",
                                               data_type="recon", input_key="main")
    (root / "val" / "c02.tif").unlink()
    option, = list_prepared_inputs(settings, "benchmark")
    assert not option.ready_for_training and option.val_count == 0
    with pytest.raises(ValueError, match='not training ready'):
        preview_prepared_dataset_change(doc, settings, "benchmark",
                                        data_type="recon", input_key="main")
    with pytest.raises(RuntimeError, match='changed since preview'):
        apply_prepared_dataset_change(doc, preview, settings=settings)
    option, = list_prepared_inputs(settings, "benchmark")
    assert option.readiness == PreparedReadiness.NOT_PREPROCESSED


def test_preprocessing_log_metadata_does_not_affect_prepared_detection(prepared):
    settings = prepared
    paths = Paths(settings)
    log = paths.preprocess_log_path(dataset_name="benchmark", data_type="recon")
    original = list_prepared_inputs(settings, "benchmark")[0]
    assert original.readiness == PreparedReadiness.PREPROCESSED
    # Even a failed/inconsistent historical log is NOT a readiness gate.
    log.write_text(yaml.safe_dump({"status": "failed", "dataset_name": "another_name"}),
                   encoding="utf-8")
    option, = list_prepared_inputs(settings, "benchmark")
    assert option.readiness == PreparedReadiness.PREPROCESSED
    assert option.ready_for_training and option.warnings == original.warnings
    log.unlink()
    assert list_prepared_inputs(settings, "benchmark")[0].readiness == PreparedReadiness.PREPROCESSED


def test_stale_registry_output_rejected(prepared):
    settings = prepared
    paths = Paths(settings)
    doc = _document(settings)
    preview = preview_prepared_dataset_change(doc, settings, "benchmark",
                                               data_type="recon", input_key="main")
    registry = load_dataset_registry(paths.dataset_registry_path())
    registry['benchmark']['description'] = 'New description'
    save_dataset_registry(registry, paths.dataset_registry_path())
    with pytest.raises(RuntimeError, match='Prepared dataset changed'):
        apply_prepared_dataset_change(doc, preview, settings=settings)


def test_explicit_paired_selection_for_supervised_training(tmp_path):
    settings = create_workspace(tmp_path / 'workspace')
    paths = Paths(settings)
    root = paths.dataset_dump_dir(dataset_name='paired', data_type='recon')
    for folder in ('resolft', 'conf'):
        (root / folder).mkdir(parents=True)
        for i in range(4):
            tifffile.imwrite(root / folder / f'cell_{i}.tif', np.ones((16,16), np.uint16) * (i+1))
    register_training_dataset_source(settings=settings, dataset_name='paired', data_format='single')
    cfg = {'dataset_name':'paired', 'pipeline':'paired_single_recon',
           'data_type':'recon', 'fmt':'single', 'pipeline_cfg': {
               'input_subfolder':'resolft', 'gt_subfolder':'conf', 'registration':False},
           'split':{'enabled':True, 'mode':'manual', 'manual':{
               'val':['cell_2.tif'], 'test':['cell_3.tif']}}}
    run_preprocessing(preview_preprocessing(cfg, settings=settings), settings=settings)
    opts = list_prepared_inputs(settings, 'paired')
    assert {o.output_key for o in opts} == {'inp', 'gt'}
    doc = _document(settings, 'denoising_hdn_sup')
    with pytest.raises(ValueError, match='requires an explicit'):
        preview_prepared_dataset_change(doc, settings, 'paired', data_type='recon', input_key='inp')
    preview = preview_prepared_dataset_change(doc, settings, 'paired',
                                               data_type='recon', input_key='inp', target_key='gt')
    apply_prepared_dataset_change(doc, preview, settings=settings)
    assert doc.read_field(('data', 'input')) == 'resolft'
    assert doc.read_field(('data', 'target')) == 'conf'
    assert doc.read_field(('data', 'paired')) is True
    assert doc.read_field(('experiment', 'task', 'supervised')) is True
    with pytest.raises(ValueError, match='unsupervised task'):
        preview_prepared_dataset_change(_document(settings), settings, 'paired',
                                        data_type='recon', input_key='inp', target_key='gt')


def test_prepared_discovery_does_not_decode_or_open_tiffs(prepared, monkeypatch):
    settings = prepared
    root = Paths(settings).dataset_preprocess_dir(dataset_name='benchmark', data_type='recon')
    (root / 'train' / 'c00.tif').write_bytes(b'not a valid TIFF')
    def forbid_open(*args, **kwargs):
        raise AssertionError('Dataset discovery must not read image headers')
    monkeypatch.setattr(tifffile, 'TiffFile', forbid_open)
    option, = list_prepared_inputs(settings, 'benchmark')
    assert option.readiness == PreparedReadiness.PREPROCESSED
    assert option.ready_for_training
    # Invalid image data is still an error when the training loader reads it.
