"""Prepared datasets: readiness, legacy compatibility, YAML binding and stale selections."""
from pathlib import Path

import numpy as np
import pytest
import yaml
import tifffile

from lisai.application import (
    PreparedReadiness, TrainingConfigDocument, apply_prepared_dataset_change, create_workspace,
    select_prepared_training_data, validate_prepared_training_selection,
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


def _layout(tmp_path, *, paired=False, root_level=False):
    settings = create_workspace(tmp_path / 'workspace')
    paths = Paths(settings)
    root = paths.dataset_preprocess_dir(dataset_name='old_benchmark', data_type='recon')
    if root_level:
        streams = {'': 'inp'}
    else:
        streams = {'resolft': 'inp'}
        if paired:
            streams['conf'] = 'gt'
    for name in streams:
        for split, files in [('train', ['cell_a.tif', 'cell_b.tif']), ('val', ['cell_c.tif'])]:
            folder = root / name / split
            folder.mkdir(parents=True, exist_ok=True)
            for filename in files:
                tifffile.imwrite(folder / filename, np.ones((16, 16), np.uint16))
    registry = {'old_benchmark': {
        'format': 'single',  # Historical alias is normalized by the registry loader
        'for_training': True,
        'defaults': {'recon': {
            'input': next(key for key, role in streams.items() if role == 'inp'),
            'target': next((key for key, role in streams.items() if role == 'gt'), None),
        }},
        'structure': {'recon': list(streams)},
        # Old registries can have no `outputs` declarations at all.
    }}
    save_dataset_registry(registry, paths.dataset_registry_path())
    return settings, root


def _doc(settings, *, paired=False):
    return TrainingConfigDocument.from_source(
        settings, 'presets/denoising_hdn_sup.yml' if paired
        else 'presets/denoising_hdn_unsup.yml'
    )


def test_missing_log_legacy_selection_and_read_only(tmp_path):
    settings, root = _layout(tmp_path, paired=True)
    paths = Paths(settings)
    observed = {}
    for file in (paths.dataset_registry_path(), *root.rglob('*.tif')):
        observed[file] = (file.read_bytes(), file.stat().st_mtime_ns)
    opts = list_prepared_inputs(settings, 'old_benchmark')
    assert {(o.output_path, o.role) for o in opts} == {('resolft', 'inp'), ('conf', 'gt')}
    assert all(o.readiness == PreparedReadiness.PREPROCESSED for o in opts)
    assert all(o.ready_for_training for o in opts)
    assert {(o.train_count, o.val_count, o.test_count) for o in opts} == {(2, 1, 0)}
    doc = _doc(settings, paired=True)
    before = doc.yaml_text
    preview = preview_prepared_dataset_change(
        doc, settings, 'old_benchmark', data_type='recon',
        input_key='resolft', target_key='conf')
    assert doc.yaml_text == before
    apply_prepared_dataset_change(doc, preview, settings=settings)
    assert doc.read_field(('data', 'input')) == 'resolft'
    assert doc.read_field(('data', 'target')) == 'conf'
    assert doc.read_field(('data', 'prep_before')) is True
    assert not paths.preprocess_log_path(dataset_name='old_benchmark', data_type='recon').exists()
    for file, (body, mtime) in observed.items():
        assert file.read_bytes() == body
        assert file.stat().st_mtime_ns == mtime


    # The training loader is responsible for reading and rejecting bad images.


def test_legacy_unlabeled_timelapse_stack_is_accepted(tmp_path):
    settings, root = _layout(tmp_path)
    reg = Paths(settings).dataset_registry_path()
    meta = yaml.safe_load(reg.read_text(encoding='utf-8'))
    meta['old_benchmark']['data_format'] = 'timelapse'
    reg.write_text(yaml.safe_dump(meta), encoding='utf-8')
    for file in (root / 'resolft').rglob('*.tif'):
        # Older TIFFs often lack explicit TYX and are read as tifffile QYX.
        tifffile.imwrite(file, np.ones((5, 16, 16), np.uint16), photometric='minisblack')
    opt, = list_prepared_inputs(settings, 'old_benchmark')
    assert opt.data_format == 'timelapse'
    assert opt.readiness == PreparedReadiness.PREPROCESSED


def test_legacy_without_unambiguous_roles_cannot_be_selected(tmp_path):
    settings, _ = _layout(tmp_path)
    registry_path = Paths(settings).dataset_registry_path()
    meta = yaml.safe_load(registry_path.read_text(encoding='utf-8'))
    meta['old_benchmark'].pop('defaults')
    registry_path.write_text(yaml.safe_dump(meta), encoding='utf-8')
    opt, = list_prepared_inputs(settings, 'old_benchmark')
    assert opt.role == 'aux'
    assert opt.readiness == PreparedReadiness.PREPROCESSED
    assert not opt.ready_for_training


def _legacy(tmp_path, *, paired=False, root_level=False):
    settings = create_workspace(tmp_path / "ws")
    paths = Paths(settings)
    root = paths.dataset_preprocess_dir(dataset_name="benchmark", data_type="recon")
    names = [""] if root_level else (["resolft", "conf"] if paired else ["resolft"])
    for subdir in names:
        for split, files in (("train", ["a.tif", "b.tif"]), ("val", ["c.tif"])):
            folder = root / subdir / split
            folder.mkdir(parents=True, exist_ok=True)
            for filename in files:
                tifffile.imwrite(folder / filename, np.ones((12, 12), np.uint16))
    source_key = "" if root_level else "resolft"
    registry = {"benchmark": {
        "usage": "training", "format": "single", "for_training": True,
        "defaults": {"recon": {"input": source_key, "target": "conf" if paired else None}},
        "structure": {"recon": names},
    }}
    save_dataset_registry(registry, paths.dataset_registry_path())
    return settings, root


def test_root_level_prepared_selection(tmp_path):
    settings, _ = _legacy(tmp_path, root_level=True)
    option, = list_prepared_inputs(settings, "benchmark")
    assert option.output_key == "main" and option.output_path == ""
    selection = select_prepared_training_data(settings, "benchmark", data_type="recon", input_key="main")
    assert selection.input == ""
    assert selection.target is None
    assert selection.training_fields()["routing"]["data_subfolder"] == "preprocess/recon"


def test_bad_gt_pair_and_stale_selection(tmp_path):
    settings, root = _legacy(tmp_path, paired=True)
    selected = select_prepared_training_data(settings, "benchmark", data_type="recon",
                                             input_key="resolft", target_key="conf")
    (root / "conf" / "val" / "c.tif").rename(root / "conf" / "val" / "different.tif")
    with pytest.raises(RuntimeError, match="changed since selection"):
        validate_prepared_training_selection(selected, settings=settings)
    with pytest.raises(ValueError, match="filenames differ"):
        select_prepared_training_data(settings, "benchmark", data_type="recon",
                                      input_key="resolft", target_key="conf")
    with pytest.raises(ValueError, match="different"):
        select_prepared_training_data(settings, "benchmark", data_type="recon",
                                      input_key="resolft", target_key="resolft")


def test_preprocessing_log_changes_do_not_invalidate_selection(tmp_path):
    settings, _ = _legacy(tmp_path)
    selected = select_prepared_training_data(
        settings, "benchmark", data_type="recon", input_key="resolft"
    )
    log = Paths(settings).preprocess_log_path(dataset_name="benchmark", data_type="recon")
    log.write_text("status: failed\ndataset_name: another_dataset\n", encoding="utf-8")
    assert validate_prepared_training_selection(selected, settings=settings) == selected
    log.write_text("not: [valid yaml", encoding="utf-8")
    assert validate_prepared_training_selection(selected, settings=settings) == selected


def test_optional_test_folder_does_not_gate_preparation(tmp_path):
    settings, root = _legacy(tmp_path)
    test_folder = root / "resolft" / "test"
    test_folder.mkdir(parents=True)
    # An optional, unusable test split does not change whether train/val
    # were prepared. The training backend handles independent evaluation.
    (test_folder / "broken.tif").write_bytes(b"not a tif")
    opt, = list_prepared_inputs(settings, "benchmark")
    assert opt.readiness == PreparedReadiness.PREPROCESSED
    assert opt.ready_for_training
