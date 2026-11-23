"""UX-2: older prepared datasets are selectable without migration or mutations."""
from __future__ import annotations

import numpy as np
import pytest
import tifffile
import yaml

from lisai.application import (
    PreparedReadiness, TrainingConfigDocument, create_workspace,
    list_prepared_inputs, preview_prepared_dataset_change,
    apply_prepared_dataset_change,
)
from lisai.data.dataset_registry import save_dataset_registry
from lisai.infra.paths import Paths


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
    assert all(o.readiness == PreparedReadiness.READY_LEGACY for o in opts)
    assert all(o.ready_for_training and not o.verified_manifest for o in opts)
    assert {(o.train_count, o.val_count, o.test_count) for o in opts} == {(2, 1, 0)}
    doc = _doc(settings, paired=True)
    before = doc.yaml_text
    preview = preview_prepared_dataset_change(
        doc, settings, 'old_benchmark', data_type='recon',
        input_key='resolft', target_key='conf')
    assert doc.yaml_text == before
    assert any('unverified' in w for w in preview.warnings)
    apply_prepared_dataset_change(doc, preview, settings=settings)
    assert doc.read_field(('data', 'input')) == 'resolft'
    assert doc.read_field(('data', 'target')) == 'conf'
    assert doc.read_field(('data', 'prep_before')) is True
    assert not paths.preprocess_log_path(dataset_name='old_benchmark', data_type='recon').exists()
    for file, (body, mtime) in observed.items():
        assert file.read_bytes() == body
        assert file.stat().st_mtime_ns == mtime


def test_root_level_legacy_output_without_log(tmp_path):
    settings, _ = _layout(tmp_path, root_level=True)
    opts = list_prepared_inputs(settings, 'old_benchmark')
    assert len(opts) == 1
    assert opts[0].output_key == 'main' and opts[0].output_path == ''
    assert opts[0].readiness == PreparedReadiness.READY_LEGACY
    preview = preview_prepared_dataset_change(
        _doc(settings), settings, 'old_benchmark', data_type='recon', input_key='main')
    assert (('data', 'input'), 'replace_me_input', '') in preview.changes


def test_missing_log_after_modern_preprocessing_is_legacy_not_verified(tmp_path):
    # Existing outputs are valid; deleting the log cannot fabricate provenance.
    settings, root = _layout(tmp_path)
    paths = Paths(settings)
    log = paths.preprocess_log_path(dataset_name='old_benchmark', data_type='recon')
    opt, = list_prepared_inputs(settings, 'old_benchmark')
    assert opt.ready_for_training and opt.readiness == PreparedReadiness.READY_LEGACY
    log.write_text(yaml.safe_dump({'status': 'failed'}), encoding='utf-8')
    opt, = list_prepared_inputs(settings, 'old_benchmark')
    assert opt.readiness == PreparedReadiness.INCOMPLETE and not opt.ready_for_training
    assert any('failed' in w for w in opt.warnings)
    log.write_text(yaml.safe_dump({'version': 1, 'status': 'success', 'items': []}), encoding='utf-8')
    opt, = list_prepared_inputs(settings, 'old_benchmark')
    assert opt.readiness == PreparedReadiness.INCOMPLETE
    assert any('incomplete/inconsistent' in w for w in opt.warnings)
    log.write_text(yaml.safe_dump({'old_report': {'n_files': 3}}), encoding='utf-8')
    opt, = list_prepared_inputs(settings, 'old_benchmark')
    assert opt.readiness == PreparedReadiness.READY_LEGACY
    log.write_text('broken: [', encoding='utf-8')
    opt, = list_prepared_inputs(settings, 'old_benchmark')
    assert opt.readiness == PreparedReadiness.INCOMPLETE


def test_legacy_requires_real_nonempty_splits_and_valid_headers(tmp_path):
    settings, root = _layout(tmp_path)
    (root / 'resolft' / 'val' / 'cell_c.tif').unlink()
    opt, = list_prepared_inputs(settings, 'old_benchmark')
    assert opt.readiness == PreparedReadiness.INCOMPLETE
    assert any('No validation' in w for w in opt.warnings)
    tifffile.imwrite(root / 'resolft' / 'val' / 'cell_c.tif', np.ones((16, 16), np.uint16))
    (root / 'resolft' / 'train' / 'cell_a.tif').write_bytes(b'not a tiff')
    opt, = list_prepared_inputs(settings, 'old_benchmark')
    assert not opt.ready_for_training
    assert any('Unreadable' in w for w in opt.warnings)
    tifffile.imwrite(root / 'resolft' / 'train' / 'cell_a.tif', np.ones((4, 16, 16), np.uint16),
                     photometric='minisblack', metadata={'axes': 'ZYX'})
    opt, = list_prepared_inputs(settings, 'old_benchmark')
    assert not opt.ready_for_training
    assert any('expected 2D' in w or 'unsupported TIFF axes' in w for w in opt.warnings)


def test_equal_counts_but_mismatched_paired_filenames_rejected(tmp_path):
    settings, root = _layout(tmp_path, paired=True)
    (root / 'conf' / 'val' / 'cell_c.tif').rename(root / 'conf' / 'val' / 'other_cell.tif')
    assert all(o.ready_for_training for o in list_prepared_inputs(settings, 'old_benchmark'))
    with pytest.raises(ValueError, match='filenames differ'):
        preview_prepared_dataset_change(_doc(settings, paired=True), settings,
            'old_benchmark', data_type='recon', input_key='resolft', target_key='conf')


def test_symlink_split_is_not_ready(tmp_path):
    settings, root = _layout(tmp_path)
    folder = root / 'resolft' / 'train'
    other = root / 'separate'
    other.mkdir()
    for file in folder.iterdir():
        file.rename(other / file.name)
    folder.rmdir()
    try:
        folder.symlink_to(other, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip('No symlink support on this filesystem')
    opt, = list_prepared_inputs(settings, 'old_benchmark')
    assert not opt.ready_for_training
    assert any('symlink' in warning for warning in opt.warnings)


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
    assert opt.readiness == PreparedReadiness.READY_LEGACY


def test_legacy_without_unambiguous_roles_cannot_be_selected(tmp_path):
    settings, _ = _layout(tmp_path)
    registry_path = Paths(settings).dataset_registry_path()
    meta = yaml.safe_load(registry_path.read_text(encoding='utf-8'))
    meta['old_benchmark'].pop('defaults')
    registry_path.write_text(yaml.safe_dump(meta), encoding='utf-8')
    opt, = list_prepared_inputs(settings, 'old_benchmark')
    assert opt.role == 'aux'
    assert opt.readiness == PreparedReadiness.INCOMPLETE
