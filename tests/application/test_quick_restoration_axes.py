"""Snapshot-specific axes must be honored without weakening generic TIFF I/O."""
from pathlib import Path

import numpy as np
import pytest
import tifffile

from lisai.application.train_restore import _load_quick_snapshot_for_prediction
from lisai.application.inference_io import load_inference_tiff


def test_unlabelled_timelapse_acceptance_is_snapshot_only(tmp_path):
    path = tmp_path / 'unlabelled.tif'
    values = np.arange(4 * 12 * 16, dtype=np.uint16).reshape(4, 12, 16)
    tifffile.imwrite(path, values, photometric='minisblack')
    with tifffile.TiffFile(path) as tif:
        assert tif.series[0].axes in {'QYX', 'IYX'}
    with pytest.raises(ValueError, match='Unsupported TIFF axes'):
        load_inference_tiff(path)  # Generic file browser is deliberately strict.
    data, info = _load_quick_snapshot_for_prediction(path, 'timelapse')
    np.testing.assert_array_equal(data, values)
    assert info.axes == 'TYX'
    assert info.shape == values.shape
    with pytest.raises(ValueError, match='incompatible'):
        _load_quick_snapshot_for_prediction(path, 'single')


def test_zyx_never_becomes_time(tmp_path):
    path = tmp_path / 'stack.tif'
    tifffile.imwrite(path, np.zeros((4, 12, 16), np.uint16),
                     metadata={'axes': 'ZYX'}, photometric='minisblack')
    with pytest.raises(ValueError, match='incompatible'):
        _load_quick_snapshot_for_prediction(path, 'timelapse')


def test_single_image_snapshots(tmp_path):
    path = tmp_path / 'raw.tif'
    tifffile.imwrite(path, np.zeros((14, 12), np.float32),
                     metadata={'axes': 'YX'}, photometric='minisblack')
    data, info = _load_quick_snapshot_for_prediction(path, 'single')
    assert data.shape == (14, 12) and info.axes == 'YX'
