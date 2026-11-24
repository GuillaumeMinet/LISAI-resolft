"""Training workflow GUI catalog must not hash all recording bytes during startup."""

import numpy as np
import pytest

from lisai.application import (
    create_quick_training_snapshot, create_workspace,
    list_quick_snapshot_summaries, load_quick_training_snapshot,
)


def test_summary_catalog_is_lightweight_and_does_not_claim_integrity(tmp_path):
    settings = create_workspace(tmp_path / 'workspace')
    snap = create_quick_training_snapshot(
        [('cell_1.tif', np.ones((2, 10, 14), np.uint16)),
         ('cell_2.tif', np.ones((2, 10, 14), np.uint16))],
        settings=settings, name='my_quick',
    )
    summary = list_quick_snapshot_summaries(settings)
    assert len(summary) == 1
    assert summary[0].name == 'my_quick'
    assert summary[0].data_type == 'recon'
    assert summary[0].data_format == 'timelapse'
    assert summary[0].recording_count == 2
    # Tamper with a recording: catalog display is still fast, actual usage
    # goes through integrity checked load_quick_training_snapshot().
    snap.recording_paths[0].write_bytes(b'corrupted')
    assert list_quick_snapshot_summaries(settings) == summary
    with pytest.raises((ValueError, OSError), match='hash|sha|size|invalid|mismatch|changed|corrupt'):
        load_quick_training_snapshot(settings, 'my_quick')
