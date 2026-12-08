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


@pytest.mark.parametrize("axes, shape, data_format", [
    (("Y", "X"), (12, 14), "single"),
    (("T", "Y", "X"), (3, 12, 14), "timelapse"),
])
def test_host_recordings_keep_explicit_axes_and_whole_recordings(tmp_path, axes, shape, data_format):
    import tifffile
    from lisai.application import TrainingRecording
    from lisai.data.dataset_registry import load_dataset_registry
    from lisai.infra.paths import Paths
    settings = create_workspace(tmp_path / "ws")
    a = np.arange(np.prod(shape), dtype=np.uint16).reshape(shape)
    snap = create_quick_training_snapshot([
        TrainingRecording("cell/one", a, axes),
        TrainingRecording("cell/two", a + 1, axes),
    ], settings=settings, name="host_arrays", data_format=data_format)
    assert len(snap.recording_paths) == 2
    for i, path in enumerate(snap.recording_paths):
        with tifffile.TiffFile(path) as tif:
            assert tif.series[0].axes == "".join(axes)
            np.testing.assert_array_equal(tif.asarray(), a + i)
    assert not load_dataset_registry(Paths(settings).dataset_registry_path())


def test_host_recording_rejects_zyx_even_with_same_rank(tmp_path):
    from lisai.application import TrainingRecording
    settings = create_workspace(tmp_path / "ws")
    with pytest.raises(ValueError, match="TYX axes"):
        create_quick_training_snapshot([
            TrainingRecording("zstack", np.ones((3, 12, 14)), ("Z", "Y", "X")),
        ], settings=settings, name="invalid")
    assert not list_quick_snapshot_summaries(settings)
