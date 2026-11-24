"""Quick snapshot: persistent, unregistered quick snapshots for direct training."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
import tifffile
import yaml

from lisai.application import (
    create_quick_training_snapshot, load_quick_training_snapshot,
    list_quick_training_snapshots,
)
from lisai.config.settings import Settings
from lisai.config.workspace import initialize_workspace
from lisai.data.dataset_registry import load_dataset_registry, save_dataset_registry
from lisai.data.import_training import import_training_dataset
from lisai.infra.paths import Paths


@pytest.fixture
def settings(tmp_path):
    workspace = tmp_path / "workspace"
    initialize_workspace(workspace)
    return Settings.from_workspace(workspace)


def _frames(frames=3):
    return np.arange(frames * 16 * 18, dtype=np.uint16).reshape(frames, 16, 18)


def test_recon_timelapse_snapshot_is_unregistered_and_reopenable(settings, tmp_path):
    source = tmp_path / "acquisition.TIFF"
    tifffile.imwrite(source, _frames(4), metadata={"axes": "TYX"}, photometric="minisblack")
    second = np.ones((3, 16, 18), dtype=np.float32)
    paths = Paths(settings)
    registry_file = paths.dataset_registry_path()
    before = registry_file.read_bytes() if registry_file.exists() else None

    snapshot = create_quick_training_snapshot(
        [source, ("other.tif", second)], settings=settings,
        name="quick_cells", source_label="ImProcess selection",
    )
    assert snapshot.data_type == "recon"
    assert snapshot.data_format == "timelapse"
    assert snapshot.input_dir == paths.dataset_dump_dir(dataset_name="quick_cells", data_type="recon")
    assert snapshot.dataset_dir == paths.dataset_dir(dataset_name="quick_cells")
    assert [p.name for p in snapshot.recording_paths] == ["acquisition.tiff", "other.tif"]
    assert (registry_file.read_bytes() if registry_file.exists() else None) == before
    assert "quick_cells" not in load_dataset_registry(registry_file)
    np.testing.assert_array_equal(tifffile.imread(snapshot.recording_paths[0]), _frames(4))
    np.testing.assert_array_equal(tifffile.imread(snapshot.recording_paths[1]), second)
    with tifffile.TiffFile(snapshot.recording_paths[1]) as stream:
        assert stream.series[0].axes == "TYX"

    metadata = yaml.safe_load(snapshot.manifest_path.read_text(encoding="utf-8"))
    assert metadata["schema_version"] == 1
    assert metadata["kind"] == "lisai_quick_training_snapshot"
    assert metadata["purpose"] == "train_and_restore"
    assert metadata["input_path"] == "dump/recon"
    assert metadata["source_label"] == "ImProcess selection"
    assert metadata["recordings"][0]["source_path"] == str(source.resolve())
    assert metadata["recordings"][0]["shape"] == [4, 16, 18]
    assert metadata["recordings"][1]["dtype"] == "float32"
    for record, copied in zip(metadata["recordings"], snapshot.recording_paths):
        assert record["sha256"] == hashlib.sha256(copied.read_bytes()).hexdigest()
        assert record["size_bytes"] == copied.stat().st_size

    reopened = Settings.from_workspace(settings.WORKSPACE_ROOT)
    assert load_quick_training_snapshot(reopened, "quick_cells") == snapshot
    assert list_quick_training_snapshots(reopened) == [snapshot]


def test_uses_configured_dump_subfolder_and_manifest_is_workspace_relative(settings):
    settings.data_cfg.subfolders["dump"] = "acquired_data"
    snapshot = create_quick_training_snapshot([_frames()], settings=settings, name="custom")
    assert snapshot.input_dir == snapshot.dataset_dir / "acquired_data" / "recon"
    metadata = yaml.safe_load(snapshot.manifest_path.read_text(encoding="utf-8"))
    assert metadata["input_path"] == "acquired_data/recon"
    # Import metadata is self-contained even if the workspace dump convention
    # is changed after import; the copied recordings remain discoverable.
    assert load_quick_training_snapshot(settings, "custom") == snapshot


def test_single_images_and_generated_names(settings):
    arr = np.full((16, 18), 42, dtype=np.uint8)
    a = create_quick_training_snapshot([arr], settings=settings, data_format="single")
    b = create_quick_training_snapshot([arr], settings=settings, data_format="single")
    assert a.name.startswith("quick_") and b.name.startswith("quick_")
    assert a.name != b.name
    assert a.recording_paths[0].name == "recording_0001.tif"
    with tifffile.TiffFile(a.recording_paths[0]) as stream:
        assert stream.series[0].axes == "YX"
    assert load_quick_training_snapshot(settings, a.name).recording_paths == a.recording_paths
    assert {snapshot.name for snapshot in list_quick_training_snapshots(settings)} == {a.name, b.name}


def test_reject_explicit_zyx_and_color_tiffs(settings, tmp_path):
    zyx = tmp_path / "volume.tif"
    tifffile.imwrite(zyx, np.ones((3, 16, 18), np.uint16),
                     photometric="minisblack", metadata={"axes": "ZYX"})
    with pytest.raises(ValueError, match="incompatible with TYX"):
        create_quick_training_snapshot([zyx], settings=settings, name="bad_z")
    rgb = tmp_path / "rgb.tif"
    tifffile.imwrite(rgb, np.ones((16, 18, 3), np.uint8), photometric="rgb")
    with pytest.raises(ValueError, match="incompatible with TYX"):
        create_quick_training_snapshot([rgb], settings=settings, name="bad_rgb")


def test_allow_explicitly_interpreted_multipage_tiff(settings, tmp_path):
    source = tmp_path / "multipage.tif"
    tifffile.imwrite(source, _frames(3), photometric="minisblack")
    with tifffile.TiffFile(source) as stream:
        assert stream.series[0].axes in {"QYX", "IYX"}
    snapshot = create_quick_training_snapshot([source], settings=settings, name="pages")
    assert snapshot.data_format == "timelapse"
    np.testing.assert_array_equal(tifffile.imread(snapshot.recording_paths[0]), _frames(3))


def test_copy_one_file_is_allowed_at_storage_layer(settings):
    # At least two independent files is an HDN workflow constraint, not a
    # constraint on this format-neutral file-snapshot service.
    snapshot = create_quick_training_snapshot([_frames()], settings=settings, name="one")
    assert len(snapshot.recording_paths) == 1


def test_registered_import_still_works_and_does_not_appear_as_snapshot(settings):
    registered = import_training_dataset(
        [_frames(2), _frames(3)], settings=settings,
        dataset_name="legacy_raw", data_format="timelapse",
    )
    assert registered.input_dir.name == "raw"
    assert "legacy_raw" in load_dataset_registry(Paths(settings).dataset_registry_path())
    assert list_quick_training_snapshots(settings) == []
    with pytest.raises(FileExistsError, match="exists or is registered"):
        create_quick_training_snapshot([_frames()], settings=settings, name="legacy_raw")


def test_registry_entry_collision_without_directory(settings):
    registry_path = Paths(settings).dataset_registry_path()
    save_dataset_registry({"reserved": {"usage": "training"}}, registry_path)
    before = registry_path.read_bytes()
    with pytest.raises(FileExistsError, match="registered"):
        create_quick_training_snapshot([_frames()], settings=settings, name="reserved")
    assert registry_path.read_bytes() == before
    assert not Paths(settings).dataset_dir(dataset_name="reserved").exists()


def test_errors_leave_no_snapshot_or_registry_change(settings, tmp_path):
    bad_cases = [
        ([("same.TIF", _frames()), ("SAME.tif", _frames())], "collide"),
        ([np.ones((16, 18), dtype=np.uint16)], "expected TYX"),
        ([np.full((3, 16, 18), np.nan)], "NaN"),
        ([np.ones((3, 16, 18, 2))], "expected TYX"),
        ([tmp_path / "does_not_exist.tif"], "existing TIFF"),
        ([np.zeros((3, 0, 18))], "nonempty"),
        ([np.ones((3, 16, 18), dtype=bool)], "real numeric"),
        ([("../bad.tif", _frames())], "Unsafe"),
    ]
    registry_path = Paths(settings).dataset_registry_path()
    before = registry_path.read_bytes() if registry_path.exists() else None
    for index, (inputs, pattern) in enumerate(bad_cases):
        name = f"bad_{index}"
        with pytest.raises((TypeError, ValueError), match=pattern):
            create_quick_training_snapshot(inputs, settings=settings, name=name)
        assert not Paths(settings).dataset_dir(dataset_name=name).exists()
    for name in ("../traversal", "CON", "bad.", "a/b"):
        with pytest.raises(ValueError, match="Unsafe"):
            create_quick_training_snapshot([_frames()], settings=settings, name=name)
    with pytest.raises(ValueError, match="Unsafe"):
        create_quick_training_snapshot([_frames()], settings=settings, data_type="../outside")
    with pytest.raises(ValueError, match="data_format"):
        create_quick_training_snapshot([_frames()], settings=settings, data_format="xyz")
    assert (registry_path.read_bytes() if registry_path.exists() else None) == before
    root = Paths(settings).training_datasets_root()
    assert not root.exists() or not any(p.name.startswith(".bad_") for p in root.iterdir())


def test_copy_failure_rolls_back_stage(settings, monkeypatch):
    from lisai.application import quick_snapshots
    actual_write = quick_snapshots._write_recordings

    def partially_write(records, destination_dir, **kwargs):
        actual_write(records[:1], destination_dir, **kwargs)
        raise OSError("copy stopped")

    monkeypatch.setattr(quick_snapshots, "_write_recordings", partially_write)
    with pytest.raises(OSError, match="copy stopped"):
        create_quick_training_snapshot([_frames(), _frames()], settings=settings, name="failed")
    root = Paths(settings).training_datasets_root()
    assert not (root / "failed").exists()
    assert not any(p.name.startswith(".failed.quick-") for p in root.iterdir())


def test_destination_collision_preserves_contents(settings):
    first = create_quick_training_snapshot([_frames()], settings=settings, name="existing")
    before = first.manifest_path.read_bytes()
    with pytest.raises(FileExistsError):
        create_quick_training_snapshot([_frames()], settings=settings, name="existing")
    assert first.manifest_path.read_bytes() == before
    with pytest.raises(FileExistsError):
        create_quick_training_snapshot([_frames()], settings=settings, name="EXISTING")


def test_missing_and_mutated_copied_files_detected(settings):
    first = create_quick_training_snapshot([_frames()], settings=settings, name="original")
    path = first.recording_paths[0]
    with path.open("r+b") as stream:
        stream.seek(100)
        original = stream.read(1)
        stream.seek(100)
        stream.write(bytes([original[0] ^ 1]))
    with pytest.raises(ValueError, match="changed since import"):
        load_quick_training_snapshot(settings, "original")
    with pytest.raises(ValueError, match="changed since import"):
        list_quick_training_snapshots(settings)
    path.unlink()
    with pytest.raises(FileNotFoundError, match="missing"):
        load_quick_training_snapshot(settings, "original")


def test_symlink_in_stored_input_rejected(settings, tmp_path):
    snapshot = create_quick_training_snapshot([_frames()], settings=settings, name="links")
    manifest = yaml.safe_load(snapshot.manifest_path.read_text(encoding="utf-8"))
    target = tmp_path / "external"
    target.mkdir()
    (target / "copied.tif").write_bytes(snapshot.recording_paths[0].read_bytes())
    snapshot.recording_paths[0].unlink()
    snapshot.input_dir.rmdir()
    try:
        snapshot.input_dir.symlink_to(target, target_is_directory=True)
    except (NotImplementedError, OSError):
        pytest.skip("Symlinks unavailable on this platform")
    with pytest.raises(ValueError, match="symlink"):
        load_quick_training_snapshot(settings, "links")


def test_tampered_manifest_paths_rejected(settings):
    snapshot = create_quick_training_snapshot([_frames()], settings=settings, name="safe")
    initial = yaml.safe_load(snapshot.manifest_path.read_text(encoding="utf-8"))
    invalid = [
        ("input_path", "../outside"),
        ("input_path", "/tmp/outside"),
        ("recordings", [{**initial["recordings"][0], "relative_path": "../outside.tif"}]),
        ("recordings", [{**initial["recordings"][0], "relative_path": "dump/other.tif"}]),
        ("kind", "unrelated"),
        ("schema_version", 999),
    ]
    for key, value in invalid:
        tampered = dict(initial)
        tampered[key] = value
        snapshot.manifest_path.write_text(yaml.safe_dump(tampered), encoding="utf-8")
        with pytest.raises((ValueError, FileNotFoundError)):
            load_quick_training_snapshot(settings, "safe")
    snapshot.manifest_path.write_text(yaml.safe_dump(initial), encoding="utf-8")
    assert load_quick_training_snapshot(settings, "safe") == snapshot


def test_unregistered_snapshot_not_in_registered_catalog(settings):
    from lisai.application import list_training_datasets
    create_quick_training_snapshot([_frames(), _frames()], settings=settings, name="unregistered")
    assert not any(entry.name == "unregistered" for entry in list_training_datasets(settings))
    assert [snap.name for snap in list_quick_training_snapshots(settings)] == ["unregistered"]
