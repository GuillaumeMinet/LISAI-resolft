"""Immutable submission: queue-compatible immutable submissions without queued jobs."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import yaml

from lisai.application import (create_workspace, prepare_training_submission,
                               validate_training_submission, load_training_submission)
from lisai.data.import_training import import_training_dataset
from lisai.infra.paths import Paths
from lisai.infra.training_snapshots import write_training_config_snapshot
from lisai_runner.queue.storage import default_queue_root, discover_jobs


def _training_yaml(settings):
    import_training_dataset([
        np.ones((3, 32, 32), np.uint16), np.ones((3, 32, 32), np.uint16) * 2,
    ], settings=settings, dataset_name="demo", data_format="timelapse")
    path = Path(__file__).resolve().parents[2] / "src/lisai/resources/configs/training/examples/vim_upsamp_singleframe.yml"
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    doc["data"].update(dataset_name="demo", input="raw", target=None, paired=False,
                       prep_before=False, already_split=False, data_format="timelapse")
    doc["experiment"].update(exp_name="ux3_test", overwrite=False)
    doc["routing"]["data_subfolder"] = ""
    return yaml.safe_dump(doc, sort_keys=False)


def test_in_memory_submission_is_frozen_and_not_queued(tmp_path):
    settings = create_workspace(tmp_path / "ws")
    text = _training_yaml(settings)
    first = prepare_training_submission(settings=settings, config_text=text)
    second = prepare_training_submission(settings=settings, config_text=text)
    assert first.submission_id != second.submission_id
    assert first.config_path != second.config_path
    assert first.config_path.read_text(encoding="utf-8") == text
    assert first.metadata_path.is_file()
    assert first.plan.mode == "train" and first.plan.config_path == first.config_path
    reloaded = load_training_submission(first.config_path, settings=settings)
    assert reloaded.config_path == first.config_path
    assert reloaded.submission_id == first.submission_id
    assert reloaded.plan.dataset_name == first.plan.dataset_name
    root = default_queue_root(paths=Paths(settings))
    jobs, bad = discover_jobs(queue_root=root)
    assert jobs == () and bad == ()
    assert validate_training_submission(first, settings=settings).config_path == first.config_path
    with pytest.raises(RuntimeError, match="changed"):
        first.config_path.write_text(text + "# altered\n", encoding="utf-8")
        validate_training_submission(first, settings=settings)


def test_file_submission_retains_source_and_original_bytes(tmp_path):
    settings = create_workspace(tmp_path / "ws")
    path = Path(settings.TRAINING_CONFIG_DIR) / "source.yml"
    path.parent.mkdir(parents=True, exist_ok=True)
    content = _training_yaml(settings) + "# source is not modified\n"
    # Keep Windows CRLF and comments byte-for-byte in the submitted snapshot.
    path.write_bytes(content.encode("utf-8").replace(b"\n", b"\r\n"))
    original = path.read_bytes()
    submission = prepare_training_submission(settings=settings, config_path=path)
    assert submission.source_config == path.resolve()
    assert submission.config_path.read_bytes() == original
    assert path.read_bytes() == original
    assert validate_training_submission(submission, settings=settings)
    submission.config_path.unlink()
    with pytest.raises(ValueError, match="missing"):
        validate_training_submission(submission, settings=settings)


def test_invalid_yaml_has_no_snapshot_side_effects(tmp_path):
    settings = create_workspace(tmp_path / "ws")
    with pytest.raises(ValueError):
        prepare_training_submission(settings=settings, config_text="experiment: [")
    root = default_queue_root(paths=Paths(settings))
    assert not (root / "submitted_configs").exists()


def test_snapshot_atomic_concurrent_and_preserves_exact_bytes(tmp_path):
    root = tmp_path / "queue"
    src = tmp_path / "source.yaml"
    src.write_bytes(b"value: 1\r\n# preserve bytes\r\n")
    def create(_):
        return write_training_config_snapshot(queue_root=root, config_path=src)
    with ThreadPoolExecutor(max_workers=8) as pool:
        snapshots = list(pool.map(create, range(24)))
    assert len({s.config_path for s in snapshots}) == 24
    assert all(s.config_path.read_bytes() == src.read_bytes() and s.config_path.suffix == ".yaml"
               for s in snapshots)
    assert not list((root / "submitted_configs").glob("*.tmp"))


def test_queue_root_env_override_and_workspace_guard(monkeypatch, tmp_path):
    settings = create_workspace(tmp_path / "ws")
    text = _training_yaml(settings)
    root = tmp_path / "override_queue"
    monkeypatch.setenv("LISAI_QUEUE_ROOT", str(root))
    submission = prepare_training_submission(settings=settings, config_text=text)
    assert submission.config_path.parent == root.resolve() / "submitted_configs"
    other = create_workspace(tmp_path / "other")
    with pytest.raises(ValueError, match="different workspace"):
        validate_training_submission(submission, settings=other)
