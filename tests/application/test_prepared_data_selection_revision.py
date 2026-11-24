"""Prepared data selection: independent prepared selection is read-only and revision guarded."""
from __future__ import annotations

import numpy as np
import pytest
import tifffile

from lisai.application import (
    PreparedReadiness, create_workspace, list_prepared_inputs,
    select_prepared_training_data, validate_prepared_training_selection,
)
from lisai.data.dataset_registry import save_dataset_registry
from lisai.infra.paths import Paths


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


def test_pair_selection_does_not_edit_any_files(tmp_path):
    settings, root = _legacy(tmp_path, paired=True)
    paths = Paths(settings)
    observed = {p: p.read_bytes() for p in (paths.dataset_registry_path(), *root.rglob("*.tif"))}
    selected = select_prepared_training_data(settings, "benchmark", data_type="recon",
                                             input_key="resolft", target_key="conf")
    assert selected.readiness == PreparedReadiness.PREPROCESSED
    assert selected.training_fields() == {
        "routing": {"data_subfolder": "preprocess/recon"},
        "data": {"dataset_name": "benchmark", "input": "resolft", "target": "conf",
                 "data_format": "single", "prep_before": True,
                 "already_split": True, "paired": True},
    }
    assert validate_prepared_training_selection(selected, settings=settings) == selected
    assert {p: p.read_bytes() for p in observed} == observed
    assert not paths.preprocess_log_path(dataset_name="benchmark", data_type="recon").exists()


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


def test_unready_prepared_data_cannot_be_selected(tmp_path):
    settings, root = _legacy(tmp_path)
    (root / "resolft" / "val" / "c.tif").unlink()
    with pytest.raises(ValueError, match="not ready"):
        select_prepared_training_data(settings, "benchmark", data_type="recon", input_key="resolft")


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
