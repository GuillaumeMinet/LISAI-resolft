"""Import-first preparation candidates: browsing must remain read-only."""
from __future__ import annotations

import numpy as np

from lisai.application import (
    create_workspace, list_dataset_preparation_candidates,
    list_prepared_inputs, preview_preprocessing, register_training_dataset_source,
    run_preprocessing,
)
from lisai.infra.paths import Paths


def _source(settings, name, *, data_type="recon"):
    return register_training_dataset_source(
        settings=settings, dataset_name=name, data_type=data_type,
        data_format="single", inputs=[
            (f"cell_{i}.tif", np.full((16, 16), i + 1, np.uint16))
            for i in range(5)
        ],
    )


def _prepare(settings, dataset):
    cfg = {"dataset_name": dataset, "pipeline": "single_recon",
           "data_type": "recon", "fmt": "single", "pipeline_cfg": {},
           "split": {"enabled": True, "mode": "manual", "manual": {
               "val": ["cell_3.tif"], "test": ["cell_4.tif"]}}}
    return run_preprocessing(preview_preprocessing(cfg, settings=settings), settings=settings)


def test_only_imported_unprepared_sources_are_initial_prepare_candidates(tmp_path):
    settings = create_workspace(tmp_path / "workspace")
    _source(settings, "needs_preparation")
    _source(settings, "already_prepared")
    _prepare(settings, "already_prepared")
    registry = Paths(settings).dataset_registry_path()
    before = registry.read_bytes()

    pending = list_dataset_preparation_candidates(settings)
    assert [entry.name for entry in pending] == ["needs_preparation"]
    assert pending[0].pending_types == ("recon",)
    assert pending[0].prepared_types == ()
    assert len(pending[0].sources) == 1
    assert pending[0].sources[0].n_files == 5

    all_entries = list_dataset_preparation_candidates(settings, include_prepared=True)
    assert [entry.name for entry in all_entries] == ["already_prepared", "needs_preparation"]
    prepared = all_entries[0]
    assert prepared.prepared_types == ("recon",)
    assert prepared.pending_types == ()
    assert not prepared.needs_preparation
    assert registry.read_bytes() == before  # browsing creates no registry changes


def test_completed_preprocessing_updates_candidates_and_preserves_source(tmp_path):
    settings = create_workspace(tmp_path / "workspace")
    source = _source(settings, "new")
    assert source.n_files == 5
    assert [c.name for c in list_dataset_preparation_candidates(settings)] == ["new"]
    _prepare(settings, "new")
    assert list_dataset_preparation_candidates(settings) == ()
    assert any(o.ready_for_training and o.role == "inp"
               for o in list_prepared_inputs(settings, "new"))
    assert [c.name for c in list_dataset_preparation_candidates(
        settings, include_prepared=True)] == ["new"]
    assert len(list_dataset_preparation_candidates(settings, include_prepared=True)[0].sources) == 1


def test_partially_prepared_source_types_still_eligible(tmp_path):
    settings = create_workspace(tmp_path / "workspace")
    _source(settings, "mixed")
    _prepare(settings, "mixed")
    _source(settings, "mixed", data_type="conf")
    pending = list_dataset_preparation_candidates(settings)
    assert len(pending) == 1
    assert pending[0].name == "mixed"
    assert pending[0].prepared_types == ("recon",)
    assert pending[0].pending_types == ("conf",)
    # Scientific pipeline compatibility remains the preprocessing backend's job.
