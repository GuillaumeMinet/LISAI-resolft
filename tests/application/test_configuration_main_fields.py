"""Configuration workspace Main tab has only real schema-backed high-priority fields."""
from __future__ import annotations

import pytest

from lisai.application import create_workspace
from lisai.application.schema_editor import (
    main_training_editor_fields, training_editor_fields, MAIN_TRAINING_FIELD_PATHS,
)


@pytest.fixture
def settings(tmp_path):
    return create_workspace(tmp_path / "ws")


@pytest.mark.parametrize("task,expected", [
    ("denoising_hdn", {"betaKL", "supervised", "name", "n_epochs", "exp_name"}),
    ("upsamp_single_frame", {"sampling_ratio", "upsampling_factor", "n_epochs", "exp_name"}),
    ("upsamp_multiframes", {"temporal_window", "upsampling_factor", "n_epochs", "exp_name"}),
    ("denoising_care", {"n_epochs", "exp_name"}),
])
def test_main_fields_are_a_curated_subset_of_real_schema(settings, task, expected):
    all_fields = {f.path: f for group in training_editor_fields(settings, task).values() for f in group}
    main = {f.path: f for group in main_training_editor_fields(settings, task).values() for f in group}
    assert expected <= {p[-1] for p in main}
    assert set(main) <= set(all_fields)
    assert set(main) <= MAIN_TRAINING_FIELD_PATHS
    assert ("data", "dataset_name") not in main
    assert ("data", "target") not in main
    assert ("training", "batch_size") not in main
    assert all(f == all_fields[p] for p, f in main.items())


def test_unknown_task_does_not_invent_scientific_controls(settings):
    main = main_training_editor_fields(settings, "unknown_task")
    paths = {f.path for group in main.values() for f in group}
    assert paths == {("experiment", "exp_name"), ("training", "n_epochs")}
