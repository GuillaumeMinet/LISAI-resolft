"""Read-only Jobs curve artifact reader, including in-flight writes and betaKL."""
from __future__ import annotations

import pytest

from lisai.application.job_artifacts import read_job_curves
from lisai.application.workspace import create_workspace
from lisai.infra.paths import Paths


@pytest.fixture
def run(tmp_path):
    settings = create_workspace(tmp_path / "workspace")
    paths = Paths(settings)
    run_dir = tmp_path / "run_01"
    run_dir.mkdir()
    return paths, run_dir


def _loss(run, text):
    paths, folder = run
    paths.loss_file_path(run_dir=folder).write_text(text, encoding="utf-8")


def _config(run, text):
    paths, folder = run
    paths.cfg_train_path(run_dir=folder).write_text(text, encoding="utf-8")


def _read(run, **options):
    paths, folder = run
    return read_job_curves(run_dir=folder, paths=paths, **options)


def test_no_data_yet_and_legacy_png_fallback(run):
    assert _read(run).curves is None
    paths, folder = run
    plot = paths.loss_plot_path(run_dir=folder)
    plot.write_bytes(b"saved old plot")
    assert _read(run).saved_plot == plot
    assert read_job_curves(run_dir=None, paths=paths).curves is None


def test_normal_training_and_single_epoch(run):
    _loss(run, "Epoch Train_loss Val_loss\n0 1.2 1.1\n")
    data = _read(run).curves
    assert data.epochs == (0.0,)
    assert data.train_loss == (1.2,)
    assert data.val_loss == (1.1,)
    assert data.reconstruction_loss is None
    assert data.weighted_kl is None


def test_hdn_components_and_effective_saved_beta(run):
    _loss(run, "Epoch Train_loss Val_loss Recons_Loss KL_Loss\n"
               "0 3.0 4.0 2.0 5.0\n1 2.5 3.0 1.0 7.5\n")
    _config(run, "experiment:\n  task:\n    name: denoising_hdn\n    betaKL: 0.2\n")
    data = _read(run).curves
    assert data.train_loss == (3.0, 2.5)
    assert data.val_loss == (4.0, 3.0)
    assert data.reconstruction_loss == (2.0, 1.0)
    assert data.kl_loss == (5.0, 7.5)
    assert data.beta_kl == 0.2
    assert data.weighted_kl == pytest.approx((1.0, 1.5))


def test_no_beta_no_guess_no_weighted_curve(run):
    _loss(run, "Epoch Train_loss Val_loss Recons_Loss KL_Loss\n0 1 2 3 4\n")
    data = _read(run)
    assert data.curves.kl_loss == (4.0,)
    assert data.curves.beta_kl is None
    assert data.curves.weighted_kl is None
    assert "betaKL unavailable" in data.message
    _config(run, "experiment:\n  task:\n    betaKL: 0.0\n")
    data = _read(run)
    assert data.curves.beta_kl == 0
    assert data.curves.weighted_kl == (0.0,)


@pytest.mark.parametrize("config", [
    "experiment:\n  task:\n    betaKL: not_a_number\n",
    "experiment:\n  task: denoising_hdn\n",
    "experiment:\n  task:\n    betaKL: .nan\n",
    "experiment:\n  task:\n    betaKL: -1\n",
    "nope: [malformed\n",
])
def test_unusable_beta_configs_leave_raw_components_visible(run, config):
    _loss(run, "Epoch Train_loss Val_loss Recons_Loss KL_Loss\n0 1 2 3 4\n")
    _config(run, config)
    data = _read(run).curves
    assert data.kl_loss == (4.0,)
    assert data.beta_kl is None
    assert data.weighted_kl is None


def test_live_partial_row_then_completed_row(run):
    _loss(run, "Epoch Train_loss Val_loss\n0 1 2\n1 0.")
    data = _read(run, running=True).curves
    assert data.epochs == (0.0,)
    _loss(run, "Epoch Train_loss Val_loss\n0 1 2\n1 0.8 1.4\n")
    data = _read(run, running=True).curves
    assert data.epochs == (0.0, 1.0)
    assert data.train_loss == (1.0, 0.8)


def test_invalid_trailing_or_middle_rows_do_not_crash(run):
    _loss(run, "Epoch Train_loss Val_loss\n0 1 2\n1 BAD 2\n2 0.9 1.5\n3 incomplete")
    data = _read(run).curves
    assert data.epochs == (0.0, 2.0)
    assert data.train_loss == (1.0, 0.9)


def test_valid_historical_final_row_without_newline(run):
    _loss(run, "Epoch Train_loss Val_loss\n0 1 2\n1 0.5 0.7")
    assert _read(run, running=False).curves.epochs == (0., 1.)
    assert _read(run, running=True).curves.epochs == (0.,)


def test_legacy_numeric_unlabeled_format(run):
    _loss(run, "0 1 2\n1 0.5 1.0\n")
    data = _read(run).curves
    assert data.epochs == (0.0, 1.0)
    assert data.val_loss == (2.0, 1.0)


def test_hdn_header_reordered_uses_columns_by_name(run):
    _loss(run, "KL_Loss Epoch Val_loss Recons_Loss Train_loss\n8 5 2.0 1.0 1.2\n")
    _config(run, "experiment:\n  task:\n    betaKL: 0.125\n")
    data = _read(run).curves
    assert data.epochs == (5.,)
    assert data.train_loss == (1.2,)
    assert data.kl_loss == (8.,)
    assert data.weighted_kl == (1.,)


def test_stray_extra_columns_are_not_mistaken_for_hdn_components(run):
    _loss(run, "Epoch Train_loss Val_loss LR Momentum\n0 1 2 0.01 0.9\n")
    data = _read(run).curves
    assert not data.has_hdn_components


def test_configured_artifact_paths_used_not_hardcoded(run):
    paths, folder = run
    # Workspace Paths already provides the routing abstraction.  Replace
    # only the selected artifact paths through a small compatible fake.
    class CustomPaths:
        def loss_file_path(self, *, run_dir):
            return run_dir / "metrics.dat"
        def cfg_train_path(self, *, run_dir):
            return run_dir / "effective.yaml"
        def loss_plot_path(self, *, run_dir):
            return run_dir / "old_plot.png"
    (folder / "metrics.dat").write_text("Epoch Train_loss Val_loss\n0 2 3\n", encoding="utf-8")
    data = read_job_curves(run_dir=folder, paths=CustomPaths())
    assert data.curves.train_loss == (2.,)


def test_active_run_directory_discovery_is_scoped_and_unambiguous(run):
    from datetime import datetime, timedelta, timezone
    from lisai.application.job_artifacts import discover_active_run_dir
    from lisai.runs.lifecycle import create_run_metadata
    paths, _folder = run
    root = paths.run_dir(dataset_name="Dataset", models_subfolder="HDN",
                         exp_name="Experiment").parent
    root.mkdir(parents=True)
    old = root / "Experiment_00"
    old.mkdir()
    oldmeta = create_run_metadata(old, dataset="Dataset", paths=paths, model_subfolder="HDN")
    fresh = root / "Experiment_01"
    fresh.mkdir()
    freshmeta = create_run_metadata(fresh, dataset="Dataset", paths=paths, model_subfolder="HDN")
    launched = datetime.now(timezone.utc) - timedelta(seconds=1)
    params = dict(paths=paths, dataset_name="Dataset", experiment_name="Experiment",
                  models_subfolder="HDN", existing_run_ids={oldmeta.run_id}, launched_at=launched)
    assert discover_active_run_dir(**params) == fresh
    assert discover_active_run_dir(**{**params, "experiment_name": "Unknown"}) is None
    assert discover_active_run_dir(**{**params, "existing_run_ids": ()}) is None
    assert discover_active_run_dir(**{**params, "launched_at": datetime.now(timezone.utc) + timedelta(minutes=1)}) is None
