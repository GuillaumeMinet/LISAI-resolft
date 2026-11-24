"""Quick restoration: headless Train & Restore workflow and run provenance."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from tifffile import imread

from lisai.application import (
    QuickTrainingRequest, commit_quick_training, create_quick_training_snapshot,
    create_workspace, list_config_sources, list_user_training_configs,
    plan_restore_from_run, preview_quick_training, restore_quick_training,
    training_command,
)
from lisai.infra.paths import Paths
from lisai.evaluation.inference.results import PredictionInfo
from lisai.infra.fs.folders import create_run_dir
from lisai.runs.lifecycle import create_run_metadata, finalize_run_completed


@pytest.fixture
def environment(tmp_path):
    settings = create_workspace(tmp_path / "ws")
    paths = Paths(settings)
    model_dir = paths.noise_model_dir(noiseModel_name="calibrated")
    model_dir.mkdir(parents=True)
    np.savez(model_dir / "GMM.npz", min_signal=[0.0], max_signal=[255.0],
             trained_weight=np.zeros((3, 2)), min_sigma=[1.0])
    (model_dir / "norm_prm.json").write_text(
        json.dumps({"clip": 0, "normalize_data": False}), encoding="utf-8")
    recordings = [
        ("cell1.tif", np.ones((3, 72, 80), dtype=np.uint16)),
        ("cell2.tif", np.ones((3, 72, 80), dtype=np.uint16) * 2),
    ]
    snapshot = create_quick_training_snapshot(recordings, settings=settings, name="quick_cells")
    preset_path = (Path(__file__).resolve().parents[2] / "src/lisai/resources/configs/training/"
                   "presets/denoising_hdn_unsup.yml")
    cfg = yaml.safe_load(preset_path.read_text(encoding="utf-8"))
    cfg.pop("metadata")
    cfg["noise_model"]["name"] = "calibrated"
    cfg["data"].update(patch_size=32, val_patch_size=32)
    cfg["experiment"]["exp_name"] = "trained_hdn"
    source = settings.TRAINING_CONFIG_DIR / "known_good.yml"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return settings, snapshot, source


def test_preflight_and_commit_keep_original_and_scientific_configuration(environment):
    settings, snapshot, source = environment
    original = source.read_bytes()
    request = QuickTrainingRequest(snapshot_name=snapshot.name, source_config=source,
                                   experiment_name="new_quick", split_seed=21)
    preview = preview_quick_training(request, settings=settings)
    assert not preview.effective_config_path.exists()
    assert preview.split_preview["seed"] == 21
    assert [len(preview.split_preview["splits"][name]) for name in ("train", "val", "test")] == [1, 1, 0]
    assert preview.effective_config["data"]["input"] == "dump/recon"
    assert preview.effective_config["data"]["dataset_name"] == snapshot.name
    assert preview.effective_config["data"]["prep_before"] is False
    assert preview.effective_config["experiment"]["exp_name"] == "new_quick"
    assert preview.effective_config["experiment"]["post_training_inference"] is False
    assert preview.effective_config["experiment"]["task"]["betaKL"] == 0.5
    assert preview.effective_config["training"]["n_epochs"] == 200
    assert preview.effective_config["model"]["parameters"]["num_latents"] == 5
    assert preview.effective_config["normalization"]["load_from_noise_model"] is True
    assert source.read_bytes() == original
    assert not list(Path(settings.TRAINING_CONFIG_DIR).glob("_quick/**/*.yml"))

    saved = commit_quick_training(preview, settings=settings)
    assert saved.config_path == preview.effective_config_path
    assert saved.dataset_name == snapshot.name
    assert saved.mode == "train" and saved.run_dir is None
    assert training_command(settings, saved)[-1] == str(settings.CONFIGS_ROOT)
    assert source.read_bytes() == original
    provenance = yaml.safe_load(saved.config_path.read_text())["experiment"]["quick_training"]
    assert provenance["kind"] == "lisai_quick_train_restore"
    assert provenance["snapshot_name"] == snapshot.name
    assert provenance["source_config_sha256"] == preview.source_revision
    assert provenance["snapshot_manifest_sha256"] == preview.snapshot_revision
    assert provenance["recordings"] == [p.name for p in snapshot.recording_paths]
    assert not any("_quick/" in name for name, _ in list_user_training_configs(settings))
    assert not any("_quick/" in entry.relative_path for entry in list_config_sources(settings, kind="local"))
    # Extra run provenance is preserved by LISAI's regular resolved config saving.
    from lisai.application import validate_training_yaml_text
    from lisai.config.io.resolver import prune_config_for_saving
    resolved = validate_training_yaml_text(saved.config_path.read_text(), settings)
    persisted = prune_config_for_saving(resolved)
    assert persisted["experiment"]["quick_training"]["source_config_sha256"] == preview.source_revision
    with pytest.raises(FileExistsError):
        commit_quick_training(preview, settings=settings)
    # A second preview is allowed and reserves another non-overwriting YAML.
    second = preview_quick_training(request, settings=settings)
    assert second.effective_config_path != saved.config_path
    assert commit_quick_training(second, settings=settings).config_path.is_file()


def test_stale_preview_rejected(environment):
    settings, snapshot, source = environment
    req = QuickTrainingRequest(snapshot_name=snapshot.name, source_config=source)
    preview = preview_quick_training(req, settings=settings)
    source.write_text(source.read_text() + "\n# changed\n")
    with pytest.raises(RuntimeError, match="changed since preview"):
        commit_quick_training(preview, settings=settings)
    assert not preview.effective_config_path.exists()
    source.write_text(source.read_text().replace("# changed", "# changed again"))
    preview = preview_quick_training(req, settings=settings)
    with snapshot.manifest_path.open("a") as stream:
        stream.write("\n# manifest changed\n")
    with pytest.raises(RuntimeError, match="snapshot changed"):
        commit_quick_training(preview, settings=settings)


def test_small_file_count_and_explicit_test_split_rejected(environment):
    settings, snap, source = environment
    one = create_quick_training_snapshot(
        [("only.tif", np.ones((3, 72, 80), dtype=np.uint16))],
        settings=settings, name="one_file",
    )
    with pytest.raises(ValueError, match="at least two independent TIFF"):
        preview_quick_training(QuickTrainingRequest(one.name, source), settings=settings)
    with pytest.raises(ValueError, match="at least 3 files"):
        preview_quick_training(
            QuickTrainingRequest(snap.name, source,
                                 split_ratios={"train": 0.6, "val": 0.2, "test": 0.2}),
            settings=settings,
        )
    authored = yaml.safe_load(source.read_text())
    authored["data"]["split_manifest"] = {
        "seed": 3, "ratios": {"train": 0.6, "val": 0.2, "test": 0.2}}
    source.write_text(yaml.safe_dump(authored))
    with pytest.raises(ValueError, match="at least 3 files"):
        preview_quick_training(QuickTrainingRequest(snap.name, source), settings=settings)


@pytest.mark.parametrize("mutation,pattern", [
    (lambda c: c["experiment"]["task"].update(supervised=True), "supervised"),
    (lambda c: c["data"].update(paired=True), "unpaired"),
    (lambda c: c["model"].update(architecture="unet"), "LVAE"),
    (lambda c: c["noise_model"].update(name="missing"), "missing"),
    (lambda c: c["data"].update(patch_size=512), "exceeds"),
    (lambda c: c["saving"].update(enabled=False), "saving.enabled"),
    (lambda c: c["experiment"].update(mode="continue_training"), "mode=train"),
])
def test_incompatible_source_fails_before_commit(environment, mutation, pattern):
    settings, snap, source = environment
    cfg = yaml.safe_load(source.read_text())
    mutation(cfg)
    source.write_text(yaml.safe_dump(cfg))
    with pytest.raises((ValueError, FileNotFoundError), match=pattern):
        preview_quick_training(QuickTrainingRequest(snap.name, source), settings=settings)


def _fake_completed_run(environment, monkeypatch):
    settings, snapshot, source = environment
    preview = preview_quick_training(QuickTrainingRequest(snapshot.name, source), settings=settings)
    plan = commit_quick_training(preview, settings=settings)
    paths = Paths(settings)
    run_dir, _ = create_run_dir(paths, snapshot.name, plan.experiment_name, plan.models_subfolder)
    metadata = create_run_metadata(run_dir, dataset=snapshot.name, paths=paths,
                                   model_subfolder=plan.models_subfolder)
    cfg_path = paths.cfg_train_path(run_dir=run_dir)
    cfg_path.parent.mkdir(exist_ok=True, parents=True)
    cfg_path.write_text(plan.config_path.read_text(), encoding="utf-8")
    finalize_run_completed(run_dir)
    from lisai.application import catalogs
    monkeypatch.setattr(catalogs, "list_usable_training_runs", lambda settings: [
        {"run_id": metadata.run_id, "dataset": snapshot.name, "run_dir": run_dir,
         "checkpoints": {"best": True, "last": False}},
    ])
    return settings, snapshot, metadata.run_id, run_dir


def test_restore_plan_validates_exact_run_provenance_and_checkpoint(environment, monkeypatch):
    settings, snap, run_id, run_dir = _fake_completed_run(environment, monkeypatch)
    plan = plan_restore_from_run(settings=settings, snapshot_name=snap.name, run_id=run_id)
    assert plan.output_dir == run_dir / "restored" / "best"
    assert plan.run_id == run_id
    with pytest.raises(FileNotFoundError, match="last checkpoint"):
        plan_restore_from_run(settings=settings, snapshot_name=snap.name, run_id=run_id, checkpoint="last")
    with pytest.raises(ValueError, match="matching quick-training provenance"):
        cfg_path = Paths(settings).cfg_train_path(run_dir=run_dir)
        cfg = yaml.safe_load(cfg_path.read_text())
        del cfg["experiment"]["quick_training"]
        cfg_path.write_text(yaml.safe_dump(cfg))
        plan_restore_from_run(settings=settings, snapshot_name=snap.name, run_id=run_id)


def test_restore_partial_failure_and_retry_without_training(environment, monkeypatch):
    settings, snap, run_id, run_dir = _fake_completed_run(environment, monkeypatch)
    plan = plan_restore_from_run(settings=settings, snapshot_name=snap.name, run_id=run_id)
    from lisai import api
    calls = []

    def fake_predict(model, data, *, settings, overrides, return_info):
        assert model.run_id == run_id
        assert overrides.checkpoint.best_or_last == "best"
        assert return_info is True
        calls.append(int(np.asarray(data).mean()))
        if calls == [1, 2]:
            raise RuntimeError("GPU allocation failed")
        result = data.astype(np.float32) + 10
        return result, PredictionInfo(tuple(range(data.shape[0])))

    monkeypatch.setattr(api, "predict", fake_predict)
    first = restore_quick_training(plan, settings=settings)
    assert len(first.completed) == 1
    assert len(first.failures) == 1
    assert len(first.skipped) == 0
    assert calls == [1, 2]
    data = imread(first.completed[0])
    assert np.all(data == 11)
    manifest = json.loads(plan.manifest_path.read_text())
    assert manifest["run_id"] == run_id and manifest["checkpoint"] == "best"
    assert manifest["recordings"]["cell1.tif"]["source_frame_indices"] == [0, 1, 2]
    assert manifest["recordings"]["cell2.tif"]["status"] == "failed"
    second = restore_quick_training(plan, settings=settings)
    assert len(second.skipped) == 1
    assert len(second.completed) == 1
    assert not second.failures
    assert calls == [1, 2, 2]
    assert all(p.is_file() for p in (*second.skipped, *second.completed))
    third = restore_quick_training(plan, settings=settings)
    assert len(third.skipped) == 2 and not third.completed
    assert calls == [1, 2, 2]
    # Don't accept user-created files outside the canonical restore destination.
    from dataclasses import replace
    with pytest.raises(ValueError, match="output destination"):
        restore_quick_training(replace(plan, output_dir=run_dir.parent), settings=settings)
