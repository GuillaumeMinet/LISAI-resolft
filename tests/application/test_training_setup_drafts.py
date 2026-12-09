"""Training setup draft: a single working YAML per workflow, plus safe quick text preflight."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import tifffile
import yaml

from lisai.application import (
    QuickTrainingRequest, TrainingConfigDocument, TrainingSetupDraft,
    compose_training_setup, create_quick_training_snapshot, create_workspace, preview_quick_training,
    revalidate_training_setup, select_prepared_training_data,
    preview_training_draft, revalidate_training_draft, submit_training_draft,
    validate_quick_training_preflight, validate_training_submission,
)
from lisai.data.dataset_registry import save_dataset_registry
from lisai.infra.paths import Paths
from lisai_runner.queue.storage import default_queue_root, discover_jobs


@pytest.fixture
def env(tmp_path):
    settings = create_workspace(tmp_path / "workspace")
    paths = Paths(settings)
    noise = paths.noise_model_dir(noiseModel_name="calibrated")
    noise.mkdir(parents=True)
    np.savez(noise / "GMM.npz", min_signal=[0.0], max_signal=[255.0],
             trained_weight=np.zeros((3, 2)), min_sigma=[1.0])
    (noise / "norm_prm.json").write_text(json.dumps({"clip": 0, "normalize_data": False}))
    snapshot = create_quick_training_snapshot(
        [("cell1.tif", np.ones((3, 72, 80), dtype=np.uint16)),
         ("cell2.tif", np.ones((3, 72, 80), dtype=np.uint16) * 2)],
        settings=settings, name="two_cells",
    )
    preset = Path(__file__).resolve().parents[2] / "src/lisai/resources/configs/training/presets/denoising_hdn_unsup.yml"
    cfg = yaml.safe_load(preset.read_text())
    cfg.pop("metadata")
    cfg["noise_model"]["name"] = "calibrated"
    cfg["data"].update(patch_size=32, val_patch_size=32)
    cfg["experiment"]["exp_name"] = "unsup"
    config = settings.TRAINING_CONFIG_DIR / "unsup.yml"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return settings, snapshot, config


def test_text_and_file_preflights_preserve_science_and_provenance(env):
    settings, snapshot, source = env
    original_bytes = source.read_bytes()
    original = preview_quick_training(QuickTrainingRequest(snapshot.name, source), settings=settings)
    text = source.read_text(encoding="utf-8")
    from_text = preview_quick_training(
        QuickTrainingRequest(snapshot.name, source, config_text=text), settings=settings,
    )
    without_path = preview_quick_training(
        QuickTrainingRequest(snapshot.name, config_text=text), settings=settings,
    )
    for result in (from_text, without_path):
        assert result.split_preview == original.split_preview
        assert result.effective_config["model"] == original.effective_config["model"]
        assert result.effective_config["training"] == original.effective_config["training"]
        assert result.effective_config["experiment"]["quick_training"]["authored_config_sha256"] == hashlib.sha256(text.encode()).hexdigest()
        assert validate_quick_training_preflight(result, settings=settings)
    info = without_path.effective_config["experiment"]["quick_training"]
    assert info["source_config"] is None
    assert info["source_config_sha256"] is None
    assert source.read_bytes() == original_bytes


def test_working_edits_override_saved_yaml_and_can_submit_without_save(env):
    settings, snapshot, source = env
    original = source.read_bytes()
    doc = TrainingConfigDocument.open(settings, source)
    doc.update_field(("training", "n_epochs"), 7)
    doc.update_field(("experiment", "task", "betaKL"), 0.8)
    draft = TrainingSetupDraft("quick", doc, snapshot.name, restore_after_training=True)
    preview = preview_training_draft(draft, settings=settings)
    provenance = preview.result.effective_config["experiment"]["quick_training"]
    assert provenance["source_config_sha256"] == hashlib.sha256(original).hexdigest()
    assert provenance["authored_config_sha256"] != provenance["source_config_sha256"]
    assert preview.result.effective_config["training"]["n_epochs"] == 7
    assert preview.result.effective_config["experiment"]["task"]["betaKL"] == 0.8
    submission = submit_training_draft(draft, preview, settings=settings)
    persisted = yaml.safe_load(submission.config_path.read_text())
    assert persisted["experiment"]["quick_training"]["snapshot_name"] == snapshot.name
    assert persisted["training"]["n_epochs"] == 7
    assert validate_training_submission(submission, settings=settings).dataset_name == snapshot.name
    assert source.read_bytes() == original
    assert not list(settings.TRAINING_CONFIG_DIR.glob("_quick/**/*.yml"))
    assert discover_jobs(queue_root=default_queue_root(paths=Paths(settings))) == ((), ())


def test_unsaved_preset_working_copy_needs_no_source_path(env):
    settings, snapshot, source = env
    doc = TrainingConfigDocument.from_text(source.read_text(), source_kind="preset", source_ref="presets/denoising_hdn_unsup.yml")
    draft = TrainingSetupDraft("quick", doc, snapshot.name)
    preview = preview_training_draft(draft, settings=settings)
    assert preview.result.effective_config["experiment"]["quick_training"]["source_config"] is None
    assert preview.result.effective_config["experiment"]["quick_training"]["source_ref"] == "presets/denoising_hdn_unsup.yml"
    assert submit_training_draft(draft, preview, settings=settings).config_path.is_file()
    assert not doc.save_path


def test_previews_invalidate_on_working_yaml_selection_and_external_file(env):
    settings, snapshot, source = env
    doc = TrainingConfigDocument.open(settings, source)
    draft = TrainingSetupDraft("quick", doc, snapshot.name)
    preview = preview_training_draft(draft, settings=settings)
    doc.update_field(("training", "n_epochs"), 42)
    with pytest.raises(RuntimeError, match="changed since preview"):
        submit_training_draft(draft, preview, settings=settings)
    preview = preview_training_draft(draft, settings=settings)
    draft.restore_after_training = True
    with pytest.raises(RuntimeError, match="changed since preview"):
        revalidate_training_draft(draft, preview, settings=settings)
    preview = preview_training_draft(draft, settings=settings)
    source.write_bytes(source.read_bytes() + b"\n# modified externally\n")
    with pytest.raises(RuntimeError, match="changed on disk"):
        submit_training_draft(draft, preview, settings=settings)


def test_snapshot_and_quick_constraints_remain_enforced(env):
    settings, snap, source = env
    doc = TrainingConfigDocument.open(settings, source)
    one = create_quick_training_snapshot([("only.tif", np.ones((3, 72, 80), dtype=np.uint16))],
                                         settings=settings, name="one_file")
    with pytest.raises(ValueError, match="at least two independent TIFF"):
        preview_training_draft(TrainingSetupDraft("quick", doc, one.name), settings=settings)
    bad = yaml.safe_load(doc.yaml_text)
    bad["experiment"]["task"]["supervised"] = True
    doc.replace_text(yaml.safe_dump(bad))
    with pytest.raises(ValueError, match="supervised"):
        preview_training_draft(TrainingSetupDraft("quick", doc, snap.name), settings=settings)


def test_isolated_workflow_drafts(env):
    settings, snapshot, source = env
    quick = TrainingSetupDraft("quick", TrainingConfigDocument.open(settings, source), snapshot.name)
    benchmark = TrainingSetupDraft("benchmark", TrainingConfigDocument.open(settings, source))
    old = benchmark.revision
    quick.document.update_field(("training", "n_epochs"), 12)
    assert quick.revision != benchmark.revision
    assert benchmark.revision == old
    with pytest.raises(TypeError, match="Benchmark selection"):
        TrainingSetupDraft("benchmark", benchmark.document, snapshot.name)


def test_benchmark_draft_reuses_prepared_selection_and_shared_submissions(env):
    settings, _, source = env
    paths = Paths(settings)
    root = paths.dataset_preprocess_dir(dataset_name="benchmark", data_type="recon")
    for split in ("train", "val"):
        folder = root / "resolft" / split
        folder.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(folder / "cell.tif", np.ones((3, 72, 80), dtype=np.uint16),
                         photometric="minisblack", metadata={"axes": "TYX"})
    save_dataset_registry({"benchmark": {
        "usage": "training", "data_format": "timelapse",
        "defaults": {"recon": {"input": "resolft"}},
        "outputs": {"recon": [{"key": "resolft", "path": "resolft", "role": "inp", "axes": "TYX"}]},
    }}, paths.dataset_registry_path())
    selection = select_prepared_training_data(settings, "benchmark", data_type="recon", input_key="resolft")
    doc = TrainingConfigDocument.open(settings, source)
    doc.update_field(("training", "n_epochs"), 13)
    draft = TrainingSetupDraft("benchmark", doc, selection)
    preview = preview_training_draft(draft, settings=settings)
    assert yaml.safe_load(preview.effective_yaml)["data"]["dataset_name"] == "benchmark"
    assert yaml.safe_load(preview.effective_yaml)["training"]["n_epochs"] == 13
    original = source.read_bytes()
    submission = submit_training_draft(draft, preview, settings=settings)
    assert submission.config_path.is_file()
    assert source.read_bytes() == original
    assert yaml.safe_load(submission.config_path.read_text(encoding="utf-8"))["training"]["n_epochs"] == 13
    assert discover_jobs(queue_root=default_queue_root(paths=paths)) == ((), ())


def _benchmark_setup(tmp_path, *, paired=False):
    settings = create_workspace(tmp_path / "ws")
    paths = Paths(settings)
    root = paths.dataset_preprocess_dir(dataset_name="benchmark", data_type="recon")
    for folder in (["resolft", "conf"] if paired else ["resolft"]):
        for split in ("train", "val"):
            location = root / folder / split
            location.mkdir(parents=True, exist_ok=True)
            for index in range(2):
                tifffile.imwrite(location / f"{index}.tif", np.ones((3, 128, 128), np.uint16),
                                 photometric="minisblack", metadata={"axes": "TYX"})
    save_dataset_registry({"benchmark": {
        "usage": "training", "format": "timelapse", "for_training": True,
        "defaults": {"recon": {"input": "resolft", "target": "conf" if paired else None}},
        "structure": {"recon": ["resolft", "conf"] if paired else ["resolft"]},
    }}, paths.dataset_registry_path())
    sample = Path(__file__).resolve().parents[2] / "src/lisai/resources/configs/training/examples/vim_upsamp_singleframe.yml"
    body = yaml.safe_load(sample.read_text(encoding="utf-8"))
    body["experiment"]["exp_name"] = "unsaved_training_test"
    body["data"]["dataset_name"] = "irrelevant_dataset"
    body["data"]["input"] = "wrong_input"
    body["training"]["n_epochs"] = 17
    base = "# Original scientific recipe\n" + yaml.safe_dump(body, sort_keys=False)
    return settings, paths, base


def test_stale_text_and_prepared_selection_are_rejected(tmp_path):
    settings, paths, base = _benchmark_setup(tmp_path)
    selected = select_prepared_training_data(settings, "benchmark", data_type="recon", input_key="resolft")
    preview = compose_training_setup(settings=settings, config_text=base, selection=selected)
    with pytest.raises(RuntimeError, match="changed since preview"):
        revalidate_training_setup(preview, settings=settings, config_text=base + "\n# change", selection=selected)
    with pytest.raises(RuntimeError, match="changed since preview"):
        revalidate_training_setup(preview, settings=settings, config_text=base, selection=None)
    file = paths.dataset_preprocess_dir(dataset_name="benchmark", data_type="recon") / "resolft" / "val" / "0.tif"
    file.unlink()
    with pytest.raises(RuntimeError, match="changed since selection"):
        revalidate_training_setup(preview, settings=settings, config_text=base, selection=selected)


def test_unsupervised_and_supervised_target_mismatch(tmp_path):
    settings, _, base = _benchmark_setup(tmp_path, paired=True)
    paired = select_prepared_training_data(settings, "benchmark", data_type="recon",
                                           input_key="resolft", target_key="conf")
    with pytest.raises(ValueError, match="unsupervised"):
        compose_training_setup(settings=settings, config_text=base, selection=paired)
    no_target = select_prepared_training_data(settings, "benchmark", data_type="recon",
                                              input_key="resolft")
    authored = yaml.safe_load(base)
    authored["experiment"]["task"] = {"name": "denoising_hdn", "supervised": True}
    with pytest.raises(ValueError, match="explicit GT"):
        compose_training_setup(settings=settings, config_text=yaml.safe_dump(authored),
                               selection=no_target)


def test_overwrite_mode_rejected_without_emitting_submission(tmp_path):
    settings, paths, base = _benchmark_setup(tmp_path)
    selection = select_prepared_training_data(settings, "benchmark", data_type="recon",
                                              input_key="resolft")
    authored = yaml.safe_load(base)
    authored["experiment"]["overwrite"] = True
    with pytest.raises(ValueError, match="overwrite"):
        compose_training_setup(settings=settings, config_text=yaml.safe_dump(authored), selection=selection)
    assert not (default_queue_root(paths=paths) / "submitted_configs").exists()


def test_root_level_prepared_output_can_be_composed(tmp_path):
    settings, paths, base = _benchmark_setup(tmp_path)
    root = paths.dataset_preprocess_dir(dataset_name="rootcase", data_type="recon")
    for split in ("train", "val"):
        folder = root / split
        folder.mkdir(parents=True)
        tifffile.imwrite(folder / "cell.tif", np.ones((3, 128, 128), np.uint16),
                         photometric="minisblack", metadata={"axes": "TYX"})
    registry = {
        "rootcase": {"usage": "training", "format": "timelapse",
                     "defaults": {"recon": {"input": ""}},
                     "structure": {"recon": [""]}},
    }
    save_dataset_registry(registry, paths.dataset_registry_path())
    selected = select_prepared_training_data(settings, "rootcase", data_type="recon", input_key="main")
    preview = compose_training_setup(settings=settings, config_text=base, selection=selected)
    assert yaml.safe_load(preview.yaml_text)["data"]["input"] == ""
    assert preview.plan.dataset_name == "rootcase"


def test_continue_and_retrain_require_existing_origin(tmp_path):
    settings, _, base = _benchmark_setup(tmp_path)
    selected = select_prepared_training_data(settings, "benchmark", data_type="recon", input_key="resolft")
    for mode in ("continue_training", "retrain"):
        authored = yaml.safe_load(base)
        authored["experiment"]["mode"] = mode
        authored["experiment"]["origin_run_dir"] = str(tmp_path / "no_such_run")
        with pytest.raises((FileNotFoundError, ValueError)):
            compose_training_setup(settings=settings, config_text=yaml.safe_dump(authored), selection=selected)
