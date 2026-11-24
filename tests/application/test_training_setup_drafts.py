"""Training setup draft: a single working YAML per workflow, plus safe quick text preflight."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from lisai.application import (
    QuickTrainingRequest, TrainingConfigDocument, TrainingSetupDraft,
    create_quick_training_snapshot, create_workspace, preview_quick_training,
    preview_training_draft, revalidate_training_draft, submit_training_draft,
    validate_quick_training_preflight, validate_training_submission,
)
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
    import tifffile
    from lisai.application import select_prepared_training_data
    from lisai.data.dataset_registry import save_dataset_registry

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
    submission = submit_training_draft(draft, preview, settings=settings)
    assert submission.config_path.is_file()
    assert source.read_text() != preview.effective_yaml
    assert discover_jobs(queue_root=default_queue_root(paths=paths)) == ((), ())
