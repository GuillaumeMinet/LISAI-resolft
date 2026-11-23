"""Session YAML composition and queued-submission compatibility (no Qt)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tifffile
import yaml

from lisai.application import (
    compose_training_setup, create_workspace, prepare_training_submission,
    revalidate_training_setup, select_prepared_training_data,
    validate_training_submission,
)
from lisai.data.dataset_registry import save_dataset_registry
from lisai.infra.paths import Paths
from lisai_runner.queue.storage import default_queue_root, discover_jobs


def _fixture(tmp_path, *, paired=False):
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


def test_compose_select_edit_and_submit_without_modifying_base(tmp_path):
    settings, paths, base = _fixture(tmp_path)
    selected = select_prepared_training_data(
        settings, "benchmark", data_type="recon", input_key="resolft")
    edited = base.replace("n_epochs: 17", "n_epochs: 19")
    preview = compose_training_setup(settings=settings, config_text=edited, selection=selected)
    effective = yaml.safe_load(preview.yaml_text)
    assert "# Original scientific recipe" in preview.yaml_text
    assert yaml.safe_load(base)["data"]["dataset_name"] == "irrelevant_dataset"
    assert effective["data"]["dataset_name"] == "benchmark"
    assert effective["routing"]["data_subfolder"] == "preprocess/recon"
    assert effective["data"]["input"] == "resolft"
    assert effective["data"]["target"] is None
    assert effective["data"]["prep_before"] and effective["data"]["already_split"]
    assert effective["training"]["n_epochs"] == 19
    assert any(path == ("data", "dataset_name") for path, _, _ in preview.field_changes)
    revalidate_training_setup(preview, settings=settings, config_text=edited, selection=selected)
    submission = prepare_training_submission(settings=settings, config_text=preview.yaml_text)
    assert validate_training_submission(submission, settings=settings).dataset_name == "benchmark"
    assert submission.config_path.is_file()
    assert submission.config_path.read_text(encoding="utf-8") == preview.yaml_text
    assert discover_jobs(queue_root=default_queue_root(paths=paths)) == ((), ())
    from lisai.application import training_command
    command = training_command(settings, submission.plan)
    assert command[command.index("--config") + 1] == str(submission.config_path)
    assert base != preview.yaml_text


def test_stale_text_and_prepared_selection_are_rejected(tmp_path):
    settings, paths, base = _fixture(tmp_path)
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
    settings, _, base = _fixture(tmp_path, paired=True)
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
    settings, paths, base = _fixture(tmp_path)
    selection = select_prepared_training_data(settings, "benchmark", data_type="recon",
                                              input_key="resolft")
    authored = yaml.safe_load(base)
    authored["experiment"]["overwrite"] = True
    with pytest.raises(ValueError, match="overwrite"):
        compose_training_setup(settings=settings, config_text=yaml.safe_dump(authored), selection=selection)
    assert not (default_queue_root(paths=paths) / "submitted_configs").exists()


def test_root_level_prepared_output_can_be_composed(tmp_path):
    settings, paths, base = _fixture(tmp_path)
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
    settings, _, base = _fixture(tmp_path)
    from lisai.application import select_prepared_training_data
    selected = select_prepared_training_data(settings, "benchmark", data_type="recon", input_key="resolft")
    for mode in ("continue_training", "retrain"):
        authored = yaml.safe_load(base)
        authored["experiment"]["mode"] = mode
        authored["experiment"]["origin_run_dir"] = str(tmp_path / "no_such_run")
        with pytest.raises((FileNotFoundError, ValueError)):
            compose_training_setup(settings=settings, config_text=yaml.safe_dump(authored), selection=selected)
