"""Mixed prepared input/GT loader formats are selectable with advisory warnings."""
from __future__ import annotations

import numpy as np
import pytest
import tifffile

from lisai.application import (
    TrainingConfigDocument, create_workspace, list_prepared_inputs,
    prepared_pair_compatibility_warnings, preview_prepared_dataset_change,
    select_prepared_training_data, validate_prepared_training_selection,
)
from lisai.data.dataset_registry import save_dataset_registry
from lisai.infra.paths import Paths


def _prepared(tmp_path, *, input_format="single", input_axes="YX", target_format=None,
              target_axes="YX", older=False):
    settings = create_workspace(tmp_path / "workspace")
    root = Paths(settings).dataset_preprocess_dir(dataset_name="vimentin", data_type="recon")
    for key, axes in (("inp_single", input_axes), ("gt_avg", target_axes)):
        for split in ("train", "val"):
            folder = root / key / split
            folder.mkdir(parents=True, exist_ok=True)
            for name in ("cell_a.tif", "cell_b.tif"):
                shape = (4, 16, 16) if axes == "TYX" else (16, 16)
                tifffile.imwrite(folder / name, np.ones(shape, dtype=np.uint16),
                                 photometric="minisblack")
    inp = {"key": "inp_single", "path": "inp_single", "role": "inp", "axes": input_axes}
    gt = {"key": "gt_avg", "path": "gt_avg", "role": "gt", "axes": target_axes}
    if not older:
        inp["data_format_override"] = input_format
        if target_format is not None:
            gt["data_format_override"] = target_format
    registry = {"vimentin": {"usage": "training", "data_format": "mltpl_snr",
                              "outputs": {"recon": [inp, gt]}}}
    save_dataset_registry(registry, Paths(settings).dataset_registry_path())
    return settings, root


def _select(settings):
    return select_prepared_training_data(settings, "vimentin", data_type="recon",
                                         input_key="inp_single", target_key="gt_avg")


def test_single_to_single_legacy_multi_snr_no_warning_and_no_registry_edit(tmp_path):
    settings, _ = _prepared(tmp_path, older=True)
    registry_file = Paths(settings).dataset_registry_path()
    original_registry = registry_file.read_bytes()
    choices = {opt.output_key: opt for opt in list_prepared_inputs(settings, "vimentin")}
    assert choices["inp_single"].data_format == "single"
    assert choices["gt_avg"].data_format == "single"
    selection = _select(settings)
    assert selection.data_format == "single"
    assert selection.warnings == ()
    assert validate_prepared_training_selection(selection, settings=settings) == selection
    doc = TrainingConfigDocument.from_source(settings, "presets/denoising_hdn_sup.yml")
    preview = preview_prepared_dataset_change(
        doc, settings, "vimentin", data_type="recon",
        input_key="inp_single", target_key="gt_avg")
    assert preview.warnings == ()
    assert doc.read_field(("data", "data_format")) == "single"  # No rewrite needed.
    assert not any(path == ("data", "data_format") for path, _, _ in preview.changes)
    assert registry_file.read_bytes() == original_registry


def test_multi_snr_input_and_single_gt_known_supported(tmp_path):
    settings, _ = _prepared(tmp_path, input_format="mltpl_snr", input_axes="TYX",
                            target_format="single", target_axes="YX")
    selection = _select(settings)
    assert selection.data_format == "mltpl_snr"  # Input controls loader.
    assert not selection.warnings


def test_timelapse_input_single_gt_allowed_with_warning(tmp_path):
    settings, _ = _prepared(tmp_path, input_format="timelapse", input_axes="TYX",
                            target_format="single", target_axes="YX")
    selection = _select(settings)
    assert selection.data_format == "timelapse"
    assert len(selection.warnings) == 1
    assert "timelapse" in selection.warnings[0]
    assert "pair targets incorrectly" in selection.warnings[0]
    assert validate_prepared_training_selection(selection, settings=settings) == selection
    doc = TrainingConfigDocument.from_source(settings, "presets/denoising_hdn_sup.yml")
    preview = preview_prepared_dataset_change(
        doc, settings, "vimentin", data_type="recon",
        input_key="inp_single", target_key="gt_avg")
    assert preview.warnings == selection.warnings
    assert "timelapse" in repr(preview.warnings)


def test_unverified_mixed_formats_warn_but_do_not_block(tmp_path):
    settings, _ = _prepared(tmp_path, input_format="single", input_axes="YX",
                            target_format="timelapse", target_axes="TYX")
    selection = _select(settings)
    assert "not been verified" in selection.warnings[0]


def test_mismatched_filenames_remain_a_hard_error(tmp_path):
    settings, root = _prepared(tmp_path, input_format="timelapse", input_axes="TYX",
                            target_format="single")
    (root / "gt_avg" / "val" / "cell_a.tif").rename(root / "gt_avg" / "val" / "unpaired.tif")
    with pytest.raises(ValueError, match="filenames differ"):
        _select(settings)


def test_same_format_does_not_generate_compatibility_warning(tmp_path):
    settings, _ = _prepared(tmp_path, input_format="timelapse", input_axes="TYX",
                            target_format="timelapse", target_axes="TYX")
    options = {opt.output_key: opt for opt in list_prepared_inputs(settings, "vimentin")}
    assert not prepared_pair_compatibility_warnings(options["inp_single"], options["gt_avg"])


def test_training_preview_carries_advisory_without_changing_input_format(tmp_path, monkeypatch):
    """A warning is preserved through the non-mutating benchmark setup preview."""
    from types import SimpleNamespace
    import yaml
    import lisai.application.training_setup as training_setup

    settings, _ = _prepared(tmp_path, input_format="timelapse", input_axes="TYX",
                            target_format="single", target_axes="YX")
    selection = _select(settings)
    document = TrainingConfigDocument.from_source(settings, "presets/denoising_hdn_sup.yml")
    original = document.yaml_text

    # Isolate setup composition from network/noise-model preflight; the
    # metadata/selection path and effective config still execute normally.
    monkeypatch.setattr(training_setup, "validate_training_yaml_text",
                        lambda content, settings: yaml.safe_load(content))
    monkeypatch.setattr(training_setup, "_plan_from_resolved_training_config",
                        lambda config, **kwargs: SimpleNamespace(
                            dataset_name=config["data"]["dataset_name"], mode="train",
                            experiment_name=config["experiment"]["exp_name"]),)
    preview = training_setup.compose_training_setup(
        settings=settings, config_text=original, selection=selection)
    fields = yaml.safe_load(preview.yaml_text)["data"]
    assert fields["data_format"] == "timelapse"  # Never uses target format.
    assert fields["input"] == "inp_single" and fields["target"] == "gt_avg"
    assert preview.warnings == selection.warnings
    assert document.yaml_text == original
