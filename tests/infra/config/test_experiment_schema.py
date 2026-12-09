from __future__ import annotations

from pathlib import Path

import pytest

from lisai.config import load_yaml
from lisai.config.io.resources import resource_directory
import lisai.config.json_schema.experiment as experiment_schema_mod
from lisai.config.json_schema import experiment_json_schema, experiment_template_json_schema
from lisai.config.models import ContinueTrainingConfig, ExperimentConfig, RetrainConfig


def _registry_entry(
    *,
    inputs: list[str],
    targets: list[str] | None = None,
    data_format: str = "single",
    input_overrides: dict[str, str] | None = None,
) -> dict:
    input_overrides = input_overrides or {}
    targets = targets or []
    outputs = []
    for input_name in inputs:
        output = {"key": input_name or "image", "path": input_name, "role": "inp", "axes": "YX"}
        if input_name in input_overrides:
            output["data_format_override"] = input_overrides[input_name]
        outputs.append(output)
    outputs.extend({"key": target_name, "path": target_name, "role": "gt", "axes": "YX"} for target_name in targets)
    return {
        "data_format": data_format,
        "usage": "training",
        "for_training": True,
        "structure": {"recon": [*inputs, *targets]},
        "outputs": {"recon": outputs},
        "defaults": {"recon": {"input": inputs[0] if len(inputs) == 1 else None, "target": targets[0] if len(targets) == 1 else None}},
    }


@pytest.mark.parametrize(
    ("config_path", "model_cls"),
    [
        (resource_directory("configs", "training", "examples", "vim_hdn_unsup_betaKL05.yml"), ExperimentConfig),
        (resource_directory("configs", "training", "examples", "continue_training.yml"), ContinueTrainingConfig),
        (resource_directory("configs", "training", "examples", "retrain.yml"), RetrainConfig),
    ],
)
def test_training_yaml_examples_validate_against_mode_specific_authoring_schemas(config_path: Path, model_cls):
    cfg = load_yaml(config_path)

    validated = model_cls.model_validate(cfg)

    assert validated.experiment.mode



def test_current_upsamp_yaml_validates_timelapse_context_channels():
    cfg = load_yaml(resource_directory("configs", "training", "examples", "vim_upsamp_multiframes_n5.yml"))

    validated = ExperimentConfig.model_validate(cfg)

    assert validated.data.timelapse_prm is not None
    context_length = validated.data.timelapse_prm.context_length
    assert context_length == 5
    assert validated.model.architecture == "unet_rcan"
    assert validated.model.parameters.UNet_prm.in_channels == context_length
    assert validated.model.parameters.UNet_prm.out_channels == context_length



def test_experiment_template_schema_allows_placeholders(settings):
    schema = experiment_template_json_schema(stg=settings)

    assert schema["title"] == "ExperimentTemplateConfig"
    assert "metadata" in schema["properties"]
    experiment_ref = schema["properties"]["experiment"]["$ref"].split("/")[-1]
    exp_name_schema = schema["$defs"][experiment_ref]["properties"]["exp_name"]
    assert "anyOf" in exp_name_schema
    assert any(item.get("pattern") for item in exp_name_schema["anyOf"])


def test_experiment_schema_adds_registry_dataset_suggestions_and_conditions(
    monkeypatch: pytest.MonkeyPatch,
 settings):
    monkeypatch.setattr(
        experiment_schema_mod,
        "_load_dataset_registry_for_schema",
        lambda *, stg: {
            "demo": _registry_entry(
                inputs=["inp_single", "inp_mltpl_snr"],
                targets=["gt_avg"],
                data_format="mltpl_snr",
                input_overrides={"inp_single": "single"},
            )
        },
    )

    schema = experiment_json_schema(stg=settings)
    data_ref = schema["properties"]["data"]["$ref"].split("/")[-1]
    data_properties = schema["$defs"][data_ref]["properties"]
    dataset_name_schema = data_properties["dataset_name"]

    assert "demo" in dataset_name_schema["examples"]
    assert any(item.get("enum") == ["demo"] for item in dataset_name_schema["anyOf"])

    known_condition = next(
        condition
        for condition in schema["allOf"]
        if condition["if"]["properties"]["data"]["properties"]["dataset_name"].get("const") == "demo"
    )
    known_data_then = known_condition["then"]["properties"]["data"]

    assert known_data_then["properties"]["input"]["enum"] == ["inp_mltpl_snr", "inp_single"]
    assert known_data_then["properties"]["target"]["anyOf"][0]["enum"] == ["gt_avg"]
    assert known_data_then["properties"]["data_format"]["anyOf"][0]["enum"] == ["mltpl_snr", "single"]

    input_format_condition = next(
        condition
        for condition in known_data_then["allOf"]
        if condition.get("if", {}).get("properties", {}).get("input", {}).get("const") == "inp_single"
    )
    assert input_format_condition["then"]["properties"]["data_format"]["anyOf"][0]["enum"] == ["single"]


def test_experiment_schema_requires_unprepared_training_for_unknown_registry_dataset(
    monkeypatch: pytest.MonkeyPatch,
 settings):
    monkeypatch.setattr(
        experiment_schema_mod,
        "_load_dataset_registry_for_schema",
        lambda *, stg: {"demo": _registry_entry(inputs=["inp"])},
    )

    schema = experiment_json_schema(stg=settings)
    unknown_condition = schema["allOf"][-1]

    dataset_name_schema = unknown_condition["if"]["properties"]["data"]["properties"]["dataset_name"]
    assert dataset_name_schema == {"not": {"enum": ["demo"]}}
    assert unknown_condition["then"]["properties"]["data"]["required"] == ["prep_before"]
    assert unknown_condition["then"]["properties"]["data"]["properties"]["prep_before"] == {"const": False}


def test_experiment_template_schema_does_not_apply_unknown_dataset_rule_to_placeholders(
    monkeypatch: pytest.MonkeyPatch,
 settings):
    monkeypatch.setattr(
        experiment_schema_mod,
        "_load_dataset_registry_for_schema",
        lambda *, stg: {"demo": _registry_entry(inputs=["inp"])},
    )

    schema = experiment_template_json_schema(stg=settings)
    unknown_condition = schema["allOf"][-1]
    dataset_name_schema = unknown_condition["if"]["properties"]["data"]["properties"]["dataset_name"]

    assert dataset_name_schema["allOf"][0] == {"not": {"enum": ["demo"]}}
    assert dataset_name_schema["allOf"][1]["not"]["pattern"]
