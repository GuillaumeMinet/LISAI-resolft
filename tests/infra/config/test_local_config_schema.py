from __future__ import annotations


from lisai.config.json_schema import local_config_json_schema


def test_local_schema_has_selector_and_rejects_legacy_infrastructure():
    schema = local_config_json_schema()
    assert "dev" in schema["properties"]
    assert "workspace" in schema["properties"]
    assert "infrastructure" not in schema["properties"]
    assert schema["additionalProperties"] is False
