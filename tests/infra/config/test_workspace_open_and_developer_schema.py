"""Small Workspace follow-up: open selected workspace and refresh developer editor schema."""
from __future__ import annotations

import argparse
import json
from types import SimpleNamespace


from lisai.config.cli import run_schema_refresh_from_args
from lisai.config.settings import Settings


def test_schema_refresh_updates_checkout_selector_in_custom_mode(settings_factory, tmp_path):
    workspace = settings_factory("schema_open").WORKSPACE_ROOT
    external = tmp_path / "custom"
    settings = Settings.from_workspace(workspace, config_root=external)
    repo_config = tmp_path / "repo" / "configs"
    repo_config.mkdir(parents=True)
    old_schema = repo_config / "schema/local-config.schema.json"
    old_schema.parent.mkdir(parents=True)
    old_schema.write_text('{"properties": {"dev": {}}}', encoding="utf-8")
    local_file = repo_config / "local.yml"
    local_file.write_text('dev:\n  enabled: true\n', encoding="utf-8")
    args = argparse.Namespace(_lisai_locations=SimpleNamespace(
        developer_mode=True, local_config_path=local_file,
    ))
    assert run_schema_refresh_from_args(args, argparse.ArgumentParser(), settings=settings) == 0
    schema = json.loads(old_schema.read_text(encoding="utf-8"))
    assert "config" in schema["properties"]
    assert "workspace" in schema["properties"]
    assert (external / "schema/experiment.schema.json").exists()


def test_schema_refresh_standalone_does_not_write_repo_selector(settings_factory, tmp_path):
    settings = settings_factory("schema_standalone")
    args = argparse.Namespace(_lisai_locations=SimpleNamespace(
        developer_mode=False, local_config_path=None,
    ))
    assert run_schema_refresh_from_args(args, argparse.ArgumentParser(), settings=settings) == 0
    assert (settings.CONFIGS_ROOT / "schema/experiment.schema.json").exists()
