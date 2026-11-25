"""Qt implementation boundaries remain auditable without an installed binding."""
from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "src/lisai"


def _source(rel):
    return (ROOT / rel).read_text(encoding="utf-8")


def test_shared_configuration_workspace_is_host_neutral_and_has_no_training_launcher():
    source = _source("qt/training/configuration_workspace.py")
    tree = ast.parse(source)
    assert any(isinstance(n, ast.ClassDef) and n.name == "TrainingConfigurationWorkspace"
               for n in tree.body)
    for expected in ("QSplitter", "Main parameters", "Advanced", "Raw YAML", "Reset",
                     "Save as…", "manageNoiseModelsRequested", "list_config_sources", "create_document_from_source"):
        assert expected in source or expected in _source("qt/config_editor.py")
    assert not any(isinstance(node, ast.ImportFrom) and "improcess" in (node.module or "").lower()
                   for node in ast.walk(tree))
    assert not any(isinstance(node, ast.Import) and any("improcess" in n.name.lower() for n in node.names)
                   for node in ast.walk(tree))
    assert "training_command" not in source
    assert "TrainingSession" not in source
    assert "prepare_training_submission" not in source
    assert "NoiseModelsPanel" not in source  # one shared standalone workspace, not a nested copy


def test_legacy_editor_keeps_default_mode_and_both_yaml_views():
    source = _source("qt/config_editor.py")
    assert "workspace_mode=False" in source
    assert "Experiment parameters" in source
    assert "Raw YAML (all parameters)" in source
    assert "documentChanged.emit(self.document)" in source


def test_application_services_remain_qt_free():
    for name in ("application/setup_drafts.py", "application/train_restore.py",
                 "application/schema_editor.py", "application/config_document.py"):
        source = _source(name)
        tree = ast.parse(source)
        assert "qtpy" not in source.lower()
        assert not any(isinstance(node, ast.ImportFrom) and "improcess" in (node.module or "").lower()
                       for node in ast.walk(tree))
        assert not any(isinstance(node, ast.Import) and any("improcess" in n.name.lower() for n in node.names)
                       for node in ast.walk(tree))
