"""Training data panel data editors remain independent of hosts and scientific execution."""
from __future__ import annotations

import ast
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[2] / "src/lisai/qt/training/data_panels.py"


def test_reusable_data_and_restoration_panels_are_host_independent():
    module = ast.parse(SOURCE.read_text(encoding="utf-8"))
    classes = {node.name for node in ast.walk(module) if isinstance(node, ast.ClassDef)}
    assert {"QuickTrainingDataWidget", "BenchmarkTrainingDataWidget", "QuickRestorationPanel"} <= classes
    imports = [node.module for node in ast.walk(module)
               if isinstance(node, ast.ImportFrom) and node.module]
    assert not any(name == "lisai.app" or name.startswith(("lisai.app.", "imswitch", "improcess"))
                   for name in imports)


def test_snapshot_and_data_selection_still_use_the_existing_services():
    content = SOURCE.read_text(encoding="utf-8")
    for service in ("create_quick_training_snapshot", "load_quick_training_snapshot",
                    "list_quick_snapshot_summaries", "DatasetLibraryWidget",
                    "plan_restore_from_run", "restore_quick_training"):
        assert service in content
    assert "QFileDialog" not in content
    assert "TrainingSession" not in content
    assert "TrainingMonitorWidget" not in content
    assert "config_text" not in content
