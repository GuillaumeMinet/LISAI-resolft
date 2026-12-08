"""Qt-free checks that the overview is a thin host of existing LISAI APIs."""
from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "src" / "lisai"


def _imports(path):
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    return [n.module for n in ast.walk(tree)
            if isinstance(n, ast.ImportFrom) and n.module]


def test_reusable_data_widgets_do_not_import_host_app():
    imports = _imports("qt/training/data_panels.py")
    assert not any((name == "lisai.app" or name.startswith(("lisai.app.", "improcess", "imswitch")))
                   for name in imports)
    text = (ROOT / "qt/training/data_panels.py").read_text()
    for name in ("QuickTrainingDataWidget", "BenchmarkTrainingDataWidget",
                 "QuickRestorationPanel"):
        assert f"class {name}(" in text
    assert "create_quick_training_snapshot" in text
    assert "DatasetLibraryWidget" in text
    assert "restore_quick_training" in text


def test_only_standalone_host_owns_file_pickers_and_monitor():
    overview = (ROOT / "qt/training/overview.py").read_text()
    page = (ROOT / "app/training_page.py").read_text()
    assert "TrainingConfigurationWorkspace" in overview
    controller = (ROOT / "qt/training/controller.py").read_text()
    assert "TrainingWorkflowController" in overview
    for name in ("TrainingSetupDraft", "preview_training_draft", "submit_training_draft"):
        assert name in controller
        assert name not in overview
    assert "QtWidgets" not in controller
    assert "QLayout" not in controller
    assert "QMessageBox" not in controller
    assert not any(name == "lisai.app" or name.startswith(("lisai.app.", "imswitch", "improcess"))
                   for name in _imports("qt/training/controller.py"))
    assert "TrainingMonitorWidget" not in overview
    assert "TrainingJobsWidget(" in page
    assert (ROOT / "qt/training/jobs.py").read_text().count("TrainingMonitorWidget(") == 1
    assert "TrainAndRestoreWidget" not in page
    assert "TrainingWorkspaceWidget" not in page
    assert "QFileDialog" not in overview
    assert "QFileDialog" in page
    assert "get_training_session" in page
    assert not any((name == "lisai.app" or name.startswith(("lisai.app.", "imswitch", "improcess")))
                   for name in _imports("qt/training/overview.py"))


def test_workspace_protects_both_workflow_drafts():
    shell = (ROOT / "app/main_window.py").read_text()
    assert "self.training.configuration_workspaces" in shell
    assert "editor.save_as()" in shell
    assert "self.training.is_busy()" in shell
    assert "self.session.is_active()" in shell
