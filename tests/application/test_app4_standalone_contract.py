"""Qt-free APP-4 boundaries and CLI help remain available in base LISAI."""
from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path


SOURCE = Path(__file__).resolve().parents[2] / "src" / "lisai"


def test_app_namespace_is_inert_without_qt():
    command = [sys.executable, "-c", (
        "import lisai; import lisai.application; import lisai.app; "
        "import sys; assert 'qtpy' not in sys.modules; "
        "assert 'pyqtgraph' not in sys.modules"
    )]
    completed = subprocess.run(command, capture_output=True, text=True, timeout=30,
                               env={**os.environ, "PYTHONPATH": str(SOURCE.parent)})
    assert completed.returncode == 0, completed.stderr


def test_app_help_without_qt_binding():
    command = [sys.executable, "-m", "lisai.app", "--help"]
    completed = subprocess.run(command, capture_output=True, text=True, timeout=30,
                               env={**os.environ, "PYTHONPATH": str(SOURCE.parent)})
    assert completed.returncode == 0, completed.stderr
    assert "--workspace" in completed.stdout
    assert "--config-root" in completed.stdout


def test_app_and_reusable_worker_have_no_improcess_or_engine_duplication():
    for name in ("app/main_window.py", "app/inference_page.py",
                 "qt/inference/worker.py"):
        path = SOURCE / name
        module = ast.parse(path.read_text())
        imported = [node.module for node in ast.walk(module)
                    if isinstance(node, ast.ImportFrom) and node.module]
        assert all(not v.startswith("imswitch") for v in imported)
        if name == "qt/inference/worker.py":
            assert all(v != "lisai.app" and not v.startswith("lisai.app.") for v in imported)


def test_training_workflow_composition_uses_explicit_parent_keywords():
    """Keep APP-4's recordings/parent constructor regression covered after WF-4."""
    shell = ast.parse((SOURCE / "app/main_window.py").read_text())
    page = ast.parse((SOURCE / "app/training_page.py").read_text())
    def constructor_calls(tree, name):
        return [node for node in ast.walk(tree)
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == name]
    shell_calls = constructor_calls(shell, "StandaloneTrainingPage")
    workspace_calls = constructor_calls(page, "TrainingOverviewWidget")
    assert len(shell_calls) == 2
    assert len(workspace_calls) == 2
    for call in shell_calls:
        assert len(call.args) == 1
        assert any(kw.arg == "parent" for kw in call.keywords)
    for call in workspace_calls:
        assert len(call.args) == 1
        assert any(kw.arg == "workflow" for kw in call.keywords)
        assert any(kw.arg == "session" for kw in call.keywords)


def test_training_qt_component_boundaries():
    """Reusable controls must not depend on app pages or ImProcess."""
    for relative in ("qt/training/quick_workflow.py", "qt/training/preprocessing.py",
                     "qt/training/workspace.py"):
        module = ast.parse((SOURCE / relative).read_text())
        imports = [node.module for node in ast.walk(module)
                   if isinstance(node, ast.ImportFrom) and node.module]
        assert all(not (name == "lisai.app" or name.startswith("lisai.app.")
                        or name.startswith(("improcess", "imswitch")))
                   for name in imports)
    qtfree = ast.parse((SOURCE / "application/train_restore.py").read_text())
    assert all(not (isinstance(node, ast.ImportFrom) and node.module == "qtpy")
               for node in ast.walk(qtfree))
