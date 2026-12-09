"""Small Shared training jobs + ImSwitch-style UX refinements; run with a real Qt binding."""
from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")
from qtpy import QtCore, QtWidgets

from lisai.app.main_window import WorkspaceSelectionDialog
from lisai.app import workspace_preferences


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_workspace_preference_is_isolated_to_gui_qsettings(qapp, tmp_path, monkeypatch):
    preference_file = tmp_path / "gui.ini"
    monkeypatch.setattr(
        workspace_preferences, "_settings",
        lambda: QtCore.QSettings(str(preference_file), QtCore.QSettings.IniFormat),
    )
    assert workspace_preferences.last_workspace_path() is None
    workspace_preferences.remember_workspace_path(tmp_path / "workspace")
    assert workspace_preferences.last_workspace_path() == str((tmp_path / "workspace").resolve())
    workspace_preferences.remember_workspace_path(tmp_path / "workspace2")
    assert workspace_preferences.last_workspace_path() == str((tmp_path / "workspace2").resolve())


def test_invalid_stored_workspace_can_be_corrected_in_chooser(qapp, tmp_path):
    old_path = str(tmp_path / "no-longer-there")
    chooser = WorkspaceSelectionDialog(initial_path=old_path, initial_error="Workspace unavailable")
    assert chooser.path_edit.text() == old_path
    assert "Workspace unavailable" in chooser.message.text()
    chooser.close()
