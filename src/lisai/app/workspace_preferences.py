"""Last-used workspace for the standalone GUI only (not LISAI CLI settings).

Qt owns the platform-specific user-settings storage. This module deliberately
stores only a selected workspace path: it never initializes, repairs or selects
an experiment-config root, and reusable LISAI/ImProcess widgets do not use it.
"""
from __future__ import annotations

from pathlib import Path

from qtpy import QtCore


_KEY = "workspace/last_opened"


def _settings():
    return QtCore.QSettings("LISAI", "Standalone")


def last_workspace_path() -> str | None:
    value = _settings().value(_KEY, "", type=str)
    return value.strip() or None


def remember_workspace_path(workspace: str | Path) -> None:
    """Persist an already-validated, successfully opened workspace."""
    path = Path(workspace).expanduser().resolve()
    preferences = _settings()
    preferences.setValue(_KEY, str(path))
    preferences.sync()
    if preferences.status() != QtCore.QSettings.NoError:
        raise OSError("Cannot save LISAI's last-used workspace preference")


__all__ = ["last_workspace_path", "remember_workspace_path"]
