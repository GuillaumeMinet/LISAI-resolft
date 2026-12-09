"""Launch LISAI's optional standalone Qt GUI with an explicit workspace."""
from __future__ import annotations

import argparse
import sys


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="LISAI standalone Training, Inference and Noise Models GUI")
    parser.add_argument("--workspace", help="Initialized LISAI workspace directory")
    parser.add_argument("--config-root", help="Optional explicit experiment config directory")
    args = parser.parse_args(argv)
    try:
        from qtpy import QtWidgets
    except (ImportError, RuntimeError) as exc:
        parser.exit(2, "LISAI Qt requires a Qt binding (e.g. PySide6), "
                    "qtpy and pyqtgraph. Install lisai[app].\n"
                    f"Details: {exc}\n")

    try:
        from .main_window import LisaiMainWindow, WorkspaceSelectionDialog, load_app_settings
        from .theme import install_standalone_theme
        from .workspace_preferences import last_workspace_path, remember_workspace_path
    except (ImportError, OSError) as exc:
        parser.exit(2, f"Cannot load LISAI application dependencies. Install lisai[app]. Details: {exc}\n")

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    try:
        install_standalone_theme(app)
    except ImportError as exc:
        parser.exit(2, "LISAI standalone styling requires qdarkstyle. "
                    f"Install lisai[app]. Details: {exc}\n")
    settings = None
    if args.workspace:
        # An explicit CLI workspace is a per-launch override: it does not
        # silently replace the user's remembered standalone default.
        try:
            settings = load_app_settings(args.workspace, config_root=args.config_root)
        except Exception as exc:
            parser.exit(2, f"Invalid LISAI workspace: {exc}\n")
    else:
        previous = last_workspace_path()
        warning = ""
        if previous:
            try:
                settings = load_app_settings(previous, config_root=args.config_root)
            except Exception as exc:
                # Do not silently choose a different workspace or repair it.
                # Present the invalid saved path in the chooser for correction.
                warning = f"Previously used workspace could not be opened: {exc}"
        if settings is None:
            chooser = WorkspaceSelectionDialog(
                config_root=args.config_root, initial_path=previous or "",
                initial_error=warning,
            )
            if chooser.exec() != QtWidgets.QDialog.Accepted:
                return 0
            settings = chooser.settings
    window = LisaiMainWindow(settings, config_root=args.config_root)
    if not args.workspace:
        try:
            remember_workspace_path(settings.WORKSPACE_ROOT)
        except OSError as exc:
            window.statusBar().showMessage(str(exc), 10000)
    window.show()
    return int(app.exec())


if __name__ == "__main__":
    raise SystemExit(main())
