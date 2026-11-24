"""Standalone smoke launcher for OV-2's reusable configuration workspace.

Usage: python scripts/lisai_training_configuration_qt_demo.py E:/lisai
       python scripts/lisai_training_configuration_qt_demo.py E:/lisai --config hdn.yml
"""
from __future__ import annotations

import argparse


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", help="Existing LISAI workspace directory")
    parser.add_argument("--config", help="Optional saved training YAML to open")
    args = parser.parse_args(argv)

    from qtpy import QtWidgets
    from lisai.config.settings import Settings
    from lisai.application import TrainingConfigDocument
    from lisai.qt.training.configuration_workspace import TrainingConfigurationWorkspace

    settings = Settings.from_workspace(args.workspace)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    document = (TrainingConfigDocument.open(settings, args.config) if args.config else None)
    window = TrainingConfigurationWorkspace(settings, document=document)
    window.setWindowTitle("LISAI — Working training configuration (OV-2)")
    window.resize(1130, 730)
    window.show()
    return app.exec() if hasattr(app, "exec") else app.exec_()


if __name__ == "__main__":
    raise SystemExit(main())
