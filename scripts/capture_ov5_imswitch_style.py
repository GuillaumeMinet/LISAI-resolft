"""Capture native LISAI standalone screens for visual review (no training).

Example:
  python scripts/capture_ov5_imswitch_style.py --workspace E:/lisai --out screenshots

Set QT_QPA_PLATFORM=offscreen for headless Qt screenshot checks. The same
screens should also be reviewed interactively at native Windows DPI scaling.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--width", type=int, default=1500)
    parser.add_argument("--height", type=int, default=900)
    args = parser.parse_args(argv)

    from qtpy import QtWidgets
    from lisai.app.main_window import LisaiMainWindow, load_app_settings
    from lisai.app.theme import install_standalone_theme

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    install_standalone_theme(app)
    settings = load_app_settings(args.workspace)
    window = LisaiMainWindow(settings)
    window.resize(args.width, args.height)
    window.show()
    args.out.mkdir(parents=True, exist_ok=True)

    def capture(name):
        app.processEvents()
        if not window.grab().save(str(args.out / f"{name}.png")):
            raise RuntimeError(f"Cannot save screenshot {name!r}")

    capture("quick_overview")
    window.training.quick.expand("config")
    capture("quick_configuration")
    window.training.workflow.setCurrentWidget(window.training.benchmark)
    capture("benchmark_overview")
    window.training.open_jobs()
    capture("jobs")
    window.hide()
    window.deleteLater()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
