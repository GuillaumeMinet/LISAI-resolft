"""Standalone-only visual integration with ImSwitch's QDarkStyle approach.

Reusable ``lisai.qt`` widgets never install or require an application theme.
A host such as ImSwitch/ImProcess keeps full ownership of its QApplication.
"""
from __future__ import annotations


def install_standalone_theme(app) -> None:
    """Install QDarkStyle, with only a few LISAI-specific selectors.

    Called after QApplication is created and before LISAI's widgets are made.
    The chosen Qt API comes from qtpy, rather than forcing PyQt5/PySide6.
    """
    import qdarkstyle
    from qtpy import API_NAME

    base = qdarkstyle.load_stylesheet(qt_api=API_NAME.lower())
    accents = """
        /* These names are local to LISAI. All other Qt controls use QDarkStyle. */
        QToolButton#lisaiCompactDisclosure {
            border: none;
            background: transparent;
            padding: 2px 4px;
            font-weight: 600;
        }
        QToolButton#lisaiCompactDisclosure:hover,
        QToolButton#lisaiCompactDisclosure:pressed {
            border: none;
            background: transparent;
        }
        QLabel#lisaiCompactSummary { color: #a8b6c5; }
        QPushButton#lisaiPrimaryAction {
            background: #1464a0;
            border-color: #267bb5;
            color: #ffffff;
            font-weight: 600;
        }
        QPushButton#lisaiPrimaryAction:hover { background: #267db7; }
        QPushButton#lisaiPrimaryAction:pressed { background: #104e80; }
        QPushButton#lisaiPrimaryAction:disabled {
            background: #343d46;
            border-color: #454f59;
            color: #89939d;
        }
        QLabel#trainingPageTitle { font-size: 16px; font-weight: bold; }
        QLabel#trainingPageSubtitle, QLabel#trainingHint { color: #a8b6c5; }
        QLabel#trainingPill {
            padding: 3px 7px;
            border: 1px solid #42566c;
            border-radius: 4px;
            color: #c5d6e5;
            background: #2e3a46;
        }
        QLabel#trainingMetricLabel { font-weight: 600; color: #a8b6c5; }
        QLabel#trainingMetricValue { font-weight: 600; }
        QPlainTextEdit#trainingMonitorLog, QPlainTextEdit#trainingJobLog {
            font-family: Consolas, 'Courier New', monospace;
        }
    """
    app.setStyleSheet(base + "\n" + accents)


__all__ = ["install_standalone_theme"]
