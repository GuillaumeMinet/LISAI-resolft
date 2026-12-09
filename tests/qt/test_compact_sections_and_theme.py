"""Shared training jobs ImSwitch-style disclosure/theme tests (run offscreen with Qt installed)."""
from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")
from qtpy import QtCore, QtTest, QtWidgets

from lisai.qt.training.compact_section import CompactSection


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_compact_section_disclosure_keeps_content_and_full_summary(app):
    section = CompactSection("Configuration", 2)
    child = QtWidgets.QLineEdit("unsaved text", section.content)
    section.content_layout.addWidget(child)
    section.set_summary("HDN · 200 epochs · an intentionally long working summary")
    seen = []
    section.editRequested.connect(lambda: seen.append("edit"))
    section.show()
    app.processEvents()
    assert section.is_expanded() is False
    assert section.collapsed.isVisible() and not section.details.isVisible()
    assert "200 epochs" in section.summary.text()
    assert "intentionally long" in section.summary.toolTip()
    QtTest.QTest.mouseClick(section.toggle, QtCore.Qt.LeftButton)
    assert seen == ["edit"]

    section.set_expanded(True)
    app.processEvents()
    assert section.is_expanded()
    assert not section.collapsed.isVisible() and section.details.isVisible()
    assert child.isVisible()
    section.set_expanded(False)
    app.processEvents()
    assert child.text() == "unsaved text"
    assert section.collapsed.isVisible() and not section.details.isVisible()
    assert section.summary.text().startswith("HDN")
    section.close()
