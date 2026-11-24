"""Shared training jobs ImSwitch-style disclosure/theme tests (run offscreen with Qt installed)."""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")
from qtpy import API_NAME, QtCore, QtTest, QtWidgets

from lisai.app.theme import install_standalone_theme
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
    assert section.details.title().startswith("⌄ 2. Configuration")
    section.set_expanded(False)
    app.processEvents()
    assert child.text() == "unsaved text"
    assert section.collapsed.isVisible() and not section.details.isVisible()
    assert section.summary.text().startswith("HDN")
    section.close()


def test_theme_is_standalone_only_and_uses_selected_qt_binding(app, monkeypatch):
    calls = []
    fake = SimpleNamespace(load_stylesheet=lambda qt_api: calls.append(qt_api) or "QWidget{}")
    monkeypatch.setitem(sys.modules, "qdarkstyle", fake)
    prior = app.styleSheet()
    try:
        install_standalone_theme(app)
        assert calls == [API_NAME.lower()]
        sheet = app.styleSheet()
        assert "QWidget{}" in sheet
        assert "#lisaiCompactDisclosure" in sheet
        assert "#lisaiPrimaryAction" in sheet
        assert "#trainingMonitorLog" in sheet
    finally:
        app.setStyleSheet(prior)


def test_two_workflows_share_disclosure_rules_without_losing_drafts(app, tmp_path):
    from lisai.application.workspace import create_workspace
    from lisai.app.training_page import StandaloneTrainingPage

    settings = create_workspace(tmp_path / "ws")
    page = StandaloneTrainingPage(settings)
    page.show()
    app.processEvents()
    for overview in (page.quick, page.benchmark):
        assert overview._expanded is None
        assert not overview.data_card.is_expanded()
        assert not overview.config_card.is_expanded()
        assert overview.data_card.summary.text()
        overview.expand("data")
        assert overview.data_card.is_expanded()
        overview.show_section("config")
        assert not overview.data_card.is_expanded()
        assert overview.config_card.is_expanded()
        overview.show_section("config")  # a sidebar Change action never closes it
        assert overview.config_card.is_expanded()
        overview.expand("config")  # clicking its title collapses it
        assert overview._expanded is None
        assert not overview.config_card.is_expanded()
    assert page.monitor is page.jobs.monitor
    page.close()
