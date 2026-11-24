"""Scientific field editor: guided parameters scroll; retired quick controls are absent."""
from __future__ import annotations

import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
try:
    from qtpy import QtCore, QtWidgets
except (ImportError, RuntimeError):
    pytest.skip("Qt binding unavailable", allow_module_level=True)

from lisai.application import create_workspace
from lisai.qt.training.workspace import TrainingWorkspaceWidget
from lisai.qt.config_editor import ScientificFieldsWidget


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_guided_parameters_scroll_without_squishing(qapp, tmp_path):
    settings = create_workspace(tmp_path / "workspace")
    widget = ScientificFieldsWidget(settings)
    widget.resize(370, 240)
    widget.load_text("experiment:\n  task:\n    name: denoising_hdn\n    betaKL: 0.5\n")
    widget.show()
    qapp.processEvents()
    assert widget.scroll_area.widget() is widget.fields_container
    assert widget.scroll_area.widgetResizable()
    assert widget.scroll_area.verticalScrollBar().maximum() > 0
    assert widget.scroll_area.height() >= widget.scroll_area.minimumHeight()
    assert widget.task_label.isVisible()
    widget.close()


def test_legacy_import_and_hdn_draft_are_absent(qapp, tmp_path):
    settings = create_workspace(tmp_path / "workspace")
    panel = TrainingWorkspaceWidget(settings)
    assert not hasattr(panel, "quick_toggle")
    assert not hasattr(panel, "quick_group")
    assert not hasattr(panel, "create_quick_hdn_draft")
    assert panel.data_page.pages.count() == 2
    assert [panel.data_page.pages.tabText(i) for i in range(2)] == [
        "Choose dataset", "Dataset Library"]
    assert not hasattr(panel.data_page, "import_button")
    panel.close()
