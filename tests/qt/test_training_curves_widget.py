"""Offscreen Jobs curves interaction when Qt + pyqtgraph are available."""
import os

import pytest
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")
pytest.importorskip("pyqtgraph")
from qtpy import QtWidgets

from lisai.application.workspace import create_workspace
from lisai.infra.paths import Paths
from lisai.qt.training.curves import TrainingCurvesWidget


@pytest.fixture
def gui(tmp_path):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    settings = create_workspace(tmp_path / "ws")
    folder = tmp_path / "run"
    folder.mkdir()
    widget = TrainingCurvesWidget(settings)
    widget.show()
    yield app, Paths(settings), folder, widget
    widget.close()


def test_hdn_curves_and_beta_from_run(gui):
    app, paths, folder, widget = gui
    paths.loss_file_path(run_dir=folder).write_text(
        "Epoch Train_loss Val_loss Recons_Loss KL_Loss\n0 1 2 3 4\n", encoding="utf-8")
    paths.cfg_train_path(run_dir=folder).write_text(
        "experiment:\n  task:\n    betaKL: 0.25\n", encoding="utf-8")
    widget.set_run(folder)
    app.processEvents()
    assert widget.stack.currentWidget() is widget.graphs
    assert widget.component_plot.isVisible()
    assert widget.component_curves["weighted"].xData.tolist() == [0.]
    assert widget.component_curves["weighted"].yData.tolist() == [1.]
    assert "0.25" in widget.message.text()
    assert widget.main_curves["train"].yData.tolist() == [1.]


def test_incremental_update_and_non_hdn(gui):
    app, paths, folder, widget = gui
    loss = paths.loss_file_path(run_dir=folder)
    loss.write_text("Epoch Train_loss Val_loss\n0 4 5\n1 3", encoding="utf-8")
    widget.set_run(folder, running=True)
    assert widget.main_curves["train"].xData.tolist() == [0.]
    assert not widget.component_plot.isVisible()
    # Without HDN components, the single loss graph uses the available width.
    app.processEvents()
    assert widget.main_plot.isVisible()
    loss.write_text("Epoch Train_loss Val_loss\n0 4 5\n1 3 4\n", encoding="utf-8")
    widget.refresh()
    assert widget.main_curves["train"].xData.tolist() == [0., 1.]
