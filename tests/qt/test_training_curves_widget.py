"""Offscreen Jobs curves interaction when Qt + pyqtgraph are available."""
import os

import pytest
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")
pytest.importorskip("pyqtgraph")
from qtpy import QtCore, QtWidgets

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
    assert widget.graph_split.orientation() == QtCore.Qt.Horizontal
    widths = widget.graph_split.sizes()
    assert len(widths) == 2
    assert widths[0] > 0 and widths[1] > 0
    assert abs(widths[0] - widths[1]) <= 5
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
    assert widget.graph_split.orientation() == QtCore.Qt.Horizontal
    # Without HDN components, the single loss graph uses the available width.
    app.processEvents()
    assert widget.main_plot.isVisible()
    loss.write_text("Epoch Train_loss Val_loss\n0 4 5\n1 3 4\n", encoding="utf-8")
    widget.refresh()
    assert widget.main_curves["train"].xData.tolist() == [0., 1.]


def test_jobs_history_and_active_views_share_run_artifacts(gui):
    from types import SimpleNamespace
    from qtpy import QtCore
    from lisai.application.jobs import LocalTrainingJobs, JobSnapshot
    from lisai.qt.training.jobs import TrainingJobsWidget

    app, paths, folder, _widget = gui
    paths.loss_file_path(run_dir=folder).write_text(
        "Epoch Train_loss Val_loss\n0 0.4 0.6\n", encoding="utf-8")

    class Session(QtCore.QObject):
        started_new = QtCore.Signal()
        changed = QtCore.Signal()
        completed = QtCore.Signal(str)
        log_appended = QtCore.Signal(str)
        has_started = False
        run_dir = None
        run_id = None
        plan = None
        log_text = ""
        stop_requested = False
        workflow_origin = "quick"
        def is_active(self):
            return self.has_started
        def snapshot(self):
            return JobSnapshot(None, "running", self.run_id, self.run_dir, None, "Running")

    session = Session()
    provider = LocalTrainingJobs(paths.settings, session, run_catalog=lambda _:
        [{"run_id":"legacy", "name":"Older HDN", "dataset":"Dataset", "run_dir":folder}])
    page = TrainingJobsWidget(paths.settings, session, provider=provider)
    page.show()
    assert page.tabs.tabText(page.curves_tab) == "Curves"
    page.tabs.setCurrentIndex(page.curves_tab)
    assert page.curves.main_curves["train"].yData.tolist() == [0.4]

    # A new local run with a known directory uses the same viewer and read path.
    session.plan = SimpleNamespace(dataset_name="Dataset", experiment_name="New",
                                   models_subfolder="HDN", mode="train", config_path="x.yml")
    session.run_dir = folder
    session.has_started = True
    session.started_new.emit()
    app.processEvents()
    page.job_list.setCurrentRow(0)
    app.processEvents()
    assert page.curves.main_curves["train"].yData.tolist() == [0.4]
    page.close()
