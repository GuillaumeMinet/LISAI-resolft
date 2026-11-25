"""NM-4 shared read-only diagnostics in Browse and Create; requires Qt extras."""
from __future__ import annotations

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")
pytest.importorskip("pyqtgraph")
from qtpy import QtCore, QtGui, QtWidgets

from lisai.application.workspace import create_workspace
from lisai.qt.noise_models import NoiseModelsWorkspace
from lisai.qt.noise_models.diagnostics import NoiseDiagnosticsViewer, GMMProgressView
from lisai.qt.noise_models.image_view import ArrayImageView


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _hist(bins=12):
    # Use authentic histogram boundaries and conditional probability rows.
    from lisai.lib.hdn.histNoiseModel import createHistogram
    rng = np.random.default_rng(96)
    signal = rng.normal(7, 1.8, (2, 18, 19))
    observed = signal + rng.normal(0, 1, signal.shape)
    return createHistogram(bins, float(signal.min()), float(signal.max()), observed, signal)


def test_shared_viewer_selectable_bins_and_session_is_read_only(qapp):
    hist = _hist()
    original = hist.copy()
    viewer = NoiseDiagnosticsViewer()
    viewer.set_arrays(hist)
    assert viewer.has_histogram
    # The plots start immediately below the host splitter: no status/banner
    # row or decorative separator consumes space above them.
    assert viewer.layout().count() == 1
    assert viewer.layout().itemAt(0).widget() is viewer.stack
    assert viewer.message.isHidden()
    assert viewer.stack.toolTip() == viewer.message.text()
    assert viewer.stack.currentIndex() == 2
    assert isinstance(viewer.stack.currentWidget().layout(), QtWidgets.QVBoxLayout)
    assert isinstance(viewer.plot_row, QtWidgets.QHBoxLayout)
    assert viewer.plot_row.itemAt(0).widget() is viewer.heatmap
    assert viewer.plot_row.itemAt(1).widget() is viewer.slice_plot
    assert not viewer.findChildren(QtWidgets.QSplitter)
    assert viewer.stack.currentWidget().layout().itemAt(1).layout().indexOf(viewer.signal_bin) >= 0
    assert viewer.heatmap.getViewBox().state["aspectLocked"]
    assert viewer.heatmap.minimumHeight() >= 280
    assert viewer.slice_plot.minimumHeight() >= 280
    # Controls are below the shared plot row, keeping plot heights aligned.
    viewer.resize(1100, 480)
    viewer.show()
    QtWidgets.QApplication.processEvents()
    assert viewer.heatmap.geometry().top() == viewer.slice_plot.geometry().top()
    assert viewer.heatmap.geometry().bottom() == viewer.slice_plot.geometry().bottom()
    assert abs(viewer.heatmap.geometry().width() - viewer.slice_plot.geometry().width()) <= 1
    assert viewer.signal_bin.maximum() == 11
    viewer.signal_bin.setValue(7)
    assert viewer.signal_value.text().startswith("Signal intensity:")
    np.testing.assert_array_equal(hist, original)
    viewer.clear()
    assert not viewer.has_histogram
    assert viewer.stack.currentWidget() is viewer.empty
    viewer.close()


def test_saved_legacy_png_fallback_and_hist_without_gmm(qapp, tmp_path):
    viewer = NoiseDiagnosticsViewer()
    image = QtGui.QImage(60, 50, QtGui.QImage.Format_RGB32)
    image.fill(QtGui.QColor("white"))
    image.save(str(tmp_path / "GMM_plot.png"))
    viewer.set_model_directory(tmp_path)
    assert viewer.stack.currentWidget() is viewer.saved_plot
    hist = _hist()
    np.save(tmp_path / "Histogram.npy", hist)
    viewer.set_model_directory(tmp_path)
    assert viewer.has_histogram
    assert viewer.stack.currentIndex() == 2
    assert "Histogram only" in viewer.message.text()
    viewer.close()


def test_create_and_browse_use_same_diagnostic_widget(qapp, tmp_path):
    settings = create_workspace(tmp_path / "ws")
    widget = NoiseModelsWorkspace(settings)
    creator = widget.creator
    assert isinstance(creator.reference_view, ArrayImageView)
    assert isinstance(creator.observation_view, ArrayImageView)
    assert isinstance(creator.histogram_view, NoiseDiagnosticsViewer)
    assert isinstance(creator.fit_diagnostics, NoiseDiagnosticsViewer)
    assert isinstance(widget.browser.plot_preview, NoiseDiagnosticsViewer)
    hist = _hist()
    creator.histogram_view.set_arrays(hist)
    creator.show_step(1)
    assert creator.viewer_stack.currentIndex() == 1
    creator.histogram_view.signal_bin.setValue(3)
    creator.show_step(2)
    creator.show_step(1)
    assert creator.histogram_view.signal_bin.value() == 3  # no recomputation
    assert not widget.browser.entries  # inspection never publishes a model
    widget.close()


def test_progress_follows_only_real_streamed_epoch_loss(qapp):
    view = GMMProgressView()
    view.feed_output("Fitting 300 epochs on cpu\n0 5.\n100 4")
    assert view.epochs == [0]
    assert view.losses == [5.]
    view.feed_output(".5\n200 4.0\nGMM fitting completed\n")
    assert view.epochs == [0, 100, 200]
    assert view.losses == [5., 4.5, 4.]
    view.reset()
    assert view.epochs == []
    view.close()


def test_vertical_resizing_is_outside_shared_plots(qapp, tmp_path):
    settings = create_workspace(tmp_path / "ws_vertical")
    workspace = NoiseModelsWorkspace(settings)
    browser = workspace.browser
    creator = workspace.creator

    assert browser.details_splitter.orientation() == QtCore.Qt.Vertical
    assert browser.details_splitter.widget(0) is browser.details
    assert browser.details_splitter.widget(1) is browser.plot_preview
    assert not browser.details_splitter.childrenCollapsible()

    assert creator.histogram_splitter.orientation() == QtCore.Qt.Vertical
    assert creator.histogram_splitter.widget(0) is creator.histogram_view
    assert creator.histogram_splitter.widget(1).isAncestorOf(creator.hist_log)
    assert creator.fit_splitter.orientation() == QtCore.Qt.Vertical
    assert creator.fit_splitter.widget(0) is creator.fit_chart_stack
    assert creator.fit_splitter.widget(1) is creator.fit_log
    assert not creator.fit_splitter.childrenCollapsible()
    for diagnostics in (creator.histogram_view, creator.fit_diagnostics, browser.plot_preview):
        assert diagnostics.plot_row.count() == 2
        assert not diagnostics.findChildren(QtWidgets.QSplitter)

    workspace.resize(1350, 960)
    workspace.show()
    workspace.mode_tabs.setCurrentIndex(1)
    creator.show_step(2)
    creator.fit_diagnostics.set_arrays(_hist())
    QtWidgets.QApplication.processEvents()
    splitter = creator.fit_splitter
    assert len(splitter.sizes()) == 2 and all(s > 0 for s in splitter.sizes())
    splitter.setSizes([700, 80])
    QtWidgets.QApplication.processEvents()
    graph_favoured = splitter.sizes()
    assert graph_favoured[0] > graph_favoured[1]
    splitter.setSizes([350, 350])
    QtWidgets.QApplication.processEvents()
    log_favoured = splitter.sizes()
    assert log_favoured[1] > graph_favoured[1]
    workspace.close()
