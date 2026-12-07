"""Read-only pyqtgraph viewer for real Jobs training metrics."""
from __future__ import annotations

from pathlib import Path

from qtpy import QtCore, QtGui, QtWidgets

from lisai.application.job_artifacts import JobCurveArtifacts, read_job_curves
from lisai.infra.paths import Paths


class TrainingCurvesWidget(QtWidgets.QWidget):
    """Present saved loss data; no subscriptions to training itself.

    The hosting Jobs view handles polling active jobs and switching run paths.
    """

    def __init__(self, settings, parent=None):
        super().__init__(parent)
        self.paths = Paths(settings)
        self._run_dir: Path | None = None
        self._running = False
        self._signature: tuple | None = None
        self._source = None
        self._fallback_pixmap = None

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(4, 5, 4, 4)
        header = QtWidgets.QHBoxLayout()
        self.message = QtWidgets.QLabel("Select a saved run to view curves.", self)
        self.message.setObjectName("trainingCurvesMessage")
        self.message.setWordWrap(True)
        header.addWidget(self.message, 1)
        self.refresh_button = QtWidgets.QPushButton("Refresh curves", self)
        self.refresh_button.setObjectName("trainingCurvesRefresh")
        self.refresh_button.clicked.connect(lambda: self.refresh(force=True))
        header.addWidget(self.refresh_button)
        layout.addLayout(header)

        self.stack = QtWidgets.QStackedWidget(self)
        layout.addWidget(self.stack, 1)
        self.empty = QtWidgets.QLabel("No recorded training losses yet.", self)
        self.empty.setAlignment(QtCore.Qt.AlignCenter)
        self.empty.setWordWrap(True)
        self.empty.setObjectName("trainingCurvesEmpty")
        self.stack.addWidget(self.empty)
        self.saved_plot = QtWidgets.QLabel(self)
        self.saved_plot.setObjectName("trainingCurvesSavedPlot")
        self.saved_plot.setAlignment(QtCore.Qt.AlignCenter)
        scroll = QtWidgets.QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setWidget(self.saved_plot)
        self.stack.addWidget(scroll)

        self.graphs = QtWidgets.QWidget(self)
        graphs_layout = QtWidgets.QVBoxLayout(self.graphs)
        graphs_layout.setContentsMargins(0, 0, 0, 0)
        self.graph_split = QtWidgets.QSplitter(QtCore.Qt.Horizontal, self.graphs)
        self.graph_split.setChildrenCollapsible(False)
        graphs_layout.addWidget(self.graph_split, 1)
        self.stack.addWidget(self.graphs)
        self.main_plot = self.component_plot = None
        self.main_curves = self.component_curves = None
        try:
            import pyqtgraph as pg
        except ImportError:
            self._plot_error = "Interactive plotting requires pyqtgraph (install lisai[qt])."
        else:
            self._plot_error = None
            self.main_plot = pg.PlotWidget(self.graph_split)
            self.main_plot.setObjectName("trainingMainLossPlot")
            self.main_plot.setLabel("bottom", "Epoch")
            self.main_plot.setLabel("left", "Loss")
            self.main_plot.showGrid(x=True, y=True, alpha=0.2)
            self.main_plot.addLegend()
            self.main_curves = {
                "train": self.main_plot.plot(name="Train", pen=pg.mkPen("#e58a54", width=2)),
                "val": self.main_plot.plot(name="Validation", pen=pg.mkPen("#67a5d7", width=2)),
            }
            self.component_plot = pg.PlotWidget(self.graph_split)
            self.component_plot.setObjectName("trainingHdnLossPlot")
            self.component_plot.setLabel("bottom", "Epoch")
            self.component_plot.setLabel("left", "Training loss component")
            self.component_plot.showGrid(x=True, y=True, alpha=0.2)
            self.component_plot.addLegend()
            self.component_curves = {
                "reconstruction": self.component_plot.plot(
                    name="Reconstruction", pen=pg.mkPen("#6ac8a6", width=2)),
                "kl": self.component_plot.plot(name="Raw KL", pen=pg.mkPen("#c89de4", width=2)),
                "weighted": self.component_plot.plot(
                    name="Weighted KL", pen=pg.mkPen("#e5c76c", width=2)),
            }
            self.graph_split.setSizes([240, 240])
            self.component_plot.hide()
        self.stack.setCurrentWidget(self.empty)
        self.refresh_button.setEnabled(False)

    def set_run(self, run_dir: Path | str | None, *, running=False):
        directory = Path(run_dir) if run_dir is not None else None
        if directory != self._run_dir:
            self._run_dir = directory
            self._signature = None
        self._running = bool(running)
        self.refresh_button.setEnabled(directory is not None)
        self.refresh()

    def refresh(self, *, force=False):
        if self._run_dir is None:
            self.stack.setCurrentWidget(self.empty)
            self.empty.setText("Run folder is not available yet.")
            self.message.setText("Waiting for the run folder…")
            return
        # No redraw for unchanged metrics.  Config may appear after the first
        # epoch, and the saved PNG is a fallback for older runs.
        paths = (self.paths.loss_file_path(run_dir=self._run_dir),
                 self.paths.cfg_train_path(run_dir=self._run_dir),
                 self.paths.loss_plot_path(run_dir=self._run_dir))
        def stamp(path):
            try:
                stat = path.stat()
                return (stat.st_mtime_ns, stat.st_size)
            except OSError:
                return None
        signature = (self._run_dir, self._running, *(stamp(path) for path in paths))
        if not force and signature == self._signature:
            return
        result = read_job_curves(run_dir=self._run_dir, paths=self.paths,
                                 running=self._running)
        self._signature = signature
        self._display(result)

    def _display(self, result: JobCurveArtifacts):
        curves = result.curves
        if curves is None or self._plot_error:
            if result.saved_plot is not None:
                pixmap = QtGui.QPixmap(str(result.saved_plot))
                if not pixmap.isNull():
                    self._fallback_pixmap = pixmap
                    self._update_saved_plot_size()
                    self.stack.setCurrentIndex(1)
                    self.message.setText((result.message or self._plot_error or "") +
                                         " Showing saved loss plot.")
                    return
            self.stack.setCurrentWidget(self.empty)
            self.empty.setText(self._plot_error or result.message or "No loss data available.")
            self.message.setText(result.message or self._plot_error or "No loss data available.")
            return
        self._fallback_pixmap = None
        x = curves.epochs
        self.main_curves["train"].setData(x, curves.train_loss)
        self.main_curves["val"].setData(x, curves.val_loss)
        has_components = curves.has_hdn_components
        self.component_plot.setVisible(has_components)
        if has_components:
            self.component_curves["reconstruction"].setData(x, curves.reconstruction_loss)
            self.component_curves["kl"].setData(x, curves.kl_loss)
            if curves.weighted_kl is not None:
                self.component_curves["weighted"].setData(x, curves.weighted_kl)
                self.component_curves["weighted"].show()
            else:
                self.component_curves["weighted"].hide()
        else:
            for line in self.component_curves.values():
                line.clear()
        self.stack.setCurrentWidget(self.graphs)
        prefix = f"{len(x)} recorded epoch{'s' if len(x) != 1 else ''}"
        if has_components:
            prefix += (f"  ·  HDN βKL = {curves.beta_kl:g}" if curves.beta_kl is not None
                       else "  ·  HDN βKL unavailable")
        if result.message:
            prefix += f"  ·  {result.message}"
        self.message.setText(prefix)

    def _update_saved_plot_size(self):
        if self._fallback_pixmap is not None:
            canvas = self.stack.widget(1)
            size = canvas.viewport().size()
            if size.width() > 0 and size.height() > 0:
                self.saved_plot.setPixmap(self._fallback_pixmap.scaled(
                    size, QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_saved_plot_size()


__all__ = ["TrainingCurvesWidget"]
