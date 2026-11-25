"""Host-neutral read-only pyqtgraph diagnostics for noise calibrations.

Works with transient creation-session arrays or persisted model artifacts.
Qt/pyqtgraph are isolated from the application-side numerical helpers.
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np
from qtpy import QtCore, QtGui, QtWidgets

from lisai.application.noise_diagnostics import (
    ConditionalHistogram, gmm_likelihood_curve, interpret_histogram,
    load_saved_diagnostics, parse_gmm_loss_line,
)


class NoiseDiagnosticsViewer(QtWidgets.QWidget):
    """2-D conditional histogram + selectable P(observation | signal) slice.

    Inspection never modifies the histogram, GMM weights, or source files.
    A saved PNG is displayed if a legacy model has no loadable histogram.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self._hist: ConditionalHistogram | None = None
        self._params: Mapping[str, np.ndarray] | None = None
        self._fallback = QtGui.QPixmap()
        body = QtWidgets.QVBoxLayout(self)
        body.setContentsMargins(0, 0, 0, 0)
        self.message = QtWidgets.QLabel("Select a histogram to inspect.", self)
        # Keep the status accessible to existing callers, but do not render a
        # redundant text header between the host splitter and the plots.
        # Exceptional diagnostics remain available as a tooltip on the viewer.
        self.message.hide()
        self.stack = QtWidgets.QStackedWidget(self)
        body.addWidget(self.stack, 1)
        self.stack.setToolTip(self.message.text())

        self.empty = QtWidgets.QLabel("No histogram available", self)
        self.empty.setAlignment(QtCore.Qt.AlignCenter)
        self.empty.setWordWrap(True)
        self.stack.addWidget(self.empty)
        self.saved_plot = QtWidgets.QLabel(self)
        self.saved_plot.setAlignment(QtCore.Qt.AlignCenter)
        self.saved_plot.setMinimumHeight(180)
        self.stack.addWidget(self.saved_plot)

        import pyqtgraph as pg
        self.pg = pg
        charts = QtWidgets.QWidget(self.stack)
        charts_layout = QtWidgets.QVBoxLayout(charts)
        charts_layout.setContentsMargins(0, 0, 0, 0)
        charts_layout.setSpacing(2)
        # A single fixed-width row keeps both plots aligned. Vertical resizing
        # belongs to each host panel, between diagnostics and the nearby logs
        # or metadata, rather than between the two scientific plots.
        self.plot_row = QtWidgets.QHBoxLayout()
        self.plot_row.setContentsMargins(0, 0, 0, 0)
        self.plot_row.setSpacing(8)
        self.heatmap = pg.PlotWidget(charts)
        self.heatmap.setLabel("left", "Reference signal intensity")
        self.heatmap.setLabel("bottom", "Noisy observation intensity")
        self.heatmap.showGrid(x=False, y=False)
        self.heatmap.setMinimumHeight(280)
        # The two histogram axes have the same physical units. Keep the image
        # square without forcing the neighbouring density curve to an invalid
        # data aspect ratio.
        self.heatmap.getViewBox().setAspectLocked(True)
        self.image = pg.ImageItem(axisOrder="row-major")
        self.heatmap.addItem(self.image)
        self.marker = pg.InfiniteLine(angle=0, movable=False,
                                      pen=pg.mkPen("#E69F00", width=2))
        self.heatmap.addItem(self.marker)
        self.heatmap.scene().sigMouseClicked.connect(self._mouse_clicked)
        self.plot_row.addWidget(self.heatmap, 1)

        # Place the bin selector below *both* plots, not under the heatmap
        # alone: otherwise the two plot areas receive different heights.
        controls = QtWidgets.QHBoxLayout()
        controls.setContentsMargins(0, 0, 0, 0)
        controls.addWidget(QtWidgets.QLabel("Signal bin", charts))
        self.signal_bin = QtWidgets.QSpinBox(charts)
        self.signal_bin.setRange(0, 0)
        self.signal_bin.valueChanged.connect(self._update_slice)
        controls.addWidget(self.signal_bin)
        self.signal_value = QtWidgets.QLabel("", charts)
        controls.addWidget(self.signal_value, 1)
        controls.addStretch(1)
        self.slice_plot = pg.PlotWidget(charts)
        self.slice_plot.setMinimumHeight(280)
        self.slice_plot.setLabel("bottom", "Noisy observation intensity")
        self.slice_plot.setLabel("left", "Probability density")
        self.slice_plot.addLegend()
        self.empirical = self.slice_plot.plot(name="Empirical histogram", pen=pg.mkPen("#0072B2", width=2))
        self.fitted = self.slice_plot.plot(name="Fitted GMM", pen=pg.mkPen("#D55E00", width=2))
        self.plot_row.addWidget(self.slice_plot, 1)
        charts_layout.addLayout(self.plot_row, 1)
        charts_layout.addLayout(controls)
        self.stack.addWidget(charts)

    def _set_status(self, message: str) -> None:
        self.message.setText(message)
        self.stack.setToolTip(message)

    @property
    def has_histogram(self) -> bool:
        return self._hist is not None

    def clear(self, message="No histogram available") -> None:
        self._hist = None
        self._params = None
        self._fallback = QtGui.QPixmap()
        self.empty.setText(message)
        self._set_status(message)
        self.stack.setCurrentWidget(self.empty)

    def set_arrays(self, histogram: ConditionalHistogram | np.ndarray,
                   parameters: Mapping[str, np.ndarray] | None = None) -> None:
        hist = histogram if isinstance(histogram, ConditionalHistogram) else interpret_histogram(histogram)
        self._hist = hist
        self._params = parameters
        self.signal_bin.blockSignals(True)
        self.signal_bin.setRange(0, hist.bins - 1)
        self.signal_bin.setValue(min(self.signal_bin.value(), hist.bins - 1))
        self.signal_bin.blockSignals(False)
        # Canonical histogram has rows=signal bins, columns=observation bins.
        heat = np.asarray(hist.probabilities, dtype=float) ** 0.25
        self.image.setImage(heat, autoLevels=True)
        self.image.setRect(QtCore.QRectF(hist.min_signal, hist.min_signal,
                                        hist.max_signal - hist.min_signal,
                                        hist.max_signal - hist.min_signal))
        self.heatmap.enableAutoRange()
        self.stack.setCurrentIndex(2)
        self._update_slice()

    def _mouse_clicked(self, event):
        if self._hist is None or not self.heatmap.getPlotItem().vb.sceneBoundingRect().contains(event.scenePos()):
            return
        location = self.heatmap.getPlotItem().vb.mapSceneToView(event.scenePos())
        index = int(np.floor((location.y() - self._hist.min_signal) / self._hist.bin_width))
        self.signal_bin.setValue(max(0, min(index, self._hist.bins - 1)))

    def _update_slice(self, *_):
        hist = self._hist
        if hist is None:
            return
        index = self.signal_bin.value()
        signal = hist.signal_at(index)
        self.signal_value.setText(f"Signal intensity: {signal:.5g}")
        self.marker.setValue(signal)
        x = hist.bin_centers
        empirical = hist.empirical_density(index)
        self.empirical.setData(x, empirical)
        self.fitted.setData([], [])
        if self._params is None:
            self._set_status("Histogram only · fit GMM to compare likelihoods.")
        else:
            try:
                curve = gmm_likelihood_curve(self._params, x, signal)
                self.fitted.setData(x, curve)
                self._set_status("Empirical density and fitted GMM · evaluated with the HDN likelihood.")
            except (ValueError, KeyError, TypeError, RuntimeError, OSError) as exc:
                self._set_status(f"Histogram available; fitted curve unavailable: {exc}")
        if not np.any(empirical > 0):
            self._set_status(self.message.text() + " No histogram observations in the selected signal bin.")

    def set_model_directory(self, directory: Path | None) -> None:
        self.clear("Select a model to inspect its diagnostics.")
        if directory is None:
            return
        directory = Path(directory)
        try:
            hist, params = load_saved_diagnostics(directory)
            # Use canonical histogram edges, also for models without calibration.json.
            self.set_arrays(hist, params)
        except (OSError, ValueError, TypeError, KeyError, ImportError) as exc:
            pixmap = self._saved_plot_pixmap(directory)
            if not pixmap.isNull():
                self._fallback = pixmap
                self._update_fallback()
                self.stack.setCurrentWidget(self.saved_plot)
                self._set_status("Interactive data unavailable; showing saved diagnostic plot.")
                return
            self.clear(f"Interactive diagnostics unavailable: {exc}")

    @staticmethod
    def _saved_plot_pixmap(directory: Path) -> QtGui.QPixmap:
        png = directory / "GMM_plot.png"
        if png.is_file():
            pixmap = QtGui.QPixmap(str(png))
            if not pixmap.isNull():
                return pixmap
        svg = directory / "GMM_plot.svg"
        if svg.is_file():
            # QtSvg is optional in some Qt builds. No Matplotlib dependency.
            try:
                from qtpy import QtSvg
                renderer = QtSvg.QSvgRenderer(str(svg))
                if renderer.isValid():
                    size = renderer.defaultSize()
                    size.scale(1200, 900, QtCore.Qt.KeepAspectRatio)
                    pixmap = QtGui.QPixmap(max(1, size.width()), max(1, size.height()))
                    pixmap.fill(QtGui.QColor("white"))
                    painter = QtGui.QPainter(pixmap)
                    try:
                        renderer.render(painter)
                    finally:
                        painter.end()
                    return pixmap
            except (ImportError, OSError, ValueError):
                pass
        return QtGui.QPixmap()

    def _update_fallback(self):
        if not self._fallback.isNull():
            self.saved_plot.setPixmap(self._fallback.scaled(
                max(120, self.saved_plot.width() - 8), max(120, self.saved_plot.height() - 8),
                QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.stack.currentWidget() is self.saved_plot:
            self._update_fallback()


class GMMProgressView(QtWidgets.QWidget):
    """Live display of the real epoch/loss lines emitted by the HDN fitter."""

    def __init__(self, parent=None):
        super().__init__(parent)
        import pyqtgraph as pg
        self.epochs: list[int] = []
        self.losses: list[float] = []
        self._pending = ""
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.last_update = QtWidgets.QLabel("Waiting for GMM loss output…", self)
        layout.addWidget(self.last_update)
        self.plot = pg.PlotWidget(self)
        self.plot.setLabel("bottom", "Epoch")
        self.plot.setLabel("left", "Negative log likelihood · batch loss")
        self.plot.showGrid(x=True, y=True, alpha=.15)
        self.curve = self.plot.plot(pen=pg.mkPen("#0072B2", width=2), symbol="o", symbolSize=5)
        layout.addWidget(self.plot, 1)

    def reset(self):
        self.epochs.clear()
        self.losses.clear()
        self._pending = ""
        self.curve.setData([], [])
        self.last_update.setText("Waiting for GMM loss output…")

    def feed_output(self, chunk: str):
        """Accept arbitrary QProcess output chunks; plot only complete real lines."""
        self._pending += chunk
        lines = self._pending.split("\n")
        self._pending = lines.pop()
        changed = False
        for line in lines:
            value = parse_gmm_loss_line(line.strip())
            if value is not None:
                epoch, loss = value
                self.epochs.append(epoch)
                self.losses.append(loss)
                changed = True
        if changed:
            self.curve.setData(self.epochs, self.losses)
            self.last_update.setText(
                f"Last reported: epoch {self.epochs[-1]} · batch loss {self.losses[-1]:.6g}"
            )


__all__ = ["NoiseDiagnosticsViewer", "GMMProgressView"]
