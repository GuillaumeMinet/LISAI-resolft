"""Embeddable HDN controls, with no inference worker or host dependencies."""
from __future__ import annotations

from qtpy import QtCore, QtWidgets


def set_form_row_visible(form, field, visible):
    """Hide both the label and field on Qt5 as well as Qt6."""
    if hasattr(form, "setRowVisible"):
        form.setRowVisible(field, visible)
    else:
        label = form.labelForField(field)
        if label is not None:
            label.setVisible(visible)
        field.setVisible(visible)
    form.invalidate()


class _HDNOptions(QtCore.QObject):
    """Edit stable HDN presentation fields; host owns prediction and publication.

    ``set_hdn_available`` controls applicability; inactive model values are
    neutral. The remembered HDN options remain available when switching back.
    """

    optionsChanged = QtCore.Signal()

    def __init__(self, parent, quality, speed, *, allow_individual_samples=True):
        super().__init__(parent)
        self._active = True
        self._updating = False
        self._allow_individual_samples = allow_individual_samples
        self._quality_form, self._speed_form = quality, speed
        self._samples = QtWidgets.QSpinBox(parent)
        self._samples.setRange(0, 10000)
        self._samples.setSpecialValueText("Model settings")
        self._samples.setToolTip("Number of stochastic draws to average; 0 uses model settings.")
        quality.addRow("HDN samples:", self._samples)
        self._publish = QtWidgets.QCheckBox("Return individual HDN samples", parent)
        self._publish.setToolTip("Request individual stochastic draws as well as the average. May use substantial RAM.")
        quality.addRow(self._publish)
        self._mode = QtWidgets.QComboBox(parent)
        self._mode.addItem("Auto", "auto")
        self._mode.addItem("Legacy (FP32, batch 1)", "legacy")
        speed.addRow("HDN execution:", self._mode)
        self._precision = QtWidgets.QComboBox(parent)
        for label, value in (("Auto", "auto"), ("FP16", "fp16"), ("FP32", "fp32")):
            self._precision.addItem(label, value)
        self._precision.setToolTip("Auto uses FP16 on compatible CUDA; FP32 otherwise. Precision may change numerical results.")
        speed.addRow("Precision:", self._precision)
        self._experimental = QtWidgets.QCheckBox("Experimental stochastic batching", parent)
        speed.addRow(self._experimental)
        self._batch = QtWidgets.QSpinBox(parent)
        self._batch.setRange(1, 10000)
        self._batch.setToolTip("Draws per forward pass, not total samples. Batch 1 is recommended.")
        speed.addRow("Batch size:", self._batch)
        for control in (self._samples, self._batch):
            control.valueChanged.connect(self._changed)
        for control in (self._mode, self._precision):
            control.currentIndexChanged.connect(self._changed)
        for control in (self._publish, self._experimental):
            control.toggled.connect(self._changed)
        self._sync()

    def _sync(self):
        auto = self._mode.currentData() == "auto"
        self._precision.setEnabled(auto)
        self._experimental.setEnabled(auto)
        self._batch.setEnabled(auto and self._experimental.isChecked())
        for form, field, visible in (
            (self._quality_form, self._samples, self._active),
            (self._quality_form, self._publish, self._active and self._allow_individual_samples),
            (self._speed_form, self._mode, self._active),
            (self._speed_form, self._precision, self._active),
            (self._speed_form, self._experimental, self._active),
            (self._speed_form, self._batch, self._active and auto and self._experimental.isChecked()),
        ):
            set_form_row_visible(form, field, visible)

    def _changed(self, *_):
        self._sync()
        if not self._updating:
            self.optionsChanged.emit()

    def set_hdn_available(self, available: bool):
        self._active = bool(available)
        self._sync()

    def current_values(self):
        if not self._active:
            return dict(hdn_num_samples=0, publish_hdn_samples=False,
                        hdn_performance_mode="auto", hdn_precision="auto", hdn_batch_size=0)
        return dict(hdn_num_samples=self._samples.value(),
                    publish_hdn_samples=self._allow_individual_samples and self._publish.isChecked(),
                    hdn_performance_mode=self._mode.currentData(),
                    hdn_precision=self._precision.currentData(),
                    hdn_batch_size=self._batch.value() if self._experimental.isChecked() else 1)

    get_values = current_values

    def set_values(self, values):
        """Partial updates preserve unrelated fields; historical batch 0 means 1."""
        self._updating = True
        try:
            for key, combo in (("hdn_performance_mode", self._mode), ("hdn_precision", self._precision)):
                if key in values:
                    index = combo.findData(values[key])
                    if index < 0:
                        raise ValueError(f"Unknown {key}: {values[key]!r}")
                    combo.setCurrentIndex(index)
            if "hdn_num_samples" in values:
                self._samples.setValue(int(values["hdn_num_samples"]))
            if "publish_hdn_samples" in values:
                self._publish.setChecked(bool(values["publish_hdn_samples"]))
            if "hdn_batch_size" in values:
                batch = int(values["hdn_batch_size"] or 1)
                self._batch.setValue(batch)
                self._experimental.setChecked(batch > 1)
        finally:
            self._updating = False
        self._changed()


class HDNInferenceOptionsWidget(QtWidgets.QWidget):
    """Compatibility widget for hosts using the separate patch-01 HDN panel."""

    optionsChanged = QtCore.Signal()

    def __init__(self, parent=None, *, allow_individual_samples=True):
        super().__init__(parent)
        form = QtWidgets.QFormLayout(self)
        self._options = _HDNOptions(self, form, form,
                                    allow_individual_samples=allow_individual_samples)
        self._options.optionsChanged.connect(self.optionsChanged.emit)

    def set_hdn_available(self, available: bool):
        self._options.set_hdn_available(available)
        self.setEnabled(available)

    def current_values(self):
        return self._options.current_values()

    get_values = current_values

    def set_values(self, values):
        self._options.set_values(values)
