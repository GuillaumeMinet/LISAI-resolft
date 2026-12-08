"""Compact native-Qt disclosure for reusable LISAI panels.

Inspired by the MoNaLISA ImProcess CompactSection interaction: collapsed
sections are one summary row; expanded sections use a native QGroupBox.
No application theme is set here, so the widget embeds safely in a host.
"""
from __future__ import annotations

from qtpy import QtCore, QtWidgets


class _TitleCollapsibleGroup(QtWidgets.QGroupBox):
    """Native section; the title also collapses, without overlay controls."""

    collapseRequested = QtCore.Signal()

    def __init__(self, title, parent=None):
        super().__init__(parent)
        self._base_title = title
        self._summary = ""
        self._update_title()

    def set_summary(self, summary):
        self._summary = str(summary)
        self._update_title()

    def _update_title(self):
        full = f"⌄ {self._base_title}"
        if self._summary:
            full += f" · {self._summary}"
        visible = self.fontMetrics().elidedText(
            full, QtCore.Qt.ElideRight, max(90, self.width() - 32)
        )
        if self.title() != visible:
            self.setTitle(visible)
        self.setToolTip(f"Click title to collapse. {full}")

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_title()

    def mouseReleaseEvent(self, event):
        if event.button() == QtCore.Qt.LeftButton:
            option = QtWidgets.QStyleOptionGroupBox()
            self.initStyleOption(option)
            title_rect = self.style().subControlRect(
                QtWidgets.QStyle.CC_GroupBox,
                option,
                QtWidgets.QStyle.SC_GroupBoxLabel,
                self,
            )
            if title_rect.contains(event.pos()):
                self.collapseRequested.emit()
                event.accept()
                return
        super().mouseReleaseEvent(event)


class CompactSection(QtWidgets.QWidget):
    """One full-width compact row, expanding into a native group box.

    ``summary`` is deliberately a normal QLabel, retaining its full text for
    accessibility, tests and tooltips. Only presentation changes when expanded;
    the content widget and all scientific controls stay alive throughout.
    """

    editRequested = QtCore.Signal()
    expandedChanged = QtCore.Signal(bool)

    def __init__(self, title: str, number: int | None = None, parent=None, *,
                 expanded: bool = False, independent: bool = False):
        super().__init__(parent)
        self._expanded = False
        self._title = title if number is None else f"{number}. {title}"
        self.setObjectName("lisaiCompactSection")
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self.collapsed = QtWidgets.QWidget(self)
        header = QtWidgets.QHBoxLayout(self.collapsed)
        header.setContentsMargins(2, 5, 2, 5)
        header.setSpacing(8)
        self.toggle = QtWidgets.QToolButton(self.collapsed)
        self.toggle.setObjectName("lisaiCompactDisclosure")
        # QDarkStyle gives QToolButton's native RightArrow an oversized glyph.
        # Use a normal text chevron, as in ImProcess's MoNaLISA CompactSection.
        # This shares the title's font metrics rather than the style's icon size.
        self.toggle.setText(f"› {self._title}")
        self.toggle.setToolButtonStyle(QtCore.Qt.ToolButtonTextOnly)
        self.toggle.setAutoRaise(True)
        self.toggle.setCursor(QtCore.Qt.PointingHandCursor)
        self.toggle.setAccessibleName(f"Expand {title}")
        self.toggle.clicked.connect(self.editRequested.emit)
        header.addWidget(self.toggle)
        self.summary = QtWidgets.QLabel("Not selected", self.collapsed)
        self.summary.setObjectName("lisaiCompactSummary")
        self.summary.setAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)
        self.summary.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        self.summary.setMinimumWidth(0)
        self.summary.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        header.addWidget(self.summary, 1)
        outer.addWidget(self.collapsed)

        self.details = _TitleCollapsibleGroup(self._title, self)
        self.details.setObjectName("lisaiCompactGroup")
        self.details.setAccessibleName(f"Expanded {title} settings")
        self.details.collapseRequested.connect(self.editRequested.emit)
        group_layout = QtWidgets.QVBoxLayout(self.details)
        group_layout.setContentsMargins(8, 10, 8, 8)
        self.content = QtWidgets.QWidget(self.details)
        self.content_layout = QtWidgets.QVBoxLayout(self.content)
        self.content_layout.setContentsMargins(0, 0, 0, 0)
        group_layout.addWidget(self.content)
        outer.addWidget(self.details)
        self.details.setVisible(False)
        if independent:
            self.editRequested.connect(lambda: self.set_expanded(not self.is_expanded()))
        self.set_expanded(expanded)

    def set_expanded(self, expanded: bool) -> None:
        changed = self._expanded != bool(expanded)
        self._expanded = bool(expanded)
        self.collapsed.setVisible(not self._expanded)
        self.details.setVisible(self._expanded)
        self.toggle.setAccessibleName(
            f"Collapse {self._title}" if self._expanded else f"Expand {self._title}"
        )

        if changed:
            self.expandedChanged.emit(self._expanded)

    def is_expanded(self) -> bool:
        return self._expanded

    def set_summary(self, text: str) -> None:
        self.summary.setText(text)
        self.summary.setToolTip(text)
        self.details.set_summary(text)


__all__ = ["CompactSection"]
