"""app/layers_popover.py -- one `Layers ▾ N` button per plane (artboard D).

Replaces the row of overlay chips that used to sit under each plane. The
button opens a popover with one checkbox (and colour swatch) per overlay
switch whose gate matches the plane; N is how many of those are on.

Like the chips before it, this owns no state: every checkbox mirrors and
forwards one View-menu QAction (SandboxWindow._build_view_menu_layer_actions,
built from overlay_toggles()), so the menu, the popover and the planes can
never disagree. A secondary row (a trace, "Connect orbit points") is
indented and follows its action's enabled state.

The popover is placed with app.popups.place (screen-aware: below the button
when it fits, else above, never off the screen).
"""

from __future__ import annotations

import dataclasses

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QAction, QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import QCheckBox, QFrame, QLabel, QToolButton, QVBoxLayout, QWidget

from app import popups


def swatch_icon(rgba: tuple[int, int, int, int] | None, size: int = 8) -> QIcon:
    """A layer's legend dot (a transparent placeholder keeps rows aligned)."""
    scale = 2
    pixmap = QPixmap(size * scale, size * scale)
    pixmap.setDevicePixelRatio(scale)
    pixmap.fill(Qt.GlobalColor.transparent)
    if rgba is not None:
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(*rgba))
        painter.drawEllipse(0, 0, size, size)
        painter.end()
    return QIcon(pixmap)


@dataclasses.dataclass
class _Row:
    key: str
    action: QAction
    gate: str
    checkbox: QCheckBox
    secondary: bool


class LayersPopover(QFrame):
    """The popup itself: a caps title and the checkboxes."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent, Qt.WindowType.Popup)
        self.setProperty("role", "popover")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(12, 10, 12, 10)
        self._layout.setSpacing(2)
        title = QLabel("LAYERS", self)
        title.setProperty("role", "capsLabel")
        self._layout.addWidget(title)

    def add_checkbox(self, checkbox: QCheckBox) -> None:
        self._layout.addWidget(checkbox)


class LayersButton(QToolButton):
    """`Layers ▾ N`; clicking toggles the popover."""

    changed = Signal()   # a row's state or visibility changed (N may differ)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setProperty("role", "ghost")
        self.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setAccessibleName("Layers")
        self.setToolTip("Overlays on this plane (also in the View menu)")
        self.popover = LayersPopover(self)
        self._rows: dict[str, _Row] = {}
        self._plane = ""
        self.clicked.connect(self.toggle_popover)
        self._refresh_text()

    # ---- rows ----------------------------------------------------------------------------
    def add_toggle(self, key: str, action: QAction, label: str, gate: str, swatch=None,
                   tooltip: str = "", secondary: bool = False) -> QCheckBox:
        box = QCheckBox(label, self.popover)
        box.setProperty("role", "layerRow")
        box.setProperty("secondary", secondary)
        if swatch is not None:
            box.setIcon(swatch_icon(swatch))
            box.setIconSize(QSize(8, 8))
        box.setToolTip(tooltip or label)
        box.setAccessibleName(label)
        box.setChecked(action.isChecked())
        box.setEnabled(action.isEnabled())
        box.toggled.connect(lambda on, a=action: a.setChecked(on) if a.isChecked() != on else None)
        action.toggled.connect(lambda on, b=box: self._mirror(b, on))
        action.changed.connect(lambda b=box, a=action: (b.setEnabled(a.isEnabled()), self._refresh_text()))
        self.popover.add_checkbox(box)
        self._rows[key] = _Row(key, action, gate, box, secondary)
        self._apply_gates()
        return box

    def _mirror(self, box: QCheckBox, on: bool) -> None:
        if box.isChecked() != on:
            box.blockSignals(True)
            box.setChecked(on)
            box.blockSignals(False)
        self._refresh_text()

    def set_plane(self, plane: str) -> None:
        """Only the rows gated to `plane` ('parameter' | 'dynamical') show."""
        self._plane = plane
        self._apply_gates()

    def _apply_gates(self) -> None:
        for row in self._rows.values():
            row.checkbox.setVisible(row.gate == self._plane)
        self.popover.adjustSize()
        self._refresh_text()

    # ---- queries (tests, the window) -----------------------------------------------------
    def checkbox(self, key: str) -> QCheckBox | None:
        row = self._rows.get(key)
        return row.checkbox if row else None

    def visible_keys(self) -> list[str]:
        return [k for k, r in self._rows.items() if r.gate == self._plane]

    def count_on(self) -> int:
        """Layers on: primary rows only (a trace or "Connect points" is a
        detail of its layer, not a layer of its own)."""
        return sum(1 for r in self._rows.values()
                   if r.gate == self._plane and not r.secondary
                   and r.action.isChecked() and r.action.isEnabled())

    def _refresh_text(self) -> None:
        n = self.count_on()
        self.setText(f"Layers ▾ {n}" if n else "Layers ▾")
        self.setAccessibleDescription(f"{n} layer{'s' if n != 1 else ''} on")
        self.changed.emit()

    # ---- popover -------------------------------------------------------------------------
    def toggle_popover(self) -> None:
        if self.popover.isVisible():
            self.popover.hide()
            return
        self.popover.ensurePolished()
        self.popover.adjustSize()
        popups.place(self.popover, self, self.popover.sizeHint(), align_right=True)
        self.popover.show()
        first = next((r.checkbox for r in self._rows.values()
                      if r.gate == self._plane and r.checkbox.isEnabled()), None)
        if first is not None:
            first.setFocus(Qt.FocusReason.PopupFocusReason)
