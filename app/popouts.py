"""popouts.py -- the windows the panels moved into (the 1.0 design pass).

Everything that is not one of the two planes lives in a menu, a dialog or
one of these:

  PopOutWindow     a non-modal window around one panel: Facts, Library,
                   Controls & Shortcuts, Rendering, Coloring (tool=False:
                   an ordinary window), or the Orbit tool (tool=True: a
                   small floating tool window). Each remembers its size and
                   position in the window's layout QSettings under its key.
  EquationPopover  the equation editor (formula field, Build ▾, the form
                   picker, the parameter table, Add pole / Add zero, Undo /
                   Redo), anchored under the header bar's f(z). A frameless
                   tool window rather than a Qt.Popup: the Build popover and
                   the form builders open dialogs from inside it, and a
                   Qt.Popup would close under them. Escape or the ✕ closes it;
                   clicking f(z) again toggles it.

Layout and persistence only: SandboxWindow builds the panels and wires them.
"""

from __future__ import annotations

from PySide6.QtCore import QByteArray, QPoint, QSettings, QSize, Qt, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (QFrame, QHBoxLayout, QLabel, QScrollArea, QToolButton, QVBoxLayout,
                               QWidget)

from app import popups


class PopOutWindow(QWidget):
    """A non-modal window holding one panel."""

    shown = Signal()

    def __init__(self, title: str, key: str, panel: QWidget, parent: QWidget,
                 settings: QSettings | None = None, *, tool: bool = False, scroll: bool = True,
                 default_size: QSize = QSize(420, 620)):
        flags = Qt.WindowType.Tool if tool else Qt.WindowType.Window
        super().__init__(parent, flags)
        self.setWindowTitle(title)
        self.setObjectName(f"{key}Window")
        self.key = key
        self.panel = panel
        self._settings = settings
        self._default_size = default_size
        self._placed = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        if scroll:
            area = QScrollArea(self)
            area.setWidgetResizable(True)
            area.setFrameShape(QFrame.Shape.NoFrame)
            area.setWidget(panel)
            layout.addWidget(area)
        else:
            layout.addWidget(panel)
        panel.show()
        # Cmd+W / Ctrl+W closes a pop-out (the main window has no Close action).
        QShortcut(QKeySequence(QKeySequence.StandardKey.Close), self, activated=self.close)

    def open(self) -> None:
        """Show (placing it the first time), raise and activate."""
        if not self._placed:
            self._placed = True
            if not self._restore_geometry():
                self.resize(self._default_size)
                parent = self.parentWidget()
                if parent is not None:
                    top_right = parent.mapToGlobal(QPoint(parent.width(), 0))
                    self.move(top_right.x() - self.width() - 24, top_right.y() + 64)
        self.show()
        self.raise_()
        self.activateWindow()
        self.shown.emit()

    def toggle(self) -> None:
        if self.isVisible():
            self.close()
        else:
            self.open()

    def _restore_geometry(self) -> bool:
        if self._settings is None:
            return False
        geometry = self._settings.value(f"popouts/{self.key}/geometry")
        if isinstance(geometry, QByteArray) and not geometry.isEmpty():
            return self.restoreGeometry(geometry)
        return False

    def save_geometry(self) -> None:
        if self._settings is not None and self._placed:
            self._settings.setValue(f"popouts/{self.key}/geometry", self.saveGeometry())

    def forget_geometry(self) -> None:
        """Reset Layout: next open places it afresh."""
        if self._settings is not None:
            self._settings.remove(f"popouts/{self.key}")
        self._placed = False

    def hideEvent(self, event) -> None:   # noqa: N802
        self.save_geometry()
        super().hideEvent(event)


class EquationPopover(QFrame):
    """The equation editor, anchored under the header bar's f(z)."""

    def __init__(self, panel: QWidget, parent: QWidget):
        super().__init__(parent, Qt.WindowType.Tool | Qt.WindowType.FramelessWindowHint)
        self.setObjectName("EquationPopover")
        self.setProperty("role", "popover")
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.panel = panel
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 10, 12, 14)
        root.setSpacing(8)
        head = QHBoxLayout()
        title = QLabel("EQUATION", self)
        title.setProperty("role", "dockTitle")
        head.addWidget(title)
        head.addStretch(1)
        self.close_button = QToolButton(self)
        self.close_button.setText("✕")
        self.close_button.setAutoRaise(True)
        self.close_button.setAccessibleName("Close the equation editor")
        self.close_button.clicked.connect(self.hide)
        head.addWidget(self.close_button)
        root.addLayout(head)
        root.addWidget(panel, 1)
        panel.show()
        QShortcut(QKeySequence(Qt.Key.Key_Escape), self, activated=self.hide)

    def popup_at(self, anchor: QWidget) -> None:
        size = QSize(max(760, self.sizeHint().width()), max(340, self.sizeHint().height()))
        popups.place(self, anchor, size, 260)
        self.show()
        self.raise_()
        self.activateWindow()
        focus = getattr(self.panel, "focus_formula", None)
        if callable(focus):
            focus()

    def toggle_at(self, anchor: QWidget) -> None:
        if self.isVisible():
            self.hide()
        else:
            self.popup_at(anchor)
