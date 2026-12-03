"""app/toast.py -- transient messages over the bottom of the window.

The status bar holds only the cursor readout and the controls hint (artboard
D); everything that used to flash through it goes here instead: "Loaded
newton3", pane hints, the precision-floor warning, render errors.

    Toast.show_message(text)                     fades after ~3 s
    Toast.show_message(text, sticky=True,        stays until dismissed (×) or
                       kind="error")             replaced by clear(key)

One toast at a time: a new message replaces the current one. A sticky
message is NOT replaced by a transient one -- an error must not vanish under
a "Loaded …" flash; the transient text then waits until the sticky one is
dismissed and is dropped (it was transient anyway).

`key` names a message so its producer can withdraw it (the precision-floor
warning clears itself when the view zooms back out).
"""

from __future__ import annotations

import shiboken6
from PySide6.QtCore import QEasingCurve, QEvent, QObject, QPropertyAnimation, Qt, QTimer, Signal
from PySide6.QtWidgets import (QFrame, QGraphicsOpacityEffect, QHBoxLayout, QLabel, QToolButton,
                               QWidget)

from app import theme

TOAST_MS = 3000
FADE_MS = 250
MARGIN = 14   # px above the bottom of the host's central area
TOP_OFFSET = 72   # px below the central area's top: past the planes' title and mode row


class Toast(QFrame):
    dismissed = Signal(str)   # the key of a sticky message the user closed

    def __init__(self, host: QWidget, bottom_anchor: QWidget | None = None,
                 top_anchor: QWidget | None = None):
        """`host` is the window it floats over. With `top_anchor` (the
        central area) the toast sits just inside that widget's top edge --
        clear of the orbit strip and Find row, where the user is looking
        while a finder runs; otherwise above `bottom_anchor` (or the status
        bar)."""
        super().__init__(host)
        self._host = host
        self._anchor = bottom_anchor
        self._top_anchor = top_anchor
        self.setProperty("role", "toast")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(14, 8, 8, 8)
        layout.setSpacing(10)
        self.label = QLabel(self)
        self.label.setWordWrap(True)
        self.label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.label, 1)
        self.close_button = QToolButton(self)
        self.close_button.setProperty("role", "icon")
        self.close_button.setText("×")
        self.close_button.setToolTip("Dismiss")
        self.close_button.setAccessibleName("Dismiss message")
        self.close_button.clicked.connect(self.dismiss)
        layout.addWidget(self.close_button)

        self._effect = QGraphicsOpacityEffect(self)
        self._effect.setOpacity(1.0)
        self.setGraphicsEffect(self._effect)
        self._fade = QPropertyAnimation(self._effect, b"opacity", self)
        self._fade.setDuration(FADE_MS)
        self._fade.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._fade.finished.connect(self._on_fade_finished)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._start_fade)

        self._text = ""
        self._key = ""
        self._sticky = False
        self.hide()
        host.installEventFilter(self)
        if bottom_anchor is not None:
            bottom_anchor.installEventFilter(self)

    # ---- public ------------------------------------------------------------------------
    def show_message(self, text: str, ms: int = TOAST_MS, *, sticky: bool = False,
                     kind: str = "info", key: str = "") -> None:
        if not text:
            return
        if self._sticky and not sticky and self.is_showing():
            return   # never cover an error/warning with a transient flash
        self._text, self._key, self._sticky = text, key, sticky
        self.label.setText(text)
        theme.set_property(self, "kind", kind)
        self.close_button.setVisible(sticky)
        self._fade.stop()
        self._effect.setOpacity(1.0)
        self.show()
        self.raise_()
        self._reposition()
        if sticky:
            self._timer.stop()
        else:
            self._timer.start(ms)

    def clear(self, key: str = "") -> None:
        """Withdraw the current message (only if it is `key`'s, when given)."""
        if key and key != self._key:
            return
        self._timer.stop()
        self._fade.stop()
        self._reset()

    def dismiss(self) -> None:
        key = self._key
        self.clear()
        self.dismissed.emit(key)

    def text(self) -> str:
        """The message showing now ('' when none) -- what tests read."""
        return self._text if self.is_showing() else ""

    def key(self) -> str:
        return self._key if self.is_showing() else ""

    def is_showing(self) -> bool:
        return not self.isHidden()

    def is_sticky(self) -> bool:
        return self._sticky and self.is_showing()

    # ---- internals -----------------------------------------------------------------------
    def _start_fade(self) -> None:
        self._fade.stop()
        self._fade.setStartValue(self._effect.opacity())
        self._fade.setEndValue(0.0)
        self._fade.start()

    def _on_fade_finished(self) -> None:
        if self._effect.opacity() <= 0.01:
            self._reset()

    def _reset(self) -> None:
        self._text, self._key, self._sticky = "", "", False
        self.hide()
        self._effect.setOpacity(1.0)

    def _reposition(self) -> None:
        host = self._host
        width = min(560, max(240, host.width() - 2 * MARGIN))
        self.setFixedWidth(width)
        self.adjustSize()
        if self._top_anchor is not None and self._top_anchor.isVisible():
            top = self._top_anchor.mapTo(host, self._top_anchor.rect().topLeft()).y()
            self.move((host.width() - width) // 2, top + TOP_OFFSET)
            return
        bottom = host.height()
        if self._anchor is not None and self._anchor.isVisible():
            bottom = self._anchor.mapTo(host, self._anchor.rect().topLeft()).y()
        else:
            bar = getattr(host, "statusBar", None)
            if callable(bar) and bar().isVisible():
                bottom = bar().geometry().top()
        self.move((host.width() - width) // 2, max(0, bottom - self.height() - MARGIN))

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        # While the window is being destroyed its anchors still send Hide /
        # Resize, after the host itself is gone.
        if not shiboken6.isValid(self._host):
            return False
        if event.type() in (QEvent.Type.Resize, QEvent.Type.Move, QEvent.Type.Show,
                            QEvent.Type.Hide) and self.is_showing():
            self._reposition()
        return False
