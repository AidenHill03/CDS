"""orbit_overlay.py -- the orbit readout bar on the dynamical plane.

A small semi-transparent bar at the bottom-left of the dynamical plane's
image: "z₀ 0.1000 + 0.1000i · n 12 · 2-cycle". It appears when an orbit
exists and fades out when the orbit is cleared.

Click it and it becomes editable in place -- the 1.0 design's "the readout
bar becomes the controls": a z₀ field (Return re-seeds there), Step, N and
Run N, and Clear. Esc, or clicking the plane, folds it back to the readout.
Clicking the dynamical plane still seeds z₀, whether or not it is open.
Points ▸ Orbit… keeps the full controls in their own window.

The overlay only talks to its ImageView: `orbit_tracker`, `orbit_changed`,
`seed_orbit`, `step_orbit`, `clear_orbit`, `orbit_readout_text()`,
`orbit_overlay_anchor()` (where its bottom-left goes) and
`is_dynamical_plane()`.
"""

from __future__ import annotations

from PySide6.QtCore import QEasingCurve, QEvent, QPoint, QPropertyAnimation, Qt, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (QFrame, QGraphicsOpacityEffect, QHBoxLayout, QLabel, QPushButton,
                               QSpinBox, QVBoxLayout, QWidget)

from app.complex_field import ComplexField

MARGIN = 10        # px from the image's bottom-left corner
FADE_MS = 220


class OrbitOverlay(QFrame):
    expanded_changed = Signal(bool)

    def __init__(self, view: QWidget):
        super().__init__(view)
        self.view = view
        self.setObjectName("OrbitOverlay")
        self.setProperty("role", "orbitOverlay")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("Click to step, run or re-seed the orbit")
        self._expanded = False
        self._effect = QGraphicsOpacityEffect(self)
        self._effect.setOpacity(1.0)
        self.setGraphicsEffect(self._effect)
        self._fade = QPropertyAnimation(self._effect, b"opacity", self)
        self._fade.setDuration(FADE_MS)
        self._fade.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._fade.finished.connect(self._on_fade_finished)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(8, 4, 8, 4)
        outer.setSpacing(4)
        self.readout = QLabel("", self)
        self.readout.setProperty("mono", True)
        self.readout.setProperty("role", "readout")
        outer.addWidget(self.readout)

        self.controls = QWidget(self)
        row = QHBoxLayout(self.controls)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        z0_label = QLabel("z₀", self.controls)
        z0_label.setProperty("mono", True)
        row.addWidget(z0_label)
        self.z0_field = ComplexField("", 0j, self.controls)
        self.z0_field.setAccessibleName("Orbit seed z0 (overlay)")
        self.z0_field.setFixedWidth(150)
        self.z0_field.committed.connect(lambda z: self.view.seed_orbit(z))
        row.addWidget(self.z0_field)
        self.step_button = QPushButton("Step", self.controls)
        self.step_button.clicked.connect(lambda: self.view.step_orbit(1))
        row.addWidget(self.step_button)
        self.n_spin = QSpinBox(self.controls)
        self.n_spin.setRange(1, 1_000_000)
        self.n_spin.setValue(10)
        self.n_spin.setFixedWidth(56)
        self.n_spin.setButtonSymbols(QSpinBox.ButtonSymbols.NoButtons)
        self.n_spin.setAccessibleName("N, steps per Run N (overlay)")
        row.addWidget(self.n_spin)
        self.run_button = QPushButton("Run N", self.controls)
        self.run_button.clicked.connect(lambda: self.view.step_orbit(self.n_spin.value()))
        row.addWidget(self.run_button)
        self.clear_button = QPushButton("Clear", self.controls)
        self.clear_button.setProperty("role", "ghost")
        self.clear_button.clicked.connect(lambda: self.view.clear_orbit())
        row.addWidget(self.clear_button)
        outer.addWidget(self.controls)
        self.controls.hide()
        QShortcut(QKeySequence(Qt.Key.Key_Escape), self, activated=lambda: self.set_expanded(False),
                  context=Qt.ShortcutContext.WidgetWithChildrenShortcut)

        view.orbit_changed.connect(self.refresh)
        view.installEventFilter(self)
        self.hide()

    # ---- state -------------------------------------------------------------------
    def has_orbit(self) -> bool:
        return self.view.orbit_tracker.state is not None and self.view.is_dynamical_plane()

    def is_expanded(self) -> bool:
        return self._expanded

    def set_expanded(self, expanded: bool) -> None:
        expanded = expanded and self.has_orbit()
        if expanded == self._expanded:
            return
        self._expanded = expanded
        self.controls.setVisible(expanded)
        self.setCursor(Qt.CursorShape.ArrowCursor if expanded else Qt.CursorShape.PointingHandCursor)
        self.setToolTip("" if expanded else "Click to step, run or re-seed the orbit")
        if expanded:
            state = self.view.orbit_tracker.state
            self.z0_field.set_value(state.z0)
            self.z0_field.line_edit.setFocus(Qt.FocusReason.MouseFocusReason)
            self.z0_field.line_edit.selectAll()
        self._place()
        self.expanded_changed.emit(expanded)

    def refresh(self) -> None:
        if self.has_orbit():
            self.readout.setText(self.view.orbit_readout_text())
            if self._expanded:
                state = self.view.orbit_tracker.state
                if not self.z0_field.line_edit.hasFocus():
                    self.z0_field.set_value(state.z0)
            self._fade.stop()
            self._effect.setOpacity(1.0)
            self.show()
            self.raise_()
            self._place()
        elif not self.view.is_dynamical_plane():
            # The plane is no longer a dynamical plane (a mode change): the
            # bar goes at once -- a fade is only for a cleared orbit.
            self._fade.stop()
            self._effect.setOpacity(1.0)
            self.hide()
            if self._expanded:
                self._expanded = False
                self.controls.hide()
                self.expanded_changed.emit(False)
        elif self.isVisible() and self._fade.state() != QPropertyAnimation.State.Running:
            # Cleared: fade out (then hide), folded back up.
            self._fade.setStartValue(self._effect.opacity())
            self._fade.setEndValue(0.0)
            self._fade.start()

    def _on_fade_finished(self) -> None:
        if self._effect.opacity() <= 0.0:
            self.hide()
            self._effect.setOpacity(1.0)
            if self._expanded:
                self._expanded = False
                self.controls.hide()
                self.expanded_changed.emit(False)

    def _place(self) -> None:
        self.adjustSize()
        anchor: QPoint = self.view.orbit_overlay_anchor()
        self.move(anchor.x() + MARGIN, anchor.y() - MARGIN - self.height())

    # ---- events --------------------------------------------------------------------
    def mousePressEvent(self, event) -> None:   # noqa: N802
        if not self._expanded and event.button() == Qt.MouseButton.LeftButton:
            self.set_expanded(True)
            event.accept()
            return
        super().mousePressEvent(event)

    def eventFilter(self, watched, event) -> bool:
        if watched is self.view:
            if event.type() in (QEvent.Type.Resize, QEvent.Type.Show) and self.isVisible():
                self._place()
            elif event.type() == QEvent.Type.MouseButtonPress and self._expanded:
                self.set_expanded(False)   # a click on the plane folds it (and still seeds)
        return False
