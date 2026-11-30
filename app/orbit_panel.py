"""app/orbit_panel.py -- the orbit strip under the dynamical plane (artboard D).

    ┃ORBIT  z₀ [0.55 − 0.35i]  Step  [10] Run N  Clear        Layers ▾ 3
    ┃n = 14 · z₁₄ = −0.1928 + 0.7079i · → attracting 3-cycle, |λ| = 5.8·10⁻⁴

Always visible, directly under whichever plane is the dynamical one
(SandboxWindow moves it with PlaneFrame.attach_strip as modes change) -- it
is meaningless without the image it overlays and must stay in reach while
the user clicks that image to seed a new orbit. It used to be a tab of the
bottom dock, where people could not find it.

The control row wraps (FlowLayout) at narrow widths, so the strip grows a
line instead of pushing the window's bottom edge off screen. The trailing
slot on the right holds the plane's Layers button (set_trailing).

This widget owns no orbit state itself -- app.orbit_tracker.OrbitTracker
(held by ImageView, since painting the traced orbit and handling the
click-to-seed gesture both live there) is the single source of truth, and
the readout's fate comes from OrbitTracker.classify, the same call the
readout chips painted on the image use.
"""

from __future__ import annotations

import math

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QFrame, QHBoxLayout, QLabel, QPushButton, QSpinBox, QVBoxLayout,
                               QWidget)

from app.lyapunov import chi_tooltip
from app.widgets import FlowLayout

_SUBSCRIPT = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
_SUPERSCRIPT = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")


def _format_complex(z: complex) -> str:
    """'−0.1928 + 0.7079i' (real minus signs); ∞ for a non-finite point."""
    if not (math.isfinite(z.real) and math.isfinite(z.imag)):
        return "∞"
    re_part = f"{z.real:.4f}".replace("-", "−")
    sign = "−" if z.imag < 0 else "+"
    return f"{re_part} {sign} {abs(z.imag):.4f}i"


def format_magnitude(x: float) -> str:
    """|λ| for the readout: 0, 0.512, or 5.8·10⁻⁴ below 10⁻³."""
    if x == 0:
        return "0"
    if not math.isfinite(x):
        return "∞"
    if x >= 1e-3:
        return f"{x:.3g}"
    mantissa, exponent = f"{x:.1e}".split("e")
    return f"{mantissa}·10{str(int(exponent)).translate(_SUPERSCRIPT)}"


def orbit_readout(state, classification, chi=None) -> str:
    """The strip's one-line readout, from OrbitTracker's state, classify()
    and (optionally) chi() -- the Lyapunov exponent, last."""
    if state is None:
        return ""
    n = state.n
    text = f"n = {n} · z{str(n).translate(_SUBSCRIPT)} = {_format_complex(state.z)}"
    c = classification
    if c.kind == "converged_fixed":
        fate = "→ attracting fixed point"
    elif c.kind == "converged_cycle":
        fate = f"→ attracting {c.period}-cycle" if c.period else "→ attracting cycle"
    elif c.kind == "undetermined":
        fate = "undetermined (iteration budget reached)"
    else:
        fate = ""
    if fate and c.multiplier is not None:
        fate += f", |λ| = {format_magnitude(abs(c.multiplier))}"
    text = f"{text} · {fate}" if fate else text
    return f"{text} · {chi.text()}" if chi is not None else text


class OrbitPanel(QFrame):
    def __init__(self, session, image_view, parent: QWidget | None = None, z0_field=None):
        super().__init__(parent)
        self.session = session
        self.image_view = image_view
        self.z0_field = z0_field
        self.setProperty("role", "orbitStrip")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self._trailing: QWidget | None = None

        self._build_ui()
        self.image_view.orbit_changed.connect(self._refresh)
        self._refresh()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(12, 8, 12, 8)
        outer.setSpacing(6)
        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.setSpacing(8)
        outer.addLayout(top)

        controls = QWidget(self)
        self._controls = FlowLayout(controls, spacing=6)
        top.addWidget(controls, 1)
        self._trailing_slot = QHBoxLayout()
        self._trailing_slot.setContentsMargins(0, 0, 0, 0)
        top.addLayout(self._trailing_slot)
        top.setAlignment(self._trailing_slot, Qt.AlignmentFlag.AlignTop)

        title = QLabel("ORBIT", controls)
        title.setProperty("role", "stripTitle")
        self._controls.addWidget(title)

        if self.z0_field is not None:
            z0 = QWidget(controls)
            z0_row = QHBoxLayout(z0)
            z0_row.setContentsMargins(0, 0, 0, 0)
            z0_row.setSpacing(4)
            z0_label = QLabel("z₀", z0)
            z0_label.setProperty("mono", True)
            z0_label.setProperty("role", "muted")
            z0_row.addWidget(z0_label)
            self.z0_field.setParent(z0)
            self.z0_field.setFixedWidth(110)
            z0_row.addWidget(self.z0_field)
            self._controls.addWidget(z0)

        step_button = QPushButton("Step", controls)
        step_button.setToolTip("Step the orbit once (Space on the dynamical plane)")
        step_button.clicked.connect(lambda: self.image_view.step_orbit(1))
        self._controls.addWidget(step_button)

        run = QWidget(controls)
        run_row = QHBoxLayout(run)
        run_row.setContentsMargins(0, 0, 0, 0)
        run_row.setSpacing(4)
        self._run_n_spin = QSpinBox(run)
        self._run_n_spin.setRange(1, 1_000_000)
        self._run_n_spin.setValue(10)
        self._run_n_spin.setFixedWidth(48)
        self._run_n_spin.setButtonSymbols(QSpinBox.ButtonSymbols.NoButtons)
        self._run_n_spin.setToolTip("N, the number of steps Run N takes")
        self._run_n_spin.setAccessibleName("N, steps per Run N")
        run_row.addWidget(self._run_n_spin)
        run_button = QPushButton("Run N", run)
        run_button.setToolTip("Run N steps (Shift+Space on the dynamical plane)")
        run_button.clicked.connect(lambda: self.image_view.step_orbit(self._run_n_spin.value()))
        run_row.addWidget(run_button)
        self._controls.addWidget(run)

        clear_button = QPushButton("Clear", controls)
        clear_button.setProperty("role", "ghost")
        # A lambda, like the other two buttons above -- NOT
        # self.image_view.clear_orbit directly, which would bind to
        # whichever ImageView is current AT CONNECT TIME and keep calling
        # that one even after set_image_view below repoints self.image_view
        # to a different pane's view.
        clear_button.clicked.connect(lambda: self.image_view.clear_orbit())
        self._controls.addWidget(clear_button)

        # The orbit readout line, under the buttons.
        self._readout_label = QLabel(self)
        self._readout_label.setWordWrap(True)
        self._readout_label.setProperty("mono", True)
        self._readout_label.setProperty("role", "readout")
        self._readout_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        outer.addWidget(self._readout_label)

    def add_control(self, widget: QWidget) -> None:
        """Appends a control to the wrapping row (after Clear)."""
        widget.setParent(self._controls.parentWidget())
        self._controls.addWidget(widget)

    # ---- trailing slot (the plane's Layers button) ----------------------------------------
    def set_trailing(self, widget: QWidget | None) -> None:
        if self._trailing is not None:
            self._trailing_slot.removeWidget(self._trailing)
        self._trailing = widget
        if widget is not None:
            widget.setParent(self)
            self._trailing_slot.addWidget(widget)
            widget.show()

    def trailing(self) -> QWidget | None:
        return self._trailing

    def focus_seed(self) -> None:
        """Ctrl/Cmd+N "Orbit": put the cursor in z₀, its text selected."""
        if self.z0_field is None:
            return
        edit = self.z0_field.line_edit
        edit.setFocus(Qt.FocusReason.ShortcutFocusReason)
        edit.selectAll()

    def run_n(self) -> int:
        """The current "Run N" count (Shift+Space in a dynamical pane uses it)."""
        return self._run_n_spin.value()

    def set_image_view(self, image_view) -> None:
        """Repoints this panel at a DIFFERENT pane's ImageView -- "the orbit
        strip follows the dynamical pane": SandboxWindow calls this whenever
        which pane counts as "the" dynamical one changes (a mode switch on
        either pane, see its own _sync_orbit_panel). A no-op if already
        pointed here.
        """
        if image_view is self.image_view:
            return
        self.image_view.orbit_changed.disconnect(self._refresh)
        self.image_view = image_view
        self.image_view.orbit_changed.connect(self._refresh)
        self._refresh()

    def readout_text(self) -> str:
        return self._readout_label.text()

    def _refresh(self) -> None:
        tracker = self.image_view.orbit_tracker
        if tracker.state is None:
            # No orbit yet: say nothing here -- the pane hint already says
            # what a click on each plane does.
            self._readout_label.setText("")
            self._readout_label.setToolTip("")
            return
        classification = tracker.classify(self.session.map, self.session.param,
                                          self.session.render_settings.max_iter,
                                          self.session.render_settings.tol)
        st, rs = self.session.settings, self.session.render_settings
        chi = tracker.chi(self.session.map, self.session.param, st.lyapunov_burn_in,
                          st.lyapunov_n, st.lyapunov_metric, rs.tol)
        self._readout_label.setText(orbit_readout(tracker.state, classification, chi))
        self._readout_label.setToolTip(f"{classification.text}\n\n{chi_tooltip(st.lyapunov_metric)}")
