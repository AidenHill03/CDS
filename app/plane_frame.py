"""plane_frame.py -- one plane of the Explore workspace (artboard D).

    PARAMETER PLANE                 [Escape|Green's|Cycles|Period]
    ┌──────────────────────────────────────────────────────────┐
    │ image (ImageView; readout chips are painted inside it)   │
    └──────────────────────────────────────────────────────────┘
    footer:  (row: tools on the left ...           [Layers ▾ N])
         or  the orbit strip, which carries the Layers button itself

The footer is either a plain row (the parameter plane: a left slot for
tools, the Layers button on the right) or, on whichever plane is the
dynamical one, the always-visible orbit strip (app.orbit_panel.OrbitPanel),
which takes the Layers button into its own control row. SandboxWindow moves
the one strip between the two frames as modes change (attach_strip).

Layout and look only: SandboxWindow decides which modes the segmented
control offers and wires every Layers row to its View-menu action.
"""

from __future__ import annotations

from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

from app import theme
from app.layers_popover import LayersButton, swatch_icon   # noqa: F401 (swatch_icon re-exported)
from app.widgets import SegmentedControl


class PlaneFrame(QWidget):
    resized = Signal()

    PLANE_TITLES = {"parameter": "PARAMETER PLANE", "dynamical": "DYNAMICAL PLANE"}

    def __init__(self, image_view: QWidget, parent: QWidget | None = None):
        super().__init__(parent)
        self.image_view = image_view
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(8)

        header = QHBoxLayout()
        header.setSpacing(10)
        self.title_label = QLabel(self)
        self.title_label.setProperty("role", "planeTitle")
        # The parameter strategy, whenever it is not the default
        # ("Escape · per-critical #1") -- never a hidden setting. A caption
        # line under the title: the row is as tall as the mode control
        # anyway, so it costs no height and takes no width from the modes.
        title_box = QVBoxLayout()
        title_box.setContentsMargins(0, 0, 0, 0)
        title_box.setSpacing(0)
        title_box.addStretch(1)
        title_box.addWidget(self.title_label)
        self.strategy_label = QLabel(self)
        self.strategy_label.setProperty("role", "caption")
        self.strategy_label.setAccessibleName("Parameter strategy")
        self.strategy_label.hide()
        title_box.addWidget(self.strategy_label)
        title_box.addStretch(1)
        header.addLayout(title_box)
        header.addStretch(1)
        self.mode_control = SegmentedControl(parent=self, accessible_name="Render mode")
        header.addWidget(self.mode_control)
        outer.addLayout(header)

        self.image_frame = QFrame(self)
        self.image_frame.setProperty("role", "planeFrame")
        frame_layout = QVBoxLayout(self.image_frame)
        frame_layout.setContentsMargins(1, 1, 1, 1)
        frame_layout.addWidget(image_view)
        outer.addWidget(self.image_frame, 1)

        # ---- footer: the plain row, or the orbit strip --------------------------------
        self.footer = QWidget(self)
        self.footer.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        self._footer_layout = QVBoxLayout(self.footer)
        self._footer_layout.setContentsMargins(0, 0, 0, 0)
        self._footer_layout.setSpacing(0)
        self.tool_row = QWidget(self.footer)
        row = QHBoxLayout(self.tool_row)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)
        self.tool_slot = QHBoxLayout()   # left: per-plane tools (the parameter plane's Find row)
        self.tool_slot.setSpacing(8)
        row.addLayout(self.tool_slot, 1)
        self.layers_button = LayersButton(self.tool_row)
        row.addWidget(self.layers_button, 0, Qt.AlignmentFlag.AlignTop)
        self._tool_row_layout = row
        self._footer_layout.addWidget(self.tool_row)
        self._footer_layout.addStretch(1)   # equalized taller than its row: tools stay on top
        outer.addWidget(self.footer)

        self.strip: QWidget | None = None
        self._plane = ""
        # The footer's content can change height without the frame resizing
        # (the strip gains a control and wraps; the Find row appears): tell
        # the window so both footers are equalized again.
        self.footer.installEventFilter(self)

    # ---- layers -------------------------------------------------------------------------
    def add_layer(self, key: str, action, label: str, gate: str, swatch=None,
                  tooltip: str = "", secondary: bool = False):
        return self.layers_button.add_toggle(key, action, label, gate, swatch, tooltip, secondary)

    def visible_layer_keys(self) -> list[str]:
        return self.layers_button.visible_keys()

    # ---- the orbit strip ----------------------------------------------------------------
    def attach_strip(self, strip: QWidget | None) -> None:
        """Make `strip` (an OrbitPanel) this frame's footer, or (None) go back
        to the plain row. The strip takes the Layers button into its own
        control row (strip.set_trailing)."""
        if strip is self.strip:
            return
        if self.strip is not None:
            old = self.strip
            self._footer_layout.removeWidget(old)
            if old.trailing() is self.layers_button:
                old.set_trailing(None)
            self.strip = None
        if strip is not None:
            strip.setParent(self.footer)
            self._footer_layout.insertWidget(0, strip)
            strip.set_trailing(self.layers_button)
            strip.show()
            self.tool_row.hide()
            self.strip = strip
        else:
            self.layers_button.setParent(self.tool_row)
            self._tool_row_layout.addWidget(self.layers_button)
            self.layers_button.show()
            self.tool_row.show()
        self.footer.updateGeometry()

    # ---- tools (the parameter plane's Find row) --------------------------------------
    def set_tools(self, widget: QWidget | None) -> None:
        """Put `widget` (or nothing) in the plain row's left slot."""
        current = getattr(self, "_tools", None)
        if current is widget:
            return
        if current is not None:
            self.tool_slot.removeWidget(current)
        self._tools = widget
        if widget is not None:
            widget.setParent(self.tool_row)
            self.tool_slot.addWidget(widget)
            widget.show()
        self.footer.updateGeometry()

    def tools(self) -> QWidget | None:
        return getattr(self, "_tools", None)

    # ---- plane ----------------------------------------------------------------------
    def set_plane(self, plane: str) -> None:
        """'parameter' or 'dynamical': the caps title, its accent, and which layers list."""
        self._plane = plane
        self.title_label.setText(self.PLANE_TITLES[plane])
        theme.set_property(self.title_label, "plane", plane)
        self.layers_button.set_plane(plane)

    def set_strategy_text(self, text: str, tooltip: str = "") -> None:
        """The header's strategy note; empty hides it."""
        self.strategy_label.setText(text)
        self.strategy_label.setToolTip(tooltip)
        self.strategy_label.setVisible(bool(text))

    def strategy_text(self) -> str:
        return self.strategy_label.text() if not self.strategy_label.isHidden() else ""

    def set_footer_visible(self, visible: bool) -> None:
        """Explore-only: hidden while a module workspace shows."""
        self.footer.setVisible(visible)

    def footer_height(self) -> int:
        """Height the footer needs at the current width (0 if hidden)."""
        if self.footer.isHidden():
            return 0
        layout = self.footer.layout()
        width = max(1, self.footer.width() or self.width())
        if layout.hasHeightForWidth():
            return layout.heightForWidth(width)
        return layout.sizeHint().height()

    def eventFilter(self, watched, event) -> bool:
        if watched is self.footer and event.type() == QEvent.Type.LayoutRequest:
            self.resized.emit()
        return super().eventFilter(watched, event)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.resized.emit()

    def plane(self) -> str:
        return self._plane

    def set_focused(self, focused: bool) -> None:
        theme.set_property(self.image_frame, "focused", focused)
