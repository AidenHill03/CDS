"""plane_frame.py -- one plane of the Explore workspace: the framed image only.

The 1.0 design pass gave every pixel it could to the planes: no title, no
mode buttons, no footer. Which plane is which (and its mode) is the small
corner label ImageView paints on the image (View ▸ Plane labels); modes are
in View ▸ Parameter plane / Dynamical plane; layers in View ▸ Layers; the
finders and the orbit in the Points menu.
"""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QFrame, QVBoxLayout, QWidget

from app import theme


class PlaneFrame(QWidget):
    resized = Signal()

    def __init__(self, image_view: QWidget, parent: QWidget | None = None):
        super().__init__(parent)
        self.image_view = image_view
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self.image_frame = QFrame(self)
        self.image_frame.setProperty("role", "planeFrame")
        frame_layout = QVBoxLayout(self.image_frame)
        frame_layout.setContentsMargins(1, 1, 1, 1)
        frame_layout.addWidget(image_view)
        outer.addWidget(self.image_frame, 1)
        self._plane = ""

    def set_plane(self, plane: str) -> None:
        """'parameter' or 'dynamical' (the corner label and focus accent follow it)."""
        self._plane = plane
        theme.set_property(self.image_frame, "plane", plane)

    def plane(self) -> str:
        return self._plane

    def set_focused(self, focused: bool) -> None:
        theme.set_property(self.image_frame, "focused", focused)

    def resizeEvent(self, event) -> None:   # noqa: N802
        super().resizeEvent(event)
        self.resized.emit()
