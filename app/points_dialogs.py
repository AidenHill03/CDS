"""points_dialogs.py -- the Points menu's small dialogs (the 1.0 design pass).

Each asks for what its finder needs and starts from the current a (or z₀),
with Find and Cancel. They replace the parameter plane's Find row and the
orbit strip's Pre-images button:

  FindCentreDialog        start a, period n (default: the period detected at a)
  FindBifurcationDialog   start a, p/q (0/1 is the root), which component
  FindMisiurewiczDialog   start a, pre-period k, period p
  PreimagesDialog         source point (default z₀), depth

values() reads the dialog; SandboxWindow runs the finder on accept.
"""

from __future__ import annotations

from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QFormLayout, QLabel, QSpinBox,
                               QVBoxLayout, QWidget)

from app import detection
from app.complex_field import ComplexField

COMPONENT_HERE = "here"   # the component a is in (its detected period), else the last centre found
COMPONENT_LAST = "last"   # the last centre found


class _PointsDialog(QDialog):
    def __init__(self, title: str, note: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setModal(True)
        outer = QVBoxLayout(self)
        self.note = QLabel(note, self)
        self.note.setWordWrap(True)
        self.note.setProperty("role", "caption")
        outer.addWidget(self.note)
        self.form = QFormLayout()
        self.form.setHorizontalSpacing(12)
        outer.addLayout(self.form)
        self.buttons = QDialogButtonBox(self)
        self.find_button = self.buttons.addButton("Find", QDialogButtonBox.ButtonRole.AcceptRole)
        self.find_button.setProperty("role", "primary")
        self.find_button.setDefault(True)
        self.buttons.addButton(QDialogButtonBox.StandardButton.Cancel)
        self.buttons.accepted.connect(self._accept_if_valid)
        self.buttons.rejected.connect(self.reject)
        outer.addWidget(self.buttons)

    def _complex_row(self, label: str, value: complex) -> ComplexField:
        field = ComplexField("", value, self)
        self.form.addRow(label, field)
        return field

    def _int_row(self, label: str, lo: int, hi: int, value: int, tooltip: str = "") -> QSpinBox:
        box = QSpinBox(self)
        box.setRange(lo, hi)
        box.setValue(value)
        box.setToolTip(tooltip)
        self.form.addRow(label, box)
        return box

    def _fields(self) -> list[ComplexField]:
        return [w for w in self.findChildren(ComplexField)]

    def _accept_if_valid(self) -> None:
        if all(f.commit() for f in self._fields()):
            self.accept()


class FindCentreDialog(_PointsDialog):
    def __init__(self, a: complex, detected_period: int, parent: QWidget | None = None):
        note = ("Newton in a, from the start point, to the centre of a hyperbolic component of "
                "period n (a parameter where the critical point is periodic).")
        if detected_period:
            note += f" At this a the detected period is {detected_period}."
        else:
            note += " No period is detected at this a."
        super().__init__("Find centre", note, parent)
        self.start = self._complex_row("Start at a =", a)
        self.period = self._int_row("Period n", 1, 64, detected_period or 1)

    def values(self) -> tuple[complex, int]:
        return self.start.value, self.period.value()


class FindBifurcationDialog(_PointsDialog):
    def __init__(self, a: complex, p: int = 1, q: int = 2, parent: QWidget | None = None):
        super().__init__(
            "Find bifurcation point",
            "Where the component's cycle has multiplier e^(2πi p/q): the p/q bond point, or the "
            "root for p/q = 0/1.", parent)
        self.start = self._complex_row("Start at a =", a)
        self.p = self._int_row("p", 0, 63, p)
        self.q = self._int_row("q", 1, 64, q)
        self.component = QComboBox(self)
        self.component.addItem("The one a is in (else the last centre found)", COMPONENT_HERE)
        self.component.addItem("The last centre found", COMPONENT_LAST)
        self.form.addRow("Component", self.component)
        self.q.valueChanged.connect(lambda q_: self.p.setMaximum(max(0, q_ - 1)))
        self.p.setMaximum(max(0, q - 1))

    def values(self) -> tuple[complex, int, int, str]:
        return self.start.value, self.p.value(), self.q.value(), self.component.currentData()


class FindMisiurewiczDialog(_PointsDialog):
    def __init__(self, a: complex, k: int = 2, p: int = 1, parent: QWidget | None = None):
        super().__init__(
            "Find Misiurewicz point",
            "A parameter where the critical point is strictly pre-periodic: f^(k+p)(c) = f^k(c).",
            parent)
        self.start = self._complex_row("Start at a =", a)
        self.k = self._int_row("Pre-period k", 1, 20, k, "Counted from the critical point itself")
        self.p = self._int_row("Period p", 1, 20, p, "Period of the cycle it lands on")

    def values(self) -> tuple[complex, int, int]:
        return self.start.value, self.k.value(), self.p.value()


class PreimagesDialog(_PointsDialog):
    def __init__(self, z0: complex, depth: int, parent: QWidget | None = None):
        super().__init__(
            "Pre-images",
            f"Marks every z with fⁿ(z) = the source point, n = 1 … depth (at most "
            f"{detection.PREIMAGE_MAX_POINTS} points): rings at depth 1, fading dots deeper.",
            parent)
        self.source = self._complex_row("Source point", z0)
        self.depth = self._int_row("Depth", 1, detection.PREIMAGE_DEPTH_MAX, depth)

    def values(self) -> tuple[complex, int]:
        return self.source.value, self.depth.value()
