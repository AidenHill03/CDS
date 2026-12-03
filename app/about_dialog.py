"""app/about_dialog.py -- the About dialog: version, author, and a short,
ACCURATE capability/roadmap summary.

The summary is deliberately re-derived from what has actually shipped
(this file's own CAPABILITIES/ROADMAP constants) for 1.0 -- an About
dialog that's wrong about what the app can do is worse than no About
dialog at all.
"""

from __future__ import annotations

from PySide6.QtWidgets import QDialog, QDialogButtonBox, QLabel, QVBoxLayout, QWidget

from app.version import AUTHOR, PRODUCT_NAME, VERSION

CAPABILITIES = (
    "Parameter and dynamical planes of any rational map you type, on the "
    "Riemann sphere: escape, Green's function, period, attracting cycles, "
    "basins, targets, Lyapunov exponents, L(a) and the bifurcation measure",
    "A formula editor with implicit multiplication, factored and "
    "partial-fraction forms, and builders from classical polynomials, "
    "zeros & poles, and poles & residues",
    "Finders for centres, bond points, component boundaries, Misiurewicz "
    "points and pre-images",
    "Dynamical facts (critical points, fixed points, attracting cycles) "
    "with a Riemann-Hurwitz check",
    "Orbits seeded by a click, stepped and classified on the plane",
    "A family library of presets and your own saved families",
    "A GPU engine whose Auto mode matches the double-precision CPU "
    "reference on screen",
)

ROADMAP = (
    "The simultaneous-approximation construction (Fisher-Hill-Lazebnik-"
    "Thompson) this sandbox exists to support: built and tested, hidden "
    "in 1.0.",
    "Deep zoom past the double-precision floor.",
)


def about_text() -> str:
    capabilities = "\n".join(f"  • {c}" for c in CAPABILITIES)
    roadmap = "\n".join(f"  • {r}" for r in ROADMAP)
    return (f"{PRODUCT_NAME}\nVersion {VERSION}\n{AUTHOR}\n\n"
            f"A rational-map dynamics sandbox, on the Riemann sphere throughout.\n\n"
            f"Capabilities:\n{capabilities}\n\n"
            f"Roadmap:\n{roadmap}")


class AboutDialog(QDialog):
    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle(f"About {PRODUCT_NAME}")

        layout = QVBoxLayout(self)
        self._label = QLabel(about_text(), self)
        self._label.setWordWrap(True)
        layout.addWidget(self._label)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok, self)
        buttons.accepted.connect(self.accept)
        layout.addWidget(buttons)
