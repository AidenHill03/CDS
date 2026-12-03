"""guides.py -- Help ▸ Guides: one short offline page per feature.

The pages are HTML in app/resources/guides/ (shown in a QTextBrowser, so
plain HTML 4 and a little CSS), with screenshots in img/ made by
tools/make_guide_screenshots.py. A page names numbers the code defines --
tolerances, depths, defaults -- as $NAME placeholders, filled in from the
code here (CONSTANTS) when the page is shown: a page cannot quote a stale
value, and a placeholder with no value is an error (app/test_guides.py
renders every page).

Keyboard shortcuts are placeholders too ($KEY_<control id>, written for the
running platform), for the same reason.
"""

from __future__ import annotations

import string
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QListWidget, QListWidgetItem, QTextBrowser, QWidget

from app import controls, detection, lyapunov, settings, targets, theme
from app.session import PRESET_FAMILY_NAMES

GUIDES_DIR = theme.resources_root() / "guides"

# (key, title, file), in Help ▸ Guides order.
GUIDES: list[tuple[str, str, str]] = [
    ("equation", "Equation and forms", "equation.html"),
    ("modes", "View modes", "modes.html"),
    ("points", "Points", "points.html"),
    ("targets", "Targets", "targets.html"),
    ("lyapunov", "Lyapunov, L(a) and the bifurcation measure", "lyapunov.html"),
    ("rendering", "Rendering and engine", "rendering.html"),
    ("library", "Library", "library.html"),
]
GUIDE_TITLES = {key: title for key, title, _ in GUIDES}


def _number(x: float) -> str:
    return f"{x:g}".replace("e-0", "e-").replace("-", "−")


def constants(platform: str | None = None) -> dict[str, str]:
    """Every $NAME a page may use, from the code."""
    values = {
        "MARK_ALL_MAX_Q": str(detection.MARK_ALL_MAX_Q),
        "PREIMAGE_MAX_POINTS": str(detection.PREIMAGE_MAX_POINTS),
        "PREIMAGE_DEPTH_MAX": str(detection.PREIMAGE_DEPTH_MAX),
        "DUPLICATE_CHORDAL": _number(detection.DUPLICATE_CHORDAL),
        "TARGETS_TOLERANCE": _number(targets.DEFAULT_TOLERANCE),
        "LYAPUNOV_BURN_IN": str(settings.DEFAULT_LYAPUNOV_BURN_IN),
        "LYAPUNOV_N": str(settings.DEFAULT_LYAPUNOV_N),
        "LYAPUNOV_CLAMP": _number(settings.DEFAULT_LYAPUNOV_CLAMP),
        "BIFURCATION_DECADES": f"{lyapunov.BIFURCATION_DECADES:g}",
        "MAX_ITER": str(settings.DEFAULT_MAX_ITER),
        "BASIN_TOL": _number(settings.DEFAULT_TOL),
        "RESOLUTION_MIN": str(settings.RESOLUTION_RANGE[0]),
        "RESOLUTION_MAX": str(settings.RESOLUTION_RANGE[1]),
        "PRESETS": ", ".join(sorted(PRESET_FAMILY_NAMES, key=str.lower)),
        "PRESET_COUNT": str(len(PRESET_FAMILY_NAMES)),
    }
    for entry in controls.CONTROLS:
        if isinstance(entry.binding, controls.KeyBinding):
            key = "KEY_" + entry.id.replace(".", "_")
            values[key] = controls.binding_label(entry.binding, platform)
    return values


def page_html(key: str, platform: str | None = None) -> str:
    """The page for `key`, its placeholders filled in (KeyError if one has no value)."""
    file = next(f for k, _, f in GUIDES if k == key)
    text = (GUIDES_DIR / file).read_text(encoding="utf-8")
    return string.Template(text).substitute(constants(platform))


class GuidesPanel(QWidget):
    """The topic list on the left, the page on the right."""

    topic_changed = Signal(str)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)
        self.topics = QListWidget(self)
        self.topics.setFixedWidth(250)
        self.topics.setWordWrap(True)
        for key, title, _ in GUIDES:
            item = QListWidgetItem(title)
            item.setData(Qt.ItemDataRole.UserRole, key)
            self.topics.addItem(item)
        self.topics.currentItemChanged.connect(
            lambda item, _prev: item is not None and self.show_topic(item.data(Qt.ItemDataRole.UserRole)))
        layout.addWidget(self.topics)
        self.browser = QTextBrowser(self)
        self.browser.setOpenExternalLinks(False)
        self.browser.setSearchPaths([str(GUIDES_DIR)])
        self.browser.anchorClicked.connect(self._on_link)
        self.browser.setOpenLinks(False)
        layout.addWidget(self.browser, 1)
        self._current = ""
        self.show_topic(GUIDES[0][0])

    def show_topic(self, key: str) -> None:
        if key not in GUIDE_TITLES:
            return
        self._current = key
        self.browser.setHtml(page_html(key))
        self.browser.verticalScrollBar().setValue(0)
        row = next(i for i, (k, _, _) in enumerate(GUIDES) if k == key)
        if self.topics.currentRow() != row:
            self.topics.blockSignals(True)
            self.topics.setCurrentRow(row)
            self.topics.blockSignals(False)
        self.topic_changed.emit(key)

    def current_topic(self) -> str:
        return self._current

    def _on_link(self, url) -> None:
        """Links between guides are written href="guide:<key>"."""
        if url.scheme() == "guide":
            self.show_topic(url.path())


def guide_files() -> list[Path]:
    return [GUIDES_DIR / f for _, _, f in GUIDES]
