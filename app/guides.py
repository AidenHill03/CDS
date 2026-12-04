"""guides.py -- Help ▸ Guides: one short offline page per feature.

The pages are Markdown in docs/guides/ (readable on GitHub as they are, and
rendered here by QTextBrowser.setMarkdown -- CommonMark plus tables, with
<sub>/<sup> for indices and powers), with screenshots in docs/guides/img/
made by tools/make_guide_screenshots.py. The Welcome window's text is
docs/guides/welcome.md, filled in the same way (app.welcome). A page names numbers the code defines --
tolerances, depths, defaults -- as $NAME placeholders, filled in from the
code here (CONSTANTS) when the page is shown: a page cannot quote a stale
value, and a placeholder with no value is an error (app/test_guides.py
renders every page).

Keyboard shortcuts are placeholders too ($KEY_<control id>, written for the
running platform), for the same reason.
"""

from __future__ import annotations

import string
import sys
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QListWidget, QListWidgetItem, QTextBrowser, QWidget

from app import controls, detection, lyapunov, settings, targets
from app.session import PRESET_FAMILY_NAMES



def _guides_dir() -> Path:
    """docs/guides in the repository, or in a PyInstaller bundle (the spec
    ships it as docs/guides)."""
    base = getattr(sys, "_MEIPASS", None)
    root = Path(base) if base else Path(__file__).resolve().parent.parent
    return root / "docs" / "guides"


GUIDES_DIR = _guides_dir()

# (key, title, file), in Help ▸ Guides order.
GUIDES: list[tuple[str, str, str]] = [
    ("planes", "Planes and navigation", "planes.md"),
    ("formula", "Formula editor and forms", "formula.md"),
    ("modes", "View modes", "modes.md"),
    ("points", "Points", "points.md"),
    ("targets", "Targets", "targets.md"),
    ("lyapunov", "Lyapunov, L(a) and the bifurcation measure", "lyapunov.md"),
    ("rendering", "Rendering engine", "rendering.md"),
    ("library", "Library", "library.md"),
    ("export", "Export", "export.md"),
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
        if isinstance(entry.binding, (controls.KeyBinding, controls.PlotKey)):
            key = "KEY_" + entry.id.replace(".", "_")
            values[key] = controls.binding_label(entry.binding, platform)
    return values


def fill(text: str, platform: str | None = None) -> str:
    """`text` with its $PLACEHOLDERS filled in (KeyError if one has no value)."""
    return string.Template(text).substitute(constants(platform))


def page_markdown(key: str, platform: str | None = None) -> str:
    """The page for `key` as Markdown, its placeholders filled in."""
    file = next(f for k, _, f in GUIDES if k == key)
    return fill((GUIDES_DIR / file).read_text(encoding="utf-8"), platform)


def welcome_markdown(platform: str | None = None) -> str:
    """The Welcome window's text (docs/guides/welcome.md), filled in."""
    return fill((GUIDES_DIR / "welcome.md").read_text(encoding="utf-8"), platform)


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
        self.browser.setMarkdown(page_markdown(key))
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
        """Links between guides are written [text](guide:<key>)."""
        if url.scheme() == "guide":
            self.show_topic(url.path())


def guide_files() -> list[Path]:
    return [GUIDES_DIR / f for _, _, f in GUIDES]
