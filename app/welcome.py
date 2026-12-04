"""welcome.py -- the Welcome window (shown on startup; Help ▸ Welcome).

A short tour of where things are in the 1.0 window (docs/guides/welcome.md), with a "Don't show
again" checkbox. The choice is stored in the window's layout QSettings
under WELCOME_KEY; SandboxWindow decides whether to show it on startup
(should_show_welcome) and Help ▸ Welcome always reopens it.

Non-modal: it never blocks the window (or the packaged build's launch
self-test) behind it.
"""

from __future__ import annotations

from PySide6.QtCore import QSettings, Qt, Signal
from PySide6.QtWidgets import (QCheckBox, QDialog, QDialogButtonBox, QLabel, QPushButton,
                               QVBoxLayout, QWidget)

from app.version import PRODUCT_NAME

WELCOME_KEY = "welcome/dont_show"


def should_show_welcome(settings: QSettings | None) -> bool:
    """True unless the user ticked "Don't show again" (no settings: never --
    tests and tools build windows without one)."""
    if settings is None:
        return False
    return str(settings.value(WELCOME_KEY, "false")).lower() != "true"


def tour_text(platform: str | None = None) -> str:
    """The tour (docs/guides/welcome.md, Markdown), each shortcut written
    for `platform` (default: the running one)."""
    from app.guides import welcome_markdown
    return welcome_markdown(platform)


class WelcomeDialog(QDialog):
    guides_requested = Signal()

    def __init__(self, settings: QSettings | None, parent: QWidget | None = None):
        super().__init__(parent)
        self._settings = settings
        self.setWindowTitle(f"Welcome to {PRODUCT_NAME}")
        self.setModal(False)
        self.setMinimumWidth(520)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 16)
        layout.setSpacing(12)
        title = QLabel(f"Welcome to {PRODUCT_NAME}", self)
        title.setProperty("role", "welcomeTitle")
        font = title.font()
        if font.pointSizeF() > 0:
            font.setPointSizeF(font.pointSizeF() * 1.5)
        else:   # the theme's fonts are pixel-sized
            font.setPixelSize(round(font.pixelSize() * 1.5))
        font.setBold(True)
        title.setFont(font)
        layout.addWidget(title)
        self.tour = QLabel(self)
        self.tour.setWordWrap(True)
        self.tour.setTextFormat(Qt.TextFormat.MarkdownText)
        self.tour.setText(tour_text())
        layout.addWidget(self.tour)
        from app.feedback import footer_text
        self.footer = QLabel(footer_text(), self)
        self.footer.setProperty("role", "caption")
        self.footer.setWordWrap(True)
        self.footer.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.footer)
        self.dont_show = QCheckBox("Don't show again", self)
        self.dont_show.setChecked(not should_show_welcome(settings) and settings is not None)
        self.dont_show.toggled.connect(self._store)
        layout.addWidget(self.dont_show)
        buttons = QDialogButtonBox(self)
        self.guides_button = QPushButton("Guides…", self)
        self.guides_button.clicked.connect(self.guides_requested.emit)
        buttons.addButton(self.guides_button, QDialogButtonBox.ButtonRole.HelpRole)
        start = buttons.addButton("Start exploring", QDialogButtonBox.ButtonRole.AcceptRole)
        start.setProperty("role", "primary")
        start.setDefault(True)
        buttons.accepted.connect(self.accept)
        layout.addWidget(buttons)

    def _store(self, dont_show: bool) -> None:
        if self._settings is not None:
            self._settings.setValue(WELCOME_KEY, dont_show)
            self._settings.sync()
