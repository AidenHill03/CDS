"""feedback_dialog.py -- the Help ▸ Send Feedback… dialog (see app.feedback).

The prefilled report is in an editable box: what the buttons open is
exactly the text there when they are clicked. Nothing is sent from the
app; each button only opens the browser or the mail client.
"""

from __future__ import annotations

from typing import Callable

from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QLabel, QPlainTextEdit, QPushButton,
                               QVBoxLayout, QWidget)

from app import feedback


class FeedbackDialog(QDialog):
    def __init__(self, report: feedback.Report, parent: QWidget | None = None,
                 open_url: Callable[[QUrl], object] = QDesktopServices.openUrl):
        super().__init__(parent)
        self._report = report
        self._open_url = open_url
        self.setWindowTitle("Send Feedback")
        self.setModal(False)
        self.setMinimumWidth(520)
        layout = QVBoxLayout(self)
        intro = QLabel("Found a bug or have an idea? Edit the text below as you like — nothing is "
                       "sent until you send it yourself from the page or the email that opens.",
                       self)
        intro.setWordWrap(True)
        layout.addWidget(intro)
        self.text = QPlainTextEdit(self)
        self.text.setAccessibleName("Feedback text")
        self.text.setPlainText(report.text())
        self.text.setMinimumHeight(200)
        layout.addWidget(self.text, 1)
        buttons = QDialogButtonBox(self)
        self.github_button = QPushButton("Report a bug on GitHub", self)
        self.github_button.setProperty("role", "primary")
        self.github_button.clicked.connect(self.open_github)
        buttons.addButton(self.github_button, QDialogButtonBox.ButtonRole.ActionRole)
        self.email_button = QPushButton("Email", self)
        self.email_button.clicked.connect(self.open_email)
        buttons.addButton(self.email_button, QDialogButtonBox.ButtonRole.ActionRole)
        buttons.addButton(QDialogButtonBox.StandardButton.Close).clicked.connect(self.close)
        layout.addWidget(buttons)
        self.last_url = ""

    def github_url(self) -> str:
        return feedback.github_url(self.text.toPlainText(), self._report.version, self._report.os)

    def mailto_url(self) -> str:
        return feedback.mailto_url(self.text.toPlainText())

    def open_github(self) -> None:
        self.last_url = self.github_url()
        self._open_url(QUrl.fromEncoded(self.last_url.encode("ascii")))

    def open_email(self) -> None:
        self.last_url = self.mailto_url()
        self._open_url(QUrl.fromEncoded(self.last_url.encode("ascii")))
