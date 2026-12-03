"""test_feedback.py -- Help ▸ Send Feedback… (app.feedback, app.feedback_dialog).

Properties: the prefilled text names the version, the OS and the formula;
both links stay under the URL limit however long the formula; the mailto
goes to FEEDBACK_EMAIL; the GitHub link fills the bug form's own field ids;
the buttons open what the (edited) box says and nothing is sent by the app;
the Welcome footer and the command box use the same constant and action.

    QT_QPA_PLATFORM=offscreen PYTHONPATH=cdx/build python -m app.test_feedback
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["HOME"] = tempfile.mkdtemp()   # never touch ~/.complexdynamics

from PySide6.QtWidgets import QApplication  # noqa: E402

failures = 0


def check(condition: bool, message: str) -> None:
    global failures
    print(f"  [{'PASS' if condition else 'FAIL'}] {message}")
    if not condition:
        failures += 1


def main() -> None:
    app = QApplication.instance() or QApplication(sys.argv)
    import yaml

    import cdx
    from app import feedback, theme
    from app import sandbox as sandbox_module
    from app.feedback_dialog import FeedbackDialog
    from app.settings import Settings
    from app.version import VERSION
    theme.apply(app)

    print("the report:")
    sandbox_module.load_settings = lambda: Settings()
    sandbox_module.save_settings = lambda s: None
    window = sandbox_module.SandboxWindow()
    window.session.map = cdx.RationalMap.from_expression("z^3 + c*z + 1", "c", {})
    window.session.param = complex(0.25, -0.5)
    report = feedback.window_report(window)
    text = report.text()
    check(f"Version: {VERSION}" in text and f"OS: {feedback.os_text()}" in text,
          f"the text names the version and the OS ({feedback.os_text()})")
    check("Formula: f(z) = " in text and "z" in text.split("Formula: f(z) = ")[1].splitlines()[0]
          and "a = 0.25-0.5i" in text and "Engine: " in text and "GPU: " in text,
          "...the formula, the value of a, the engine and the GPU")
    check(feedback.os_text().endswith(")") and "(" in feedback.os_text(),
          "the OS line carries the architecture")

    print("\nthe links:")
    gh = feedback.github_url(text, report.version, report.os)
    parts = urlsplit(gh)
    query = parse_qs(parts.query)
    check(gh.startswith(feedback.ISSUES_NEW_URL + "?") and query["template"] == ["bug.yml"]
          and query["version"] == [VERSION] and query["details"][0] == text,
          "GitHub: the bug form, its version and details fields prefilled with the text")
    form = yaml.safe_load((Path(feedback.__file__).resolve().parent.parent / ".github"
                           / "ISSUE_TEMPLATE" / "bug.yml").read_text(encoding="utf-8"))
    ids = {item.get("id") for item in form["body"]}
    check({"version", "os", "details", "steps", "expected", "actual"} <= ids
          and set(query) - {"template"} <= ids,
          "every prefilled parameter is a field id of bug.yml (version, OS, steps, expected/actual)")
    mail = feedback.mailto_url(text)
    check(mail.startswith(f"mailto:{feedback.FEEDBACK_EMAIL}?")
          and unquote(parse_qs(urlsplit(mail).query)["body"][0]) == text,
          f"Email: mailto:{feedback.FEEDBACK_EMAIL} with the same text")
    check(feedback.FEEDBACK_EMAIL == "aidenh823@outlook.com", "FEEDBACK_EMAIL is the one constant")

    long_formula = "+".join(f"{k}*z^{k % 9}" for k in range(1, 4000))
    long = feedback.Report(VERSION, feedback.os_text(), "Auto", "", "GPU", long_formula, "0")
    long_text = long.text()
    check(len(long_text) < 1500 and "trimmed" in long_text,
          f"a very long formula ({len(long_formula)} characters) is trimmed in the text")
    huge = long_text + "\n" + "x" * 20000   # and if the user pastes a lot more
    for name, url in (("GitHub", feedback.github_url(huge, VERSION, "os")),
                      ("Email", feedback.mailto_url(huge)),
                      ("GitHub, long formula", feedback.github_url(long_text, VERSION, "os"))):
        check(len(url.encode("utf-8")) <= feedback.MAX_URL_BYTES,
              f"{name}: the URL stays under {feedback.MAX_URL_BYTES} bytes "
              f"({len(url.encode('utf-8'))})")

    print("\nthe dialog:")
    opened = []
    dialog = FeedbackDialog(report, window, open_url=opened.append)
    check(dialog.text.toPlainText() == text and not dialog.text.isReadOnly(),
          "it shows the whole report, editable, before anything is opened")
    dialog.text.setPlainText(text + "It crashed when I pressed 3.")
    dialog.github_button.click()
    dialog.email_button.click()
    check(len(opened) == 2 and opened[0].toString(opened[0].ComponentFormattingOption.FullyEncoded)
          .startswith(feedback.ISSUES_NEW_URL)
          and opened[1].scheme() == "mailto" and opened[1].path() == feedback.FEEDBACK_EMAIL
          and "pressed%203" in opened[1].toString(opened[1].ComponentFormattingOption.FullyEncoded),
          "the buttons open GitHub and the mail client with the edited text, and nothing else")
    dialog.close()

    print("\nin the window:")
    help_texts = [a.text() for a in window.help_menu.actions() if a.text()]
    check("Send Feedback…" in help_texts, "Help ▸ Send Feedback…")
    window.feedback_action.trigger()
    check(window.feedback_dialog is not None and window.feedback_dialog.isVisible()
          and f"Version: {VERSION}" in window.feedback_dialog.text.toPlainText(),
          "...opens the dialog with this window's report")
    window.feedback_dialog.close()
    window.command_box.open()
    best = window.command_box.candidates("send feedback")
    check(bool(best) and best[0].label == "Help ▸ Send Feedback", "the ⌘K box finds Send Feedback")
    window.command_box.hide()
    from app.welcome import WelcomeDialog
    welcome = WelcomeDialog(None)
    check(welcome.footer.text() == feedback.footer_text()
          == f"Found a bug or have an idea? Help ▸ Send Feedback, or email {feedback.FEEDBACK_EMAIL}.",
          "the Welcome footer, from the constant")
    welcome.close()
    window.shutdown(drain_ms=3000)
    window.close()

    print(f"\n{'ALL CHECKS PASSED' if failures == 0 else 'SOME CHECKS FAILED'} "
          f"({failures} failure{'' if failures == 1 else 's'})")
    raise SystemExit(0 if failures == 0 else 1)


if __name__ == "__main__":
    main()
