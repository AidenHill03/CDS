"""feedback.py -- Help ▸ Send Feedback…

A small dialog with the report prefilled -- app version, OS and
architecture, the engine chosen and the one that ran, the GPU renderer,
the formula and the value of a -- in an editable box, and two ways to send
it, both of which only OPEN something for the user to finish: nothing is
sent from the app.

  - Report a bug on GitHub: the repository's bug form
    (.github/ISSUE_TEMPLATE/bug.yml) in the browser. Issue forms ignore a
    `body=` parameter; each field is prefilled by its own id instead
    (version, os, details), so the report goes in `details`.
  - Email: a mailto: link to FEEDBACK_EMAIL with the same text.

Both links stay under MAX_URL_BYTES (browsers and mail clients cut long
URLs): a long formula is trimmed first, then the text itself.

FEEDBACK_EMAIL is the one place the address lives (the Welcome footer and
the guides' $FEEDBACK_EMAIL read it too).
"""

from __future__ import annotations

import platform
import sys
from dataclasses import dataclass
from urllib.parse import quote, urlencode

FEEDBACK_EMAIL = "aidenh823@outlook.com"
ISSUES_NEW_URL = "https://github.com/AidenHill03/CDS/issues/new"
BUG_TEMPLATE = "bug.yml"
MAX_URL_BYTES = 6000
MAX_FORMULA_CHARS = 400   # a formula longer than this is trimmed in the report
TRIM_MARK = " … [trimmed]"


@dataclass(frozen=True)
class Report:
    version: str
    os: str              # "macOS 14.6 (arm64)"
    engine: str          # "Auto" (the setting)
    engine_ran: str      # what rendered the last image ("GPU float32 → float64 recompute")
    gpu: str             # the GL renderer string, or why there is none
    formula: str
    a: str

    def text(self, max_formula: int = MAX_FORMULA_CHARS) -> str:
        formula = self.formula
        if len(formula) > max_formula:
            formula = formula[:max_formula] + f"{TRIM_MARK} ({len(self.formula)} characters)"
        return "\n".join([
            f"Version: {self.version}",
            f"OS: {self.os}",
            f"Engine: {self.engine}" + (f" (ran: {self.engine_ran})" if self.engine_ran else ""),
            f"GPU: {self.gpu}",
            f"Formula: f(z) = {formula}",
            f"a = {self.a}",
            "",
            "What happened, and what did you expect?",
            "",
        ])


def _macos_version() -> str:
    """The real macOS version. A Python built against an old SDK is told
    10.16 (platform.mac_ver(), and the system plist it reads is the compat
    copy); sw_vers, its own binary, is not."""
    import subprocess
    try:
        out = subprocess.run(["sw_vers", "-productVersion"], capture_output=True, text=True,
                             timeout=2).stdout.strip()
        if out:
            return out
    except (OSError, subprocess.SubprocessError):
        pass
    return platform.mac_ver()[0] or platform.release()


def _rosetta() -> bool:
    """True for an x86-64 process translated by Rosetta on Apple Silicon."""
    try:
        import subprocess
        out = subprocess.run(["sysctl", "-n", "sysctl.proc_translated"], capture_output=True,
                             text=True, timeout=2).stdout.strip()
        return out == "1"
    except (OSError, subprocess.SubprocessError):
        return False


def os_text() -> str:
    """'macOS 14.6 (arm64)', 'macOS 14.6 (x86_64, Rosetta)', 'Windows 11 (AMD64)',
    'Linux 6.8 (x86_64)'."""
    machine = platform.machine() or "unknown"
    if sys.platform == "darwin":
        name = f"macOS {_macos_version()}"
        if _rosetta():
            machine += ", Rosetta"
    elif sys.platform.startswith("win"):
        name = f"Windows {platform.release()} ({platform.version()})"
    else:
        name = f"{platform.system()} {platform.release()}"
    return f"{name} ({machine})"


def window_report(window) -> Report:
    """The report for a SandboxWindow as it is now."""
    from app.version import VERSION
    from app.complex_field import format_complex_literal
    gpu_engine = getattr(window, "gpu_engine", None)
    if gpu_engine is None:
        gpu = "no GPU engine"
    else:
        info = gpu_engine.info
        gpu = info.renderer or (f"none ({info.reason})" if info.reason else "not started")
    session = window.session
    return Report(version=VERSION, os=os_text(), engine=str(session.settings.engine),
                  engine_ran=window.engine_status() or "", gpu=gpu,
                  formula=session.map.to_formula(), a=format_complex_literal(session.param))


def _fit(build, text: str) -> str:
    """build(text) -> URL, with `text` cut from the end until the URL fits."""
    url = build(text)
    while len(url.encode("utf-8")) > MAX_URL_BYTES and text:
        over = len(url.encode("utf-8")) - MAX_URL_BYTES
        text = text[:max(0, len(text) - max(16, over // 3))]
        url = build(text + TRIM_MARK if text else "")
    return url


def github_url(text: str, version: str = "", os_name: str = "") -> str:
    """The bug form, its fields prefilled (under MAX_URL_BYTES)."""
    def build(details: str) -> str:
        return f"{ISSUES_NEW_URL}?" + urlencode(
            {"template": BUG_TEMPLATE, "version": version, "os": os_name, "details": details},
            quote_via=quote)
    return _fit(build, text)


def mailto_url(text: str, subject: str = "Project Phoenix feedback") -> str:
    """mailto:FEEDBACK_EMAIL with the subject and body (under MAX_URL_BYTES)."""
    def build(body: str) -> str:
        return (f"mailto:{FEEDBACK_EMAIL}?subject={quote(subject, safe='')}"
                f"&body={quote(body, safe='')}")
    return _fit(build, text)


def footer_text() -> str:
    """The Welcome window's last line."""
    return f"Found a bug or have an idea? Help ▸ Send Feedback, or email {FEEDBACK_EMAIL}."
