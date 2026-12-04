"""test_guides.py -- Help ▸ Guides and the Welcome window.

Properties, not golden text: every page renders with every placeholder
filled from the code, every image and cross-link resolves, each Help ▸
Guides entry opens its own page, the pages state the engine contract the
way app/gpu/routing.py defines it, and "Don't show again" round-trips.

    QT_QPA_PLATFORM=offscreen PYTHONPATH=cdx/build python -m app.test_guides
"""

from __future__ import annotations

import os
import re
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["HOME"] = tempfile.mkdtemp()   # never touch ~/.complexdynamics

from PySide6.QtCore import QSettings, Qt, QUrl  # noqa: E402
from PySide6.QtGui import QTextDocument  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

failures = 0


def check(condition: bool, message: str) -> None:
    global failures
    print(f"  [{'PASS' if condition else 'FAIL'}] {message}")
    if not condition:
        failures += 1


def main() -> None:
    app = QApplication.instance() or QApplication(sys.argv)
    from app import controls, guides, theme
    from app import sandbox as sandbox_module
    from app.settings import Settings
    theme.apply(app)

    print("guide pages:")
    check([k for k, _, _ in guides.GUIDES]
          == ["planes", "formula", "modes", "points", "targets", "lyapunov", "rendering",
              "library", "export"],
          "one page per feature: Planes and navigation, Formula editor and forms, View modes, "
          "Points, Targets, Lyapunov/L(a)/bifurcation, Rendering engine, Library, Export")
    check(guides.GUIDES_DIR == Path(guides.__file__).resolve().parent.parent / "docs" / "guides",
          "the pages are docs/guides/*.md in the repository")
    texts = {}
    for key, title, file in guides.GUIDES + [("welcome", "Welcome", "welcome.md")]:
        path = guides.GUIDES_DIR / file
        try:
            md = (guides.welcome_markdown() if key == "welcome" else guides.page_markdown(key))
            ok = True
        except (KeyError, ValueError) as exc:
            md, ok = "", False
            print(f"      {file}: {exc!r}")
        check(path.is_file() and ok and "$" not in md,
              f"{file}: renders, every $PLACEHOLDER filled from the code")
        if key != "welcome":
            check(md.lstrip().startswith(f"# {title}\n"), f"{file}: its heading is '{title}'")
            imgs = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", md)
            check(imgs and all((guides.GUIDES_DIR / src).is_file() for src in imgs),
                  f"{file}: has screenshots, and every one exists ({', '.join(imgs)})")
        links = re.findall(r"\]\(guide:([a-z]+)\)", md)
        check(all(link in guides.GUIDE_TITLES for link in links),
              f"{file}: every cross-link names a guide")
        doc = QTextDocument()
        doc.setMarkdown(md)
        texts[key] = doc.toPlainText()
        check("<sub>" not in texts[key] and "<sup>" not in texts[key] and "**" not in texts[key],
              f"{file}: Qt renders its markup (no raw tags or ** in the text)")

    stale = ("Add pole", "Add zero", "Map ▸ Library", "View ▸ Facts", "Find bifurcation point",
             "Find Misiurewicz point", "Show found ")
    check(not any(s in t for t in texts.values() for s in stale if s != "Show found ")
          and all("Show found " not in t or "Show found points" in t for t in texts.values()),
          "no page names a control 1.0 moved or removed (Add pole/zero, Map ▸ Library, "
          "View ▸ Facts, the old Find labels)")
    check("implicit multiplication" in texts["formula"] and "common factor" in texts["formula"].lower(),
          "Formula covers implicit multiplication and common-factor reduction")
    check(all(f"{m}." in texts["modes"] for m in ("Escape", "Green's", "Period", "Cycles", "Basins")),
          "View modes has a paragraph per mode")
    check("Click the bar" in texts["points"] and "Run N" in texts["points"],
          "Points describes the orbit bar on the dynamical plane")
    check(all(w in texts["welcome"] for w in ("parameter plane", "dynamical plane", "Shift-drag",
                                                 "command box", "Help ▸ Guides")),
          "Welcome covers the two planes, pan/zoom/box zoom, the command box and the guides")

    from app import detection, lyapunov, settings, targets
    check(f"q ≤ {detection.MARK_ALL_MAX_Q}" in texts["points"]
          and str(detection.PREIMAGE_MAX_POINTS) in texts["points"],
          "Points quotes the code's own limits (mark-all q, pre-image point cap)")
    check(f"{lyapunov.BIFURCATION_DECADES:g} decades" in texts["lyapunov"]
          and f"B = {settings.DEFAULT_LYAPUNOV_BURN_IN}" in texts["lyapunov"]
          and f"N = {settings.DEFAULT_LYAPUNOV_N}" in texts["lyapunov"],
          "Lyapunov quotes the code's defaults (burn-in, N, the log scale's decades)")
    check("log d + Σ G(c" in texts["lyapunov"] and "(2/d) log|Res F|" in texts["lyapunov"]
          and "(1/2π) ΔL" in texts["lyapunov"] and "(1/p) log|λ|" in texts["lyapunov"],
          "L(a) for a polynomial, DeMarco's formula, μ_bif = (1/2π)ΔL and the exact cycle value "
          "χ = (1/p) log|λ| are stated as the code computes them")
    tip = sandbox_module.strategy_header_text("parameter_lyapunov_exponent", "slowest", 0,
                                              "max", True)[1]
    check("(2/d) log|Res F|" in tip and "infinity included" in tip,
          "...matching the L(a) header tooltip's DeMarco formula")
    check("Auto (the default) is display-exact" in texts["rendering"]
          and "CPU is the bit-exact reference" in texts["rendering"]
          and "within 10−4" in texts["rendering"],
          "Rendering: Auto is display-exact; Engine = CPU is the bit-exact reference; values "
          "within 1e-4 relative (app/gpu/routing.py)")
    from app.gpu import routing
    check("DISPLAY-EXACT" in routing.__doc__ and "1e-4" in routing.__doc__
          and "bit-for-bit" in routing.__doc__,
          "...which is what routing.py's own contract says")
    check(str(targets.DEFAULT_TOLERANCE).replace("-0", "-").replace("-", "−") in texts["targets"],
          "Targets quotes the default chordal tolerance")
    check(all(name in texts["library"] for name in sandbox_module.PRESET_FAMILY_NAMES),
          "Library lists every preset family")
    check(controls.binding_label(controls.entry("app.edit_equation").binding) in texts["formula"]
          and controls.binding_label(controls.entry("plot.parameter_mode").binding) in texts["modes"]
          and controls.binding_label(controls.entry("plot.reset_view").binding) in texts["welcome"],
          "shortcuts are written from the registry, for this platform")

    print("\nHelp ▸ Guides in the window:")
    sandbox_module.load_settings = lambda: Settings()
    sandbox_module.save_settings = lambda s: None
    window = sandbox_module.SandboxWindow()
    window.show()
    app.processEvents()
    check([a.text() for a in window.help_menu.actions() if a.text()][:2] == ["Welcome", "Guides"]
          and [a.text() for a in window.guides_menu.actions()]
          == [t.replace("&", "&&") for _, t, _ in guides.GUIDES],
          "Help ▸ Welcome, then Help ▸ Guides ▸ one entry per page")
    for key, title, _ in guides.GUIDES:
        window.guides_window.hide()
        window.guide_actions[key].trigger()
        app.processEvents()
        browser = window.guides_panel.browser
        img = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", guides.page_markdown(key))[0]
        loaded = browser.document().resource(QTextDocument.ResourceType.ImageResource, QUrl(img))
        check(window.guides_window.isVisible() and not window.guides_window.isModal()
              and window.guides_panel.current_topic() == key
              and window.guides_panel.topics.currentItem().text() == title
              and loaded is not None and not loaded.isNull(),
              f"Help ▸ Guides ▸ {title}: opens its page, with its screenshot loaded")
    browser.anchorClicked.emit(QUrl("guide:library"))
    check(window.guides_panel.current_topic() == "library", "a guide: link opens that guide")
    window.guides_window.hide()

    print("\nWelcome:")
    from app.welcome import WELCOME_KEY, WelcomeDialog, should_show_welcome, tour_text
    check(not should_show_welcome(None) and not window.maybe_show_welcome()
          and window.welcome_dialog is None,
          "a window without layout settings (tests, tools) never shows Welcome on its own")
    ini = os.path.join(tempfile.mkdtemp(), "layout.ini")
    store = QSettings(ini, QSettings.Format.IniFormat)
    check(should_show_welcome(store), "a fresh install shows it")
    first = sandbox_module.SandboxWindow(layout_settings=store)
    first.show()
    check(first.maybe_show_welcome() and first.welcome_dialog.isVisible()
          and not first.welcome_dialog.isModal()
          and first.welcome_dialog.windowTitle() == "Welcome to Project Phoenix",
          "on startup: 'Welcome to Project Phoenix', non-modal")
    check("Points" in tour_text() and controls.binding_label(controls.entry("app.facts").binding)
          in first.welcome_dialog.tour.text()
          and first.welcome_dialog.tour.textFormat() == Qt.TextFormat.MarkdownText,
          "the tour names the menus, with this platform's shortcuts")
    first.welcome_dialog.guides_button.click()
    check(first.guides_window.isVisible(), "Guides… opens Help ▸ Guides")
    first.welcome_dialog.dont_show.setChecked(True)
    first.close()
    store.sync()
    again = QSettings(ini, QSettings.Format.IniFormat)
    check(str(again.value(WELCOME_KEY)).lower() == "true" and not should_show_welcome(again),
          "'Don't show again' is stored in settings")
    second = sandbox_module.SandboxWindow(layout_settings=again)
    check(not second.maybe_show_welcome(), "...and the next start skips it")
    second.welcome_action.trigger()
    check(second.welcome_dialog.isVisible() and second.welcome_dialog.dont_show.isChecked(),
          "Help ▸ Welcome reopens it (the box still ticked)")
    second.welcome_dialog.dont_show.setChecked(False)
    check(should_show_welcome(QSettings(ini, QSettings.Format.IniFormat)),
          "unticking it brings it back on startup")
    second.close()
    window.close()
    check(isinstance(WelcomeDialog(None), WelcomeDialog), "the dialog builds without settings")

    print(f"\n{'ALL CHECKS PASSED' if failures == 0 else 'SOME CHECKS FAILED'} "
          f"({failures} failure{'' if failures == 1 else 's'})")
    raise SystemExit(0 if failures == 0 else 1)


if __name__ == "__main__":
    main()
