"""test_command_box.py -- the ⌘K / Ctrl+K command box (app/command_box.py).

Properties: the fuzzy matcher's contract (in-order subsequence, word starts
and runs rank higher), every enabled menu command is a candidate under its
menu path, and Enter runs a command, loads a Library family, or applies a
formula -- the same effect as the menu item, the Library row, or Return in
the equation editor. Esc closes without running anything.

    QT_QPA_PLATFORM=offscreen PYTHONPATH=cdx/build python -m app.test_command_box
"""

from __future__ import annotations

import os
import sys
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["HOME"] = tempfile.mkdtemp()   # never touch ~/.complexdynamics

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

failures = 0


def check(condition: bool, message: str) -> None:
    global failures
    print(f"  [{'PASS' if condition else 'FAIL'}] {message}")
    if not condition:
        failures += 1


def main() -> None:
    app = QApplication.instance() or QApplication(sys.argv)
    from app import command_box, controls, theme
    from app import sandbox as sandbox_module
    from app.settings import Settings
    theme.apply(app)

    print("fuzzy matching:")
    f = command_box.fuzzy_score
    check(f("sv", "Single view") is not None and f("vs", "Single view") is None,
          "the typed characters must appear in order")
    check(f("SINGLE", "single view") is not None, "case-insensitive")
    check(f("sv", "Single view") > f("sv", "Save Experiment"),
          "word starts rank higher (sv: Single view over Save Experiment)")
    check(f("gree", "Green's") > f("gree", "Get rid of edge"), "a contiguous run ranks higher")
    check(command_box.looks_like_formula("z^2+c") and command_box.looks_like_formula("2(a-1)")
          and not command_box.looks_like_formula("single view"),
          "formulas are told from names by z, an operator, a digit or a bracket")

    sandbox_module.load_settings = lambda: Settings()
    sandbox_module.save_settings = lambda s: None
    window = sandbox_module.SandboxWindow()
    window.show()
    app.processEvents()
    box = window.command_box

    print("\nopening:")
    check(window.command_box_action in window.edit_menu.actions()
          and window.command_box_action.shortcut().toString() == "Ctrl+K"
          and controls.entry("app.command_box").binding.sequences == ("Ctrl+K",),
          "Edit ▸ Command… is ⌘K / Ctrl+K, from the controls registry")
    window.command_box_action.trigger()
    app.processEvents()
    check(box.isVisible() and box.field.text() == "",
          "it opens with an empty field, focused")
    labels = [c.label for c in box._commands]
    check("View ▸ Single view" in labels and "Points ▸ Find centre" in labels
          and "View ▸ Parameter plane ▸ Green's" in labels
          and not any(label.startswith("Edit ▸ Command") for label in labels),
          f"every menu command is a candidate under its menu path ({len(labels)}), not itself")
    check(not any(label.endswith("▸ Escape & potential") for label in labels),
          "the View menu's group headers are not commands")
    import gc
    import shiboken6
    gc.collect()
    check(all(shiboken6.isValid(m) for m in (window.points_menu, window.parameter_mode_menu,
                                             window.layers_menu, window.engine_menu)),
          "reading the menus leaves them alive (no QAction.menu() ownership transfer)")

    print("\nrunning:")
    QTest.keyClicks(box.field, "single vi")
    check(box.results.currentItem() is not None
          and box.results.currentItem().text().startswith("View ▸ Single view"),
          "'single vi' highlights View ▸ Single view")
    QTest.keyClick(box.field, Qt.Key.Key_Return)
    app.processEvents()
    check(not box.isVisible() and window.single_view_action.isChecked(),
          "Enter runs it (Single view is on) and closes the box")
    window.coupled_view_action.setChecked(True)

    box.open()
    QTest.keyClicks(box.field, "mcmullen3")
    QTest.keyClick(box.field, Qt.Key.Key_Return)
    app.processEvents()
    check(window.session.map.name == "mcmullen3",
          "a Library family by name loads it (its name first, though 'mcmullen3' also parses)")

    box.open()
    QTest.keyClicks(box.field, "cz^3 + 1")
    check(box._shown and box._shown[0].kind == "formula", "a formula is offered first")
    QTest.keyClick(box.field, Qt.Key.Key_Return)
    app.processEvents()
    z, c = 0.3 + 0.2j, -0.5 + 0.1j
    check(window.session.map.to_formula() == "cz^3 + 1"
          and abs(window.session.map.eval(z, c) - (c * z ** 3 + 1)) < 1e-12,
          "Enter applies it as the editor's Return would (implicit multiplication: c*z^3 + 1)")

    box.open()
    QTest.keyClicks(box.field, "lyap")
    QTest.keyClick(box.field, Qt.Key.Key_Down)
    second = box._shown[1].label
    QTest.keyClick(box.field, Qt.Key.Key_Return)
    app.processEvents()
    mode = "lyapunov" if "Dynamical" in second else "parameter_lyapunov"
    check(any(p.render_mode == mode for p in window.panes),
          f"Down moves the highlight; Enter runs that one ({second})")

    box.open()
    before = window.session.map.serialize()
    QTest.keyClicks(box.field, "z^2 +")
    check(not box._shown and "formula" in box.message.text(),
          f"nothing matches and it is not a formula: the box says why ({box.message.text()!r})")
    QTest.keyClick(box.field, Qt.Key.Key_Return)
    QTest.keyClick(box.field, Qt.Key.Key_Escape)
    app.processEvents()
    check(not box.isVisible() and window.session.map.serialize() == before,
          "Esc closes it; nothing ran")

    window.shutdown(drain_ms=3000)
    window.close()
    print(f"\n{'ALL CHECKS PASSED' if failures == 0 else 'SOME CHECKS FAILED'} "
          f"({failures} failure{'' if failures == 1 else 's'})")
    raise SystemExit(0 if failures == 0 else 1)


if __name__ == "__main__":
    main()
