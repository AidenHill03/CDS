"""make_guide_screenshots.py -- regenerate the images in Help ▸ Guides.

Builds the window offscreen (the plain sandbox: Approximation is off for 1.0)
and saves one or two PNGs per guide into docs/guides/img/, named as the
guides' image links expect (app/test_guides.py checks every one exists).
Run it after a change to the UI the guides show:

    PYTHONPATH=cdx/build python tools/make_guide_screenshots.py

Never touches ~/.complexdynamics: HOME points at a temporary directory.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
for p in (REPO, REPO / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
os.environ["HOME"] = tempfile.mkdtemp()

OUT = REPO / "docs" / "guides" / "img"
WIDTH = 760   # the guides' text column; images are scaled to it


def main() -> None:
    from snapshot_ui import _prepare_qt_env, _settle
    _prepare_qt_env()
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtGui import QPainter
    from PySide6.QtWidgets import QApplication

    from app import theme
    from app.sandbox import SandboxWindow

    app = QApplication.instance() or QApplication(sys.argv)
    theme.apply(app)
    OUT.mkdir(parents=True, exist_ok=True)
    window = SandboxWindow()
    window.move(0, 0)
    window.resize(1389, 868)
    window.show()
    _settle(app, window)

    def save(name: str, pixmap) -> None:
        if pixmap.width() > WIDTH:
            pixmap = pixmap.scaledToWidth(WIDTH, Qt.TransformationMode.SmoothTransformation)
        pixmap.save(str(OUT / f"{name}.png"))
        print(f"  {name}.png  {pixmap.width()}x{pixmap.height()}")

    def window_with(popup):
        _settle(app, window)
        img = window.grab()
        if popup is not None:
            p = QPainter(img)
            p.drawPixmap(window.mapFromGlobal(popup.geometry().topLeft()), popup.grab())
            p.end()
        return img

    lib = window.library_panel

    # Planes and navigation: the whole window on the Mandelbrot family, a
    # chosen and an orbit seeded; then the command box with a query typed.
    lib.load_family("mandelbrot")
    window._apply_param_change(complex(-0.1226, 0.7449))
    window.image_view2.seed_orbit(complex(0.1, 0.1))
    window.image_view2.step_orbit(8)
    save("planes", window_with(None))
    window.image_view2.clear_orbit()
    window.command_box.open()
    window.command_box.field.setText("lyap")
    save("command-box", window_with(window.command_box))
    window.command_box.hide()

    # Equation and forms: the editor open under f(z), on McMullen's family
    # in partial fractions.
    lib.load_family("mcmullen2")
    window.edit_equation()
    window.equation_panel.set_form("partial")
    window.equation_panel.flush_preview()
    save("equation-editor", window_with(window.equation_popover))
    window.equation_panel.set_form("expression")
    window.equation_popover.hide()

    # View modes: Period on the parameter plane, Basins on the dynamical one.
    lib.load_family("mandelbrot")
    window._apply_param_change(complex(-0.1226, 0.7449))
    window.mode_combo.setCurrentText("parameter_period")
    window.mode_combo2.setCurrentText("basin")
    save("view-modes", window_with(None))

    # Points: a centre, its bond points and a Misiurewicz point on the
    # parameter plane, and the Orbit window.
    window.mode_combo.setCurrentText("parameter")
    window.mode_combo2.setCurrentText("julia")
    window._apply_param_change(complex(-0.1, 0.7))
    window.find_centre()
    window.wait_for_finder()
    window.mark_all_bifurcations()
    window.wait_for_finder()
    window.find_misiurewicz(2, 1, a=complex(-1.95, 0))
    window.wait_for_finder()
    window.image_view2.seed_orbit(complex(0.1, 0.1))
    window.image_view2.step_orbit(12)
    window.image_view2.orbit_overlay.set_expanded(True)
    window.orbit_window.open()
    window.orbit_window.move(window.mapToGlobal(QPoint(40, window.height() - 190)))
    save("points", window_with(window.orbit_window))
    window.orbit_window.hide()
    window.image_view2.orbit_overlay.set_expanded(False)
    window.image_view2.clear_orbit()
    window.clear_found()

    # Targets: Newton's method for z^3 - 1 with its family preset (the three
    # roots), in Single view; the editor in the Coloring window.
    from app.targets import family_preset
    lib.load_family("newton3")
    window._set_focused_pane(window.pane2)
    window.coupled_view_action.setChecked(False)
    window.mode_combo2.setCurrentText("targets")
    window.targets_panel.apply_preset(family_preset("newton3"))
    save("targets", window_with(None))
    window.coloring_window.open()
    _settle(app, window)
    save("targets-editor", window.coloring_window.grab())
    window.coloring_window.hide()
    window.coupled_view_action.setChecked(True)
    window.mode_combo2.setCurrentText("julia")

    # Lyapunov, L(a) and the bifurcation measure.
    lib.load_family("mandelbrot")
    window._set_focused_pane(window.pane)
    window.mode_combo.setCurrentText("parameter_lyapunov")
    window.mode_combo2.setCurrentText("lyapunov")
    save("lyapunov", window_with(None))
    window.mode_combo.setCurrentText("parameter_lyapunov_exponent")
    window.mode_combo2.setCurrentText("parameter_bifurcation")
    save("l-and-bifurcation", window_with(None))
    window.mode_combo.setCurrentText("parameter")
    window.mode_combo2.setCurrentText("julia")

    # Rendering and engine: the Rendering settings window.
    window.rendering_window.open()
    _settle(app, window)
    save("rendering-settings", window.rendering_window.grab())
    window.rendering_window.hide()

    # Library.
    window.library_window.open()
    _settle(app, window)
    save("library", window.library_window.grab())
    window.library_window.hide()

    # Export: the Export Image dialog on the parameter plane.
    from app.sandbox import ExportImageDialog
    window._set_focused_pane(window.pane)
    dialog = ExportImageDialog(window.session, window.pane, window)
    dialog.show()
    _settle(app, window)
    for _ in range(20):
        app.processEvents()
    save("export", dialog.grab())
    dialog.close()

    window.shutdown(drain_ms=3000)
    window.close()


if __name__ == "__main__":
    main()
