"""test_targets.py -- the Targets mode in the app: settings, presets,
colouring, the render-cache split between compute and display, recolouring
without a render, and sessions.

Run from the repository root (offscreen is fine):
    QT_QPA_PLATFORM=offscreen PYTHONPATH=cdx/build python -m app.test_targets
"""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

import numpy as np
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

import cdx
import app.sandbox as sandbox_module
import app.session as session_module
import app.settings as settings_module
from app.render_cache import RenderCache
from app.session import Session, render_map
from app.settings import Settings
from app.targets import (TargetRow, TargetsConfig, attractors_preset, color_targets,
                         describe_pixel, family_preset, legacy_preset)

failures = 0


def check(cond: bool, what: str) -> None:
    global failures
    print(f"  [{'PASS' if cond else 'FAIL'}] {what}")
    if not cond:
        failures += 1


def settle(app: QApplication, window, seconds: float = 20.0) -> None:
    """Pumps events until no pane has a pending render (or `seconds` pass)."""
    end = time.time() + seconds
    while time.time() < end:
        app.processEvents()
        if not any(p.pending_tasks for p in window.panes):
            break
        time.sleep(0.01)
    app.processEvents()


def main() -> None:
    global failures
    app = QApplication.instance() or QApplication([])
    # As app/test_sandbox.py: never touch ~/.complexdynamics.
    sandbox_module.load_settings = lambda: Settings()
    sandbox_module.save_settings = lambda settings: None
    fake_library = tempfile.mktemp(suffix="-library.txt")
    sandbox_module.library_path = lambda: fake_library
    fake_config = Path(tempfile.mkdtemp(suffix="-config"))
    settings_module.config_dir = lambda: fake_config

    print("=== app Targets mode ===")

    print("\nSettings:")
    legacy = legacy_preset()
    check([r.value for r in legacy.rows] == ["1", "∞"] and legacy.seed == "0"
          and legacy.other_color == legacy.undecided_color == "#000000" and legacy.shading == "flat",
          "legacy preset: seed 0, targets 1 (white) and ∞ (blue), other/undecided black, flat")
    check(TargetsConfig.from_dict(legacy.to_dict()) == legacy, "to_dict / from_dict round-trips")
    bad = legacy.copy()
    bad.rows.append(TargetRow("a+", "#ff0000"))
    bad.seed = "z^2"
    errs = bad.errors()
    check("row2" in errs and "seed" in errs, "a bad target and a seed using z are both reported")
    check(legacy.engine_targets() == [("1", "converges"), ("inf", "converges")],
          "∞ reaches the engine as 'inf'")
    recolored = legacy.copy()
    recolored.rows[0].color = "#ff0000"
    recolored.rows[0].label = "one"
    recolored.shading = "speed"
    recolored.other_color = "#00ff00"
    check(recolored.compute_key("parameter") == legacy.compute_key("parameter"),
          "colours, labels and shading are not in the compute key")
    moved = legacy.copy()
    moved.rows[0].match = "lands"
    check(moved.compute_key("parameter") != legacy.compute_key("parameter"),
          "a match rule is in the compute key")
    seeded = legacy.copy()
    seeded.seed = "a"
    check(seeded.compute_key("dynamical") == legacy.compute_key("dynamical")
          and seeded.compute_key("parameter") != legacy.compute_key("parameter"),
          "the seed is a parameter-plane-only setting")

    print("\nColouring:")
    labels = np.array([[0.0, 1.0, -1.0, -2.0]])
    smooth = np.array([[1.0, 50.0, 3.0, 0.0]])
    rgb = color_targets(labels, smooth, legacy, 200)
    check(tuple(rgb[0, 0]) == (255, 255, 255) and tuple(rgb[0, 1]) == (0x2f, 0x6f, 0xe0)
          and tuple(rgb[0, 2]) == (0, 0, 0) and tuple(rgb[0, 3]) == (0, 0, 0),
          "flat: each target's own colour; other and undecided black")
    split = legacy.copy()
    split.other_color, split.undecided_color = "#ff0000", "#00ff00"
    rgb = color_targets(labels, smooth, split, 200)
    check(tuple(rgb[0, 2]) == (255, 0, 0) and tuple(rgb[0, 3]) == (0, 255, 0),
          "other and undecided are separate colours")
    shaded = legacy.copy()
    shaded.shading = "speed"
    rgb = color_targets(np.array([[0.0, 0.0]]), np.array([[1.0, 150.0]]), shaded, 200)
    check(rgb[0, 0, 0] > rgb[0, 1, 0] > 0.15 * 255 - 1,
          "by speed: slower is darker, never below the 15 % floor")
    check(describe_pixel(0, 1, legacy) == "→ 1" and describe_pixel(1, 1, legacy) == "→ ∞"
          and describe_pixel(-1, 2, legacy) == "other: 2-cycle"
          and describe_pixel(-2, 0, legacy) == "undecided",
          "readout: '→ 1', '→ ∞', 'other: 2-cycle', 'undecided'")

    print("\nPresets:")
    m = cdx.RationalMap.mandelbrot()
    att = attractors_preset(m, complex(-1, 0))
    values = [r.value for r in att.rows]
    check("∞" in values and len(att.rows) == 2,
          "Attractors at a = -1 (basilica): ∞ and the 2-cycle, one row each")
    cycle_row = next(r for r in att.rows if r.value != "∞")
    check("2-cycle" in cycle_row.label and cycle_row.warning,
          "the 2-cycle's point moves with a: the row carries the warning")
    check(not next(r for r in att.rows if r.value == "∞").warning, "∞ does not move: no warning")
    check(len({r.color for r in att.rows}) == len(att.rows), "rows get distinct colours")
    newton = family_preset("newton3")
    check(newton is not None and len(newton.rows) == 3, "newton3's family preset: its three roots")
    check(family_preset("mandelbrot") is None, "a family without one has no family preset")

    print("\nrender_map and the cache:")
    cache = RenderCache(1 << 28)
    vp = cdx.Viewport(complex(-0.5, 0), 1.5, 48)
    rs = cdx.RenderSettings(200, 2.0, 1e-6, 0)
    before = session_module.RENDER_COMPUTE_COUNT
    p1 = render_map(m, 0j, vp, rs, "parameter_targets", cache=cache, targets=legacy)
    p2 = render_map(m, 0j, vp, rs, "parameter_targets", cache=cache, targets=recolored)
    check(session_module.RENDER_COMPUTE_COUNT == before + 1 and p2 is p1,
          "a colour-only change is a cache hit (one computation for both)")
    render_map(m, 0j, vp, rs, "parameter_targets", cache=cache, targets=moved)
    check(session_module.RENDER_COMPUTE_COUNT == before + 2, "a match change renders again")
    dup = legacy.copy()
    dup.rows = [TargetRow("∞", "#ffffff"), TargetRow("inf", "#000000")]
    pd = render_map(m, 0j, vp, rs, "parameter_targets", cache=cache, targets=dup)
    check(pd.conflicts == int((pd[0] == 0).sum()) > 0,
          "the payload carries the conflict count (a duplicated ∞ row)")
    pj = render_map(m, complex(-1, 0), vp, rs, "targets", cache=cache, targets=legacy)
    check(pj.shape == (3, 48, 48) and set(np.unique(pj[0])) <= {1.0, -1.0, -2.0},
          "dynamical Targets: stacked (labels, smooth, period)")

    print("\nSessions:")
    s = Session()
    s.targets = attractors_preset(m, complex(-1, 0))
    s.targets.shading = "speed"
    data = s.snapshot_to_dict([(cdx.Viewport(0j, 1.5, 64), "parameter_targets"),
                               (cdx.Viewport(0j, 2.0, 64), "targets")], 0, True)
    restored = Session()
    panes, *_rest = restored.restore_from_snapshot(json.loads(json.dumps(data)))
    check([mode for _vp, mode in panes] == ["parameter_targets", "targets"]
          and restored.targets == s.targets,
          "a session saved in Targets mode reloads identically (modes and settings)")
    old = dict(data)
    del old["targets"]
    restored2 = Session()
    restored2.restore_from_snapshot(json.loads(json.dumps(old)))
    check(restored2.targets == legacy_preset(), "a session without Targets settings gets the legacy preset")

    print("\nWindow: recolouring never renders:")
    window = sandbox_module.SandboxWindow(
        layout_settings=QSettings(str(fake_config / "layout.ini"), QSettings.Format.IniFormat))
    window.resize(1440, 900)
    window.show()
    settle(app, window)
    pane = next(p for p in window.panes if p.render_mode in sandbox_module.PARAMETER_PLANE_MODES)
    window._set_focused_pane(pane)
    window._on_mode_changed(pane, "parameter_targets")
    settle(app, window)
    check(window.targets_panel.isVisibleTo(window.coloring_panel)
          and not window.coloring_panel._columns.isVisibleTo(window.coloring_panel),
          "the Coloring tab shows the Targets editor while the focused pane is in Targets mode")
    check(window.targets_panel.seed_row.isVisibleTo(window.targets_panel),
          "the seed field shows on the parameter plane")
    view = pane.image_view
    escaped_px = np.argwhere(view._buffer_payload[0] == 1)   # → ∞ (row 1 of the legacy preset)
    check(len(escaped_px) > 0, "the legacy preset sends the Mandelbrot exterior to ∞")
    starts, computes = window.render_start_count, session_module.RENDER_COMPUTE_COUNT
    blue_before = view._pixmap.toImage().pixelColor(0, 0)
    window.targets_panel._set_row_color(1, "#ff8000")
    app.processEvents()
    check(window.render_start_count == starts and session_module.RENDER_COMPUTE_COUNT == computes,
          "a target colour change starts no render (render counter unchanged)")
    after = view._pixmap.toImage().pixelColor(0, 0)
    check(blue_before.name() == "#2f6fe0" and after.name() == "#ff8000",
          "…but the image is recoloured (corner pixel blue → orange)")
    window.targets_panel.shading.setCurrentIndex(window.targets_panel.shading.findData("speed"))
    app.processEvents()
    check(window.render_start_count == starts, "a shading change starts no render either")
    window.targets_panel.table.cellWidget(0, 0).setText("-1")
    window.targets_panel.apply_pending()
    check(window.render_start_count == starts + 1, "editing a target's value does render")
    settle(app, window)
    other = next(p for p in window.panes if p is not pane)
    window._set_focused_pane(other)
    window._on_mode_changed(other, "targets")
    settle(app, window)
    check(window.targets_panel.isVisibleTo(window.coloring_panel)
          and not window.targets_panel.seed_row.isVisibleTo(window.targets_panel),
          "dynamical Targets: the editor shows without the seed field")
    window._on_mode_changed(other, "julia")
    check(not window.targets_panel.isVisibleTo(window.coloring_panel),
          "leaving Targets mode brings back the ordinary Coloring fields")
    window.close()

    print(f"\n{'ALL CHECKS PASSED' if failures == 0 else 'SOME CHECKS FAILED'} "
          f"({failures} failure{'' if failures == 1 else 's'})")
    raise SystemExit(0 if failures == 0 else 1)


if __name__ == "__main__":
    main()
