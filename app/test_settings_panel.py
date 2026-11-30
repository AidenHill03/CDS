"""test_settings_panel.py -- property-based checks for app/settings_panel.

Tests SettingsPanel STANDALONE, constructed with its own Session and a spy
`on_apply` callback, rather than through a real SandboxWindow -- this is
what keeps these tests from ever touching the real
~/.complexdynamics/settings.json (see app/test_sandbox.py's own note on the
same concern for its SandboxWindow-level tests): SettingsPanel itself never
imports app.settings' load_settings/save_settings at all, only the
generic FIELD_SPECS/validate_field/Settings/slow_render_warning helpers.

Run with:

    QT_QPA_PLATFORM=offscreen \\
    QT_QPA_PLATFORM_PLUGIN_PATH=$(python3 -c "import PySide6,os;print(os.path.join(os.path.dirname(PySide6.__file__),'Qt','plugins','platforms'))") \\
    PYTHONPATH=cdx/build python3 -m app.test_settings_panel

(from the repository root).
"""

from __future__ import annotations

from PySide6.QtWidgets import QApplication, QCheckBox, QComboBox, QDoubleSpinBox

from app.session import Session
from app.settings import FIELD_SPECS, Settings
from app.settings_panel import FIELD_GROUPS, SettingsPanel

failures = 0


def check(cond: bool, what: str) -> None:
    global failures
    print(f"  [{'PASS' if cond else 'FAIL'}] {what}")
    if not cond:
        failures += 1


def main() -> None:
    app = QApplication.instance() or QApplication([])

    print("=== app.settings_panel tests ===")

    # ---- FIELD_GROUPS covers every FIELD_SPECS entry exactly once -----------------
    # A field present in FIELD_SPECS but missing from every group is silently
    # unreachable in the UI -- exactly the bug that shipped Stage 3's own
    # greens_potential without a way to switch it in-app until this test was
    # added; a field listed twice would build the same widget in two groups,
    # with only the last one's Apply-time read ever winning.
    print("\nFIELD_GROUPS completeness:")
    grouped_fields = [name for names in FIELD_GROUPS.values() for name in names]
    check(set(grouped_fields) == set(FIELD_SPECS),
          "every FIELD_SPECS entry appears in exactly one FIELD_GROUPS group")
    check(len(grouped_fields) == len(set(grouped_fields)),
          "no field is listed in more than one group")

    # ---- initial widget values match session.settings -----------------------------
    print("\ninitial values:")
    session = Session(settings=Settings(resolution=500, max_iter=300, escape_radius=3.0,
                                        tol=1e-5, threads=2, cache_budget_bytes=64 * 1024 * 1024))
    applied: list[Settings] = []
    panel = SettingsPanel(session, applied.append)

    check(panel._widgets["resolution"].value() == 500, "resolution widget starts at session.settings")
    check(panel._widgets["max_iter"].value() == 300, "max_iter widget starts at session.settings")
    check(abs(panel._widgets["escape_radius"].value() - 3.0) < 1e-9,
          "escape_radius widget starts at session.settings")
    check(panel._widgets["threads"].value() == 2, "threads widget starts at session.settings")
    check(panel._widgets["cache_budget_bytes"].value() == 64,
          "cache budget widget shows MB, not raw bytes (64 MB, not 67108864)")

    # ---- Apply: all-valid -----------------------------------------------------------
    print("\napply (all valid):")
    panel._widgets["resolution"].setValue(600)
    panel._widgets["threads"].setValue(3)
    panel._apply()

    check(len(applied) == 1, "a valid Apply calls on_apply exactly once")
    check(applied[-1].resolution == 600 and applied[-1].threads == 3,
          "the Settings passed to on_apply reflects the edited widget values")
    check(panel.errors() == {}, "no error text after a valid Apply")

    # ---- Apply: an invalid field shows an inline error and applies nothing ---------
    print("\napply (one field invalid):")
    applied.clear()
    panel._widgets["resolution"].setValue(700)      # a valid change, on its own
    # QDoubleSpinBox's own range floor is the FieldSpec's `minimum` even
    # when that minimum is EXCLUSIVE (see _spinbox_for's comment) -- so
    # escape_radius=0.0 is a value the WIDGET happily accepts but
    # validate_field rejects (must be > 0, not >= 0), the one invalid
    # case genuinely reachable by driving the widgets themselves rather
    # than constructing a bad Settings directly.
    panel._widgets["escape_radius"].setValue(0.0)
    panel._apply()

    check(len(applied) == 0, "an invalid field means on_apply is NOT called at all")
    errors = panel.errors()
    check(list(errors) == ["escape_radius"] and "Escape radius" in errors["escape_radius"],
          "the error is shown inline, under the offending field only, naming it")
    check(panel._field_errors["escape_radius"].isVisibleTo(panel)
          and panel._widgets["escape_radius"].property("invalid") is True,
          "...as visible error text plus an error border (no tinted field)")
    check(panel._widgets["escape_radius"].value() == 0.0 and panel._widgets["resolution"].value() == 700,
          "what was typed stays put (a live form doesn't snap values back under the user)")
    panel._widgets["escape_radius"].setValue(3.0)
    panel._apply()
    check(len(applied) == 1 and applied[-1].resolution == 700 and panel.errors() == {}
          and not panel._widgets["escape_radius"].property("invalid"),
          "fixing the field clears its error and applies the pending changes together")
    applied.clear()
    panel._apply()
    check(applied == [], "applying with nothing changed does nothing (no needless re-render)")

    # ---- coloring fields: QComboBox for choices, generic apply round-trip ------------
    print("\ncoloring fields (choices widgets):")
    palette_widget = panel._widgets["color_palette"]
    scaling_widget = panel._widgets["color_scaling"]
    check(isinstance(palette_widget, QComboBox), "color_palette gets a QComboBox, not a spinbox")
    check(isinstance(scaling_widget, QComboBox), "color_scaling gets a QComboBox, not a spinbox")
    check([palette_widget.itemText(i) for i in range(palette_widget.count())]
          == list(FIELD_SPECS["color_palette"].choices),
          "the combo box's items match FIELD_SPECS' choices, in order")
    check(palette_widget.currentText() == session.settings.color_palette,
          "the combo box starts on session.settings' current palette")

    applied.clear()
    palette_widget.setCurrentText("viridis")
    scaling_widget.setCurrentText("histogram")
    panel._widgets["color_period"].setValue(15.0)
    panel._apply()
    check(len(applied) == 1, "changing only combo-box/period fields still triggers a valid Apply")
    check(applied[-1].color_palette == "viridis" and applied[-1].color_scaling == "histogram"
         and applied[-1].color_period == 15.0,
          "the applied Settings reflects the combo-box selections and the period spinbox")

    # ---- Green's function fields: QCheckBox for the bool field ------------------------
    print("\nGreen's function fields (checkbox widget):")
    contour_widget = panel._widgets["greens_contour"]
    check(isinstance(contour_widget, QCheckBox), "greens_contour gets a QCheckBox, not a spinbox")
    check(contour_widget.isChecked() == session.settings.greens_contour,
          "the checkbox starts on session.settings' current value (False)")

    applied.clear()
    contour_widget.setChecked(True)
    panel._widgets["greens_band_width"].setValue(3.0)
    panel._apply()
    check(len(applied) == 1, "changing only the checkbox/band-width fields still triggers a "
                             "valid Apply")
    check(applied[-1].greens_contour is True and applied[-1].greens_band_width == 3.0,
          "the applied Settings reflects the checkbox state and the band-width spinbox")

    # ---- Stage 3: greens_potential gets a QComboBox, round-trips through Apply --------
    print("\nStage 3 (greens_potential -- switchable in-app, per the milestone's own spec):")
    potential_widget = panel._widgets["greens_potential"]
    check(isinstance(potential_widget, QComboBox),
          "greens_potential gets a QComboBox, not a spinbox")
    check(potential_widget.currentText() == session.settings.greens_potential,
          "the combo box starts on session.settings' current value (pragmatic)")

    applied.clear()
    potential_widget.setCurrentText("conformal")
    panel._apply()
    check(len(applied) == 1, "changing only the potential combo box still triggers a valid Apply")
    check(applied[-1].greens_potential == "conformal",
          "the applied Settings reflects the combo-box selection")

    # ---- Stage 4: param_marker_step/rate get spinboxes, round-trip through Apply ------
    print("\nStage 4 (param_marker_step/rate -- tunable in-app, per the milestone's own spec):")
    step_widget = panel._widgets["param_marker_step"]
    rate_widget = panel._widgets["param_marker_rate"]
    check(isinstance(step_widget, QDoubleSpinBox) and isinstance(rate_widget, QDoubleSpinBox),
          "param_marker_step/rate both get QDoubleSpinBoxes, not combo boxes")
    check(abs(step_widget.value() - session.settings.param_marker_step) < 1e-9 and
         abs(rate_widget.value() - session.settings.param_marker_rate) < 1e-9,
          "both spinboxes start on session.settings' current values")

    applied.clear()
    step_widget.setValue(9.0)
    rate_widget.setValue(30.0)
    panel._apply()
    check(len(applied) == 1, "changing only the marker step/rate fields still triggers a valid Apply")
    check(applied[-1].param_marker_step == 9.0 and applied[-1].param_marker_rate == 30.0,
          "the applied Settings reflects both spinbox values")

    # ---- Clear Cache ------------------------------------------------------------------
    print("\nclear cache:")
    session.cache.put(("k",), __import__("numpy").zeros((4, 4)))
    check(session.cache.stats.entry_count == 1, "sanity: cache has one entry before clearing")
    panel._clear_cache()
    check(session.cache.stats.entry_count == 0, "Clear Cache empties the session's cache")

    # ---- cache readout label reflects live stats -----------------------------------
    print("\ncache readout:")
    session.cache.get(("nonexistent",))   # one miss
    panel._refresh_cache_readout()
    check("miss" in panel._cache_readout_label.text(), "the readout label mentions misses")
    check(str(session.cache.stats.misses) in panel._cache_readout_label.text(),
          "the readout label's miss count matches the cache's actual stats")

    # ---- slow-render hint updates as widgets change ---------------------------------
    print("\nslow-render hint:")
    panel._widgets["resolution"].setValue(FIELD_SPECS["resolution"].minimum)
    panel._widgets["max_iter"].setValue(10)
    panel._update_slow_render_hint()
    check(panel._slow_render_label.text() == "",
          "a small resolution/iteration combination shows no warning")

    panel._widgets["resolution"].setValue(FIELD_SPECS["resolution"].maximum)
    panel._widgets["max_iter"].setValue(FIELD_SPECS["max_iter"].maximum)
    panel._update_slow_render_hint()
    check(panel._slow_render_label.text() != "",
          "a large resolution/iteration combination shows a warning, live -- before Apply, "
          "not just after")

    # ---- live apply: debounced, exactly once per pause -------------------------------------
    print("\nlive apply (UI redesign):")
    from PySide6.QtTest import QTest
    from app.settings_panel import COLORING_GROUPS, RENDERING_GROUPS, SETTINGS_APPLY_DEBOUNCE_MS
    live_session = Session()
    live_applied: list[Settings] = []
    live = SettingsPanel(live_session, live_applied.append, groups=RENDERING_GROUPS)
    live._widgets["max_iter"].setValue(201)
    live._widgets["max_iter"].setValue(202)
    live._widgets["max_iter"].setValue(203)
    check(live_applied == [], "edits don't apply immediately")
    QTest.qWait(SETTINGS_APPLY_DEBOUNCE_MS + 150)
    check(len(live_applied) == 1 and live_applied[0].max_iter == 203,
          "three quick edits apply once, after the pause, with the last value")
    check(set(live._widgets) == {f for fs in RENDERING_GROUPS.values() for f in fs}
          and "color_palette" not in live._widgets,
          "the Rendering tab holds only its own groups")
    coloring = SettingsPanel(live_session, live_applied.append, groups=COLORING_GROUPS)
    live_session.apply_settings(live_applied[0])
    live_applied.clear()
    coloring._widgets["color_palette"].setCurrentText("viridis")
    coloring._apply()
    check(len(live_applied) == 1 and live_applied[0].max_iter == 203
          and live_applied[0].color_palette == "viridis",
          "a Coloring change keeps the Rendering values already applied (merged, not reverted)")
    check(set(RENDERING_GROUPS) == {"Rendering", "Parameter plane", "Lyapunov", "L(a) and bifurcation",
                                   "Navigation", "Cache"}
          and set(COLORING_GROUPS) == {"Coloring", "Green's function", "Lyapunov colours"},
          "Rendering: rendering/parameter plane/Lyapunov/navigation/cache; "
          "Coloring: coloring/Green's/Lyapunov colours")

    print(f"\n{'ALL CHECKS PASSED' if failures == 0 else 'SOME CHECKS FAILED'} "
          f"({failures} failure{'' if failures == 1 else 's'})")
    raise SystemExit(0 if failures == 0 else 1)


if __name__ == "__main__":
    main()
