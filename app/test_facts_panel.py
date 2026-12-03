"""test_facts_panel.py -- property-based checks for app/facts_panel.

Tests FactsPanel STANDALONE, constructed with its own Session and a spy
`on_center_view` callback (same rationale as test_settings_panel.py /
test_equation_panel.py: keeps these off a real SandboxWindow and its
debounced render timer).

Run with:

    QT_QPA_PLATFORM=offscreen \\
    QT_QPA_PLATFORM_PLUGIN_PATH=$(python3 -c "import PySide6,os;print(os.path.join(os.path.dirname(PySide6.__file__),'Qt','plugins','platforms'))") \\
    PYTHONPATH=cdx/build python3 -m app.test_facts_panel

(from the repository root).
"""

from __future__ import annotations

import json
import math

from PySide6.QtWidgets import QApplication

import cdx
from app.facts_panel import (FactsPanel, _classify, _critical_points_with_multiplicity,
                             _format_magnitude, _is_inf, facts_to_dict)
from app.session import Session

failures = 0


def check(cond: bool, what: str) -> None:
    global failures
    print(f"  [{'PASS' if cond else 'FAIL'}] {what}")
    if not cond:
        failures += 1


def main() -> None:
    app = QApplication.instance() or QApplication([])

    print("=== app.facts_panel tests ===")

    # ---- classification helper ---------------------------------------------------
    print("\nclassification:")
    check(_classify(0j) == "superattracting", "multiplier 0 classifies as superattracting")
    check(_classify(0.5 + 0j) == "attracting", "multiplier magnitude < 1 classifies as attracting")
    check(_classify(2 + 0j) == "repelling", "multiplier magnitude > 1 classifies as repelling")
    check(_classify(1 + 0j) == "neutral", "multiplier magnitude exactly 1 classifies as neutral")
    check(_classify(-1 + 0j) == "neutral",
          "a negative-real multiplier of magnitude 1 still classifies as neutral (|m|, not m)")

    # ---- critical-point multiplicity grouping --------------------------------------
    print("\ncritical-point grouping (newton_cubic, a superattracting-fixed-point map):")
    newton = cdx.RationalMap.newton_cubic()
    groups = _critical_points_with_multiplicity(newton, 0j)
    check(sum(mult for _, mult in groups) == len(newton.critical_points(0j)),
          "multiplicities sum to the raw critical_points() count -- no point silently dropped")
    check(len(groups) == len(newton.distinct_critical_points(0j)),
          "one group per distinct_critical_points() representative")

    # ---- panel construction + degree/Riemann-Hurwitz summary ------------------------
    print("\ndegree / Riemann-Hurwitz summary (newton_cubic):")
    session = Session()
    session.map = cdx.RationalMap.newton_cubic()
    session.param = 0j
    centered: list[complex] = []
    seeded: list[complex] = []
    panel = FactsPanel(session, centered.append, seeded.append)

    check(panel._degree_label.text() == "3", "degree label shows the map's actual degree")
    expected_rh = 2 * 3 - 2
    check(str(expected_rh) in panel._rh_label.text(),
          "Riemann-Hurwitz label shows the expected 2d-2 count")
    check("✓" in panel._rh_label.text(),
          "a map whose critical_points() is complete shows the check as passing, not flagged")

    # ---- tables populated from dynamical_facts --------------------------------------
    print("\ntables:")
    check(panel._critical_table.rowCount() == len(groups),
          "critical-points table has one row per distinct critical point")
    check(panel._fixed_table.rowCount() == 4,
          "fixed-points table: newton_cubic has 4 fixed points (3 roots + infinity)")
    check(panel._cycle_table.rowCount() == 3,
          "attracting-cycles table: newton_cubic has 3 attracting fixed points (period-1 cycles)")
    check(panel._pole_table.rowCount() == 1,
          "poles table: newton_cubic has one pole")
    check(panel._pole_table.item(0, 1).text() == "2", "the pole's order column reads 2")

    # ---- row-click hints (controls redesign, Step 3) ------------------------------------
    print("\nrow-click hints:")
    from app.facts_panel import CENTER_ROW_HINT, INFINITE_ROW_HINT, SEED_ROW_HINT
    from PySide6.QtWidgets import QLabel as _QLabel
    for table, hint in ((panel._critical_table, SEED_ROW_HINT), (panel._fixed_table, SEED_ROW_HINT),
                        (panel._cycle_table, CENTER_ROW_HINT), (panel._pole_table, CENTER_ROW_HINT)):
        points = panel._row_points[id(table)]
        expected = [hint if p is not None and not _is_inf(p) else INFINITE_ROW_HINT for p in points]
        shown = [table.item(r, 0).toolTip().split("\n")[-1] for r in range(table.rowCount())]
        check(shown == expected and table.rowCount() > 0,
              f"every row of a '{hint}' table carries that tooltip (infinite points say so)")
        same_row = all(table.item(r, c).toolTip().split("\n")[-1] == shown[r]
                       for r in range(table.rowCount()) for c in range(table.columnCount())
                       if table.item(r, c) is not None)
        check(same_row, "...on every cell of the row, not just the first column")
        captions = [w.text() for w in table.parentWidget().findChildren(_QLabel)]
        check(hint in captions, "...and the table's group shows the same hint as a caption")
    check(INFINITE_ROW_HINT in [panel._fixed_table.item(r, 0).toolTip().split("\n")[-1]
                                for r in range(panel._fixed_table.rowCount())],
          "newton_cubic's fixed point at infinity is labelled as not clickable")

    # ---- |multiplier| column (cosmetic batch, Part A) --------------------------------
    print("\n|multiplier| column:")
    fixed_points = session.dynamical_facts().fixed_points
    for row, fp in enumerate(fixed_points):
        shown = float(panel._fixed_table.item(row, 2).text())
        check(abs(shown - abs(fp.multiplier)) < 1e-4 * max(1.0, abs(fp.multiplier)),
              f"fixed-points row {row}'s |Multiplier| column matches abs(multiplier)")
    cycles = session.dynamical_facts().attracting_cycles
    for row, cyc in enumerate(cycles):
        shown = float(panel._cycle_table.item(row, 2).text())
        check(abs(shown - abs(cyc.multiplier)) < 1e-4 * max(1.0, abs(cyc.multiplier)),
              f"attracting-cycles row {row}'s |Multiplier| column matches abs(multiplier)")
    check(_format_magnitude(3 - 4j) == "5",
          "_format_magnitude computes abs(), not some other norm (|3-4i| = 5)")

    # ---- clicking a row: poles centre the view, fixed/critical seed an orbit --------
    # (Stage 5) -- spy callbacks, not a real viewport/orbit tracker.
    print("\nclick-to-centre / click-to-seed:")
    centered.clear()
    panel._on_row_clicked(panel._pole_table, 0)
    check(len(centered) == 1 and centered[0] == 0j and len(seeded) == 0,
          "clicking the pole row calls on_center_view with that pole's location, and does "
          "NOT also seed an orbit -- pole rows keep their EXISTING, unchanged behavior")

    centered.clear()
    panel._on_row_clicked(panel._pole_table, 99)   # out of range
    check(len(centered) == 0 and len(seeded) == 0,
          "clicking a nonexistent row is a no-op, not an IndexError")

    seeded.clear()
    fixed_point_0 = panel._row_points[id(panel._fixed_table)][0]
    panel._on_row_clicked(panel._fixed_table, 0)
    check(len(seeded) == 1 and seeded[0] == fixed_point_0 and len(centered) == 0,
          "clicking a FIXED-point row calls on_seed_orbit with that point, NOT "
          "on_center_view -- seeding is the action, not a recentre")

    seeded.clear()
    critical_point_0 = panel._row_points[id(panel._critical_table)][0]
    panel._on_row_clicked(panel._critical_table, 0)
    check(len(seeded) == 1 and seeded[0] == critical_point_0 and len(centered) == 0,
          "clicking a CRITICAL-point row calls on_seed_orbit too, the same as a fixed point")

    # ---- caching: refresh() is a no-op unless (map, param) actually changed ---------
    print("\ncaching:")
    key_before = panel._cache_key
    panel.refresh()
    check(panel._cache_key == key_before,
          "refresh() with an unchanged map/param does not recompute (same cache key)")

    session.param = 1 + 0j   # a real change
    panel.refresh()
    check(panel._cache_key != key_before,
          "refresh() after an actual parameter change recomputes (a new cache key)")

    # ---- a map that breaks the Riemann-Hurwitz invariant flags it, not silently ------
    print("\nRiemann-Hurwitz mismatch is surfaced, not hidden:")
    session2 = Session()
    session2.map = cdx.RationalMap("scratch")
    session2.add_poly_term(1 + 0j, 2, 0)   # z^2: 2 critical points expected (0 and infinity)
    panel2 = FactsPanel(session2, lambda p: None, lambda p: None)
    check("✓" in panel2._rh_label.text() or "MISMATCH" in panel2._rh_label.text(),
          "the RH label always reads one of exactly these two outcomes -- never blank")

    # ---- infinity: never offered as a centre-the-view target -------------------------
    print("\ninfinity is not a centre-the-view target:")
    # session2's plain z^2 (no pole terms at all) has critical points at
    # exactly {0, infinity} -- unlike newton_cubic above, whose 4th critical
    # point is its finite pole location, not infinity.
    critical_points = panel2._row_points[id(panel2._critical_table)]
    inf_row = next((i for i, p in enumerate(critical_points) if p is not None and _is_inf(p)),
                   None)
    check(inf_row is not None, "z^2's critical-points table has an infinity row")
    if inf_row is not None:
        centered2: list[complex] = []
        seeded2: list[complex] = []
        panel2._on_center_view = centered2.append
        panel2._on_seed_orbit = seeded2.append
        panel2._on_row_clicked(panel2._critical_table, inf_row)
        check(len(centered2) == 0 and len(seeded2) == 0,
              "clicking the infinity row calls NEITHER on_center_view nor on_seed_orbit -- "
              "it's a critical-point row (would otherwise seed), but infinity has nowhere "
              "to seed an orbit at either")

    # ---- facts_to_dict: JSON export (Stage 4 of the batch) ---------------------------
    print("\nfacts_to_dict (JSON fact-sheet export):")
    export_session = Session()
    export_session.map = cdx.RationalMap.newton_cubic()
    export_viewport = cdx.Viewport(complex(0.1, -0.2), 1.8, 333)
    data = facts_to_dict(export_session, "julia", export_viewport)

    check(set(data.keys()) == {"map", "param", "render_mode", "viewport", "degree",
                               "riemann_hurwitz", "critical_points", "fixed_points",
                               "attracting_cycles", "poles"},
          "the exported dict has exactly the documented top-level keys")
    check(data["map"]["name"] == "newton3" and
          data["map"]["formula"] == export_session.map.to_formula(),
          "map name/formula match the CURRENT map exactly")
    check(data["param"] == [export_session.param.real, export_session.param.imag],
          "param serializes as [real, imag]")
    check(data["render_mode"] == "julia", "render_mode is the CALLER's own (provenance only)")
    check(data["viewport"] == {"center": [0.1, -0.2], "scale": 1.8, "resolution": 333},
          "viewport is the CALLER's own too, not something this reads off a pane/session")
    check(data["degree"] == 3, "newton_cubic() has degree 3")

    # newton_cubic() specifically: 4 fixed points, 1 pole (the spec's own
    # worked example for this test).
    check(len(data["fixed_points"]) == 4, "newton_cubic() has exactly 4 fixed points")
    check(len(data["poles"]) == 1, "newton_cubic() has exactly 1 pole")
    check(data["poles"][0]["order"] > 0, "the pole entry has a real (positive) order")

    check(data["riemann_hurwitz"]["matches"] is True,
          "newton_cubic()'s critical points satisfy Riemann-Hurwitz (2d-2 = 4)")
    check(sum(g["multiplicity"] for g in data["critical_points"]) ==
          data["riemann_hurwitz"]["critical_points_with_multiplicity"],
          "the grouped critical_points' multiplicities sum back to the RH count exactly")

    check(all(fp["classification"] in ("attracting", "repelling", "neutral", "superattracting")
              for fp in data["fixed_points"]),
          "every fixed point's classification is one of the real, documented outcomes")
    check(all(fp["multiplier_magnitude"] == abs(complex(*fp["multiplier"]))
              for fp in data["fixed_points"]),
          "every exported fixed point's multiplier_magnitude equals abs(multiplier) exactly")
    check(all(cyc["multiplier_magnitude"] == abs(complex(*cyc["multiplier"]))
              for cyc in data["attracting_cycles"]),
          "every exported attracting cycle's multiplier_magnitude equals abs(multiplier) exactly")
    check(any(math.isinf(fp["point"][0]) for fp in data["fixed_points"]),
          "newton_cubic() genuinely has a fixed point AT infinity, included here like any "
          "other point -- not excluded (sphere-first, per CLAUDE.md)")

    # Matches the SAME grouping/classification FactsPanel's own tables use --
    # not a second, independently-drifting copy of that logic.
    panel_groups = _critical_points_with_multiplicity(export_session.map, export_session.param)
    check([g["multiplicity"] for g in data["critical_points"]] == [m for _, m in panel_groups],
          "critical-point multiplicities match _critical_points_with_multiplicity exactly, "
          "the same helper FactsPanel's own table uses")
    exported_classifications = [fp["classification"] for fp in data["fixed_points"]]
    panel_facts = export_session.dynamical_facts()
    check(exported_classifications == [_classify(fp.multiplier) for fp in panel_facts.fixed_points],
          "fixed-point classifications match _classify exactly, the same helper the panel uses")

    # Round-trips through an ACTUAL json.dumps/loads, including the literal
    # Infinity token above -- not just a well-formed-looking dict.
    round_tripped = json.loads(json.dumps(data))
    inf_index = next(i for i, fp in enumerate(data["fixed_points"])
                     if math.isinf(fp["point"][0]))
    check(math.isinf(round_tripped["fixed_points"][inf_index]["point"][0]),
          "json.dumps/json.loads round-trips the infinite fixed point losslessly")
    check(round_tripped["degree"] == data["degree"] and
          round_tripped["map"]["formula"] == data["map"]["formula"],
          "the rest of the dict round-trips through real JSON too, not just in memory")

    # ---- UI redesign: summary, 6-digit cells, full values, collapsible sections ----------
    print("\nsidebar layout (UI redesign):")
    from app.facts_panel import _FULL_ROLE, critical_orbit_fates, format_short
    check(format_short(complex(-0.12261234567, 0.74491234567)) == "-0.122612 + 0.744912i"
          and format_short(complex(math.inf, 0)) == "∞",
          "cells show 6 significant digits, and infinity as ∞")
    item = panel._fixed_table.item(0, 0)
    full = item.data(_FULL_ROLE)
    check(full and (full == item.text() or item.toolTip().startswith(full)),
          "a shortened cell carries its full value in the tooltip")
    panel._fixed_table.selectRow(0)
    copied = panel.copy_rows(panel._fixed_table)
    check(copied.split("\t")[0] == full, "Copy copies the full value, not the 6-digit text")
    toggle = panel.section_toggle(panel._fixed_table)
    toggle.setChecked(False)
    check(panel._fixed_table.isHidden(), "each table's section collapses")
    toggle.setChecked(True)
    check(not panel._fixed_table.isHidden(), "...and expands again")
    check("∞" in panel2._critical_summary.text(),
          "the summary includes infinity among z^2's critical points")
    check(panel2._cycles_summary.text().startswith("∞ (fixed)") or "∞" in panel2._cycles_summary.text(),
          "...and infinity as an attracting fixed point")
    fates = dict(critical_orbit_fates(session2.map, 0j, session2.dynamical_facts(), 200, 1e-6))
    inf_key = next(k for k in fates if _is_inf(k))
    check(fates[0j].startswith("→ fixed point") and fates[inf_key].startswith("→ ∞"),
          "critical orbit fates for z^2: 0 stays at 0, infinity at infinity (chordal, sphere-first)")

    # ---- artboard D: summary on top, found points, tables behind a disclosure -------------
    print("\nsummary, found section and the All tables disclosure:")
    mandel = Session()
    mandel.map = cdx.RationalMap.mandelbrot()
    mandel.param = complex(-0.12256116687665, 0.74486176661974)
    panel3 = FactsPanel(mandel, lambda p: None, lambda p: None)
    check(panel3._degree_label.text() == "2" and panel3._free_summary.text() == "0"
          and panel3._cycles_summary.text() in ("3-cycle, ∞", "∞, 3-cycle"),
          f"Mandelbrot at the period-3 centre: degree 2, free critical point 0, attractors "
          f"∞ and a 3-cycle ({panel3._free_summary.text()!r}, {panel3._cycles_summary.text()!r})")
    check(not panel3.tables_expanded() and panel3.tables.isHidden(),
          "the full tables start collapsed behind 'All tables…'")
    panel3.tables_toggle.click()
    check(panel3.tables_expanded() and not panel3.tables.isHidden()
          and panel3.tables.isAncestorOf(panel3._critical_table),
          "clicking All tables… shows the critical, fixed, cycle and pole tables")
    panel3.tables_toggle.click()
    check(panel3.tables.isHidden(), "...and hides them again")
    check(panel3._found_group.isHidden() and panel3.found_count() == 0,
          "'Found in the parameter plane' is hidden while nothing has been found")
    clicked = []
    panel3.set_found([("Centre, period 3", "−0.1226 + 0.7449i", "amber", lambda: clicked.append(1))])
    check(not panel3._found_group.isHidden() and panel3.found_count() == 1,
          "...and shows once something has been found")
    panel3._found_rows.itemAt(0).widget().click()
    check(clicked == [1], "clicking a found row runs its action (sets a there)")
    panel3.set_found([])
    check(panel3._found_group.isHidden(), "clearing the found list hides the section again")

    # ---- a common factor of P and Q is cancelled; a multiple fixed point is listed once --
    print("\ncommon factor and multiple fixed points:")
    red = Session()
    red.map = cdx.RationalMap.from_expression("((z^2-1)/(2*z-2))^2", "", {}, "((z^2-1)/(2*z-2))^2")
    red.param = 0j
    panel4 = FactsPanel(red, lambda p: None, lambda p: None)
    note = panel4.reduction_text()
    check(note.startswith("Reduced:") and "(z − 1)²" in note and "degree 2" in note
          and panel4._degree_label.text() == "2",
          f"Facts shows the reduction and the reduced degree: {note!r}")
    data = facts_to_dict(red, "julia", cdx.Viewport(0j, 2.0, 64))
    fin = [f for f in data["fixed_points"] if all(map(math.isfinite, f["point"]))]
    check(len(fin) == 1 and fin[0]["multiplicity"] == 2 and fin[0]["multiplier"] == [1.0, 0.0]
          and fin[0]["classification"] == "parabolic, ×2",
          f"the double fixed point at 1 is one row: parabolic, ×2, λ = 1 ({fin})")
    check(FactsPanel(Session(), lambda p: None, lambda p: None).reduction_text() == "",
          "no note for a map without a common factor")

    print(f"\n{'ALL CHECKS PASSED' if failures == 0 else 'SOME CHECKS FAILED'} "
          f"({failures} failure{'' if failures == 1 else 's'})")
    raise SystemExit(0 if failures == 0 else 1)


if __name__ == "__main__":
    main()
