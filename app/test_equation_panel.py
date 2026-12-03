"""test_equation_panel.py -- property-based checks for app/equation_panel.

Tests EquationPanel STANDALONE, constructed with its own Session and a spy
`on_edit` callback, rather than through a real SandboxWindow (same rationale
as app/test_settings_panel.py: this is what keeps these tests off the real
~/.complexdynamics/settings.json and off a real debounced render timer).

Replaces app/test_term_editor_panel.py (retired along with the two-table
term/pole editor it tested): parse/validate, parameter-select, Apply, and
pole/zero-addition checks stand in for the old poly/pole-table ones.

Run with:

    QT_QPA_PLATFORM=offscreen \\
    QT_QPA_PLATFORM_PLUGIN_PATH=$(python3 -c "import PySide6,os;print(os.path.join(os.path.dirname(PySide6.__file__),'Qt','plugins','platforms'))") \\
    PYTHONPATH=cdx/build python3 -m app.test_equation_panel

(from the repository root).
"""

from __future__ import annotations

from PySide6.QtWidgets import QApplication

import cdx
from app.equation_panel import EquationPanel
from app.mathdisplay import map_parameter_names, typeset_source
from app.session import Session

failures = 0


def check(cond: bool, what: str) -> None:
    global failures
    print(f"  [{'PASS' if cond else 'FAIL'}] {what}")
    if not cond:
        failures += 1


def main() -> None:
    app = QApplication.instance() or QApplication([])

    print("=== app.equation_panel tests ===")

    # ---- initial state: a term-based preset (mandelbrot) shown/parsed on construction --
    print("\ninitial state (term-based preset):")
    session = Session()   # starts on cdx.RationalMap.mandelbrot(), term-based, one parameter
    edits: list[None] = []
    panel = EquationPanel(session, lambda: edits.append(None))

    check(panel._formula_edit.text() == session.map.to_formula(),
          "formula field is pre-filled from the map's own to_formula() on construction")
    check(panel._active_combo.count() == 1 and panel._active_combo.currentText() == "a",
          "mandelbrot's single parameter 'a' is auto-selected as active")
    check(len(panel._param_fields) == 0,
          "no fixed-value fields are shown -- the only parameter is the active one")
    check(not session.map.is_pq_backed(),
          "construction alone does not convert a term-based preset to P/Q backing")
    check(not panel._undo_button.isEnabled() and not panel._redo_button.isEnabled(),
          "undo/redo both start disabled")

    # ---- live validation: invalid syntax marks the field, does not touch session.map ---
    print("\nlive validation (invalid syntax):")
    before = session.map
    panel._formula_edit.setText("z^2 + sin(a)")   # transcendental -- rejected by the parser
    check(panel._formula_edit.property("invalid") is True,
          "a transcendental function marks the formula field invalid")
    check(panel._error_label.text() != "", "the parser's own error message is shown")
    check(session.map is before, "invalid live input never touches session.map")

    panel._formula_edit.setText("z^2 +")   # syntactically incomplete
    check(panel._formula_edit.property("invalid") is True,
          "incomplete syntax also marks the field invalid")
    check(session.map is before, "still untouched")

    # ---- special polynomials: parse warning above degree 25 ---------------------------
    print("\nspecial-polynomial degree warning:")
    panel._formula_edit.setText("z - hermite(25, z)/d(hermite(25, z))")
    check(panel.warning_text() == "" and panel._error_label.text() == "",
          "hermite(25, ...) parses with no warning")
    panel._formula_edit.setText("z - hermite(30, z)/d(hermite(30, z))")
    check("degree above 25" in panel.warning_text() and not panel._formula_edit.property("invalid"),
          "hermite(30, ...) shows a WARNING (not an error): " + panel.warning_text().splitlines()[0][:60])
    panel._formula_edit.setText("hermite(41, z)")
    check(panel._formula_edit.property("invalid") is True and panel.warning_text() == ""
          and "at most 40" in panel._error_label.text(),
          "hermite(41, ...) is an error, and the warning is cleared")
    check(session.map is before, "still untouched")

    # ---- live validation: valid syntax clears the error and updates the param UI -------
    print("\nlive validation (valid syntax, new parameter list):")
    panel._formula_edit.setText("z^2 + b/z")
    check(not panel._formula_edit.property("invalid"), "valid syntax clears the invalid styling")
    check(panel._error_label.text() == "", "valid syntax clears the error label")
    check(panel._current_params == ["b"], "the parsed parameter list updates live")
    check(panel._active_combo.count() == 1 and panel._active_combo.currentText() == "b",
          "the new single parameter is auto-selected active")
    check(session.map is before, "still untouched -- live validation never applies")

    # ---- Apply: builds the P/Q map, replaces session.map only on success ---------------
    print("\nApply (single parameter, auto-active):")
    edits.clear()
    panel._apply()
    check(session.map is not before, "Apply replaces session.map")
    check(session.map.is_pq_backed(), "the new map is P/Q-backed")
    check(session.map.pq_active_param == "b", "the active parameter round-trips through Apply")
    check(len(edits) == 1, "a successful Apply notifies on_edit exactly once")
    check(panel._undo_button.isEnabled(), "undo becomes available after a successful Apply")
    z = 1.5 + 0.3j
    check(abs(session.map.eval(z, 2 + 0j) - (z * z + (2 + 0j) / z)) < 1e-9,
          "the applied map evaluates as the authored formula, with the active parameter bound")

    # ---- Apply: invalid formula leaves the last valid map in place ---------------------
    print("\nApply (invalid formula, non-destructive):")
    before2 = session.map
    edits.clear()
    panel._formula_edit.setText("z^2 + log(b)")
    panel._apply()
    check(session.map is before2, "Apply on invalid syntax leaves session.map untouched")
    check(panel._error_label.text() != "", "the failure is reported in the error label")
    check(len(edits) == 0, "a failed Apply never notifies on_edit")

    # ---- multi-parameter: active selection + fixed-value substitution ------------------
    print("\nmulti-parameter Apply (explicit active + fixed values):")
    panel._formula_edit.setText("z^2 + p*z + q")
    check(panel._current_params == ["p", "q"], "both parameters are parsed")
    check(panel._active_combo.count() == 2, "the active combo lists both parameters")
    idx = panel._active_combo.findText("q")
    panel._active_combo.setCurrentIndex(idx)
    check(list(panel._param_fields.keys()) == ["p"],
          "only the NON-active parameter ('p') gets a fixed-value field")
    panel._param_fields["p"].set_value(3 + 0j)
    edits.clear()
    panel._apply()
    check(session.map.is_pq_backed(), "multi-parameter Apply succeeds")
    check(session.map.pq_active_param == "q", "the explicitly chosen parameter is active")
    check(session.map.pq_fixed_params.get("p") == 3 + 0j,
          "the other parameter is substituted as a constant at its entered value")
    z, q = 0.4 - 0.2j, -1 + 0.5j
    check(abs(session.map.eval(z, q) - (z * z + 3 * z + q)) < 1e-9,
          "the built map matches the fully-substituted expression (p=3, active=q)")

    # ---- add pole / add zero: forward root -> factor on the current P/Q ----------------
    print("\nadd pole / add zero:")
    before_eval = session.map.eval(z, q)
    pole_loc = 2 + 0j
    panel._pole_field.set_value(pole_loc)
    edits.clear()
    panel._add_pole()
    check(len(edits) == 1, "a successful Add Pole notifies on_edit")
    after_pole_eval = session.map.eval(z, q)
    check(abs(after_pole_eval - before_eval / (z - pole_loc)) < 1e-9,
          "Add Pole divides the map's value by (z - location), matching add_pole_at's contract")
    check(session.map.to_formula() == panel._formula_edit.text(),
          "the formula field shows the map's updated authored text after Add Pole")

    before_zero_eval = session.map.eval(z, q)
    zero_loc = -1 + 0j
    panel._zero_field.set_value(zero_loc)
    edits.clear()
    panel._add_zero()
    check(len(edits) == 1, "a successful Add Zero notifies on_edit")
    after_zero_eval = session.map.eval(z, q)
    check(abs(after_zero_eval - before_zero_eval * (z - zero_loc)) < 1e-9,
          "Add Zero multiplies the map's value by (z - location), matching add_zero_at's contract")

    # ---- add pole / add zero from a term-based map: implicit conversion first ----------
    print("\nadd pole from a term-based map (implicit P/Q conversion):")
    session2 = Session()   # mandelbrot again, term-based
    panel2 = EquationPanel(session2, lambda: None)
    check(not session2.map.is_pq_backed(), "starts term-based")
    panel2._pole_field.set_value(5 + 0j)
    panel2._add_pole()
    check(session2.map.is_pq_backed(), "Add Pole on a term-based map converts it to P/Q first")
    z2, a2 = 0.1 + 0.1j, 0.7 + 0j
    expected = cdx.RationalMap.mandelbrot().eval(z2, a2) / (z2 - (5 + 0j))
    check(abs(session2.map.eval(z2, a2) - expected) < 1e-9,
          "the resulting map matches the original formula divided by the new pole factor")

    # ---- undo / redo ---------------------------------------------------------------------
    print("\nundo/redo:")
    session3 = Session()
    edits3: list[None] = []
    panel3 = EquationPanel(session3, lambda: edits3.append(None))
    panel3._formula_edit.setText("z^2 + c")
    panel3._apply()
    # .serialize() STRINGS, not the map object itself -- add_pole_at below
    # mutates session3.map IN PLACE (see RationalMap.add_pole_at's own doc
    # comment), so a bare `map_after_apply = session3.map` would just alias
    # the same underlying object and "move" along with it, silently making
    # this comparison vacuous.
    text_after_apply = session3.map.serialize()
    panel3._pole_field.set_value(1 + 0j)
    panel3._add_pole()
    text_after_pole = session3.map.serialize()
    check(panel3._undo_button.isEnabled(), "undo is available after two mutations")

    panel3._undo()
    check(session3.map.serialize() == text_after_apply,
          "undo restores the map from immediately before Add Pole")
    check(panel3._redo_button.isEnabled(), "redo becomes available after an undo")

    panel3._redo()
    check(session3.map.serialize() == text_after_pole,
          "redo restores the map from after Add Pole")

    panel3._undo()
    panel3._undo()
    check(not panel3._undo_button.isEnabled(),
          "undo exhausts back to the map from construction and then disables itself")

    # ---- refresh_from_session: external map replacement resyncs the panel, clears history --
    print("\nrefresh_from_session:")
    session3.map = cdx.RationalMap.newton_cubic()
    panel3.refresh_from_session()
    check(panel3._formula_edit.text() == session3.map.to_formula(),
          "refresh_from_session re-pulls the formula field from the (externally replaced) map")
    check(not panel3._undo_button.isEnabled() and not panel3._redo_button.isEnabled(),
          "refresh_from_session clears undo/redo history -- it spans an unrelated map now")

    # ---- a common factor of P and Q: the formula stays as typed, a note says so -------
    print("\ncommon factor note:")
    session4 = Session()
    panel4 = EquationPanel(session4, lambda: None)
    check(panel4.reduction_text() == "", "no note for a map without a common factor")
    panel4._formula_edit.setText("((z^2-1)/(2*z-2))^2")
    panel4._apply()
    note = panel4.reduction_text()
    check(note.startswith("Reduced:") and "(z − 1)²" in note and "degree 2" in note
          and panel4._formula_edit.text() == "((z^2-1)/(2*z-2))^2",
          f"Reduced note shown, formula kept as typed: {note!r}")

    # ---- implicit multiplication (cdx/rational_parser.hpp) ----------------------------
    print("\nimplicit multiplication:")
    session5 = Session()
    panel5 = EquationPanel(session5, lambda: None)
    panel5._formula_edit.setText("3a z^2 + 2(z+1)")
    panel5._live_preview.flush()
    check(panel5._error_label.text() == "" and panel5._current_params == ["a"],
          "'3a z^2 + 2(z+1)' parses live, with parameter a")
    check(panel5._preview.plain_text() == "3az² + 2(z + 1)",
          f"...and the preview typesets how it was read: {panel5._preview.plain_text()!r}")
    panel5._apply()
    z, a = 0.3 + 0.4j, -0.2 + 0.1j
    check(abs(session5.map.eval(z, a) - (3 * a * z * z + 2 * (z + 1))) < 1e-12,
          "Apply builds 3*a*z^2 + 2*(z+1)")
    panel5._formula_edit.setText("cz^2")
    check(panel5._current_params == ["c"], "'cz^2' is c times z^2 (parameter c)")

    # A map whose parameter is named "ab" (an old save, or typed as ab*z):
    # its own parameter names are declared in the editor, so "ab" stays one
    # name, and "a" and "b" standing alone make it ambiguous.
    session5.map = cdx.RationalMap.from_expression("ab*z^2 + 1", "ab", {}, "ab family")
    panel5.refresh_from_session()
    panel5._formula_edit.setText("abz^2 + 1")
    check(panel5._current_params == ["ab"],
          "with the map's own parameter 'ab' declared, 'abz^2' is ab*z^2")
    panel5._live_preview.flush()
    check(panel5._preview.node() == typeset_source(
              "abz^2 + 1", ["ab"]),
          "...and the preview reads it the same way")
    panel5._formula_edit.setText("abz + a + b")
    err = panel5._error_label.text()
    check("ambiguous" in err and "ab*z" in err and "a*b*z" in err,
          f"'abz + a + b' is refused, naming both readings: {err!r}")

    print("\nthe Library is unchanged by implicit multiplication:")
    from app.session import default_library
    lib = default_library()
    same = []
    for name in lib.names():
        m = lib.find(name)
        src = m.to_formula()
        declared = map_parameter_names(m)
        new = cdx.parse_rational_coefficients(src, {"a": 0.3 - 0.2j}, declared)
        old = cdx.parse_rational_coefficients(src, {"a": 0.3 - 0.2j}, implicit_multiplication=False)
        again = cdx.RationalMap.deserialize(m.serialize())
        same.append(new == old and cdx.parse_rational_parameters(src, declared)
                    == cdx.parse_rational_parameters(src, implicit_multiplication=False)
                    and all(again.eval(w, 0.1 + 0.2j) == m.eval(w, 0.1 + 0.2j)
                            for w in (0.37 + 0.21j, -1.1 + 0.4j)))
    check(len(same) >= 10 and all(same),
          f"every Library expression ({len(same)}) parses to exactly the same P/Q and parameters "
          "as the pre-1.0 grammar, and round-trips through save/load")

    print("\nsaved families:")
    legacy_save = "map old\npq ab*z^2 + 1\nend\n"
    old_map = cdx.RationalMap.deserialize(legacy_save)
    check(old_map.pq_active_param == "ab" and abs(old_map.eval(0.5, 2) - 1.5) < 1e-12,
          "an old 'pq' save line is read with the grammar it was written in (ab one parameter)")
    m2 = cdx.RationalMap.from_expression("ab*z^2 + c", "ab", {"c": 1 + 0j}, "two")
    back = cdx.RationalMap.deserialize(m2.serialize())
    check(back.pq_active_param == "ab" and back.pq_fixed_params == {"c": 1 + 0j}
          and back.eval(0.5, 2) == m2.eval(0.5, 2),
          "a saved family with a multi-letter parameter loads as before (its names are declared)")
    m3 = cdx.RationalMap.from_expression("cz^2 + 1", "", {}, "implicit")
    back3 = cdx.RationalMap.deserialize(m3.serialize())
    check(back3.to_formula() == "cz^2 + 1" and back3.pq_active_param == "c"
          and back3.eval(0.5, 2) == m3.eval(0.5, 2),
          "a family typed with implicit multiplication saves and loads as typed")

    print(f"\n{'=' * 60}")
    if failures:
        print(f"{failures} check(s) FAILED")
    else:
        print("all checks passed")


if __name__ == "__main__":
    main()
    import sys
    sys.exit(1 if failures else 0)
