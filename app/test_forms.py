"""test_forms.py -- the factored / partial-fraction forms in the app (app/forms.py,
app/form_builders.py, the Equation tab's form picker, the Library).

Properties, not golden images:
  * ROUND TRIP over every Library family (cdx's own and the family-builder
    presets) and the Kim operator: factored -> P/Q and partial -> P/Q agree
    with the map at 64 random points to 1e-12, at several a;
  * a spec's generated expression equals its own entries evaluated directly
    (k * prod (z - zeta)^m / prod (z - pi)^n; P + sum r/(z - pi)^s), symbolic
    in a, at random (z, a);
  * the displayed text: 6 significant figures, signs distributed, at most 6
    factors / terms then "… (+n more)", the tooltip has all of them and the
    caption every value at full precision; "at a = …" exactly when computed;
  * a cancellation is reported, not silent;
  * entries are validated (z, other parameters, a vanishing top residue);
  * the Equation tab: the picker, "at a" following the parameter, the
    builders applying and saving (the Library keeps the form), a factored
    expression typed straight into f(z).

Run with (from the repository root):

    QT_QPA_PLATFORM=offscreen PYTHONPATH=cdx/build python -m app.test_forms
"""

from __future__ import annotations

import cmath
import random
import sys

from PySide6.QtWidgets import QApplication

import cdx
from app import forms
from app.mathdisplay import Note, plain_text

failures = 0
KIM = "z^3*(2*(a-1)+a^2 +4*(a-1)*z+2*(a-1)*z^2)/((2*(a-1) + 4*(a-1)*z + (a^2+2*a-2)*z^2)^2)"
A_VALUES = [0.3 + 0.1j, -0.75 + 0.2j, 1.7 - 0.4j]


def check(cond: bool, what: str) -> None:
    global failures
    print(f"  [{'PASS' if cond else 'FAIL'}] {what}")
    if not cond:
        failures += 1


def rel(u: complex, v: complex) -> float:
    m = max(abs(u), abs(v))
    return 0.0 if m == 0 else abs(u - v) / m


def ev(coeffs, z):
    v = 0j
    for c in reversed(coeffs):
        v = v * z + c
    return v


def from_expr(text: str, name: str = "t") -> cdx.RationalMap:
    params = cdx.parse_rational_parameters(text)
    return cdx.RationalMap.from_expression(text, "a" if params else "", {}, name)


def points_away_from(pts, n=64, seed=11):
    scale = max([1.0] + [abs(p) for p in pts])
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        z = cmath.rect(rng.uniform(0.1, 2.0) * scale, rng.uniform(0, 2 * cmath.pi))
        if all(abs(z - p) >= 0.25 * scale / max(1, len(pts)) ** 0.5 for p in pts):
            out.append(z)
    return out


def term_size(P: cdx.PartialFractions, z: complex) -> float:
    """The sum of the magnitudes of P's terms at z (cdx/test/test_forms.py)."""
    s = sum(abs(c) * abs(z) ** i for i, c in enumerate(P.poly))
    for part in P.parts:
        s += sum(abs(r) / abs(z - part.pole) ** (k + 1) for k, r in enumerate(part.r))
    return s


def library_round_trip() -> None:
    print("\nround trip over the Library:")
    from app.session import default_library
    lib = default_library()
    families = [(n, lib.find(n)) for n in lib.names()] + [("Kim", from_expr(KIM, "Kim"))]
    for name, m in families:
        for a in (A_VALUES if m.has_parameter() else [0j]):
            F = cdx.factored_form(m, a)
            P = cdx.partial_fractions(F)
            Nf, Df = F.expand()
            Np, Dp = P.expand()
            worst = 0.0
            for z in points_away_from([r.point for r in list(F.zeros) + list(F.poles)]):
                fz = m.eval(z, a)
                # The partial-fraction sum relative to its terms' magnitudes:
                # where they cancel (Kim near a = 0), |f| is far below them
                # and no evaluation of the sum beats eps times them.
                ts = max(term_size(P, z), abs(fz))
                worst = max(worst, rel(ev(Nf, z) / ev(Df, z), fz), abs(ev(Np, z) / ev(Dp, z) - fz) / ts,
                            rel(F.eval(z), fz), abs(P.eval(z) - fz) / ts)
            check(worst < 1e-12 and not F.cancelled and F.degree() == m.degree(a),
                  f"{name} at a = {forms.pretty_number(a)}: degree {F.degree()}, worst {worst:.1e}")


def spec_semantics() -> None:
    print("\nspecs: the generated expression is the entered form:")
    rng = random.Random(5)
    fs = forms.FactoredSpec("2-i", [("1", 2), ("-a", 1), ("0.5i", 3)], [("2", 1), ("a+1", 2)])
    ps = forms.PartialSpec(["1", "0", "-a"], [("0", ["0", "a"]), ("a-1", ["-2", "1.5-0.3i", "a"])])
    for spec in (fs, ps):
        m = forms.build_map(spec)
        worst = 0.0
        for _ in range(64):
            a = complex(rng.uniform(-1, 1), rng.uniform(-1, 1))
            z = complex(rng.uniform(-3, 3), rng.uniform(-3, 3))
            # Away from the poles: next to one, evaluating either side is
            # ill-conditioned and says nothing about the two being equal.
            if any(abs(z - forms.entry_value(loc, a)) < 0.3 for loc, *_ in spec.poles):
                continue
            if spec.form == "factored":
                v = forms.entry_value(spec.k, a)
                for loc, mult in spec.zeros:
                    v *= (z - forms.entry_value(loc, a)) ** mult
                for loc, n in spec.poles:
                    v /= (z - forms.entry_value(loc, a)) ** n
            else:
                terms = [forms.entry_value(c, a) * z ** k for k, c in enumerate(spec.poly)]
                for loc, res in spec.poles:
                    p = forms.entry_value(loc, a)
                    terms += [forms.entry_value(r, a) / (z - p) ** s for s, r in enumerate(res, 1)]
                v = sum(terms)
                # A sum's own rounding is relative to its terms, not to its
                # value (which can nearly cancel next to a zero of f).
                scale = sum(abs(t) for t in terms)
                worst = max(worst, abs(m.eval(z, a) - v) / scale)
                continue
            worst = max(worst, rel(m.eval(z, a), v))
        # 1e-10, not the round trip's 1e-12: m.eval is the EXPANDED P/Q (degree
        # 7 here, |z| up to 3), whose own rounding is ~1e-11 against the
        # terms; what this checks is the spec's meaning, not its precision.
        check(worst < 1e-10, f"{spec.form}: {spec.expression()}  (worst {worst:.1e})")
        check(forms.spec_from_json(m.authored_form) == spec, f"{spec.form}: the map remembers its spec")
        check(m.has_parameter(), f"{spec.form}: still a family in a (kept symbolic)")
    m = forms.build_map(forms.FactoredSpec("1", [("1", 2), ("a", 1)], [("0", 1)]))
    F = cdx.factored_form(m, 0.4 + 0j)
    mults = sorted((round(r.point.real, 9), r.multiplicity) for r in F.zeros)
    check(mults == [(0.4, 1), (1.0, 2)] and len(F.poles) == 1,
          "built zeros (1, ×2) and (a, ×1): the engine finds them at a = 0.4")


def text_and_display() -> None:
    print("\nnumbers and factors:")
    cases = [(1.5, "1.5"), (-2, "-2"), (0.3 - 1.2j, "0.3-1.2i"), (1e-7, "1e-7"), (2j, "2i"),
             (-1j, "-i"), (1 + 1e-17j, "1"), (123456789.0, "1.23457e8"), (1 / 3, "0.333333")]
    for z, want in cases:
        check(forms.number_text(z) == want, f"number_text({z}) = {forms.number_text(z)!r}")
    for z, want in [(1.5, "z-1.5"), (-2, "z+2"), (0.3 - 1.2j, "z-0.3+1.2i"), (0, "z"), (-1j, "z+i")]:
        got = forms._linear(forms.number_text(z))
        check(got == want, f"z − ({forms.number_text(z)}) written {got!r}")
    check(forms._linear("a") == "z-a" and forms._linear("-a") == "z+a"
          and forms._linear("2*a+1") == "z-(2*a+1)", "symbolic locations: z − a, z + a, z − (2a + 1)")

    print("\nthe Equation-tab forms:")
    kim = from_expr(KIM, "Kim")
    d = forms.form_display(kim, 0.3 + 0.1j, "factored")
    txt = plain_text(d.node)
    check(d.at_a == "at a = 0.3 + 0.1i", f"Kim factored: labelled {d.at_a!r}")
    check("z³" in txt and "²" in txt and "(z + 1.30199 + 0.175643i)²" in txt,
          f"Kim factored: triple zero at 0 and double poles shown with exponents: {txt}")
    check(cdx.parse_rational_parameters(d.full_source) == [], "the tooltip text is a valid expression")
    d = forms.form_display(kim, 0.3 + 0.1j, "partial")
    check(d.total == 6 and d.shown == 6 and "/(z + 1.30199 + 0.175643i)²" in plain_text(d.node),
          f"Kim partial fractions: P has 2 terms + 2 principal parts of order 2: {plain_text(d.node)}")
    check("r2 = " in d.caption and "1.30199062" in d.caption,
          "the caption lists every residue at full precision")

    mc = cdx.RationalMap.mcmullen(2)
    d = forms.form_display(mc, -0.15 + 0.1j, "partial")
    check(plain_text(d.node) == "z² + (−0.15 + 0.1i)/z²", f"McMullen partial: {plain_text(d.node)}")

    big = from_expr("z^20 + a/(z-1)^3 + 1/(z+2)")
    d = forms.form_display(big, 0.3 + 0.1j, "factored")
    def has_more(n):
        found = []
        def walk(x):
            if isinstance(x, Note):
                found.append(x.text)
            for attr in ("l", "r", "x", "base"):
                if hasattr(x, attr):
                    walk(getattr(x, attr))
        walk(n)
        return found
    notes = has_more(d.node)
    check(notes == ["… (+18 more)"] and d.total == 26 and d.shown == 8,
          f"24 zeros: 6 shown, then {notes} (poles: 2 of 2)")
    check(d.full_source.count("(z") == 26 and d.caption.count("zero ") == 24,
          "the tooltip has all 26 factors and the caption all 24 zeros")
    d = forms.form_display(big, 0.3 + 0.1j, "partial")
    check(plain_text(d.node) == "z²⁰ + 1/(z + 2) + (0.3 + 0.1i)/(z − 1)³",
          f"its partial fractions are exact where they should be: {plain_text(d.node)}")

    newton = cdx.RationalMap.newton_cubic()
    d = forms.form_display(newton, 0j, "partial")
    check(d.at_a == "" and plain_text(d.node) == "0.666667z + 0.333333/z²",
          f"Newton z³ − 1 (no parameter, no 'at a'): {plain_text(d.node)}")

    d = forms.form_display(from_expr("(z^2-1)/(z-1)"), 0j, "factored")
    check("cancels" in d.note and "(z − 1)" in d.note and "degree 1" in d.note
          and plain_text(d.node) == "(z + 1)",
          f"cancellation reported: {d.note!r}")

    fs = forms.FactoredSpec("3", [("1", 2), ("-a", 1)], [("2", 1), ("i", 1), ("-i", 1)])
    m = forms.build_map(fs)
    d = forms.form_display(m, 0.5, "factored")
    check(d.symbolic and d.at_a == "" and plain_text(d.node) == "(3(z − 1)²(z + a))/((z − 2)(z − i)(z + i))",
          f"built factored, shown as built: {plain_text(d.node)}")
    d = forms.form_display(m, 0.5, "partial")
    check(not d.symbolic and d.at_a == "at a = 0.5", "...its partial fractions are computed at a, and say so")

    print("\nvalidation:")
    for spec, want in [(forms.FactoredSpec("1", [("z", 1)], []), "must not contain z"),
                       (forms.FactoredSpec("b", [("1", 1)], []), "only a may appear"),
                       (forms.FactoredSpec("1", [("", 1)], []), "is empty"),
                       (forms.PartialSpec([], [("1", ["1", "0"])]), "r2 is 0"),
                       (forms.PartialSpec(["0"], []), "identically zero")]:
        try:
            spec.validate()
            msg = ""
        except forms.FormError as e:
            msg = str(e)
        check(want in msg, f"rejected: {msg!r}")


def qt_checks() -> None:
    app = QApplication.instance() or QApplication([])
    from app.equation_panel import EquationPanel
    from app.session import Session
    from app.library_panel import LibraryPanel, built_form_text

    print("\nEquation tab:")
    session = Session()
    edits = []
    panel = EquationPanel(session, lambda: edits.append(1))
    panel.resize(900, 220)
    panel.show()
    check(panel.form_picker().labels() == ["Expression", "Factored", "Partial fractions"],
          "the form picker: Expression | Factored | Partial fractions")
    check(panel.apply_expression(KIM), "Kim applied")
    session.param = 0.3 + 0.1j
    panel.set_form("factored")
    check(panel.form_view().isVisibleTo(panel) and not panel.preview().isVisibleTo(panel),
          "Factored replaces the expression preview")
    check(panel.form_at_text() == "at a = 0.3 + 0.1i", f"labelled {panel.form_at_text()!r}")
    session.param = -0.75 + 0.2j
    panel.schedule_form_refresh()
    panel.refresh_forms()
    check(panel.form_at_text() == "at a = −0.75 + 0.2i", "the label follows a")
    panel.set_form("expression")
    check(panel.preview().isVisibleTo(panel) and panel.form_at_text() == "",
          "Expression: the typed formula again, no 'at a'")

    check(panel.apply_expression("3*(z-1)^2*(z+a)/((z-2)*(z^2+1))"),
          "a factored expression typed into f(z) is accepted as is")
    panel.set_form("factored")
    zs = sorted((round(r.point.real, 9), r.multiplicity) for r in cdx.factored_form(session.map, 0.5).zeros)
    check(zs == [(-0.5, 1), (1.0, 2)], f"...and factors back to its zeros at a = 0.5: {zs}")

    print("\nbuilders:")
    names = [a.text() for a in panel.build_menu().actions()]
    check(names == ["From a classical polynomial…", "From zeros & poles…", "From poles & residues…"],
          f"Build ▾ offers {names}")
    saved = []
    def save_family(name):
        session.save_to_library(name)
        saved.append(name)
        return name
    panel.set_save_family_handler(save_family)
    panel.open_zeros_poles_builder()
    zp = panel.form_builder("factored")
    check(zp.isVisible() and "Filled from the current map at a" in zp.source_label.text(),
          f"From zeros & poles… opens filled from the current map: {zp.source_label.text()!r}")
    zp.set_spec(forms.FactoredSpec("1", [("1", 2), ("a", 1)], [("0", 1)]))
    check(zp.apply_button.isEnabled() and "degree 3" in zp.stats_label.text(),
          f"a valid table: {zp.stats_label.text()!r}")
    zp.k_field.setText("z")
    zp.recompute()
    check(not zp.apply_button.isEnabled() and "must not contain z" in zp.error_label.text(),
          "an entry with z is refused, Apply disabled")
    zp.k_field.setText("2")
    check(zp.apply(), "Apply")
    check(forms.spec_from_json(session.map.authored_form).zeros == [("1", 2), ("a", 1)]
          and panel.form() == "factored" and panel.form_at_text() == "as built",
          "the map remembers the table; the tab shows it as built")
    check(plain_text(panel.form_view().node()) == "(2(z − 1)²(z − a))/z", plain_text(panel.form_view().node()))
    panel.undo()
    check(session.map.authored_form == "" and session.map.to_formula() == "3*(z-1)^2*(z+a)/((z-2)*(z^2+1))",
          "Undo restores the previous map")
    panel.redo()
    check(session.map.authored_form != "", "Redo brings the built map back, with its form")

    panel.open_poles_residues_builder()
    pr = panel.form_builder("partial")
    pr.set_spec(forms.PartialSpec(["0", "0", "1"], [("0", ["0", "a"])]))
    check(pr.poles_table.columnCount() == 4, "residue columns r₁ r₂ for an order-2 pole")
    pr.poles_table.cellWidget(0, 1).setValue(3)
    check(pr.poles_table.columnCount() == 5 and pr.spec().poles[0][1] == ["0", "a", "0"],
          "raising the order adds r₃ (= 0 until edited)")
    pr.poles_table.cellWidget(0, 1).setValue(2)
    check(pr.spec().poles[0][1] == ["0", "a"], "lowering it drops r₃")
    check(pr.save(), "Save as family")
    entry = session.library.find(saved[-1]) if saved else None
    check(entry is not None and forms.spec_from_json(entry.authored_form) == pr.spec(),
          f"the Library entry {saved[-1] if saved else '?'!r} keeps the partial-fraction table")
    check(built_form_text(entry) == "built from poles & residues", "...and says how it was built")
    text = session.library.serialize()
    lib2 = cdx.FamilyLibrary.deserialize(text)
    check(lib2.find(saved[-1]).authored_form == entry.authored_form, "...across a save and reload")
    session.load_from_library("mandelbrot")
    panel.refresh_from_session()
    panel.set_form("expression")
    session.load_from_library(saved[-1])
    panel.refresh_from_session()
    check(panel.form() == "partial" and plain_text(panel.form_view().node()) == "z² + a/z²",
          "loading it opens in the form it was built in, symbolic")
    panel.open_poles_residues_builder()
    check(pr.spec().poles == [("0", ["0", "a"])] and "as it was built" in pr.source_label.text(),
          "the builder re-opens on its own table")
    for d in (zp, pr):
        d.hide()


def main() -> None:
    print("=== app.forms tests ===")
    library_round_trip()
    spec_semantics()
    text_and_display()
    qt_checks()
    print(f"\n{'=' * 60}")
    print(f"{failures} check(s) FAILED" if failures else "all checks passed")


if __name__ == "__main__":
    main()
    sys.exit(1 if failures else 0)
