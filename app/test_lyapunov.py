"""test_lyapunov.py -- app/lyapunov.py: chi with the exact cycle value, and
the readouts (orbit strip, Info chip under the cursor).

  * z^2 + a at a = 0.2: the orbit ends on the discovered attracting fixed
    point, so chi is the exact log|lambda| = log(1 - sqrt 0.2), to 1e-12;
  * a = i (Misiurewicz): the 2-cycle is repelling, so no exact value -- the
    finite-time one, ~(1/2) log(4 sqrt 2);
  * a = -1: superattracting -> "−∞ (superattracting)";
  * Euclidean: an orbit escaping to infinity keeps its (positive) finite-
    time value; the superattracting cycle at infinity is not substituted;
  * the parameter-plane readout is the max over free critical orbits;
  * the Info chip shows chi under the cursor on both planes.

Run from the repository root:
    QT_QPA_PLATFORM=offscreen PYTHONPATH=cdx/build python -m app.test_lyapunov
"""

from __future__ import annotations

import math
import sys

import cdx

from app.lyapunov import Chi, critical_chi, orbit_chi

failures = 0


def check(cond: bool, what: str) -> None:
    global failures
    print(f"  [{'PASS' if cond else 'FAIL'}] {what}")
    if not cond:
        failures += 1


def chi_of(m, a, z0, metric="spherical", n=1000) -> Chi:
    return orbit_chi(m, a, z0, 100, n, metric, cdx.dynamical_facts(m, a).attracting_cycles, 1e-6)


def main() -> None:
    mb = cdx.RationalMap.from_expression("z^2+a", "a", {})
    print("=== app.lyapunov ===")

    print("\nExact values from discovered cycles:")
    c = chi_of(mb, 0.2, 0j)
    want = math.log(1 - math.sqrt(0.2))
    check(c.kind == "exact" and c.period == 1 and abs(c.value - want) < 1e-12,
          f"a = 0.2: exact (cycle) χ = {c.value:.15f} vs log(1 − √0.2) ({c.value - want:+.1e})")
    check(c.text() == "Lyapunov χ = −0.5928 · exact (cycle)", f"…reads {c.text()!r}")
    c = chi_of(mb, 1j, 0j)
    check(c.kind == "finite" and abs(c.value - 0.5 * math.log(4 * math.sqrt(2))) < 1e-9,
          f"a = i: the 2-cycle repels, so finite-time χ = {c.value:.6f} ≈ ½ log(4√2)")
    check(c.text() == "Lyapunov χ = 0.8664 · finite-time, N = 1000", f"…reads {c.text()!r}")
    c = chi_of(mb, -1, 0j)
    check(c.kind == "superattracting" and c.value == -math.inf
          and c.text() == "Lyapunov χ = −∞ (superattracting)", f"a = −1: {c.text()!r}")
    c = chi_of(mb, 1, 0j, "euclidean")
    check(c.kind == "finite" and c.escaped and c.value > 1,
          f"Euclidean, a = 1 (escapes): finite-time {c.value:.2f} > 0, not ∞'s superattracting cycle")
    check(c.text().endswith("(escaped)"), f"…reads {c.text()!r}")
    c = chi_of(mb, 1, 0j)
    check(c.kind == "superattracting", "spherical, a = 1: −∞ (∞ is superattracting)")
    # Period 2 at a = -0.9: the exact value is (1/2) log|lambda|, lambda = 4(1 + a).
    c = chi_of(mb, -0.9, 0j)
    check(c.kind == "exact" and c.period == 2 and abs(c.value - 0.5 * math.log(4 * 0.1)) < 1e-12,
          f"a = −0.9: period 2, χ = ½ log|4(1+a)| exactly ({c.value:.12f})")

    print("\nParameter plane (max over free critical orbits):")
    best = critical_chi(mb, 0.2, 100, 1000, "spherical")
    check(best is not None and best[1] == 0 and best[0].kind == "exact"
          and abs(best[0].value - want) < 1e-12, "z² + a at 0.2: critical point #0, exact")
    cubic = cdx.RationalMap.from_expression("z^3-3*z+a", "a", {})
    best = critical_chi(cubic, 0.1, 100, 1000, "euclidean")
    each = [chi_of(cubic, 0.1, c, "euclidean").value for c in cubic.free_critical_points(0.1)]
    check(best is not None and len(each) == 2 and each[0] != each[1]
          and all(math.isfinite(v) for v in each) and best[0].value == max(each)
          and best[1] == each.index(max(each)),
          f"z³ − 3z + a (Euclidean, both escape): the larger critical χ, and its index ({', '.join(f'{v:.3f}' for v in each)})")

    print("\nReadouts in the window:")
    from PySide6.QtCore import QPointF
    from PySide6.QtWidgets import QApplication
    from app.sandbox import SandboxWindow
    app = QApplication.instance() or QApplication(sys.argv)
    window = SandboxWindow()
    window.session.map = mb
    window.session.param = complex(0.2, 0)
    dyn = next(v for v in (window.image_view, window.image_view2)
               if v.pane.render_mode not in __import__("app.sandbox", fromlist=["x"]).PARAMETER_PLANE_MODES)
    par = window.image_view if dyn is window.image_view2 else window.image_view2
    text = dyn.chi_text_at(0.1 + 0.1j)
    check(text == "Lyapunov χ = −0.5928 · exact (cycle)", f"dynamical plane, z = 0.1+0.1i: {text!r}")
    check(dyn.chi_text_at(3 + 0j) == "Lyapunov χ = −∞ (superattracting)", "dynamical plane, z = 3: escapes, −∞")
    text = par.chi_text_at(-0.9 + 0j)
    check(text.startswith("Lyapunov χ = −0.4581 · exact (cycle)") and "max over free critical orbits" in text,
          f"parameter plane, a = −0.9: {text!r}")
    window.show()
    app.processEvents()
    dyn.cursor_chi_changed.emit(dyn.chi_text_at(0.1 + 0.1j))
    check(window.info_panel.chi_text() == "Lyapunov χ = −0.5928 · exact (cycle)"
          and "χ = −0.5928" in window.info_panel.toPlainText()
          and "superattracting" in window.info_panel.toPlainText(),
          "the Info tab's 'Under the cursor' shows the chip and the metric's note")
    dyn.leaveEvent(None)
    check(window.info_panel.chi_text() == "", "leaving the plane hides it")
    window.close()


if __name__ == "__main__":
    main()
    print(f"\n{'ALL CHECKS PASSED' if failures == 0 else 'SOME CHECKS FAILED'} "
          f"({failures} failure{'' if failures == 1 else 's'})")
    sys.exit(0 if failures == 0 else 1)
