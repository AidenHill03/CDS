"""test_detection.py -- the engine's finders (cdx/detection.hpp) through the bindings.

Properties and closed forms, not golden values from a previous run:
  * the exact parameter derivative and 2-jet against finite differences,
    for term maps (polynomial terms, poles, a pole that moves with a) and a
    P/Q map with a in the denominator;
  * pre-images of z^2 + c against +-sqrt(w - c), and of z + a/z (a pole)
    against the quadratic formula; infinity as a pre-image; the point cap;
  * Mandelbrot centres, bond points, the parabolic root and Misiurewicz
    points at their known values; wrong-type roots rejected;
  * McMullen z^2 + a/z^2: a period-2 centre on the chosen free critical point;
  * cancellation.

Run from the repository root:
    PYTHONPATH=cdx/build python cdx/test/test_detection.py
"""

from __future__ import annotations

import cmath
import math
import re
import sys

import cdx

failures = 0
INF = complex("inf")


def check(cond: bool, what: str) -> None:
    global failures
    print(f"  [{'PASS' if cond else 'FAIL'}] {what}")
    if not cond:
        failures += 1


def close(a: complex, b: complex, tol: float) -> bool:
    return abs(a - b) <= tol * max(1.0, abs(b))


def same_set(xs, ys, tol: float) -> bool:
    xs, ys = list(xs), list(ys)
    if len(xs) != len(ys):
        return False
    for x in xs:
        j = min(range(len(ys)), key=lambda k: abs(ys[k] - x))
        if abs(ys[j] - x) > tol * max(1.0, abs(x)):
            return False
        ys.pop(j)
    return True


def jet_matches_fd(m, z: complex, a: complex, what: str) -> None:
    j = m.jet(z, a)
    h = 1e-6
    fz = (m.eval(z + h, a) - m.eval(z - h, a)) / (2 * h)
    fa = (m.eval(z, a + h) - m.eval(z, a - h)) / (2 * h)
    fzz = (m.deriv(z + h, a) - m.deriv(z - h, a)) / (2 * h)
    fza = (m.deriv(z, a + h) - m.deriv(z, a - h)) / (2 * h)
    ok = (close(j["f"], m.eval(z, a), 1e-13) and close(j["fz"], fz, 1e-7)
          and close(j["fzz"], fzz, 1e-6) and close(j["fa"], fa, 1e-7)
          and close(j["fza"], fza, 1e-6) and j["fa"] == m.param_deriv(z, a))
    check(ok, f"{what}: jet (f, f_z, f_zz, f_a, f_za) matches finite differences")


def main() -> None:
    print("=== cdx detection tests ===")

    # ---- the exact derivative in a ------------------------------------------------------
    print("\nparameter derivative (exact):")
    mandel = cdx.RationalMap.mandelbrot()
    check(mandel.has_parameter() and mandel.param_deriv(0.3 + 0.1j, 0.2j) == 1,
          "z^2 + a: df/da = 1")
    jet_matches_fd(mandel, 0.3 + 0.1j, -0.4 + 0.2j, "z^2 + a")
    jet_matches_fd(cdx.RationalMap.mcmullen(3), 0.7 - 0.4j, 0.05 + 0.02j, "z^3 + a/z^3 (pole term)")
    moving = cdx.RationalMap("moving pole")
    moving.add_poly(1 + 0j, 2, 0)
    moving.add_pole(0j, 0.5 + 0j, 2, 1)
    moving.pole_terms()[0].location_is_param = True
    jet_matches_fd(moving, 1.1 + 0.3j, 0.2 - 0.1j, "z^2 + 0.5a/(z - a)^2 (pole moving with a)")
    pq = cdx.RationalMap.from_expression("(z^3 + a*z)/(a*z^2 + 1)", "", {})
    check(pq.is_pq_backed() and pq.has_parameter(), "a P/Q map with a in P and Q")
    jet_matches_fd(pq, 0.6 + 0.2j, 0.3 + 0.4j, "(z^3 + a z)/(a z^2 + 1) (P/Q)")
    check(not cdx.RationalMap.from_expression("z^2 - 1", "", {}).has_parameter(),
          "a map with no parameter says so")

    # ---- pre-images ------------------------------------------------------------------------
    print("\npre-images:")
    c, w = -0.12 + 0.74j, 0.3 + 0.2j
    pre = cdx.preimages(mandel, c, w, 2)
    level1 = [cmath.sqrt(w - c), -cmath.sqrt(w - c)]
    level2 = [s * cmath.sqrt(u - c) for u in level1 for s in (1, -1)]
    check(len(pre.levels) == 2 and same_set(pre.levels[0], level1, 1e-12)
          and same_set(pre.levels[1], level2, 1e-12) and pre.total == 6 and not pre.capped,
          "z^2 + c: depth-2 pre-images are +-sqrt(+-sqrt(w - c) - c) to 1e-12")
    zpa = cdx.RationalMap.from_expression("z + a/z", "", {})
    a, w = 0.3 - 0.1j, 1.2 + 0.5j
    disc = cmath.sqrt(w * w - 4 * a)
    pre = cdx.preimages(zpa, a, w, 1)
    check(same_set(pre.levels[0], [(w + disc) / 2, (w - disc) / 2], 1e-12),
          "z + a/z (a pole at 0): pre-images of w solve z^2 - w z + a = 0")
    pre = cdx.preimages(zpa, a, INF, 2)
    inf_count = sum(1 for lvl in pre.levels for z in lvl if not cmath.isfinite(z))
    check(same_set([z for z in pre.levels[0] if cmath.isfinite(z)], [0j], 1e-14) and inf_count == 1,
          "pre-images of infinity: the pole 0, and infinity itself (reported once, not iterated)")
    check(all(abs(zpa.eval(z, a)) < 1e-6 for z in pre.levels[1]),
          "...whose own pre-images (level 2) map to 0")
    pre = cdx.preimages(mandel, c, 0.1j, 6, max_points=50)
    check(pre.capped and pre.total <= 50 and pre.total >= 30,
          f"the point cap stops the d^k growth and says so ({pre.total} points)")
    pre = cdx.preimages(mandel, c, 0.1j, 5)
    check(pre.total == 2 + 4 + 8 + 16 + 32 and pre.max_residual < 1e-12,
          f"uncapped depth 5: 62 points, each mapping to its parent (max residual {pre.max_residual:.1e})")

    # ---- centres ---------------------------------------------------------------------------
    print("\ncentres (Mandelbrot):")
    known3 = [-0.12256116687665 + 0.74486176661974j, -1.75487766624670 + 0j,
              -0.12256116687665 - 0.74486176661974j]
    found = [cdx.find_centre(mandel, a0, 3) for a0 in (-0.1 + 0.7j, -1.7, -0.1 - 0.7j)]
    check(all(r.converged for r in found)
          and all(close(r.a, k, 1e-12) for r, k in zip(found, known3)),
          "period 3: -0.12256 + 0.74486i, -1.75488, and the conjugate, to 1e-12")
    r = cdx.find_centre(mandel, -1.31, 4)
    check(r.converged and close(r.a, -1.31070264133683, 1e-12), "period 4 near -1.31: -1.31070264133683")
    check(re.fullmatch(r"Newton, residual \d+e[-+]\d+, \d+ its?", r.certainty) is not None,
          f"each result says how it was obtained ({r.certainty!r})")
    check(r.critical_index == 0 and abs(r.multiplier) < 1e-10, "...on critical point #0, superattracting")
    r = cdx.find_centre(mandel, 0.01, 2)
    check(not r.converged and "period 1" in r.message,
          "a root of lower period is rejected: the period must be minimal")
    check(cdx.detected_period(mandel, -0.12 + 0.74j, 0) == 3 and cdx.detected_period(mandel, 1.0, 0) == 0,
          "the default period is the one detected at a (0 when the critical orbit escapes)")

    # ---- bifurcation points ----------------------------------------------------------------
    print("\nbifurcation points (Mandelbrot):")
    r = cdx.find_bifurcation(mandel, 0, 1, 1, 2)
    check(r.converged and close(r.a, -0.75, 1e-12) and close(r.multiplier, -1, 1e-10),
          "main cardioid, 1/2 bond: a = -0.75 (multiplier -1)")
    r = cdx.find_bifurcation(mandel, 0, 1, 1, 3)
    check(r.converged and close(r.a, -0.125 + 0.649519052838329j, 1e-12),
          "1/3 bond: a = -0.125 + 0.649519052838329i")
    r = cdx.find_bifurcation(mandel, -1.75, 3, 0, 1)
    check(r.converged and r.kind == "root" and close(r.a, -1.75, 1e-7),
          f"root of the period-3 component near -1.75: -1.75 (got {r.a.real:.12f}, {r.certainty})")
    bd = cdx.component_boundary(mandel, 0, 1, 0, 64)
    # main cardioid: a = lambda/2 - lambda^2/4, i.e. |1 - sqrt(1 - 4a)| = 1
    check(len(bd) >= 60 and all(abs(abs(1 - cmath.sqrt(1 - 4 * p)) - 1) < 1e-8 for p in bd),
          f"component boundary of the main cardioid lies on |lambda| = 1 ({len(bd)} points)")

    # ---- Misiurewicz points -------------------------------------------------------------------
    print("\nMisiurewicz points (Mandelbrot):")
    r = cdx.find_misiurewicz(mandel, 0.05 + 0.95j, 2, 2)
    check(r.converged and close(r.a, 1j, 1e-12) and r.preperiod == 2 and r.period == 2
          and abs(r.multiplier) > 1,
          f"a = i is type (2, 2), landing on a repelling 2-cycle (|lambda| = {abs(r.multiplier):.3f})")
    r = cdx.find_misiurewicz(mandel, -1.95, 2, 1)
    check(r.converged and close(r.a, -2, 1e-12) and close(r.multiplier, 4, 1e-10),
          "a = -2 is type (2, 1): 0 -> -2 -> 2 -> 2, lambda = 4")
    r = cdx.find_misiurewicz(mandel, -1.99, 3, 1)
    check(not r.converged or not close(r.a, -2, 1e-6),
          "asking for (3, 1) near -2 never returns -2, a point of smaller pre-period")
    if r.converged:
        check(close(r.a, -1.5436890126920764, 1e-10), "...it finds the (3, 1) point -1.543689")

    # ---- a rational family: McMullen z^2 + a/z^2 ------------------------------------------------
    print("\nMcMullen z^2 + a/z^2:")
    mc = cdx.RationalMap.mcmullen(2)
    a0 = -0.17 - 0.15j
    idx = cdx.choose_critical_index(mc, a0)
    check(cdx.detected_period(mc, a0, idx) == 2, "period 2 is detected at a0 = -0.17 - 0.15i")
    r = cdx.find_centre(mc, a0, 2, idx)
    f = lambda z: z * z + r.a / (z * z)  # noqa: E731
    check(r.converged and abs(r.z ** 4 - r.a) < 1e-12 and abs(f(f(r.z)) - r.z) < 1e-12
          and r.critical_index == idx,
          f"a period-2 centre on a FREE critical point (c^4 = a), a = {r.a:.6f}")
    check(abs(r.a - a0) < 0.05 and r.a.imag < 0,
          "...the centre of the component a0 is in, not its conjugate (the critical point "
          "chosen is the one on the cycle, not merely a non-escaping one)")
    bond = cdx.find_bifurcation(mc, r.a, 2, 1, 2, idx)
    bd = cdx.component_boundary(mc, r.a, 2, idx, 128)

    def winding(points, p):
        return round(sum(cmath.phase((points[(i + 1) % len(points)] - p) / (points[i] - p))
                         for i in range(len(points))) / (2 * math.pi))
    check(bond.converged and len(bd) > 100 and winding(bd, r.a) == 1
          and min(abs(b - bond.a) for b in bd) < 0.02,
          "its 1/2 bond point lies on the boundary of THAT component (|lambda| = 1 winds once "
          "around the centre)")

    # ---- cancellation ------------------------------------------------------------------------
    print("\ncancellation:")
    token = cdx.CancelToken()
    token.cancel()
    r = cdx.find_centre(mandel, -0.1 + 0.7j, 3, 0, token)
    pre = cdx.preimages(mandel, c, 0.1j, 4, cancel=token)
    check(r.cancelled and not r.converged and pre.cancelled,
          "a cancelled token stops a finder; nothing is reported as found")

    print(f"\n{'ALL CHECKS PASSED' if failures == 0 else 'SOME CHECKS FAILED'} "
          f"({failures} failure{'' if failures == 1 else 's'})")
    sys.exit(0 if failures == 0 else 1)


if __name__ == "__main__":
    main()
