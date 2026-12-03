"""Common factors of P and Q are cancelled before analysis
(notes/prompts/2026-12-02-E-cancellation.md; RationalMap::pq_reduction).

The parser keeps a fraction as typed, so ((z^2-1)/(2z-2))^2 arrives as
(z^2-1)^2 / (4 (z-1)^2): degree 4, where the map is (z+1)^2/4. Before the
reduction it reported four scattered fixed points near 1 (two "attracting",
two "repelling"), critical points at the cancelled root, 4 pre-images,
L undefined, and 0/0 around z = 1. These are the properties that pin it:

  * the constant factor: degree, the parabolic fixed point once, critical
    points, pre-images, L and renders all those of (z+1)^2/4;
  * a factor that moves with a, (z-a)(z^2+a)/(z-a): z^2 + a at every a,
    evaluation included (its critical value a IS the cancelled point);
  * a cancellation at one isolated a (Kim at a = -1) stays degenerate;
  * a multiple fixed point is reported once, with multiplier exactly 1 --
    and two distinct near-parabolic fixed points 1e-6 apart stay two;
  * maps without a common factor (every Library family) are not touched.

Run: PYTHONPATH=cdx/build python cdx/test/test_cancellation.py
"""
from __future__ import annotations

import math
import sys

import numpy as np

import cdx

failures = 0
INF = complex(math.inf, 0)


def check(cond: bool, what: str) -> None:
    global failures
    print(f"  [{'PASS' if cond else 'FAIL'}] {what}")
    if not cond:
        failures += 1


def rmap(expr: str, param: str = "") -> cdx.RationalMap:
    return cdx.RationalMap.from_expression(expr, param, {}, expr)


def finite(points) -> list[complex]:
    return [complex(p) for p in points if math.isfinite(complex(p).real)]


def level1(m: cdx.RationalMap, a: complex, w: complex) -> list[complex]:
    return [complex(z) for lvl in cdx.preimages(m, a, w, 1).levels for z in lvl]


def julia(m: cdx.RationalMap, a: complex) -> np.ndarray:
    st = cdx.RenderSettings()
    st.max_iter = 200
    r = cdx.Renderer(map=cdx.Map.custom(m, a), viewport=cdx.Viewport(complex(-0.5, 0.0), 2.5, 96),
                     settings=st)
    return np.asarray(r.render_julia())


def test_constant_factor() -> None:
    print("\n((z^2-1)/(2*z-2))^2 -- the factor (z-1)^2 does not move:")
    m, ref = rmap("((z^2-1)/(2*z-2))^2"), rmap("(z+1)^2/4")
    red = m.pq_reduction()
    check(red.kind == "constant" and red.roots == [1 + 0j] and list(red.multiplicities) == [2]
          and red.original_degree == 4,
          f"reduction: {red.kind}, roots {list(red.roots)} x {list(red.multiplicities)}, "
          f"was degree {red.original_degree}")
    check(m.degree(0j) == 2, f"degree 2 (was 4): {m.degree(0j)}")
    check(m.to_formula() == "((z^2-1)/(2*z-2))^2", f"the formula stays as typed: {m.to_formula()!r}")
    fps = m.fixed_points(0j)
    fin = [f for f in fps if math.isfinite(f.point.real)]
    check(len(fin) == 1 and abs(fin[0].point - 1) < 1e-12 and fin[0].multiplicity == 2
          and abs(fin[0].multiplier - 1) < 1e-12,
          "one finite fixed point: 1, ×2, |λ − 1| < 1e-12 "
          f"({[(complex(f.point), f.multiplicity, abs(f.multiplier - 1)) for f in fin]})")
    inf = [f for f in fps if not math.isfinite(f.point.real)]
    check(len(inf) == 1 and inf[0].multiplier == 0, "∞ is a superattracting fixed point")
    crit = m.critical_points(0j)
    check(sorted(finite(crit), key=abs) == [-1 + 0j] and len(crit) == 2 and not math.isfinite(crit[1].real),
          f"critical points {{−1, ∞}} only: {[complex(c) for c in crit]}")
    w = complex(0.37, 0.21)
    pre = level1(m, 0j, w)
    check(len(pre) == 2 and all(abs(m.eval(z, 0j) - w) < 1e-12 for z in pre),
          f"2 pre-images of a generic w, each mapping to w: {pre}")
    L, Lref = cdx.polynomial_lyapunov_exponent(m, 0j), cdx.polynomial_lyapunov_exponent(ref, 0j)
    check(L.ok and abs(L.value - Lref.value) < 1e-12,
          f"L defined (exact) and equal to L of (z+1)^2/4 to 1e-12: {L.value} vs {Lref.value}")
    near = [m.eval(1 + d, 0j) for d in (0.0, 1e-9, -1e-7j, 1e-5)]
    check(all(abs(v - ((2 + d) ** 2) / 4) < 1e-12 for v, d in zip(near, (0.0, 1e-9, -1e-7j, 1e-5))),
          f"no 0/0 at or near z = 1: f(1) = {near[0]}, f(1 + 1e-9) = {near[1]}")
    check(np.array_equal(julia(m, 0j), julia(ref, 0j)), "renders identical to (z+1)^2/4 (Julia, CPU)")
    check(m.is_polynomial_structurally(), "the reduced map is a polynomial (so the GPU takes it)")
    print("\n(z^2-1)*(z-a)/((z-1)*(z+2)) -- a constant factor in a family with a parameter:")
    f = rmap("(z^2-1)*(z-a)/((z-1)*(z+2))", "a")
    g = rmap("(z+1)*(z-a)/(z+2)", "a")
    ok = f.pq_reduction().kind == "constant"
    for a in (0.5j, complex(-0.3, 0.8), 2.0):
        ok = ok and f.degree(a) == 2 and abs(f.eval(0.7 + 0.1j, a) - g.eval(0.7 + 0.1j, a)) < 1e-14
        cf = sorted(finite(f.critical_points(a)), key=lambda z: (z.real, z.imag))
        cg = sorted(finite(g.critical_points(a)), key=lambda z: (z.real, z.imag))
        ok = ok and len(cf) == len(cg) and all(abs(x - y) < 1e-12 for x, y in zip(cf, cg))
    check(ok, "reduced once for every a: degree, values and critical points (to 1e-12) those of "
              "(z+1)(z-a)/(z+2)")


def test_moving_factor() -> None:
    print("\n(z-a)*(z^2+a)/(z-a) -- the factor (z-a) moves with a:")
    m, ref = rmap("(z-a)*(z^2+a)/(z-a)", "a"), cdx.RationalMap.mandelbrot()
    check(m.pq_reduction().kind == "moving", f"reduction kind: {m.pq_reduction().kind}")
    for a in (complex(0.3, 0.2), -0.7j, 1.1):
        fx = sorted(finite(f.point for f in m.fixed_points(a)), key=lambda z: (z.real, z.imag))
        fr = sorted(finite(f.point for f in ref.fixed_points(a)), key=lambda z: (z.real, z.imag))
        check(m.degree(a) == 2 and len(fx) == 2 and all(abs(x - y) < 1e-12 for x, y in zip(fx, fr)),
              f"a = {a}: degree 2, fixed points those of z^2 + a ({fx})")
    ok = True
    for a in (complex(0.3, 0.2), -0.7j, 1.1, -1.0, 0.25):
        L, Lr = cdx.polynomial_lyapunov_exponent(m, a), cdx.polynomial_lyapunov_exponent(ref, a)
        ok = ok and L.ok and abs(L.value - Lr.value) < 1e-12 and abs(m.eval(a, a) - (a * a + a)) < 1e-14
    check(ok, "L(a) and f(a) those of z^2 + a at 5 a (the critical value a is the cancelled point)")
    check(m.pq_reduction().reduced_polynomial and cdx.polynomial_escape_certified(m)
          and not rmap("(z-a)*(z^2+1)/((z-a)*(z+2))", "a").is_polynomial_structurally(),
          "what is left is a polynomial at every a, so the exact L(a) applies (and only then)")
    j = m.jet(0.4 + 0.1j, 0.3 + 0.2j)
    jr = ref.jet(0.4 + 0.1j, 0.3 + 0.2j)
    check(abs(j["f"] - jr["f"]) < 1e-13 and abs(j["fz"] - jr["fz"]) < 1e-13
          and abs(j["fa"] - jr["fa"]) < 1e-8,
          f"the jet (f, f_z, f_a) matches z^2 + a (f_a by a central difference: "
          f"{abs(j['fa'] - jr['fa']):.1e})")
    common = m.pq_common_factor(0.3 + 0.2j)
    check(len(common) == 1 and abs(common[0].point - (0.3 + 0.2j)) < 1e-12,
          f"the factor that cancels at a = 0.3+0.2i is (z − a): {[complex(c.point) for c in common]}")


def test_isolated() -> None:
    print("\nKim, (z^2+a)/(z^2-1) -- a shared root only at a = −1:")
    kim = rmap("(z^2+a)/(z^2-1)", "a")
    check(kim.pq_reduction().kind == "none", "not reduced: no common factor at a generic a")
    check(kim.degree(-1) == 2 and kim.degree(-0.9) == 2,
          "degree 2 at a = −1 as before (a degenerate parameter, left as one)")
    check(not cdx.estimate_lyapunov_exponent(kim, -1).ok, "L at a = −1 still undefined")


def test_multiple_fixed_points() -> None:
    print("\nMultiple fixed points, reported once:")
    m = rmap("z^2 + 1/4")
    fin = [f for f in m.fixed_points(0j) if math.isfinite(f.point.real)]
    check(len(fin) == 1 and abs(fin[0].point - 0.5) < 1e-12 and fin[0].multiplicity == 2
          and fin[0].multiplier == 1,
          f"z^2 + 1/4: ½, ×2, λ = 1 ({[(complex(f.point), f.multiplicity, complex(f.multiplier)) for f in fin]})")
    d = 5e-7   # fixed points ½ ± d of z^2 + 1/4 − d^2: distinct, 1e-6 apart
    m = rmap(f"z^2 + {0.25 - d * d!r}")
    fin = [f for f in m.fixed_points(0j) if math.isfinite(f.point.real)]
    check(len(fin) == 2 and all(f.multiplicity == 1 for f in fin)
          and abs(abs(fin[0].point - fin[1].point) - 2 * d) < 1e-9,
          f"two near-parabolic fixed points 1e-6 apart stay two: "
          f"{[(complex(f.point), f.multiplicity) for f in fin]}")
    m = rmap("z + (z-1)^3")   # a triple fixed point at 1
    fin = [f for f in m.fixed_points(0j) if math.isfinite(f.point.real)]
    check(len(fin) == 1 and fin[0].multiplicity == 3 and abs(fin[0].point - 1) < 1e-10,
          f"z + (z−1)^3: 1, ×3 ({[(complex(f.point), f.multiplicity) for f in fin]})")
    m = rmap("z^2 - 1")
    check(all(f.multiplicity == 1 for f in m.fixed_points(0j)), "simple fixed points keep multiplicity 1")


def test_untouched() -> None:
    print("\nMaps without a common factor are not touched:")
    lib = cdx.FamilyLibrary.with_defaults()
    kinds = {name: lib.find(name).pq_reduction().kind for name in lib.names()}
    check(all(k == "none" for k in kinds.values()), f"every built-in family: no reduction ({kinds})")
    for expr in ("z^2 + a", "(z^3 - 1)/(3*z^2)", "z^2 + a/z^2", "(z^2+a)/(z^2-1)"):
        m = rmap(expr, "a" if "a" in expr else "")
        check(m.pq_reduction().kind == "none" and not m.pq_reduction().failure, f"{expr}: none")


def main() -> None:
    print("=== Common factors of P and Q (PQReduction) ===")
    test_constant_factor()
    test_moving_factor()
    test_isolated()
    test_multiple_fixed_points()
    test_untouched()
    print(f"\n{'ALL CHECKS PASSED' if failures == 0 else 'SOME CHECKS FAILED'} ({failures} failures)")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
