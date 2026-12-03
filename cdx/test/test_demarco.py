"""DeMarco's exact formula for L(f) on rational maps
(notes/prompts/2026-11-30-D-demarco.md; cdx/lyapunov.hpp, demarco_parts).

  L(f) + log d = sum_j G_F(c^_j) - (2/d) log|Res F|

The properties that pin it:
  * z^d: L = log d to 1e-12, and |Res(z^d, w^d)| = 1 (the normalization);
  * polynomials entered as rational maps agree with B's exact formula;
  * McMullen, Newton for z^3 - 1 and Kim agree with the (independent)
    backward-orbit estimator within 3 standard errors at M = 20 000;
  * L is a conjugacy invariant: L(phi f phi^-1) = L(f) for a Moebius phi
    that moves infinity -- which catches a wrong treatment of infinity as a
    critical point or of the kappa normalization;
  * the bifurcation mass of z^2 + a/z^2 in a large square equals the slope
    of L against log|a| far out (measured, not assumed);
  * kappa agrees at two generic points on every Library family.

Run: PYTHONPATH=cdx/build python cdx/test/test_demarco.py
"""
from __future__ import annotations

import cmath
import math
import sys

import numpy as np

import cdx

failures = 0


def check(cond: bool, what: str) -> None:
    global failures
    print(f"  [{'PASS' if cond else 'FAIL'}] {what}")
    if not cond:
        failures += 1


def rmap(expr: str, param: str = "") -> cdx.RationalMap:
    return cdx.RationalMap.from_expression(expr, param, {}, expr)


def cplx(z: complex) -> str:
    return f"({z.real!r}+({z.imag!r})*i)"


def test_power_maps() -> None:
    print("\nz^d:")
    for d in (2, 3, 5):
        L = cdx.lyapunov_exact_rational(rmap(f"z^{d}"), 0j)
        check(L.ok and L.demarco and abs(L.value - math.log(d)) < 1e-12,
              f"z^{d}: L = log {d} to 1e-12 ({L.value - math.log(d):.1e})")
        N = [0j] * d + [1 + 0j]
        D = [1 + 0j] + [0j] * d
        check(abs(cdx.log_abs_homogeneous_resultant(N, D, d)) < 1e-15, f"|Res(z^{d}, w^{d})| = 1")
        t = 0.7 - 1.3j
        lr = cdx.log_abs_homogeneous_resultant([t * c for c in N], [t * c for c in D], d)
        check(abs(lr - 2 * d * math.log(abs(t))) < 1e-13, f"Res(tF) = t^{2 * d} Res F")


def test_polynomials() -> None:
    print("\nPolynomials entered as rational maps (vs B's exact formula):")
    rng = np.random.default_rng(7)
    worst = 0.0
    m = rmap("z^2 + a", "a")
    for _ in range(5):
        a = complex(*rng.uniform(-2, 2, 2))
        worst = max(worst, abs(cdx.lyapunov_exact_rational(m, a).value
                               - cdx.polynomial_lyapunov_exponent(m, a).value))
    check(worst < 1e-10, f"z^2 + a at 5 random a: agree to 1e-10 (worst {worst:.1e})")
    m, worst = rmap("3*z^3 + a*z + 1", "a"), 0.0
    for _ in range(3):
        a = complex(*rng.uniform(-2, 2, 2))
        worst = max(worst, abs(cdx.lyapunov_exact_rational(m, a).value
                               - cdx.polynomial_lyapunov_exponent(m, a).value))
    check(worst < 1e-10, f"3z^3 + az + 1 at 3 random a (non-monic): agree to 1e-10 (worst {worst:.1e})")


def test_against_estimator() -> None:
    print("\nRational families vs the backward-orbit estimator (M = 20 000, B's seed):")
    cases = [("(z^4+a)/z^2", "a", [complex(0.05, 0.3), 0.1, complex(-0.2, 0.15)]),
             ("(2*z^3+1)/(3*z^2)", "", [0j]),
             ("(z^2+a)/(z^2-1)", "a", [0.3 + 0j, complex(-0.4, 0.9), complex(2.0, -1.0)])]
    for expr, param, avals in cases:
        m = rmap(expr, param)
        for a in avals:
            ex = cdx.lyapunov_exact_rational(m, a)
            es = cdx.estimate_lyapunov_exponent(m, a, samples=20000)
            check(ex.ok and es.ok and abs(ex.value - es.value) < 3 * es.std_error,
                  f"{expr} at a = {a}: DeMarco {ex.value:.5f}, estimator {es.value:.5f} ± "
                  f"{es.std_error:.5f} ({abs(ex.value - es.value) / es.std_error:.1f} se)")
    # The values worked out before the prompt was written (a finite-difference det F').
    m = rmap("(z^4+a)/z^2", "a")
    check(abs(cdx.lyapunov_exact_rational(m, complex(0.05, 0.3)).value - 1.09416) < 1e-5
          and abs(cdx.lyapunov_exact_rational(rmap("(2*z^3+1)/(3*z^2)"), 0j).value - 0.89588) < 1e-5,
          "McMullen at 0.05+0.3i is 1.09416 and Newton for z^3 - 1 is 0.89588 (the prompt's table)")


def conjugate(expr: str, alpha: complex, beta: complex, gamma: complex, delta: complex) -> str:
    """phi o f o phi^-1 with phi(z) = (alpha z + beta)/(gamma z + delta)."""
    inv = f"(({cplx(delta)})*z-({cplx(beta)}))/(-({cplx(gamma)})*z+({cplx(alpha)}))"
    f_inv = "(" + expr.replace("z", "(" + inv + ")") + ")"
    return f"(({cplx(alpha)})*{f_inv}+({cplx(beta)}))/(({cplx(gamma)})*{f_inv}+({cplx(delta)}))"


def test_conjugation() -> None:
    print("\nInvariance under Moebius conjugation (infinity moves):")
    rng = np.random.default_rng(11)
    for expr in ("(z^2+0.3)/(z^2-1)", "(2*z^3+1)/(3*z^2)", "z^2 - 1"):
        # A well-conditioned phi: a nearly singular one (|det| << its
        # entries) makes the PARSED conjugate itself inaccurate -- its
        # critical points miss phi(0), phi(inf) by ~1e-10 and L moves by
        # ~1e-9 through Res, the input's error, not the formula's.
        while True:
            alpha, beta, gamma, delta = (complex(*rng.uniform(-1, 1, 2)) for _ in range(4))
            size = abs(alpha) ** 2 + abs(beta) ** 2 + abs(gamma) ** 2 + abs(delta) ** 2
            if abs(alpha * delta - beta * gamma) >= size / 4 and abs(gamma) > 0.2:   # moves infinity
                break
        g = rmap(conjugate(expr, alpha, beta, gamma, delta))
        f = rmap(expr)
        Lf, Lg = cdx.lyapunov_exact_rational(f, 0j), cdx.lyapunov_exact_rational(g, 0j)
        P = cdx.demarco_parts(g, 0j)
        check(Lf.ok and Lg.ok and abs(Lf.value - Lg.value) < 1e-10,
              f"{expr}: L(f) = L(phi f phi^-1) to 1e-10 ({Lf.value:.12f} vs {Lg.value:.12f}; the "
              f"conjugate has {P.finite_critical} finite + {P.infinite_critical} infinite critical points)")


def test_bifurcation_mass() -> None:
    print("\nBifurcation mass of z^2 + a/z^2 against the slope of L at |a| = 100:")
    m = rmap("(z^4+a)/z^2", "a")
    angles = [2 * math.pi * k / 16 + 0.1 for k in range(16)]
    slope = float(np.mean([(cdx.lyapunov_exact_rational(m, 200 * cmath.exp(1j * t)).value
                            - cdx.lyapunov_exact_rational(m, 100 * cmath.exp(1j * t)).value) / math.log(2)
                           for t in angles]))
    print(f"    measured slope dL/dlog|a| = {slope:.6f}")
    # The locus sits well inside |a| < 1; on [-R, R]^2 the 5-point Laplacian
    # summed over the interior telescopes to the boundary flux.
    R, res = 3.0, 256
    r = cdx.Renderer(map=cdx.Map.custom(m, 0j), viewport=cdx.Viewport(0j, R, res),
                     settings=cdx.RenderSettings())
    L, _se, _ex = r.render_parameter_lyapunov_exponent()
    L = np.asarray(L)
    h = 2 * R / (res - 1)
    lap = L[2:, 1:-1] + L[:-2, 1:-1] + L[1:-1, 2:] + L[1:-1, :-2] - 4 * L[1:-1, 1:-1]
    mass = float(np.nansum(lap)) / (2 * math.pi)
    check(int(np.isnan(L).sum()) == 0, "no undefined pixel in the view (an even grid misses a = 0)")
    check(abs(mass - slope) < 0.02 * abs(slope),
          f"mass in [−{R:g}, {R:g}]² = {mass:.5f}, slope {slope:.5f}: within 2 % "
          f"({100 * abs(mass - slope) / abs(slope):.2f} %)")


def test_kappa_library() -> None:
    print("\nkappa at two generic points, every Library family:")
    lib = cdx.FamilyLibrary.with_defaults()
    worst, bad = 0.0, []
    for name in lib.names():
        m = lib.find(name)
        for a in (complex(0.31, 0.17), complex(-0.8, 0.45), complex(1.7, -0.6)):
            P = cdx.demarco_parts(m, a)
            if not P.ok or P.finite_critical + P.infinite_critical != 2 * P.d - 2:
                bad.append((name, a, P.failure))
            worst = max(worst, P.kappa_mismatch)
    check(not bad and worst < 1e-10,
          f"all {len(lib.names())} families at 3 a: kappa agrees to 1e-10 (worst {worst:.1e}) {bad}")


def test_degenerate() -> None:
    print("\nDegenerate parameters:")
    kim = rmap("(z^2+a)/(z^2-1)", "a")
    P = cdx.demarco_parts(kim, -1)
    check(not cdx.lyapunov_exact_rational(kim, -1).ok and not P.ok and "Res F = 0" in P.failure,
          f"Kim at a = −1: undefined ({P.failure})")
    near = [cdx.lyapunov_exact_rational(kim, -1 + 1e-3 * cmath.exp(1j * t)) for t in (0.3, 1.9, 4.0)]
    check(all(L.ok and math.isfinite(L.value) for L in near),
          f"1e-3 away: finite ({[round(L.value, 5) for L in near]})")
    check(not cdx.lyapunov_exact_rational(rmap("(z^4+a)/z^2", "a"), 0j).ok,
          "McMullen at a = 0 (z^4/z^2: N and D share z^2): undefined")


def main() -> None:
    print("=== DeMarco's formula for L(f) ===")
    test_power_maps()
    test_polynomials()
    test_against_estimator()
    test_conjugation()
    test_bifurcation_mass()
    test_kappa_library()
    test_degenerate()
    print(f"\n{'ALL CHECKS PASSED' if failures == 0 else 'SOME CHECKS FAILED'} ({failures} failures)")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
