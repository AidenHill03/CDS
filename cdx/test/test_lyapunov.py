"""test_lyapunov.py -- the orbit Lyapunov exponent kernel (cdx/lyapunov.hpp)
through the bindings: cdx.lyapunov_orbit and cdx.spherical_derivative.

Properties and hand-checked values, not golden images:
  * f# against its definition |f'|(1+|z|^2)/(1+|f|^2) from eval/deriv at
    ordinary points, and its invariance under the isometry z -> 1/z
    (g(w) = 1/f(1/w) has g#(w) = f#(1/w)) -- which is what makes the
    two-chart evaluation legitimate;
  * z^2 + a at a = 0.2: the attracting fixed point's log(1 - sqrt(0.2));
  * z^2 on |z| = 1: f# = 2 exactly, both metrics. The FORWARD orbit only
    stays on the circle for a few dozen steps: |z| = 1 is the (repelling)
    Julia set, the rounding error doubles every step, and by step ~55 the
    orbit has left for 0 or infinity. So log 2 is checked over the first
    25 steps (B = 0), not at N = 1000;
  * Misiurewicz a = i: the critical orbit lands on the repelling 2-cycle
    {-1+i, -i}: chi = (1/2) log(4 sqrt 2), the same in both metrics;
  * a = -1: the critical point is periodic: -inf, flagged superattracting;
  * poles: f# is finite at a pole and at infinity. The Newton map
    (z^2+1)/(2z) sends its pole 0 to infinity, a repelling fixed point
    (multiplier 2 in the w = 1/z chart): chi = log 2 exactly. For
    z^2 + 1/z (the prompt's example) infinity is SUPERattracting (local
    degree 2), so an orbit through the pole 0 has chi = -inf -- finite
    terms, NaN-free, and correctly flagged rather than finite;
  * Euclidean escape: positive outside M (the classic pictures), while
    the spherical value is -inf (infinity is superattracting);
  * L(f) (Part 3): log 2 for z^2 and z^2 - 1; the exact polynomial formula
    against the backward-orbit estimate to 3 significant digits on three
    polynomials, one non-monic; L >= (1/2) log d on rational maps.

Run from the repository root:
    PYTHONPATH=cdx/build python cdx/test/test_lyapunov.py
"""

from __future__ import annotations

import cmath
import math
import random
import sys

import cdx

failures = 0


def check(cond: bool, what: str) -> None:
    global failures
    print(f"  [{'PASS' if cond else 'FAIL'}] {what}")
    if not cond:
        failures += 1


def rmap(expr: str, param: str = "a") -> cdx.RationalMap:
    return cdx.RationalMap.from_expression(expr, param, {})


def sharp_by_definition(m: cdx.RationalMap, a: complex, z: complex) -> float:
    fz, dz = m.eval(z, a), m.deriv(z, a)
    return abs(dz) * (1 + abs(z) ** 2) / (1 + abs(fz) ** 2)


INF = complex(math.inf, 0)


def main() -> None:
    rng = random.Random(7)
    print("=== Lyapunov exponents: the kernel ===")

    print("\nThe spherical derivative:")
    maps = [("z^2+a", 0.3 + 0.1j), ("(z^2+a)/(z^2-1)", 0.4 - 0.2j), ("z^3+a/z^3", 0.05j),
            ("(z^3-a)/(3*z^2)", 1.0)]
    worst = 0.0
    for expr, a in maps:
        m = rmap(expr)
        for _ in range(200):
            z = complex(rng.uniform(-2, 2), rng.uniform(-2, 2))
            want = sharp_by_definition(m, a, z)
            if 1e-3 < want < 1e3:
                worst = max(worst, abs(cdx.spherical_derivative(m, a, z) - want) / want)
    check(worst < 1e-11, f"f# == |f'|(1+|z|²)/(1+|f|²) at 800 ordinary points (worst rel. {worst:.1e})")

    # g(w) = 1/f(1/w): conjugating by the isometry 1/z must not change f#.
    worst = 0.0
    for expr, recip in [("z^2+a", "w^2/(1+a*w^2)"), ("(z^2+a)/(z^2-1)", "(1-w^2)/(1+a*w^2)")]:
        f, g = rmap(expr), rmap(recip.replace("w", "z"))
        a = 0.3 + 0.2j
        for _ in range(200):
            w = complex(rng.uniform(-3, 3), rng.uniform(-3, 3))
            fs, gs = cdx.spherical_derivative(f, a, 1 / w), cdx.spherical_derivative(g, a, w)
            worst = max(worst, abs(fs - gs) / max(gs, 1e-300))
    check(worst < 1e-11, f"g#(w) == f#(1/w) for g = 1/f(1/w) (worst rel. {worst:.1e})")

    print("\nz² + a, a = 0.2 (attracting fixed point (1 − √0.2)/2):")
    mb = rmap("z^2+a")
    want = math.log(1 - math.sqrt(0.2))
    r = cdx.lyapunov_orbit(mb, 0.2, 0j, 100, 1000)
    check(abs(r.value - want) < 1e-3, f"finite-time χ = {r.value:.6f} vs log λ = {want:.6f} (< 1e-3)")
    check(r.terms == 900 and not r.superattracting and not r.escaped, "900 terms (k = 100 … 999), no flags")

    print("\nz² on the unit circle (θ = 0.1234567):")
    z0 = cmath.exp(2j * math.pi * 0.1234567)
    pts = [cmath.exp(2j * math.pi * k / 997) for k in range(997)]
    err = max(abs(cdx.spherical_derivative(mb, 0, z) - 2) for z in pts)
    check(err < 1e-14, f"f# = 2 on |z| = 1 to machine precision (max error {err:.1e})")
    # Off the circle by d, f# = 2 + O(d²) but |f'| = 2 + O(d): over 25 steps
    # (d <= 2^25 * 1e-16) both stay at log 2 to 1e-9.
    for metric in ("spherical", "euclidean"):
        r = cdx.lyapunov_orbit(mb, 0, z0, 0, 25, metric)
        check(abs(r.value - math.log(2)) < 1e-9,
              f"{metric}: χ over the first 25 steps = log 2 ({r.value - math.log(2):+.1e})")
    r = cdx.lyapunov_orbit(mb, 0, z0, 0, 60)
    check(abs(abs(r.last) - 1) > 1e-3,
          f"…and by step 60 rounding has pushed the orbit off the repelling circle (|z₆₀| = {abs(r.last):.3g})")

    print("\nMisiurewicz a = i (critical orbit lands on the 2-cycle {−1+i, −i}):")
    want = 0.5 * math.log(4 * math.sqrt(2))
    for metric in ("spherical", "euclidean"):
        r = cdx.lyapunov_orbit(mb, 1j, 0j, 100, 1000, metric)
        check(abs(r.value - want) < 1e-9, f"{metric}: χ = {r.value:.8f} vs ½ log(4√2) = {want:.8f}")

    print("\nSuperattracting:")
    r = cdx.lyapunov_orbit(mb, -1, 0j)
    check(r.value == -math.inf and r.superattracting, "a = −1, critical orbit {0, −1}: −∞, flagged")
    r = cdx.lyapunov_orbit(mb, 0.2, INF)
    check(r.value == -math.inf and r.superattracting, "z₀ = ∞ for a polynomial: −∞ (∞ superattracting)")
    r = cdx.lyapunov_orbit(mb, 1, 0j)
    check(r.value == -math.inf and r.superattracting,
          "spherical: an orbit escaping to ∞ (a = 1) has χ = −∞ -- correct, not a bug")

    print("\nPoles:")
    newton = rmap("(z^2+1)/(2*z)", "")
    check(abs(cdx.spherical_derivative(newton, 0, 0j) - 2) < 1e-15
          and abs(cdx.spherical_derivative(newton, 0, INF) - 2) < 1e-15,
          "Newton for z²−1: f# = 2 at the pole 0 and at ∞ (by hand: (1/f)′(0) = 2, g′(0) = 2)")
    r = cdx.lyapunov_orbit(newton, 0, 0j)
    check(abs(r.value - math.log(2)) < 1e-12 and math.isinf(r.last.real),
          f"its orbit 0 → ∞ → ∞ …: χ = log 2 ({r.value - math.log(2):+.1e}), z_N = ∞ exactly")
    f = rmap("z^2+1/z", "")
    s0 = cdx.spherical_derivative(f, 0, 0j)
    check(abs(s0 - 1) < 1e-15, f"z² + 1/z: f# at the pole 0 is finite (= 1; got {s0})")
    r = cdx.lyapunov_orbit(f, 0, 0j)
    check(r.value == -math.inf and r.superattracting and not r.nan,
          "z² + 1/z from the pole 0: lands on ∞, superattracting (local degree 2): −∞, NaN-free")
    bad = 0
    for expr, a in maps + [("z^2+1/z", 0), ("(z^2+1)/(2*z)", 0)]:
        m = rmap(expr) if "a" in expr else rmap(expr, "")
        for _ in range(200):
            z = complex(rng.uniform(-3, 3), rng.uniform(-3, 3))
            for metric in ("spherical", "euclidean"):
                v = cdx.lyapunov_orbit(m, a, z, 100, 1000, metric)
                bad += v.nan or math.isnan(v.value)
    check(bad == 0, f"2400 orbits on six maps, both metrics: no NaN ({bad})")

    print("\nEuclidean (log|f′|) in the escaping region:")
    for a in (1, 2j, -2.5, 0.3):
        r = cdx.lyapunov_orbit(mb, a, 0j, 100, 1000, "euclidean")
        check(r.escaped and r.value > 1, f"a = {a}: escapes, χ = {r.value:.2f} > 0")
    try:
        cdx.lyapunov_orbit(mb, 0, 0j, 100, 1000, "hyperbolic")
        check(False, "an unknown metric raises ValueError")
    except ValueError:
        check(True, "an unknown metric raises ValueError")

    # ---- L(f), the exponent of the measure of maximal entropy (Part 3) ----------
    print("\nL(f): exact for polynomials, estimated along backward orbits:")
    L = cdx.polynomial_lyapunov_exponent(mb, 0)
    check(L.ok and L.exact and abs(L.value - math.log(2)) < 1e-15, f"z²: L = log 2 ({L.value!r})")
    check(abs(cdx.polynomial_lyapunov_exponent(mb, -1).value - math.log(2)) < 1e-15,
          "z² − 1 (in M, critical orbit bounded): L = log 2")
    check(not cdx.polynomial_lyapunov_exponent(rmap("(z^2+a)/(z^2-1)"), 0.3).ok,
          "the exact formula refuses a map that is not a polynomial")
    # 3a against 3b on three polynomials, one non-monic (3z³ + az + 1: the
    # leading coefficient enters through G's offset log|a_d|/(d-1), which a
    # monic conjugate shows is the right normalization). M = 10^6, so the
    # estimate's standard error (~3e-4) is below the 3-digit tolerance.
    for expr, a in [("z^2+a", 0.5 + 0.5j), ("z^3-3*z+a", 0.7 + 0.2j), ("3*z^3+a*z+1", 0.5 - 0.4j)]:
        m = rmap(expr)
        ex = cdx.polynomial_lyapunov_exponent(m, a).value
        es = cdx.estimate_lyapunov_exponent(m, a, samples=1000000)
        # 3 significant digits: within half a unit of the third digit.
        sig3 = abs(es.value - ex) < 0.5 * 10.0 ** (math.floor(math.log10(abs(ex))) - 2)
        check(sig3 and abs(es.value - ex) < 3 * es.std_error,
              f"{expr} at a = {a}: exact {ex:.5f}, estimate {es.value:.5f} ± {es.std_error:.5f} "
              f"(3 significant digits, {abs(es.value - ex) / es.std_error:.1f} se)")
    lib = cdx.FamilyLibrary.with_defaults()
    for name, a in [("mcmullen3", 0.105 - 0.0075j), ("mcmullen2", 0.1), ("newton3", 0)]:
        m = lib.find(name)
        d = m.degree(a)
        es = cdx.estimate_lyapunov_exponent(m, a, samples=20000)
        check(es.ok and not es.exact and es.value - 3 * es.std_error >= 0.5 * math.log(d),
              f"{name} (d = {d}): L = {es.value:.4f} ± {es.std_error:.4f} ≥ ½ log d = {0.5 * math.log(d):.4f}")
    kim = rmap("(z^2+a)/(z^2-1)")
    check(not cdx.estimate_lyapunov_exponent(kim, -1).ok and cdx.estimate_lyapunov_exponent(kim, -0.9).ok,
          "Kim at a = −1 is the constant 1 (a shared root): undefined, not log 0; a = −0.9 is fine")
    r1 = cdx.estimate_lyapunov_exponent(mb, 0.3, samples=3000)
    r2 = cdx.estimate_lyapunov_exponent(mb, 0.3, samples=3000)
    check(r1.value == r2.value, "the same seed gives the same estimate (one random stream)")


if __name__ == "__main__":
    main()
    print(f"\n{'ALL CHECKS PASSED' if failures == 0 else 'SOME CHECKS FAILED'} "
          f"({failures} failure{'' if failures == 1 else 's'})")
    sys.exit(0 if failures == 0 else 1)
