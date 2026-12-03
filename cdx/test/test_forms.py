"""test_forms.py -- factored and partial-fraction forms (cdx/forms.hpp) through the bindings.

Properties and closed forms:
  * round trip over every Library family and the Kim operator, at several a:
    factored -> P/Q and partial fractions -> P/Q, multiplied out, agree with
    the form itself and with the map at 64 random points to 1e-12 relative
    (a partial-fraction sum relative to the sum of its terms' magnitudes:
    where they cancel, |f| is far below them and no evaluation of the sum
    can do better than eps times them);
  * the same over 400 random a for Kim (double poles, a triple zero): every
    multiplicity found, not just at three chosen values;
  * closed forms: Newton z^3 - 1 = (2/3)z + (1/3)/z^2, McMullen z^2 + a/z^2,
    a triple zero and a 4-fold pole with known residues;
  * simple poles: r = N(pi)/D'(pi);
  * multiplicity: k-fold roots merged (k = 2..5), two distinct roots 1e-6
    apart not merged;
  * cancellation reported, never silent; the reduced map is what is left;
  * a partial-fraction form built by hand survives expand -> factor -> back;
  * authored_form: serialized, kept by deserialize (both representations and
    the Library), cleared by add_pole_at / add_zero_at.

Run from the repository root:
    PYTHONPATH=cdx/build python cdx/test/test_forms.py
"""

from __future__ import annotations

import cmath
import random
import sys

import cdx

failures = 0
KIM = "z^3*(2*(a-1)+a^2 +4*(a-1)*z+2*(a-1)*z^2)/((2*(a-1) + 4*(a-1)*z + (a^2+2*a-2)*z^2)^2)"
A_VALUES = [0.3 + 0.1j, -0.75 + 0.2j, 1.7 - 0.4j]


def check(cond: bool, what: str) -> None:
    global failures
    print(f"  [{'PASS' if cond else 'FAIL'}] {what}")
    if not cond:
        failures += 1


def close(a: complex, b: complex, tol: float) -> bool:
    return abs(a - b) <= tol * max(1.0, abs(b))


def ev(coeffs, z):
    v = 0j
    for c in reversed(coeffs):
        v = v * z + c
    return v


def from_expr(text: str, name: str = "t") -> cdx.RationalMap:
    params = cdx.parse_rational_parameters(text)
    return cdx.RationalMap.from_expression(text, "a" if params else "", {}, name)


def sample_points(f: cdx.FactoredForm, n: int = 64, seed: int = 7):
    """n points spread over the region of the zeros and poles, each at least
    a quarter of that region's scale from every one of them (near a root the
    evaluation itself is ill-conditioned, whichever form is evaluated)."""
    pts = [r.point for r in list(f.zeros) + list(f.poles)]
    scale = max([1.0] + [abs(p) for p in pts])
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        z = cmath.rect(rng.uniform(0.1, 2.0) * scale, rng.uniform(0.0, 2 * cmath.pi))
        if all(abs(z - p) >= 0.25 * scale / max(1, len(pts)) ** 0.5 for p in pts):
            out.append(z)
    return out


def rel(u: complex, v: complex) -> float:
    m = max(abs(u), abs(v))
    return 0.0 if m == 0 else abs(u - v) / m


def term_size(P: cdx.PartialFractions, z: complex) -> float:
    """The sum of the magnitudes of P's terms at z: the scale its rounding
    error is relative to."""
    s = sum(abs(c) * abs(z) ** i for i, c in enumerate(P.poly))
    for part in P.parts:
        s += sum(abs(r) / abs(z - part.pole) ** (k + 1) for k, r in enumerate(part.r))
    return s


def round_trip(m: cdx.RationalMap, a: complex) -> tuple[float, float, float, float]:
    """(factored vs its P/Q, partial vs its P/Q, factored vs the map,
    partial vs the map) -- worst relative difference over 64 points; the two
    partial-fraction ones relative to term_size (the sum can cancel: Kim near
    a = 0 has |f| ~ 1e-2 of its terms, which then cost 1e-2 in plain relative
    error however exactly the residues are known)."""
    F = cdx.factored_form(m, a)
    P = cdx.partial_fractions(F)
    Nf, Df = F.expand()
    Np, Dp = P.expand()
    w = [0.0, 0.0, 0.0, 0.0]
    for z in sample_points(F):
        fz = m.eval(z, a)
        w[0] = max(w[0], rel(F.eval(z), ev(Nf, z) / ev(Df, z)))
        pz, ts = P.eval(z), term_size(P, z)
        w[1] = max(w[1], abs(pz - ev(Np, z) / ev(Dp, z)) / max(ts, abs(pz)))
        w[2] = max(w[2], rel(F.eval(z), fz))
        w[3] = max(w[3], abs(pz - fz) / max(ts, abs(fz)))
    return tuple(w)


print("=== round trip over the Library (and Kim) ===")
lib = cdx.FamilyLibrary.with_defaults()
families = [(name, lib.find(name)) for name in lib.names()] + [("kim", from_expr(KIM, "kim"))]
for name, m in families:
    for a in (A_VALUES if m.has_parameter() else [0j]):
        w = round_trip(m, a)
        F = cdx.factored_form(m, a)
        check(max(w) < 1e-12 and not F.cancelled and F.degree() == m.degree(a),
              f"{name} at a={a}: degree {F.degree()}, worst {max(w):.1e} "
              f"({', '.join(f'{x:.1e}' for x in w)}; zeros {[z.multiplicity for z in F.zeros]}, "
              f"poles {[p.multiplicity for p in F.poles]})")

# A k-fold root's estimates can sit lopsided around it; the clustering once
# kept their centroid (~1e-8 off) there and reported a double pole as two
# simple ones at ~0.3% of random a -- invisible at three fixed values, and
# which ones hit depended on the platform's rounding.
kim = from_expr(KIM, "kim")
rng = random.Random(11)
lost, worst = [], 0.0
for _ in range(400):
    a = complex(rng.uniform(-2, 2.5), rng.uniform(-1, 1))
    if abs(a - 1) < 0.05 or abs(a) < 0.05:
        continue          # a = 1: Kim degenerates (N and D vanish); a = 0: likewise
    F = cdx.factored_form(kim, a)
    if sorted(p.multiplicity for p in F.poles) != [2, 2] or max(z.multiplicity for z in F.zeros) != 3:
        lost.append(a)
    worst = max(worst, max(round_trip(kim, a)))
# 1e-11, not 1e-12: random a come within 0.05 of a = 0, where N and D both
# nearly vanish and evaluating the map itself loses a digit (8e-13 seen);
# the lopsided-centroid bug this guards against costs 1e-8 .. 1e-5.
check(not lost and worst < 1e-11,
      f"kim over 400 random a: double poles and the triple zero always found "
      f"({len(lost)} lost{': ' + str(lost[:3]) if lost else ''}), worst {worst:.1e}")

print("=== closed forms ===")
F = cdx.factored_form(cdx.RationalMap.newton_cubic(), 0j)
P = cdx.partial_fractions(F)
check(close(F.k, 2 / 3, 1e-14) and len(F.poles) == 1 and F.poles[0].multiplicity == 2
      and abs(F.poles[0].point) < 1e-14, "Newton z^3-1: k = 2/3, double pole at 0")
check(sorted(round(abs(z.point), 12) for z in F.zeros) == [round(2 ** (-1 / 3), 12)] * 3,
      "Newton z^3-1: zeros on |z| = 2^(-1/3)")
check(len(P.poly) == 2 and close(P.poly[1], 2 / 3, 1e-14) and abs(P.poly[0]) < 1e-14,
      "Newton z^3-1: polynomial part (2/3) z")
check(len(P.parts) == 1 and close(P.parts[0].r[1], 1 / 3, 1e-14) and abs(P.parts[0].r[0]) < 1e-14,
      "Newton z^3-1: principal part (1/3)/z^2")

for a in A_VALUES:
    P = cdx.partial_fraction_form(cdx.RationalMap.mcmullen(2), a)
    ok = (len(P.poly) == 3 and close(P.poly[2], 1, 1e-14) and abs(P.poly[0]) < 1e-14
          and len(P.parts) == 1 and P.parts[0].order == 2
          and close(P.parts[0].r[1], a, 1e-13) and abs(P.parts[0].r[0]) < 1e-13)
    check(ok, f"McMullen z^2 + a/z^2 at a={a}: P = z^2, r2 = a, r1 = 0")

m = from_expr("(z-1)^3*(z+2)/((z-0.5)^4)")
F = cdx.factored_form(m, 0j)
P = cdx.partial_fractions(F)
mult = sorted((round(r.point.real, 9), r.multiplicity) for r in F.zeros)
check(mult == [(-2.0, 1), (1.0, 3)] and len(F.poles) == 1 and F.poles[0].multiplicity == 4,
      f"(z-1)^3 (z+2)/(z-1/2)^4: zeros {mult}, 4-fold pole")
# (z-1)^3 (z+2) = w^4 - 3/2... with w = z - 1/2: expand by hand
# (w-1/2)^3 (w+5/2) = w^4 + w^3 - 3 w^2 + 7/4 w - 5/16 ... the residues are
# the coefficients below w^4: r1 = 1, r2 = -3, r3 = 7/4, r4 = -5/16.
want = [1, -3, 1.75, -0.3125]
check(all(close(P.parts[0].r[i], want[i], 1e-12) for i in range(4)) and len(P.poly) == 1
      and close(P.poly[0], 1, 1e-12), "4-fold pole: residues 1, -3, 7/4, -5/16 and P = 1")

m = from_expr("z^20 + a/(z-1)^3 + 1/(z+2)")
P = cdx.partial_fraction_form(m, 0.3 + 0.1j)
by = {round(p.pole.real, 6): p for p in P.parts}
check(len(P.poly) == 21 and P.poly[20] == 1 and all(abs(c) < 1e-14 for c in P.poly[:20])
      and close(by[1.0].r[2], 0.3 + 0.1j, 1e-10) and close(by[-2.0].r[0], 1, 1e-10),
      "z^20 + a/(z-1)^3 + 1/(z+2): P = z^20 exactly (the input's own coefficients, not re-expanded)")

print("=== simple poles: r = N(pi)/D'(pi) ===")
rng = random.Random(3)
for trial in range(5):
    zs = [complex(rng.uniform(-2, 2), rng.uniform(-2, 2)) for _ in range(4)]
    ps = [complex(rng.uniform(-2, 2), rng.uniform(-2, 2)) for _ in range(3)]
    F = cdx.FactoredForm()
    F.k = complex(rng.uniform(0.5, 2), rng.uniform(-1, 1))
    F.zeros = [cdx.RootCluster(z, 1) for z in zs]
    F.poles = [cdx.RootCluster(p, 1) for p in ps]
    N, D = F.expand()
    dD = [k * c for k, c in enumerate(D)][1:]
    P = cdx.partial_fractions(F)
    ok = all(close(part.r[0], ev(N, part.pole) / ev(dD, part.pole), 1e-11) for part in P.parts)
    check(ok and len(P.poly) == 2, f"random degree-4/3 map #{trial + 1}: every residue is N/D'")

print("=== multiplicity ===")
for k in (2, 3, 4, 5):
    c = 0.7 - 0.4j
    F = cdx.FactoredForm()
    F.k = 1
    F.zeros = [cdx.RootCluster(c, k), cdx.RootCluster(-1.5 + 0.2j, 1)]
    N, D = F.expand()
    cl = cdx.root_clusters(N)
    got = sorted(r.multiplicity for r in cl)
    near = [r for r in cl if r.multiplicity == k]
    check(got == sorted([1, k]) and near and abs(near[0].point - c) < 1e-10,
          f"{k}-fold root merged, located to {abs(near[0].point - c) if near else float('nan'):.1e}")
F = cdx.FactoredForm()
F.k = 1
F.zeros = [cdx.RootCluster(1, 1), cdx.RootCluster(1 + 1e-6, 1), cdx.RootCluster(-2, 1)]
N, _ = F.expand()
check(sorted(r.multiplicity for r in cdx.root_clusters(N)) == [1, 1, 1],
      "two distinct roots 1e-6 apart stay distinct")
check([r.multiplicity for r in cdx.root_clusters([0, 0, 2])] == [2],
      "2 z^2: one double root at 0")

print("=== cancellation ===")
# A factor P and Q share at every a is cancelled by the map itself
# (RationalMap::pq_reduction, test_cancellation.py), so the factored form
# already sees the reduced map; only an isolated shared root is left for
# factor_fraction to report as cancelled.
m = from_expr("(z^2-1)/(z-1)")
F = cdx.factored_form(m, 0j)
red = m.pq_reduction()
check(red.kind == "constant" and close(red.roots[0], 1, 1e-12) and list(red.multiplicities) == [1]
      and not F.cancelled and len(F.zeros) == 1 and close(F.zeros[0].point, -1, 1e-12)
      and not F.poles and F.degree() == 1,
      "(z^2-1)/(z-1): the map cancels (z - 1); factored form is z + 1")
m = from_expr("(z-a)^3/((z-a)*(z+2))")
F = cdx.factored_form(m, 0.5 + 0j)
common = m.pq_common_factor(0.5 + 0j)
check(m.pq_reduction().kind == "moving" and len(common) == 1 and common[0].multiplicity == 1
      and [(round(z.point.real, 9), z.multiplicity) for z in F.zeros] == [(0.5, 2)]
      and len(F.poles) == 1 and F.degree() == 2,
      "(z-a)^3/((z-a)(z+2)): one moving factor cancelled, double zero left")
P = cdx.partial_fractions(F)
check(len(P.parts) == 1 and close(P.parts[0].r[0], 6.25, 1e-12),
      "...and its partial fractions use the reduced map (r = (-2-1/2)^2 = 6.25)")

F = cdx.factored_form(from_expr("(z^2+a)/(z^2-1)"), -1 + 0j)
check(sorted(round(c.point.real, 9) for c in F.cancelled) == [-1.0, 1.0] and F.degree() == 0,
      "Kim at a = -1 (an isolated shared root): factor_fraction still reports both cancelled")

print("=== hand-built partial fractions survive the round trip ===")
P0 = cdx.PartialFractions()
P0.poly = [1 + 1j, 0, 2]
P0.parts = [cdx.PrincipalPart(0.5j, [1, -2 + 1j, 0.25]), cdx.PrincipalPart(-1.25, [3j])]
N, D = P0.expand()
F = cdx.factor_fraction(N, D)
P1 = cdx.partial_fractions(F)
by_pole = {round(p.pole.real, 8) + 1j * round(p.pole.imag, 8): p for p in P1.parts}
ok = len(P1.parts) == 2 and all(close(a_, b_, 1e-11) for a_, b_ in zip(P1.poly, P0.poly))
for part in P0.parts:
    q = by_pole.get(round(part.pole.real, 8) + 1j * round(part.pole.imag, 8))
    ok = ok and q is not None and q.order == part.order and all(close(x, y, 1e-10) for x, y in zip(q.r, part.r))
check(ok, "polynomial part and both principal parts (orders 3 and 1) recovered")

print("=== authored_form ===")
m = from_expr("3*(z-1)^2*(z+a)/((z-2)*(z^2+1))", "built")
spec = '{"form":"factored","k":"3","zeros":[["1",2],["-a",1]],"poles":[["2",1],["i",1],["-i",1]]}'
m.authored_form = spec
out = cdx.RationalMap.deserialize(m.serialize())
check(out.authored_form == spec
      and out.to_formula() == m.to_formula(), "P/Q map: form line round-trips with the source")
lib = cdx.FamilyLibrary()
lib.add(m)
lib2 = cdx.FamilyLibrary.deserialize(lib.serialize())
check(lib2.find("built").authored_form == spec, "Library: the form is remembered")
t = cdx.RationalMap.mandelbrot()
t.authored_form = "x\ny"
out = cdx.RationalMap.deserialize(t.serialize())
check(out.authored_form == "x y", "term map: kept, newline flattened")
m.add_zero_at(0.5)
check(m.authored_form == "", "add_zero_at clears it (the map no longer matches the spec)")

print()
print("FAIL" if failures else "PASS", f"({failures} failure{'s' if failures != 1 else ''})")
sys.exit(1 if failures else 0)
