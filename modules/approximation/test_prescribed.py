"""test_prescribed.py -- prescribed fixed points (prescribed.py) in the construction.

Every value is checked on the COMPOSED map (cdx.ComposedMap eval / deriv),
not on the linear system that produced it:
  * a repelling fixed point on the boundary of a two-region target (disk.png),
    with and without a multiplier: |r(p) - p| < 1e-10, |r'(p) - lambda| <
    1e-8 |lambda|; the certificate is rerun and still holds;
  * several points at once;
  * the branch: w is a pre-image of M^-1(p) under F^n, and the chosen branch
    is the nearest of the d^n -- no other gives a smaller correction;
  * the quadrature's vanishing moments at infinity survive the correction;
  * refused: the same point with two multipliers, a point on a pole;
  * a constraint big enough to lose the certificate says so (both ways:
    the traps themselves, and the Fatou-set check), never a stale one;
  * an attracting prescribed point inside a region is flagged;
  * the option is validated, reported, and absent options change nothing.

Run with (from the repository root):

    PYTHONPATH=cdx/build python -m modules.approximation.test_prescribed
"""

from __future__ import annotations

import itertools
import os

import numpy as np

from modules.approximation import construction, prescribed

REF = os.path.join(os.path.dirname(__file__), "test_reference")
DISK = os.path.join(REF, "disk.png")
OPTS = dict(rational_degree=150, anchor_degree=12)
P_EDGE = 0.6 + 0.0137j            # on the disk's boundary (a pixel edge on the real axis is at 0.6)
P_EDGE2 = -0.6 + 0.0137j
failures = 0


def check(cond, what):
    global failures
    print(f"  [{'PASS' if cond else 'FAIL'}] {what}")
    if not cond:
        failures += 1


def build(fps, **extra):
    return construction.image_to_basins(DISK, fixed_points=fps, **OPTS, **extra)


def main():
    print("=== modules.approximation prescribed fixed points ===")

    print("\nbaseline (no constraints):")
    r0, info0 = construction.image_to_basins(DISK, **OPTS)
    r1, info1 = build([])
    check(np.array_equal(info0["residues"], info1["residues"]) and info0["constant"] == info1["constant"]
          and info1["prescribed"] is None and info0["inner_iterations"] == info1["inner_iterations"],
          "fixed_points=[] is the unconstrained build, bit for bit")
    check(info0["dynamics"]["fatou_set_verified"], "the unconstrained disk build is certified")

    print("\na repelling fixed point on the boundary, no multiplier:")
    r, info = build([(P_EDGE, None)])
    cm = r.cdx_composed()
    pr = info["prescribed"]
    err = abs(cm.eval(P_EDGE) - P_EDGE)
    check(err < 1e-10, f"|r(p) - p| = {err:.1e} on the composed map")
    lam_free = cm.deriv(P_EDGE)
    check(abs(lam_free) > 1 and pr["rows"][0]["kind"] == "repelling"
          and "Julia" in pr["rows"][0]["basin"], f"repelling (|r'(p)| = {abs(lam_free):.3g}), on the Julia set")
    check(pr["outcome"] == "still certified" and info["dynamics"]["fatou_set_verified"]
          and info["dynamics"]["certificate"] is not None,
          f"the certificate is rerun on the corrected S: {pr['outcome']}")
    check(info["inner_iterations"] == info0["inner_iterations"], "n is kept (the constraint was solved for it)")
    check("Prescribed 1 fixed point" in construction.report(info) and "still certified" in construction.report(info),
          "the report says what was prescribed and what became of the certificate")

    print("\nwith a multiplier:")
    for lam in (-2 + 1j, 50.0):
        r, info = build([(P_EDGE, lam)])
        cm = r.cdx_composed()
        pr = info["prescribed"]
        e1 = abs(cm.eval(P_EDGE) - P_EDGE)
        e2 = abs(cm.deriv(P_EDGE) - lam)
        check(e1 < 1e-10 and e2 < 1e-8 * abs(lam),
              f"lambda = {lam}: |r(p) - p| = {e1:.1e}, |r'(p) - lambda| = {e2:.1e}; {pr['outcome']}")
        check(pr["all_met"] and pr["outcome"] == "still certified", f"lambda = {lam}: still certified")

    print("\ntwo points:")
    r, info = build([(P_EDGE, None), (P_EDGE2, -2)])
    cm = r.cdx_composed()
    check(abs(cm.eval(P_EDGE) - P_EDGE) < 1e-10 and abs(cm.eval(P_EDGE2) - P_EDGE2) < 1e-10
          and abs(cm.deriv(P_EDGE2) + 2) < 1e-8 * 2, "both fixed, the second with r' = -2")

    print("\nthe branch:")
    S = info0["runge"]
    d, n = r0.d, r0.n
    u = (P_EDGE - r0.origin) / r0.scale
    s0 = S(np.array([P_EDGE]))[0]
    w, _ = prescribed.pull_back(u, s0, d, n)
    fw = w
    for _ in range(n):
        fw = prescribed.model(fw, d)
    check(abs(fw - u) < 1e-9 * max(1, abs(u)), f"F^n(w) = M^-1(p) (error {abs(fw - u):.1e})")
    # All d^n pre-images (d = 2, n = 6: 64), by pulling back along every branch.
    level = [u]
    for _ in range(n):
        level = [x for t in level for x in prescribed.preimages(t, d)]
    best = min(abs(x - s0) for x in level)
    check(len(level) == d ** n and abs(abs(w - s0) - best) < 1e-9,
          f"the chosen branch is the nearest of all {len(level)} pre-images (|w - S(p)| = {abs(w - s0):.3g})")
    check(abs(prescribed.iterate_deriv(w, d, n) - _numeric_deriv(w, d, n)) < 1e-5 * abs(_numeric_deriv(w, d, n)),
          "(F^n)'(w) by the chain rule matches a central difference")

    print("\nthe moments at infinity survive:")
    r, info = build([(P_EDGE, -2 + 1j)])
    inf = info["dynamics"]["infinity"]
    k = inf["min_vanishing_order"] - 1
    check(np.all(inf["relative_moments"][:k] < 1e-13),
          f"sum dres p^j = 0 for j < {k}: relative moments {np.array2string(inf['relative_moments'][:k], precision=1)}")

    print("\nrefused:")
    for fps, want in [([(P_EDGE, 1.5), (P_EDGE, 2.5)], "same point with different multipliers"),
                      ([(P_EDGE, None), (P_EDGE, None)], "same point"),
                      ([(complex(info0["poles"][0]), None)], "pole of S")]:
        try:
            build(fps)
            msg = ""
        except prescribed.ConstraintError as e:
            msg = str(e)
        check(want in msg, f"{fps}: {msg!r}")
    try:
        construction.parse_options(fixed_points=[(1, 2, 3)])
        msg = ""
    except ValueError as e:
        msg = str(e)
    check("fixed_points" in msg, f"a malformed option is rejected: {msg!r}")
    check(construction.parse_options(fixed_points=[0.5, (0.6, None), (0.7, 2j)])["fixed_points"]
          == [prescribed.Constraint(0.5), prescribed.Constraint(0.6), prescribed.Constraint(0.7, 2j)],
          "p, (p, None) and (p, lambda) are all accepted")

    print("\ncertificate lost:")
    r, info = build([(P_EDGE, 3.0)])
    pr = info["prescribed"]
    cm = r.cdx_composed()
    check(abs(cm.eval(P_EDGE) - P_EDGE) < 1e-10 and abs(cm.deriv(P_EDGE) - 3) < 3e-8,
          "lambda = 3: the constraints are met...")
    check(pr["outcome"] == "certificate lost" and "certificate lost" in pr["message"]
          and not info["dynamics"]["fatou_set_verified"],
          f"...and the certificate is reported lost: {pr['message']}")
    r, info = build([(1.25 + 0.05j, 2.0)])
    pr = info["prescribed"]
    check(pr["outcome"] == "certificate lost" and "margin exceeded by" in pr["message"]
          and info["dynamics"]["certificate"] is None and info["dynamics"]["critical"]["method"] == "none",
          f"next to a trap: traps lost, nothing stale shown: {pr['message']}")

    print("\nan attracting point inside a region:")
    r, info = build([(0.01j, 0.5)])
    row = info["prescribed"]["rows"][0]
    check(row["kind"] == "attracting" and "extra attractor" in row["warning"] and row["region"] == 2,
          f"flagged: {row['warning']}")
    check("WARNING" in construction.report(info), "...in the report too")
    s = construction.summary(info)
    check(s["prescribed"]["rows"][0]["kind"] == "attracting", "the JSON summary carries the prescribed data")

    print(f"\n{'ALL CHECKS PASSED' if failures == 0 else 'SOME CHECKS FAILED'} "
          f"({failures} failure{'' if failures == 1 else 's'})")
    raise SystemExit(0 if failures == 0 else 1)


def _numeric_deriv(w, d, n, h=1e-6):
    def Fn(x):
        for _ in range(n):
            x = prescribed.model(x, d)
        return x
    return (Fn(w + h) - Fn(w - h)) / (2 * h)


if __name__ == "__main__":
    main()
