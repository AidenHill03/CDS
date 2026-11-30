"""test_targets.py -- Targets ("fate") colouring: Renderer.render_parameter_targets
and render_julia_targets through the bindings.

Properties and independently checked facts, not golden images:
  * Mandelbrot, seed 0, target ∞: the labels agree with the escape render's
    escaped mask at every pixel of a 128² grid;
  * f_a(z) = (z² + a)/(1 + a): fixed points 1 (every a) and a (moving), ∞
    superattracting. Points checked by direct iteration; the slow a = 1+0.1i
    (|f'(1)| ~ 0.995) is undecided at max_iter 200 and → 1 with enough
    iterations; the [-6,4]x[-5,5] grid's split is in a sanity range;
  * a pure-NumPy reference on a 64² grid agrees with the engine at every
    pixel the engine decided;
  * "lands on": the Misiurewicz points a = -2 (0 → -2 → 2, a repelling fixed
    point) and a = i (0 lands on the repelling 2-cycle through a - 1); a
    repelling target never matches by convergence;
  * conflicts: a duplicated row is counted, and the first row wins;
  * seeds: free critical point #0 of z² + a is seed 0, critical value #0 is
    seed a;
  * dynamical plane: the basilica's 2-cycle and ∞; a target any cycle point
    of an attracting cycle matches.

Run from the repository root:
    PYTHONPATH=cdx/build python cdx/test/test_targets.py
"""

from __future__ import annotations

import sys

import numpy as np

import cdx

failures = 0


def check(cond: bool, what: str) -> None:
    global failures
    print(f"  [{'PASS' if cond else 'FAIL'}] {what}")
    if not cond:
        failures += 1


def renderer(expr: str, center: complex, scale: float, res: int, max_iter: int,
             param: complex = 0j) -> cdx.Renderer:
    m = cdx.RationalMap.from_expression(expr, "a", {})
    s = cdx.RenderSettings()
    s.max_iter = max_iter
    return cdx.Renderer(map=cdx.Map.custom(m, param), viewport=cdx.Viewport(center, scale, res),
                        settings=s)


def at(expr: str, a: complex, max_iter: int, targets, seed: str = "0", **kw) -> tuple[int, float, int]:
    """(label, smooth, period) at the single parameter a. A 1-pixel
    viewport's pixel sits at center - scale, so the scale is far below
    double resolution: the pixel IS a."""
    r = renderer(expr, a, 1e-300, 1, max_iter)
    lab, sm, per, _c = r.render_parameter_targets(seed, targets, **kw)
    return int(lab[0, 0]), float(sm[0, 0]), int(per[0, 0])


FAMILY = "(z^2+a)/(1+a)"
FAMILY_TARGETS = [("1", "converges"), ("a", "converges"), ("inf", "converges")]


def reference_family_labels(center: complex, scale: float, res: int, steps: int) -> np.ndarray:
    """Pure NumPy: iterate 0 under (z²+a)/(1+a) `steps` times and read off
    which fixed point the orbit ended next to (-1: none of them yet)."""
    xs = center.real - scale + 2 * scale * np.arange(res) / (res - 1)
    ys = center.imag - scale + 2 * scale * np.arange(res) / (res - 1)
    a = xs[None, :] + 1j * ys[:, None]           # row 0 at the bottom, like cdx
    z = np.zeros_like(a)
    with np.errstate(all="ignore"):
        escaped = np.zeros(a.shape, dtype=bool)
        for _ in range(steps):
            z = np.where(escaped, z, (z * z + a) / (1 + a))
            escaped |= ~(np.abs(z) < 1e150)   # parked at ∞ (no inf*inf = nan)
        z = np.where(escaped, np.inf, z)
        def chordal(u, v):
            return 2 * np.abs(u - v) / np.sqrt((1 + np.abs(u) ** 2) * (1 + np.abs(v) ** 2))
        d_inf = np.where(np.isinf(z), 0.0, 2 / np.sqrt(1 + np.abs(z) ** 2))
        out = np.full(a.shape, -1)
        out[chordal(z, a) < 1e-4] = 1
        out[chordal(z, 1.0) < 1e-4] = 0
        out[d_inf < 1e-4] = 2
        out[~np.isfinite(a) | (np.abs(1 + a) < 1e-12)] = -1
    return out


def main() -> None:
    print("=== Targets colouring ===")

    print("\nMandelbrot, seed 0, target ∞ vs the escape render's mask (128²):")
    r = renderer("z^2+a", complex(-0.5, 0), 1.5, 128, 200)
    lab, sm, per, conflicts = r.render_parameter_targets("0", [("∞", "converges")])
    _vals, esc = r.render_parameter(None, cdx.ParameterStrategy.Slowest, 0)
    mismatch = int(((lab == 0) != (esc == 1)).sum())
    check(mismatch == 0, f"labels == escaped mask at every pixel ({mismatch} differ)")
    check(set(np.unique(lab)) <= {0.0, -1.0, -2.0}, "labels are 0 (∞), -1 (other) or -2 (undecided)")
    check(np.all(per[lab == 0] == 1), "an escaping pixel's period is 1 (∞ is a fixed point)")
    check(conflicts == 0, "one target: no conflicts")
    interior = (lab == -1)
    check(interior.sum() > 0.8 * (esc == 0).sum(),
          "most of the interior settles onto an attracting cycle ('other')")

    print("\n(z²+a)/(1+a), seed 0, targets 1 / a / ∞ -- points by direct iteration:")
    for a, want in [(3, 0), (-4, 0), (0.3, 1), (complex(-0.5, 0.5), 2)]:
        got = at(FAMILY, complex(a), 200, FAMILY_TARGETS)
        check(got[0] == want, f"a = {a}: target {want} (got {got[0]})")
    slow = complex(1, 0.1)
    check(at(FAMILY, slow, 200, FAMILY_TARGETS)[0] == -2,
          "a = 1+0.1i is undecided at max_iter 200 (|f'(1)| ~ 0.995: slow)")
    check(at(FAMILY, slow, 20000, FAMILY_TARGETS)[0] == 0,
          "a = 1+0.1i converges to 1 once max_iter is high enough (20000)")

    print("\n(z²+a)/(1+a) on [-6,4]x[-5,5] at 2000 iterations (sanity ranges):")
    r = renderer(FAMILY, complex(-1, 0), 5, 300, 2000)
    lab, _sm, _per, _c = r.render_parameter_targets("0", FAMILY_TARGETS)
    frac = {k: float((lab == k).mean()) for k in (0, 1, 2)}
    print(f"    → 1: {frac[0]:.1%}   → a: {frac[1]:.1%}   → ∞: {frac[2]:.1%}")
    check(0.82 < frac[0] < 0.92, "about 87 % go to 1")
    check(0.07 < frac[2] < 0.13, "about 10 % go to ∞")
    check(0.007 < frac[1] < 0.025, "about 1.4 % go to a")

    print("\nPure-NumPy reference, 64², every decided pixel:")
    center, scale, res = complex(-1, 0), 5.0, 64
    r = renderer(FAMILY, center, scale, res, 2000)
    lab, _sm, _per, _c = r.render_parameter_targets("0", FAMILY_TARGETS)
    ref = reference_family_labels(center, scale, res, 4000)
    decided = lab != -2
    target_px = decided & (lab >= 0)
    bad_target = int((target_px & (ref != lab)).sum())
    bad_other = int((decided & (lab == -1) & (ref >= 0)).sum())
    check(bad_target == 0, f"every pixel the engine sends to a target, NumPy sends there too "
                           f"({bad_target} differ)")
    check(bad_other == 0, f"no 'other' pixel is one NumPy sends to a target ({bad_other} differ)")
    check(decided.mean() > 0.97, f"the engine decides almost every pixel ({decided.mean():.1%})")

    print("\nLands on (Misiurewicz):")
    t = [("2", "lands")]
    check(at("z^2+a", complex(-2, 0), 50, t)[0] == 0, "a = -2: 0 → -2 → 2 lands on 2")
    check(at("z^2+a", complex(-2, 0), 50, [("2", "converges")])[0] == -2,
          "…but 2 is repelling: 'converges to 2' never matches (undecided)")
    lab_i = at("z^2+a", 1j, 50, [("a-1", "lands")])
    check(lab_i[0] == 0 and lab_i[1] == 2.0,
          "a = i: 0 → i → -1+i lands on the target a - 1 at n = 2")
    check(at("z^2+a", complex(-1.9, 0), 50, t)[0] != 0, "a = -1.9 does not land on 2")
    check(at("z^2+a", complex(0.5, 0), 50, [("2", "lands"), ("inf", "converges")])[0] == 1,
          "a = 0.5 escapes past 2 without landing on it: the ∞ row matches")

    print("\nConflicts:")
    r = renderer("z^2+a", complex(-0.5, 0), 1.5, 64, 200)
    lab, _sm, _per, conflicts = r.render_parameter_targets("0", [("inf", "converges"),
                                                                ("inf", "converges")])
    check(conflicts == int((lab == 0).sum()) and conflicts > 0,
          "a duplicated ∞ row conflicts at every escaping pixel")
    check(not np.any(lab == 1), "the first row wins every conflict")

    print("\nSeeds:")
    r = renderer("z^2+a", complex(-0.5, 0), 1.5, 64, 200)
    base = r.render_parameter_targets("0", [("inf", "converges")])[0]
    cp = r.render_parameter_targets("", [("inf", "converges")], seed_kind="critical_point")[0]
    check(np.array_equal(base, cp), "free critical point #0 of z² + a is the seed 0")
    seed_a = r.render_parameter_targets("a", [("inf", "converges")])[0]
    cv = r.render_parameter_targets("", [("inf", "converges")], seed_kind="critical_value")[0]
    check(np.array_equal(seed_a, cv), "critical value #0 is the seed a")
    try:
        r.render_parameter_targets("a+", [("inf", "converges")])
        check(False, "a bad seed raises ValueError")
    except ValueError:
        check(True, "a bad seed raises ValueError")
    try:
        r.render_parameter_targets("0", [("1", "sometimes")])
        check(False, "an unknown match raises ValueError")
    except ValueError:
        check(True, "an unknown match raises ValueError")
    # Non-ASCII: "∞" (and " ∞ ", "INF") are infinity on every compiler (MSVC
    # once encoded the literal in the ANSI code page); anything else non-ASCII
    # is a ValueError quoting the whole character (the parsers once quoted
    # one byte of it -- invalid UTF-8, so a UnicodeDecodeError instead).
    check(all(np.array_equal(r.render_parameter_targets("0", [(v, "converges")])[0], base)
              for v in ("∞", " ∞ ", "INF", "Infinity")), "'∞', ' ∞ ', 'INF', 'Infinity' are all the target ∞")
    for v in ("∞x", "é", "z+à"):
        try:
            r.render_parameter_targets("0", [(v, "converges")])
            msg = None
        except ValueError as e:
            msg = str(e)
        except Exception as e:   # noqa: BLE001 -- the failure being guarded against
            msg = f"{type(e).__name__}: {e}"
        bad = v.strip("z+")[0]
        check(msg is not None and f"unexpected character '{bad}'" in msg, f"{v!r} raises ValueError: {msg!r}")

    print("\nDynamical plane (basilica z² - 1):")
    r = renderer("z^2+a", 0j, 2.0, 129, 300, param=complex(-1, 0))
    lab, _sm, per, _c = r.render_julia_targets([("0", "converges"), ("inf", "converges")])
    mid = 64   # pixel (64, 64) is z = 0
    check(int(lab[mid, mid]) == 0 and int(per[mid, mid]) == 2,
          "z = 0 converges onto the 2-cycle {0, -1} through the target 0")
    check(int(lab[mid, 128]) == 1, "z = 2 escapes to ∞")
    lab_m1 = r.render_julia_targets([("-1", "converges"), ("inf", "converges")])[0]
    check(np.array_equal(lab_m1, lab),
          "a target on ANY point of the attracting cycle (-1 instead of 0) matches the same pixels")


if __name__ == "__main__":
    main()
    print(f"\n{'ALL CHECKS PASSED' if failures == 0 else 'SOME CHECKS FAILED'} "
          f"({failures} failure{'' if failures == 1 else 's'})")
    sys.exit(0 if failures == 0 else 1)
