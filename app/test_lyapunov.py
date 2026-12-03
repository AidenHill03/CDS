"""test_lyapunov.py -- the Lyapunov exponent in the app: the readouts (Part 1)
and the render modes (Part 2), all through one engine path
(cdx pixel_lyapunov: exact on resolved attracting cycles, else finite-time).

Readouts (app.lyapunov.point_chi -- a one-pixel render):
  * z^2 + a at a = 0.2: exact log|lambda| = log(1 - sqrt 0.2), to 1e-12;
  * a = i (Misiurewicz): the 2-cycle repels -- finite-time ~(1/2) log(4 sqrt 2);
  * a = -1: superattracting -> "−∞ (superattracting)";
  * a = -0.9: period 2, exactly (1/2) log|4(1 + a)|;
  * Euclidean: an escaping orbit keeps its positive finite-time value;
  * the parameter-plane readout is the max over free critical orbits.

Render modes:
  * Mandelbrot parameter plane, 128²: chi < 0 at every pixel inside the main
    cardioid (|1 - sqrt(1 - 4a)| < 1), and equal to the closed form
    log|1 - sqrt(1 - 4a)| to 1e-9 wherever the cycle was resolved;
  * the readout at a pixel is that pixel's value in the image;
  * z^2 (a = 0), dynamical plane: -inf (superattracting) off the unit circle
    -- inside (-> 0) and outside (-> inf). ON the circle chi = log 2, but a
    pixel half a pixel off it leaves within a few steps (the circle repels
    and doubles the error each step), so at any ordinary zoom no pixel shows
    log 2; it is checked on a viewport 1e-13 wide centred on the circle,
    over the first 25 steps (B = 0, finite-time only: given 500 steps the
    tracker watches the orbit leave and resolve to 0 or ∞), where every
    pixel stays on it;
  * Min <= Max pointwise, and per-critical selects one orbit;
  * the colouring: diverging about 0, -inf at the darkest end, NaN grey,
    the neutral band exactly the midpoint;
  * recolouring (±L, colour map) starts no render: render counters unchanged;
  * the mode buttons: the two newest modes per plane sit behind "More ▾".

Run from the repository root:
    QT_QPA_PLATFORM=offscreen PYTHONPATH=cdx/build python -m app.test_lyapunov
"""

from __future__ import annotations

import cmath
import dataclasses
import math
import sys
import time

import numpy as np

import cdx

from app import lyapunov as L
from app.lyapunov import LyapunovConfig, point_chi

failures = 0


def check(cond: bool, what: str) -> None:
    global failures
    print(f"  [{'PASS' if cond else 'FAIL'}] {what}")
    if not cond:
        failures += 1


RS = cdx.RenderSettings(500, 2.0, 1e-6, 0)


def chi_at(m, a, z0, metric="spherical"):
    return point_chi(m, a, z0, "dynamical", RS, LyapunovConfig(metric=metric))[0]


def renderer(m, center, scale, res, param=0j, max_iter=500):
    return cdx.Renderer(map=cdx.Map.custom(m, param), viewport=cdx.Viewport(center, scale, res),
                        settings=cdx.RenderSettings(max_iter, 2.0, 1e-6, 0))


def wait_for(app, pred, timeout_s: float = 120.0) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        app.processEvents()
        if pred():
            return True
        time.sleep(0.02)
    return False


def main() -> None:
    mb = cdx.RationalMap.from_expression("z^2+a", "a", {})
    print("=== Lyapunov in the app ===")

    print("\nReadouts (one-pixel renders):")
    c = chi_at(mb, 0.2, 0j)
    want = math.log(1 - math.sqrt(0.2))
    check(c.kind == "exact" and c.period == 1 and abs(c.value - want) < 1e-12,
          f"a = 0.2: exact (cycle) χ = {c.value:.15f} vs log(1 − √0.2) ({c.value - want:+.1e})")
    check(c.text() == "Lyapunov χ = −0.5928 · exact (cycle)", f"…reads {c.text()!r}")
    c = chi_at(mb, 1j, 0j)
    check(c.kind == "finite" and abs(c.value - 0.5 * math.log(4 * math.sqrt(2))) < 1e-9,
          f"a = i: the 2-cycle repels, so finite-time χ = {c.value:.6f} ≈ ½ log(4√2)")
    check(c.text() == "Lyapunov χ = 0.8664 · finite-time, N = 1000", f"…reads {c.text()!r}")
    c = chi_at(mb, -1, 0j)
    check(c.kind == "superattracting" and c.value == -math.inf
          and c.text() == "Lyapunov χ = −∞ (superattracting)", f"a = −1: {c.text()!r}")
    c = chi_at(mb, -0.9, 0j)
    check(c.kind == "exact" and c.period == 2 and abs(c.value - 0.5 * math.log(0.4)) < 1e-12,
          f"a = −0.9: period 2, χ = ½ log|4(1+a)| exactly ({c.value:.12f})")
    c = chi_at(mb, 1, 0j, "euclidean")
    check(c.kind == "finite" and c.value > 1,
          f"Euclidean, a = 1 (escapes): finite-time {c.value:.2f} > 0, not ∞'s superattracting cycle")
    check(chi_at(mb, 1, 0j).kind == "superattracting", "spherical, a = 1: −∞ (∞ is superattracting)")
    cubic = cdx.RationalMap.from_expression("z^3-3*z+a", "a", {})
    cfg = LyapunovConfig(metric="euclidean")
    best, k = point_chi(cubic, 0, 0.1, "parameter", RS, cfg)
    each = [point_chi(cubic, 0, 0.1, "parameter", RS, dataclasses.replace(cfg, strategy="per_critical"), i)
            for i in (0, 1)]
    check(k in (0, 1) and best.value == max(e[0].value for e in each) == each[k][0].value
          and each[0][0].value != each[1][0].value and [e[1] for e in each] == [0, 1],
          f"z³ − 3z + a (Euclidean): max over the two labelled critical orbits "
          f"({each[0][0].value:.3f}, {each[1][0].value:.3f}) is #{k}")

    print("\nMandelbrot parameter plane, 128²:")
    n = 128
    r = renderer(mb, complex(-0.5, 0), 1.5, n)
    chi, kind, period, crit = r.render_parameter_lyapunov()
    xs = -2.0 + 3.0 * np.arange(n) / (n - 1)
    ys = -1.5 + 3.0 * np.arange(n) / (n - 1)
    a = xs[None, :] + 1j * ys[:, None]           # row 0 at the bottom, like cdx
    lam = np.abs(1 - np.sqrt(1 - 4 * a))
    card = lam < 1
    check(card.sum() > 1500 and bool(np.all(chi[card] < 0)),
          f"χ < 0 at all {int(card.sum())} pixels inside the main cardioid")
    exact = card & (kind == 1) & (period == 1)
    err = float(np.max(np.abs(chi[exact] - np.log(lam[exact]))))
    check(exact.sum() > 0.9 * card.sum() and err < 1e-9,
          f"…= log|1 − √(1−4a)| to 1e-9 where the cycle resolved ({int(exact.sum())} px, max error {err:.1e})")
    check(bool(np.all(crit[kind != 3] == 0)), "one free critical point: every value comes from #0")
    check(bool(np.all(kind[np.abs(a) > 2.1] == 2)), "|a| > 2 (escapes): −∞, superattracting ∞")
    row, col = 40, 90
    got = point_chi(mb, 0, complex(xs[col], ys[row]), "parameter", RS, LyapunovConfig())[0]
    check(abs(got.value - chi[row, col]) < 1e-12 or got.value == chi[row, col],
          f"the readout at a pixel is the image's value there ({got.value:.6g})")
    chi_min = r.render_parameter_lyapunov(strategy="min")[0]
    check(np.array_equal(chi_min, chi, equal_nan=True), "unicritical: Min == Max")

    print("\nCubic z³ − 3z + a (two free critical points):")
    rc = renderer(cubic, 0j, 2.0, 48)
    hi, _k, _p, hi_c = rc.render_parameter_lyapunov(metric="euclidean")
    lo, _k, _p, lo_c = rc.render_parameter_lyapunov(metric="euclidean", strategy="min")
    p1 = rc.render_parameter_lyapunov(metric="euclidean", strategy="per_critical", critical_index=1)
    both = ~np.isnan(hi) & ~np.isnan(lo)
    check(bool(np.all(lo[both] <= hi[both])), "Min ≤ Max at every pixel")
    check(bool(np.all(p1[3][p1[1] != 3] == 1)) and bool(np.any(hi_c != lo_c)),
          "per-critical #1 reports critical #1; Max and Min pick different orbits somewhere")

    print("\nz² dynamical plane (a = 0):")
    r = renderer(mb, 0j, 2.0, 129)
    chi, kind, _p = r.render_julia_lyapunov()
    zs = -2.0 + 4.0 * np.arange(129) / 128
    z = zs[None, :] + 1j * zs[:, None]
    h = 4.0 / 128
    off = np.abs(np.abs(z) - 1) > h / 2
    check(bool(np.all(kind[off] == 2)) and bool(np.all(np.isinf(chi[off]))),
          "−∞ (superattracting) everywhere off the circle: inside → 0, outside → ∞")
    exactly = np.abs(z) == 1.0      # ±1, ±i: their orbits stay on the circle exactly
    near = ~off & ~exactly
    check(int(exactly.sum()) == 4 and bool(np.all(np.abs(chi[exactly] - math.log(2)) < 1e-12)),
          "the 4 pixels exactly on the circle (±1, ±i) stay on it: χ = log 2")
    check(bool(np.all(np.isinf(chi[near]))),
          f"the other {int(near.sum())} pixels within half a pixel of it leave (it repels): −∞")
    worst = 0.0
    for theta in (0.1234567, 0.37, 0.8):
        rz = renderer(mb, cmath.exp(2j * math.pi * theta), 1e-13, 16)
        cz, _kz, _pz = rz.render_julia_lyapunov(burn_in=0, n=25, exact=False)
        worst = max(worst, float(np.max(np.abs(cz - math.log(2)))))
    check(worst < 1e-9, f"on a 1e-13-wide view of the circle, χ over 25 steps = log 2 at every pixel "
                        f"(worst {worst:.1e})")

    print("\nColouring:")
    rgb = L.color_lyapunov(np.array([[-math.inf, -2.0, 0.0, 0.004, 2.0, 50.0, math.nan]]), 2.0)
    mid = rgb[0, 2]
    check(np.array_equal(rgb[0, 0], rgb[0, 1]), "−∞ takes the darkest end, the same as −L")
    check(np.array_equal(rgb[0, 3], mid) and tuple(mid) == L.COLORMAPS["dusk"][3][1],
          "|χ| < ε (0.004 < 0.01) is exactly the neutral midpoint")
    check(np.array_equal(rgb[0, 4], rgb[0, 5]), "clamped at +L")
    check(tuple(rgb[0, 6]) == L.UNDEFINED_RGB, "NaN (undefined) is grey")
    check(int(rgb[0, 0].sum()) < int(mid.sum()) and int(rgb[0, 4].sum()) < int(mid.sum()),
          "both ends darker than the neutral midpoint (a diverging map)")
    check(not np.array_equal(L.color_lyapunov(np.array([[-1.0]]), 4.0),
                             L.color_lyapunov(np.array([[-1.0]]), 2.0)),
          "a different ±L recolours the same χ")

    print("\nIn the window:")
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    import tempfile
    from pathlib import Path

    from app import sandbox as sb
    from app import session as session_module
    from app import settings as settings_module
    from app.settings import Settings
    app = QApplication.instance() or QApplication(sys.argv)
    # As app/test_sandbox.py: never touch ~/.complexdynamics.
    sb.load_settings = lambda: Settings()
    sb.save_settings = lambda settings: None
    fake_library = tempfile.mktemp(suffix="-library.txt")
    sb.library_path = lambda: fake_library
    fake_config = Path(tempfile.mkdtemp(suffix="-config"))
    settings_module.config_dir = lambda: fake_config
    window = sb.SandboxWindow()
    window.show()
    window._apply_param_change(complex(0.2, 0))
    left, right = window.plane_frame, window.plane_frame2
    check(left.mode_control.labels() == ["Escape", "Green's", "Cycles", "Period"]
          and right.mode_control.labels() == ["Escape", "Basins", "Green's"],
          "the visible segments: the older modes")
    check(left.mode_control.overflow_items()[:2] == ["parameter_targets", "parameter_lyapunov"]
          and right.mode_control.overflow_items() == ["targets", "lyapunov"]
          and [b.text() for b in left.mode_control.more_buttons()] == ["More ▾"],
          "Targets and Lyapunov sit behind 'More ▾' in each plane")
    left.mode_control.trigger("parameter_lyapunov")
    more = left.mode_control.more_buttons()[0]
    check(window.pane.render_mode == "parameter_lyapunov" and more.text() == "Lyapunov ▾"
          and more.isChecked() and left.mode_control.current() == "parameter_lyapunov",
          "choosing Lyapunov from More: the pane switches, the button reads 'Lyapunov ▾'")
    right.mode_control.trigger("lyapunov")

    def settled() -> bool:
        # The full-resolution buffer has arrived (the preview is a quarter of it).
        return all(p.image_view._buffer_mode == p.render_mode
                   and p.image_view._buffer_payload is not None
                   and p.image_view._buffer_payload.shape[-1] >= p.viewport.resolution
                   for p in window.panes)
    check(wait_for(app, settled), "both planes render in Lyapunov mode")
    starts, computes = window.render_start_count, session_module.RENDER_COMPUTE_COUNT
    view = window.pane.image_view
    before = view._pixmap.toImage()
    window._on_settings_applied(dataclasses.replace(window.session.settings, lyapunov_clamp=0.5))
    QTest.qWait(400)
    after = view._pixmap.toImage()
    check(window.render_start_count == starts and session_module.RENDER_COMPUTE_COUNT == computes,
          "changing ±L starts no render (render counters unchanged)")
    check(before != after, "…but the image is recoloured")
    window._on_settings_applied(dataclasses.replace(window.session.settings, lyapunov_colormap="orchid"))
    QTest.qWait(400)
    check(window.render_start_count == starts and session_module.RENDER_COMPUTE_COUNT == computes
          and view._pixmap.toImage() != after, "a colour-map change recolours without rendering too")
    text = window.image_view2.chi_text_at(0.1 + 0.1j)
    check(text == "Lyapunov χ = −0.5928 · exact (cycle)", f"the cursor chip on the dynamical plane: {text!r}")
    window._on_settings_applied(dataclasses.replace(window.session.settings, lyapunov_n=400))
    QTest.qWait(400)
    check(window.render_start_count > starts, "changing N does render")
    left.mode_control.trigger("parameter")
    check(more.text() == "More ▾" and not more.isChecked() and window.pane.render_mode == "parameter",
          "back to Escape: the button reads 'More ▾' again")
    wait_for(app, settled)

    print("\nL(a) and the bifurcation measure in the window (Part 3):")
    check(left.mode_control.overflow_items()[2:] == ["parameter_lyapunov_exponent", "parameter_bifurcation"],
          "L(a) and Bifurcation are in the parameter plane's More ▾")
    left.mode_control.trigger("parameter_lyapunov_exponent")
    check(left.strategy_text() == "L(a) · exact", f"the header says L(a) is exact: {left.strategy_text()!r}")
    check(wait_for(app, settled), "L(a) renders")
    left.mode_control.trigger("parameter_bifurcation")
    check(wait_for(app, settled), "the bifurcation measure renders")
    chips = dict((k, v) for k, v in window.image_view.readout_chips() if k)
    mass = window.image_view.bifurcation_mass()
    check(mass is not None and chips.get("μ") == f"mass {mass:.4f} in view" and 0.3 < mass <= 0.52,
          f"a chip reads the mass in the view ({chips.get('μ')!r}; the default view holds most of M)")
    check(window.facts_panel.L_text().endswith("· exact"), f"Facts: L(a) = {window.facts_panel.L_text()!r}")
    window.close()

    # ---- Part 3 without the window ---------------------------------------------------
    from app.session import render_map
    from app.render_cache import RenderCache
    print("\nL(a) = log 2 + G_a(0) outside M, against the Green's mode:")
    # The parameter Green's mode iterates the critical point 0, so it IS
    # G_a(0) = ½ G_M(a). At its default escape radius it is truncated
    # (~1e-3 / 2^n); at R = 1e8 that error is below double precision.
    vp = cdx.Viewport(complex(-0.5, 0), 1.5, 128)
    rs_far = cdx.RenderSettings(2000, 1e8, 1e-6, 0)
    Lp = render_map(mb, 0j, vp, rs_far, "parameter_lyapunov_exponent")
    g = render_map(mb, 0j, vp, rs_far, "parameter_greens")
    out = g > 0
    err = float(np.max(np.abs(Lp[0][out] - math.log(2) - g[out])))
    check(out.sum() > 5000 and err < 1e-9 and bool(np.all(Lp[2] == 1)),
          f"exact at every pixel, and L − log 2 = Green's mode to 1e-9 outside M ({err:.1e})")
    check(bool(np.all(Lp[0][~out] == math.log(2))), "inside M (G = 0): L = log 2 exactly")

    print("\nBifurcation measure of z² + a over [−4, 4]²:")
    vp4 = cdx.Viewport(0j, 4.0, 256)
    cache = RenderCache(1 << 28)
    before = session_module.RENDER_COMPUTE_COUNT
    bif = render_map(mb, 0j, vp4, RS, "parameter_bifurcation", cache=cache)
    render_map(mb, 0j, vp4, RS, "parameter_lyapunov_exponent", cache=cache)
    check(session_module.RENDER_COMPUTE_COUNT == before + 2,
          "the bifurcation mode reuses the L(a) render (switching between them is a cache hit)")
    dens = bif[3]
    mass = L.mass_in_view(dens, vp4, 0j, 4.0)
    check(abs(mass - 0.5) < 0.02, f"total mass in a view of radius 4: {mass:.4f} (½ ± 0.02)")
    # ∂M, filaments included (no pixel-level mask sees those): the Koebe lower
    # bound dist(a, M) >= sinh G / (2 e^G |∇G|), G = G_M = 2(L − log 2).
    h = L.pixel_spacing(vp4)
    G = 2 * (bif[0] - math.log(2))
    gy, gx = np.gradient(G, h)
    with np.errstate(all="ignore"):
        dist = np.where(G > 0, np.sinh(G) / (2 * np.exp(G) * np.hypot(gx, gy)), 0.0)
    top = float(np.nanmax(dens))
    ratio = {k: float(np.nanmax(np.abs(dens[dist > k * h])) / top) for k in (2, 6)}
    print(f"    outside M, max density / max: {ratio[2]:.1e} beyond 2 px of ∂M, {ratio[6]:.1e} beyond 6 px")
    check(ratio[6] < 1e-3,
          "density outside M is below 1e-3 of its maximum away from ∂M (6 px: the 5-point Laplacian's "
          "error near ∂M is a fixed fraction per pixel of distance, ~4e-3 at 2 px at any resolution)")

    # Cubic z³ − 3z + a: two critical points ±1 with critical values ∓2 + a, so
    # G(±1) = G(∓2 + a)/3 ≈ (1/3) log|a| and L ≈ log 3 + (2/3) log|a|: total mass 2/3.
    cubic3 = cdx.RationalMap.from_expression("z^3-3*z+a", "a", {})
    vpc = cdx.Viewport(0j, 5.5, 256)
    bc = render_map(cubic3, 0j, vpc, RS, "parameter_bifurcation")
    mc = L.mass_in_view(bc[3], vpc, 0j, 5.5)
    check(abs(mc - 2 / 3) < 0.02, f"z³ − 3z + a (two critical points): total mass {mc:.4f} (⅔ ± 0.02)")

    print("\nRational families (exact, DeMarco):")
    kim = cdx.RationalMap.from_expression("(z^2+a)/(z^2-1)", "a", {})
    pk = render_map(kim, 0j, cdx.Viewport(0j, 2.0, 25), RS, "parameter_lyapunov_exponent")
    defined = ~np.isnan(pk[0])
    check(pk.shape == (3, 25, 25) and bool(np.all(pk[2][defined] == 1)) and bool(np.all(pk[1] == 0)),
          "full resolution (25² for a 25² view), exact, no standard errors")
    check(int((~defined).sum()) == 1 and bool(np.isnan(pk[0][12, 6])),
          "undefined only at a = −1, where Kim's map is the constant 1 (Res F = 0)")
    check(bool(np.all(np.isfinite(pk[0][11:14, 5:8][defined[11:14, 5:8]])))
          and int(defined[11:14, 5:8].sum()) == 8,
          "the 8 pixels around a = −1 are finite (critical points collide, the sum stays finite)")
    check(bool(np.all(pk[0][defined] >= 0.5 * math.log(2) - 1e-9)),
          "L ≥ ½ log d at every other pixel")
    for a in (0.3 + 0j, complex(-0.4, 0.9)):
        ex, est = L.lyapunov_exponent(kim, a), cdx.estimate_lyapunov_exponent(kim, a, samples=20000)
        check(ex.ok and ex.demarco and abs(ex.value - est.value) < 3 * est.std_error,
              f"Kim at a = {a}: DeMarco {ex.value:.5f} within 3 se of the estimator "
              f"{est.value:.5f} ± {est.std_error:.5f}")
    check(L.L_text(L.lyapunov_exponent(kim, 0.3)).endswith("· exact (DeMarco)")
          and L.L_text(L.lyapunov_exponent(mb, 0.3)).endswith("· exact"),
          "the label says 'exact (DeMarco)' for a rational map, 'exact' for a polynomial")
    rest = cdx.estimate_lyapunov_exponent(mb, 0.5 + 0.5j, samples=200000)
    exact = cdx.polynomial_lyapunov_exponent(mb, 0.5 + 0.5j)
    check(abs(rest.value - exact.value) < 3 * rest.std_error,
          f"the estimator on a polynomial is within 3 se of the exact value "
          f"({rest.value:.4f} ± {rest.std_error:.4f} vs {exact.value:.4f})")
    check(L.L_text(cdx.estimate_lyapunov_exponent(kim, 0.3, samples=2000)).endswith("· estimated, M = 2000"),
          "the estimator (tests only) still labels itself 'estimated, M = 2000'")


if __name__ == "__main__":
    main()
    print(f"\n{'ALL CHECKS PASSED' if failures == 0 else 'SOME CHECKS FAILED'} "
          f"({failures} failure{'' if failures == 1 else 's'})")
    sys.exit(0 if failures == 0 else 1)
