"""test_gpu.py -- the GPU engine (prompt C, step 1: escape / smooth, both planes).

Routing (no GL needed):
  * FLOAT32_PIXEL_LIMIT is 2^-20, and past_float32_precision switches
    exactly there, for a centre-dominated and a scale-dominated view;
  * the chip texts; decide() for every setting, with fake engines (no GPU,
    an unported mode, a plan the GPU cannot run, past float32 with and
    without float64);
  * the Engine setting (default Auto, its four choices).

GPU (an OpenGL 3.3 core context; skipped with a message when none can be
made, unless CDX_GPU_REQUIRE=1, which CI sets on Linux under Mesa llvmpipe
together with CDX_GPU_ALLOW_SOFTWARE=1):
  * both precisions pass their self-test (float64 only if offered);
  * AUTO is DISPLAY-EXACT against Engine = CPU (app/gpu/routing.py), every
    ported mode (julia; parameter: unicritical, multicritical slowest /
    fastest / per-critical, non-monic, degree 6; Green's both planes;
    L(a); the bifurcation measure, whose L is float64 everywhere), at a
    moderate zoom and just above the float32 threshold: labels 100 %
    identical, every pixel kept from the float32 pass within 1e-4 relative
    (the smooth count relative to max(|nu|, 1)), and the painted image
    (app.sandbox.array_to_rgb) within one colour level on >= 99.9 % of
    pixels. Fixed-up pixels' differences and the raw float32 / float64
    figures are printed as diagnostics, not asserted, and so is a table of
    long-dwell views at the Mandelbrot boundary;
  * a job's pixel mask: masked pixels bit-identical to an unmasked render,
    every mode and precision;
  * changing a or a coefficient compiles nothing; a new structure compiles
    one program;
  * tiles: a large job runs in several tiles with monotone progress, and a
    cancel between tiles returns None;
  * a lost context is recreated once (same image); lost twice, the engine
    gives up and render_map renders on the CPU, saying why;
  * switching Engine to CPU and back reuses the cache and the programs;
  * the window's status chip names the engine and the renderer.

CPU fallback (CDX_GPU_FORCE_UNAVAILABLE=1, in a subprocess): every render
mode renders through the CPU and the report says "no usable GPU".

Run from the repository root (a real display: not QT_QPA_PLATFORM=offscreen,
which has no OpenGL on macOS):
    PYTHONPATH=cdx/build python -m app.gpu.test_gpu
"""
from __future__ import annotations

import os
import subprocess
import sys
import time

import numpy as np

import cdx

from app.gpu import glsl, parity, routing
from app.gpu.engine import GpuEngine, GpuInfo, GpuUnavailable
from app.gpu.routing import (FLOAT32_PIXEL_LIMIT, Decision, EngineReport, decide,
                             past_float32_precision)

failures = 0


def check(cond: bool, what: str) -> None:
    global failures
    print(f"  [{'PASS' if cond else 'FAIL'}] {what}")
    if not cond:
        failures += 1


def report(what: str) -> None:
    print(f"  [INFO] {what}")


# ---- routing ---------------------------------------------------------------------------
class _AllValid(dict):
    """A validation cache in which every test has run and passed."""
    def __contains__(self, key):
        return True

    def __missing__(self, key):
        return True


class FakeEngine:
    def __init__(self, available=True, fp64=False, beats=False, reason=""):
        self.info = GpuInfo(available, renderer="Fake GPU", fp64=fp64, reason=reason)
        # every precision and kernel family validated (routing.self_test, mode_validated)
        self._self_test = _AllValid({"fp64_faster": beats})

    @property
    def available(self):
        return self.info.available


def threshold_viewport(center: complex, res: int, factor: float) -> cdx.Viewport:
    """A view whose pixel is `factor` times the float32 limit at `center`."""
    pix = factor * FLOAT32_PIXEL_LIMIT * abs(center)
    return cdx.Viewport(center, pix * (res - 1) / 2, res)


def test_routing() -> None:
    print("\nRouting:")
    check(FLOAT32_PIXEL_LIMIT == 2.0 ** -20, "the float32 limit is 2^-20 of max(|centre|, scale)")
    c = complex(-0.743643887037151, 0.131825904205330)
    check(not past_float32_precision(threshold_viewport(c, 512, 1.01))
          and past_float32_precision(threshold_viewport(c, 512, 0.99)),
          "centre-dominated view: float32 just above the limit, past it just below")
    # scale-dominated: centre 0, scale s -> pixel 2s/(res-1) against s
    res = 512
    s_edge = 1.0
    vp_hi = cdx.Viewport(0j, s_edge, res)
    check(not past_float32_precision(vp_hi), "a view at the origin is never past it at sane sizes")
    vp_tiny = cdx.Viewport(0j, 1e-3, 2 ** 22)   # pixel = 2s/(res-1) ~ 4.8e-10 < 2^-20 * 1e-3
    check(past_float32_precision(vp_tiny), "scale-dominated: past it once a pixel < 2^-20 · scale")

    check(EngineReport("gpu32", "Intel UHD 617", 41.2).chip_text() == "GPU float32 · Intel UHD 617 · 41 ms",
          "chip: 'GPU float32 · <renderer> · 41 ms'")
    check(EngineReport("cpu", reason="auto: past float32 precision", ms=812).chip_text()
          == "CPU float64 (auto: past float32 precision) · 812 ms",
          "chip: 'CPU float64 (auto: past float32 precision)'")
    check(EngineReport("cpu", reason="no usable GPU: llvmpipe", ms=5).chip_text()
          == "CPU (no usable GPU: llvmpipe) · 5 ms", "chip: 'CPU (no usable GPU: llvmpipe)'")
    check(EngineReport("gpu64", "X", cached=True).chip_text() == "GPU float64 · X · cached",
          "chip: a cache hit says so")
    check(EngineReport("gpu32fix", "Intel UHD 617", 120, fixup_fraction=0.123,
                       fixup_engine="GPU").chip_text()
          == "GPU float32 + f64 fix-up (12 %, GPU) · Intel UHD 617 · 120 ms",
          "chip: 'GPU float32 + f64 fix-up (n %, GPU)' names the fix-up engine")
    check(EngineReport("gpu64", "X", 9, reason="auto: past float32 precision").chip_text()
          == "GPU float64 (auto: past float32 precision) · X · 9 ms",
          "chip: 'GPU float64 (auto: past float32 precision)'")

    near = cdx.Viewport(complex(-0.75, 0), 1.5, 512)
    deep = threshold_viewport(c, 512, 0.5)
    ok_plan = {"ok": True, "z_terms": 3, "a_terms": 2, "seeds": [0j], "coeffs": [0j, 0j, 1 + 0j],
               "all_critical": [0j]}
    check(decide("cpu", FakeEngine(), "parameter", near, ok_plan) == Decision("cpu"),
          "setting CPU: the CPU, no reason needed")
    d = decide("auto", None, "parameter", near, ok_plan)
    check(d.engine == "cpu" and d.reason.startswith("no usable GPU"), "no engine: CPU, 'no usable GPU'")
    d = decide("auto", FakeEngine(False, reason="llvmpipe"), "parameter", near, ok_plan)
    check(d == Decision("cpu", "no usable GPU: llvmpipe"), "software GL: 'no usable GPU: llvmpipe'")
    d = decide("auto", FakeEngine(), "parameter_basin", near, None)
    check(d.engine == "cpu" and "not on the GPU" in d.reason, "an unported mode: CPU, says so")
    d = decide("auto", FakeEngine(), "parameter", near,
               {"ok": False, "reason": "critical points move with a"})
    check(d == Decision("cpu", "critical points move with a: not on the GPU yet"),
          "a plan the GPU cannot run: CPU, with the plan's reason")
    check(decide("auto", FakeEngine(), "parameter", near, ok_plan) == Decision("gpu32fix"),
          "auto, moderate zoom: GPU float32 + f64 fix-up")
    check(decide("auto", FakeEngine(fp64=False), "parameter", deep, ok_plan)
          == Decision("cpu", "auto: past float32 precision"),
          "auto past float32, no float64: CPU float64")
    check(decide("auto", FakeEngine(fp64=True, beats=False), "parameter", deep, ok_plan)
          == Decision("cpu", "auto: past float32 precision"),
          "auto past float32, GPU float64 slower than the CPU: CPU float64")
    check(decide("auto", FakeEngine(fp64=True, beats=True), "parameter", deep, ok_plan)
          == Decision("gpu64", "auto: past float32 precision"),
          "auto past float32, GPU float64 validated and faster: GPU float64")
    L = "parameter_lyapunov_exponent"
    check(decide("auto", FakeEngine(fp64=True, beats=True), L, near, ok_plan, float64_only=True)
          == Decision("gpu64", "bifurcation: float64 L"),
          "bifurcation (float64 only), fast GPU float64: GPU float64 even at moderate zoom")
    check(decide("gpu32", FakeEngine(fp64=False), L, near, ok_plan, float64_only=True)
          == Decision("cpu", "bifurcation: float64 L"),
          "bifurcation, no GPU float64: CPU float64 even with GPU float32 chosen")
    check(decide("gpu64", FakeEngine(fp64=True, beats=False), L, near, ok_plan, float64_only=True)
          == Decision("gpu64"), "bifurcation, GPU float64 chosen: GPU float64")
    check(decide("cpu", FakeEngine(fp64=True, beats=True), L, near, ok_plan, float64_only=True)
          == Decision("cpu"), "bifurcation, CPU chosen: the CPU")
    check(decide("gpu64", FakeEngine(fp64=False), "parameter", near, ok_plan) == Decision("gpu32fix"),
          "GPU float64 chosen but unavailable: behaves as Auto")
    check(decide("gpu32", FakeEngine(), "parameter", near, ok_plan) == Decision("gpu32"),
          "GPU float32 chosen: raw float32, no fix-up")
    check(decide("gpu32", FakeEngine(), "parameter", deep, ok_plan) == Decision("gpu32"),
          "GPU float32 forced: kept even past the limit")

    # step 4a: which maps with moving critical points the GPU takes
    vp4 = cdx.Viewport(0j, 2.0, 16)
    st4 = cdx.RenderSettings()
    E = lambda e: cdx.RationalMap.from_expression(e, "a", {}, e)   # noqa: E731
    c1 = E("z^3 + a*z + 1")
    modes4 = ("parameter", "parameter_lyapunov_exponent", "parameter_lyapunov", "parameter_targets",
              "parameter_period")
    p = {mo: routing.escape_plan(c1, 0j, vp4, st4, mo) for mo in modes4}
    check(all(p[mo]["ok"] and p[mo]["moving"]["kind"] == 2 for mo in modes4)
          and [round(abs(c), 12) for c in p["parameter"]["moving"]["collisions"]] == [0.0],
          "z^3 + a z + 1: every parameter mode solves its two critical points per pixel; the one "
          "label collision is a = 0")
    q = routing.escape_plan(E("z^2 + a*z"), 0j, vp4, st4, "parameter_greens")
    check(q["ok"] and q["moving"]["kind"] == 1, "z^2 + a z: Green's follows its one moving critical point")
    g = routing.escape_plan(c1, 0j, vp4, st4, "parameter_greens")
    w = routing.escape_plan(E("z^4 + a*z^2 + z"), 0j, vp4, st4, "parameter")
    pre = routing.escape_plan(E("z^3 + a*z^2"), 0j, vp4, st4, "parameter")
    check(not g["ok"] and not w["ok"] and not pre["ok"] and "move with a" in w["reason"],
          "CPU: Green's of a cubic (front() is not a label), a quartic (f' cubic), and a cubic whose "
          "other critical point is pre-fixed (the unicritical path's front())")

    mv = routing.escape_plan(E("(z-a)*(z^2+a)/(z-a)"), 0j, vp4, st4, "parameter")
    cst = routing.escape_plan(cdx.RationalMap.from_expression("((z^2-1)/(2*z-2))^2", "", {}, "c"),
                              0j, vp4, st4, "julia")
    check(not mv["ok"] and mv["reason"] == routing.COMMON_FACTOR_MOVES and cst["ok"],
          "a common factor that moves with a: CPU, with the reason; a constant one is cancelled "
          "once, so ((z^2-1)/(2z-2))^2 stays on the GPU")

    from app.settings import FIELD_SPECS, Settings
    spec = FIELD_SPECS["engine"]
    check(Settings().engine == "auto" and spec.choices == ("auto", "gpu32", "gpu64", "cpu"),
          "Engine setting: Auto by default; Auto | GPU float32 | GPU float64 | CPU")


# ---- GPU -------------------------------------------------------------------------------
M = cdx.RationalMap.mandelbrot()
SEAHORSE = complex(-0.743643887037151, 0.131825904205330)


def cpu_render(m, a, vp, st, mode, strategy="slowest", index=0):
    r = cdx.Renderer(map=cdx.Map.custom(m, a), viewport=vp, settings=st)
    if mode == "julia":
        v, _labels, e = r.render_julia(None)
    else:
        v, e = r.render_parameter(None, routing._strategy_enum(strategy), index)
    return v, e


# float32 smooth parity is asserted where the CPU orbit escapes within this
# many iterations: past it, near a boundary, float32 orbits leave the
# float64 ones (measured: see the long-dwell table and the checkpoint notes).
FLOAT32_SMOOTH_DWELL = 50


def gpu_parity(engine, m, a, vp, st, mode, kind, strategy="slowest", index=0, dwell_cap=None):
    plan = routing.escape_plan(m, a, vp, st, mode, strategy, index)
    assert plan["ok"], plan["reason"]
    v, e = cpu_render(m, a, vp, st, mode, strategy, index)
    arr, rep = routing.render_on_gpu(engine, Decision(kind), plan, mode, vp, st, strategy)
    where = e > 0.5
    if dwell_cap is not None:
        where &= v < dwell_cap
    return parity.compare(e, arr[1], v, arr[0], where), rep


PARITY_CASES = [
    # (name, map, a, mode, strategy, moderate view (centre, scale), threshold centre)
    ("Mandelbrot", M, 0j, "parameter", "slowest", (complex(-0.75, 0), 1.5), complex(0, 1)),
    ("Mandelbrot at -1.5437 (Misiurewicz)", M, 0j, "parameter", "slowest",
     (complex(-1.5, 0), 0.2), complex(-1.5436890126920764, 0)),
    ("z^3 - 3z + a, slowest", cdx.RationalMap.from_expression("z^3 - 3*z + a", "a", {}), 0j,
     "parameter", "slowest", (0j, 3.0), complex(-2.0, 2.0)),
    ("z^3 - 3z + a, fastest", cdx.RationalMap.from_expression("z^3 - 3*z + a", "a", {}), 0j,
     "parameter", "fastest", (0j, 3.0), complex(-2.0, 2.0)),
    ("z^3 - 3z + a, per-critical 1", cdx.RationalMap.from_expression("z^3 - 3*z + a", "a", {}), 0j,
     "parameter", "per_critical", (0j, 3.0), complex(-2.0, 2.0)),
    ("multibrot 6", cdx.RationalMap.multibrot(6), 0j, "parameter", "slowest", (0j, 1.3),
     complex(0.0, 1.0)),
    ("0.5 z^2 + a (non-monic)", cdx.RationalMap.from_expression("0.5*z^2 + a", "a", {}), 0j,
     "parameter", "slowest", (complex(-1.0, 0), 3.0), complex(0.0, 0.5)),
    ("Julia z^2 + (-0.12 + 0.75i)", M, complex(-0.12, 0.75), "julia", "slowest", (0j, 1.5),
     complex(0.3, 0.05)),
    ("Julia 2z^3 + (0.1 + 0.2i) (non-monic)", cdx.RationalMap.from_expression("2*z^3 + a", "a", {}),
     complex(0.1, 0.2), "julia", "slowest", (0j, 1.0), complex(0.35, 0.3)),
]


# DISPLAY-EXACT (app/gpu/routing.py): labels identical to float64's; kept
# float32 values within KEPT_REL of float64's; the painted image within one
# colour level of Engine = CPU's on >= RGB_AGREE of pixels.
KEPT_REL = 1e-4
RGB_AGREE = 0.999


def _labels(mode: str, arr: np.ndarray) -> np.ndarray | None:
    """The label image Auto must get exactly right (None: compared through
    the value and the colours alone)."""
    if mode in ("julia", "parameter"):
        return arr[1] > 0.5
    if mode in ("greens", "parameter_greens"):
        return arr > 0.0
    if mode in ("lyapunov", "parameter_lyapunov"):   # kind, period, which critical point
        return (arr[1] * 4096 + arr[2]) * 64 + arr[3]
    if mode in ("targets", "parameter_targets"):     # the row (or other / undecided), the period
        a = np.asarray(arr)
        return a[0] * 4096 + a[2]
    if mode == "basin":                                # the basin and its step count (shading)
        return arr[0] * 1e6 + arr[1]
    if mode == "parameter_period":                     # period, undetermined, infinity, mixed
        return arr[0] * 8 + arr[1] + 2 * arr[2] + 4 * arr[3]
    return None


def _value(mode: str, arr: np.ndarray) -> np.ndarray:
    if mode in ("basin", "parameter_period"):          # no continuous value: labels alone
        return np.zeros(np.asarray(arr).shape[-2:])
    if mode in ("greens", "parameter_greens"):
        return arr
    if mode == "parameter_bifurcation":
        return arr[3]
    if mode in ("targets", "parameter_targets"):
        return np.asarray(arr)[1]
    return arr[0]


def auto_display_exact(engine, m, a, vp, st, mode, strategy="slowest", index=0, **kw):
    """Auto through render_map (the app's path) against Engine = CPU:
    (label agreement or None, max rel error on kept pixels, max rel error on
    fixed pixels, share of pixels within one colour level, report)."""
    from app.session import render_map
    from app.sandbox import array_to_rgb
    from app.settings import Settings
    r = EngineReport()
    out = render_map(m, a, vp, st, mode, strategy=strategy, critical_index=index, engine="auto",
                     gpu=engine, report=r, **kw)
    cpu = render_map(m, a, vp, st, mode, strategy=strategy, critical_index=index, **kw)
    lo, lc = _labels(mode, out), _labels(mode, cpu)
    agree = None if lo is None else float(np.mean(lo == lc))
    vo, vc = _value(mode, out), _value(mode, cpu)
    # a count (the smooth escape value) and chi (diverging about 0) are
    # relative to max(|v|, 1); the potentials and L to |v|
    floor = 1.0 if mode in ("julia", "parameter", "lyapunov", "parameter_lyapunov", "targets",
                            "parameter_targets") else 1e-300
    with np.errstate(invalid="ignore", divide="ignore"):
        rel = np.where(vo == vc, 0.0, np.abs(vo - vc) / np.maximum(np.abs(vc), floor))
    rel = np.where(np.isnan(vo) & np.isnan(vc), 0.0, rel)
    rel = np.where(np.isnan(rel), np.inf, rel)
    kept = np.ones(vo.shape, bool) if r.mask is None else r.mask == 0
    if mode == "parameter_bifurcation":
        kept = np.zeros(vo.shape, bool)        # float64 everywhere: nothing kept from float32
    # Labels: identical on every pixel the float32 pass kept. A pixel the
    # fix-up recomputed carries the fix-up engine's float64 label: the CPU's
    # own (identical) when the fix-up runs on the CPU; GPU float64's
    # otherwise, which can differ from cdx's on a long chaotic orbit (two
    # roundings, neither the true orbit -- measured: z^3 + a, an 800-step
    # transient into a superattracting cycle that one rounding reaches
    # within 1000 steps and the other does not). Those are counted.
    if lo is not None:
        diff = lo != lc
        agree_kept = float(np.mean(~diff[kept])) if kept.any() else 1.0
        fixed_diff = int((diff & ~kept).sum())
        gpu_fix = r.engine == "gpu32fix" and r.fixup_engine == "GPU"
        agree = agree_kept if gpu_fix else float(np.mean(~diff))
        r.fixed_label_diff = fixed_diff
    worst_kept = float(rel[kept].max()) if kept.any() else 0.0
    worst_fixed = float(rel[~kept].max()) if (~kept).any() else 0.0
    s = Settings()
    rgb_o = array_to_rgb(out, mode, s, st.max_iter, kw.get("targets")).astype(int)
    rgb_c = array_to_rgb(cpu, mode, s, st.max_iter, kw.get("targets")).astype(int)
    if mode in ("targets", "parameter_targets") and getattr(out, "conflicts", None) != cpu.conflicts:
        r.conflict_mismatch = (getattr(out, "conflicts", None), cpu.conflicts)
    rgb_ok = float(np.mean(np.abs(rgb_o - rgb_c).max(axis=-1) <= 1))
    return agree, worst_kept, worst_fixed, rgb_ok, r


_ENGINE = [None]   # test_parity's engine, for _auto_row's reports


def _auto_row(name, where, mode, agree, worst_kept, worst_fixed, rgb_ok, r) -> None:
    ok = (r.engine in ("gpu32fix", "gpu64", "cpu") and (agree is None or agree == 1.0)
          and worst_kept <= KEPT_REL and rgb_ok >= RGB_AGREE
          and getattr(r, "conflict_mismatch", None) is None)
    if mode != "parameter_bifurcation":
        ok = ok and r.engine == "gpu32fix"
    if r.engine == "cpu" and "failed its GPU self-test" in (r.reason or ""):
        # Auto did the right thing: this kernel failed its validation on this
        # machine, so the whole image is cdx's -- reported with the reason
        why = (routing.validation_failure(_ENGINE[0], mode, False, True)
               or routing.validation_failure(_ENGINE[0], mode, False, False))
        report(f"{name} · {where}: engine cpu, not asserted -- the GPU kernel failed its "
               f"validation here ({why or r.reason})")
        if agree is None or agree == 1.0:
            return
    lab = "—" if agree is None else f"{100 * agree:.3f} %"
    extra = getattr(r, "fixed_label_diff", 0)
    if extra:
        lab += f" (kept; {extra} fixed pixel(s) carry GPU float64's label, not cdx's)"
    fix = (f"fix-up {100 * r.fixup_fraction:.1f} % on {r.fixup_engine}" if r.engine == "gpu32fix"
           else f"engine {r.engine}")
    check(ok, f"{name} · {where}: labels {lab}, kept max rel {worst_kept:.1e}, "
              f"RGB ±1 on {100 * rgb_ok:.3f} %, {fix} (fixed max rel {worst_fixed:.1e}, reported)")


def test_parity(engine) -> None:
    _ENGINE[0] = engine
    kinds = ["gpu32"] + (["gpu64"] if routing.has_fp64(engine) else [])
    st = cdx.RenderSettings()
    st.max_iter = 500
    res = 192
    report(f"fix-up engine on this machine: {'GPU' if routing.fp64_beats_cpu(engine) else 'CPU'} "
           f"float64 (GPU/CPU seconds at {routing.FP64_BENCH_RES}²: "
           f"{engine.__dict__.get('_self_test', {}).get('fp64_times')})")
    print("  Auto, display-exact -- asserted: labels 100 %, kept values rel <= 1e-4, "
          "RGB within 1 level on >= 99.9 %:")
    for name, m, a, mode, strategy, (center, scale), tcenter in PARITY_CASES:
        index = 1 if strategy == "per_critical" else 0
        for where, vp in (("moderate", cdx.Viewport(center, scale, res)),
                          ("just above the threshold", threshold_viewport(tcenter, res, 1.25))):
            assert not past_float32_precision(vp)
            _auto_row(name, where, mode, *auto_display_exact(engine, m, a, vp, st, mode, strategy, index))
            for kind in kinds:   # the raw engines, as diagnostics
                p, _ = gpu_parity(engine, m, a, vp, st, mode, kind, strategy, index)
                report(f"      raw {kind} (not asserted): {p.row()}")

    print("\n  Auto, step-2 modes (same criterion):")
    cub = cdx.RationalMap.from_expression("z^3 - 3*z + a", "a", {})
    nm = cdx.RationalMap.from_expression("0.5*z^2 + a", "a", {})
    for name, m, a_, mode, (center, scale), tcenter in (
            ("Green's, Julia z^2 + (-0.12 + 0.75i)", M, complex(-0.12, 0.75), "greens", (0j, 1.5),
             complex(0.3, 0.05)),
            ("Green's, Mandelbrot", M, 0j, "parameter_greens", (complex(-0.75, 0), 1.5), complex(0, 1)),
            ("Green's, z^3 - 3z + a", cub, 0j, "parameter_greens", (0j, 3.0), complex(-2.0, 2.0)),
            ("L(a), Mandelbrot", M, 0j, "parameter_lyapunov_exponent", (complex(-0.75, 0), 1.5),
             complex(0, 1)),
            ("L(a), z^3 - 3z + a", cub, 0j, "parameter_lyapunov_exponent", (0j, 3.0), complex(-2.0, 2.0)),
            ("L(a), 0.5 z^2 + a", nm, 0j, "parameter_lyapunov_exponent", (complex(-1.0, 0), 3.0),
             complex(0.0, 0.5)),
            ("bifurcation (float64 L), Mandelbrot", M, 0j, "parameter_bifurcation",
             (complex(-0.75, 0), 1.5), complex(0, 1))):
        for where, vp in (("moderate", cdx.Viewport(center, scale, 128)),
                          ("just above the threshold", threshold_viewport(tcenter, 128, 1.25))):
            _auto_row(name, where, mode, *auto_display_exact(engine, m, a_, vp, st, mode))

    print("\n  Auto, Lyapunov chi (orbit tracker on the GPU; same criterion):")
    from app.lyapunov import LyapunovConfig
    for name, m, a_, mode, (center, scale), tcenter, cfg, idx in (
            ("chi, Julia z^2 + (-0.12 + 0.75i)", M, complex(-0.12, 0.75), "lyapunov", (0j, 1.5),
             complex(0.3, 0.05), LyapunovConfig(), 0),
            ("chi, Julia, Euclidean", M, complex(-0.12, 0.75), "lyapunov", (0j, 1.5),
             complex(0.3, 0.05), LyapunovConfig(metric="euclidean"), 0),
            ("chi, Mandelbrot (max)", M, 0j, "parameter_lyapunov", (complex(-0.75, 0), 1.5),
             complex(0, 1), LyapunovConfig(), 0),
            ("chi, z^3 + a", cdx.RationalMap.multibrot(3), 0j, "parameter_lyapunov", (0j, 1.3),
             complex(0.0, 1.0), LyapunovConfig(), 0),
            ("chi, 0.5 z^2 + a (non-monic)", nm, 0j, "parameter_lyapunov", (complex(-1.0, 0), 3.0),
             complex(0.0, 0.5), LyapunovConfig(), 0),
            ("chi, z^3 - 3z + a (max; two critical points)", cub, 0j, "parameter_lyapunov", (0j, 2.5),
             complex(-2.0, 2.0), LyapunovConfig(), 0),
            ("chi, z^3 - 3z + a (min)", cub, 0j, "parameter_lyapunov", (0j, 2.5), complex(-2.0, 2.0),
             LyapunovConfig(strategy="min"), 0),
            ("chi, z^3 - 3z + a (per-critical 1)", cub, 0j, "parameter_lyapunov", (0j, 2.5),
             complex(-2.0, 2.0), LyapunovConfig(strategy="per_critical"), 1)):
        for where, vp in (("moderate", cdx.Viewport(center, scale, 128)),
                          ("just above the threshold", threshold_viewport(tcenter, 128, 1.25))):
            _auto_row(name, where, mode, *auto_display_exact(engine, m, a_, vp, st, mode, index=idx,
                                                             lyapunov=cfg))

    print("\n  Auto, Targets (orbit tracker, landings; same criterion, and the conflict count):")
    from app.targets import TargetRow, TargetsConfig, legacy_preset
    for name, m, a_, mode, (center, scale), tcenter, cfg in (
            ("Targets, basilica: inf, 0, -1 (a conflict)", M, complex(-1.0, 0.0), "targets", (0j, 1.8),
             complex(0.3, 0.05), TargetsConfig(rows=[TargetRow("inf"), TargetRow("0"), TargetRow("-1")])),
            ("Targets, rabbit: lands on inf / 0, speed shading", M, complex(-0.12, 0.75), "targets",
             (0j, 1.5), complex(0.3, 0.05),
             TargetsConfig(shading="speed", rows=[TargetRow("inf", match="lands"),
                                                  TargetRow("0", match="lands")])),
            ("Targets, Mandelbrot legacy (1, inf)", M, 0j, "parameter_targets", (complex(-0.75, 0), 1.5),
             complex(0, 1), legacy_preset()),
            ("Targets, Mandelbrot inf + 0, speed shading", M, 0j, "parameter_targets",
             (complex(-0.75, 0), 1.5), complex(0, 1),
             TargetsConfig(shading="speed", rows=[TargetRow("inf"), TargetRow("0")])),
            ("Targets, z^3 - 3z + a, critical value 0", cub, 0j, "parameter_targets", (0j, 2.5),
             complex(-2.0, 2.0), TargetsConfig(seed_kind="critical_value", seed_index=0,
                                               rows=[TargetRow("inf"), TargetRow("2", match="lands")]))):
        for where, vp in (("moderate", cdx.Viewport(center, scale, 128)),
                          ("just above the threshold", threshold_viewport(tcenter, 128, 1.25))):
            _auto_row(name, where, mode, *auto_display_exact(engine, m, a_, vp, st, mode, targets=cfg))
    print("\n  Auto, step 3: Basins and Period (labels only; same criterion):")
    for name, m, a_, mode, (center, scale), tcenter, idx in (
            ("Basins, basilica", M, complex(-1.0, 0.0), "basin", (0j, 1.8), complex(0.3, 0.05), 0),
            ("Basins, rabbit", M, complex(-0.12, 0.75), "basin", (0j, 1.5), complex(0.3, 0.05), 0),
            ("Basins, z^3 + 0.4i", cdx.RationalMap.multibrot(3), complex(0.0, 0.4), "basin", (0j, 1.5),
             complex(0.3, 0.05), 0),
            ("Period, Mandelbrot", M, 0j, "parameter_period", (complex(-0.75, 0), 1.5), complex(0, 1), 0),
            ("Period, z^3 - 3z + a, critical 1", cub, 0j, "parameter_period", (0j, 2.5),
             complex(-2.0, 2.0), 1)):
        for where, vp in (("moderate", cdx.Viewport(center, scale, 128)),
                          ("just above the threshold", threshold_viewport(tcenter, 128, 1.25))):
            _auto_row(name, where, mode, *auto_display_exact(engine, m, a_, vp, st, mode, index=idx))

    print("\n  Auto, step 4a: critical points that move with a, solved per pixel (same criterion):")
    E = lambda e: cdx.RationalMap.from_expression(e, "a", {}, e)   # noqa: E731
    c1, c2, c3 = E("z^3 + a*z + 1"), E("z^3 + a^2*z + a"), E("(1+a)*z^3 + z^2 + a")
    q2, lg = E("z^2 + a*z"), E("laguerre(3,a,z) + a")
    v1, t1 = (complex(0, 0.1), 2.2), complex(1.2, 1.0)        # z^3 + a z + 1: the cut from 0
    v2, t2 = (0j, 2.0), complex(1.0, 0.7)                      # the double collision at 0
    vq, tq = (complex(1.0, 0.2), 2.6), complex(1.0, 2.0)
    per = LyapunovConfig(strategy="per_critical")
    for name, m, mode, strategy, idx, kw, (center, scale), tcenter in (
            ("z^3 + a z + 1, slowest", c1, "parameter", "slowest", 0, {}, v1, t1),
            ("z^3 + a z + 1, fastest", c1, "parameter", "fastest", 0, {}, v1, t1),
            ("z^3 + a z + 1, per-critical 1", c1, "parameter", "per_critical", 1, {}, v1, t1),
            ("z^3 + a^2 z + a, per-critical 0 (double collision)", c2, "parameter", "per_critical", 0,
             {}, v2, t2),
            ("(1 + a) z^3 + z^2 + a (leading coefficient moves)", c3, "parameter", "slowest", 0, {},
             (0j, 2.5), complex(0.5, 1.0)),
            ("laguerre(3, a, z) + a, per-critical 1", lg, "parameter", "per_critical", 1, {}, (0j, 4.0),
             complex(1.0, 2.0)),
            ("z^2 + a z (one moving point)", q2, "parameter", "slowest", 0, {}, vq, tq),
            ("Green's, z^2 + a z", q2, "parameter_greens", "slowest", 0, {}, vq, tq),
            ("L(a), z^3 + a z + 1", c1, "parameter_lyapunov_exponent", "slowest", 0, {}, v1, t1),
            ("L(a), z^2 + a z", q2, "parameter_lyapunov_exponent", "slowest", 0, {}, vq, tq),
            ("chi, z^3 + a z + 1 (max)", c1, "parameter_lyapunov", "slowest", 0,
             {"lyapunov": LyapunovConfig()}, v1, t1),
            ("chi, z^3 + a z + 1 (per-critical 1)", c1, "parameter_lyapunov", "slowest", 1,
             {"lyapunov": per}, v1, t1),
            ("chi, z^3 + a^2 z + a (per-critical 0)", c2, "parameter_lyapunov", "slowest", 0,
             {"lyapunov": per}, v2, t2),
            ("Period, z^3 + a z + 1, critical 1", c1, "parameter_period", "slowest", 1, {}, v1, t1),
            ("Targets, z^3 + a z + 1, critical point 1: inf", c1, "parameter_targets", "slowest", 0,
             {"targets": TargetsConfig(seed_kind="critical_point", seed_index=1,
                                       rows=[TargetRow("inf")])}, v1, t1),
            ("Targets, z^3 + a z + 1, critical value 0: inf, lands 1", c1, "parameter_targets",
             "slowest", 0, {"targets": TargetsConfig(seed_kind="critical_value", seed_index=0,
                                                    rows=[TargetRow("inf"), TargetRow("1", match="lands")])},
             v1, t1)):
        for where, vp in (("moderate", cdx.Viewport(center, scale, 128)),
                          ("just above the threshold", threshold_viewport(tcenter, 128, 1.25))):
            _auto_row(name, where, mode, *auto_display_exact(engine, m, 0j, vp, st, mode, strategy, idx,
                                                             **kw))
    # f' with a COMPLEX coefficient on z: the tracker's derivative once
    # multiplied componentwise (C(k, 0) * gc_k), dropping its imaginary part
    # -- chi -0.734 for -0.366 at this a; every earlier case had real ones
    a_c = complex(-0.9428571428571428, -0.21428571428571397)
    for name, mode, kw in (("chi, Julia z^3 + a z + 1, complex a", "lyapunov", {"lyapunov": LyapunovConfig()}),
                           ("Targets, Julia z^3 + a z + 1: inf, 0.5873 - 0.1358i", "targets",
                            {"targets": TargetsConfig(rows=[TargetRow("inf"),
                                                            TargetRow("0.5872458492324226-0.135788629581886i")])})):
        for where, vp in (("moderate", cdx.Viewport(0j, 1.6, 128)),
                          ("just above the threshold", threshold_viewport(complex(0.3, 0.2), 128, 1.25))):
            _auto_row(name, where, mode, *auto_display_exact(engine, c1, a_c, vp, st, mode, **kw))
    for label, m, mode, why in (("z^4 + a z^2 + z", E("z^4 + a*z^2 + z"), "parameter",
                                 "critical points move with a"),
                                ("z^3 + a z + 1", c1, "parameter_greens", "critical point moves with a")):
        r = EngineReport()
        from app.session import render_map
        render_map(m, 0j, cdx.Viewport(0j, 2.0, 32), st, mode, engine="auto", gpu=engine, report=r)
        check(r.engine == "cpu" and why in r.reason,
              f"{label}, {mode}: outside step 4a, renders on the CPU saying why ({r.chip_text()!r})")

    from app.session import render_map
    r = EngineReport()
    render_map(M, 0j, cdx.Viewport(complex(-0.75, 0), 1.5, 32), st, "parameter_targets", engine="auto",
               gpu=engine, report=r, targets=TargetsConfig(rows=[TargetRow("a")]))
    check(r.engine == "cpu" and "targets depend on a" in r.reason,
          f"a target that moves with a renders on the CPU, saying why ({r.chip_text()!r})")

    print("\n  Long-dwell views at the Mandelbrot boundary (raw engines REPORTED; Auto asserted):")
    for center, scale, it in ((SEAHORSE, 1e-1, 200), (SEAHORSE, 1e-3, 500), (SEAHORSE, None, 500),
                              (complex(-1.25066, 0.02012), 1e-3, 1000)):
        st2 = cdx.RenderSettings()
        st2.max_iter = it
        vp = threshold_viewport(center, res, 1.25) if scale is None else cdx.Viewport(center, scale, res)
        for kind in kinds:
            p, _ = gpu_parity(engine, M, 0j, vp, st2, "parameter", kind)
            report(f"{center:.6f} scale {vp.scale:.1e} max_iter {it} · raw {kind}: "
                   f"{'meets' if p.labels_pass else 'MISSES'} the label criterion · {p.row()}")
        agree, wk, wf, rgb_ok, r = auto_display_exact(engine, M, 0j, vp, st2, "parameter")
        report(f"      Auto there: labels {100 * agree:.3f} %, kept max rel {wk:.1e}, RGB ±1 on "
               f"{100 * rgb_ok:.3f} %, fix-up {100 * r.fixup_fraction:.1f} % on {r.fixup_engine}")


def test_engine(engine) -> None:
    print("\nEngine:")
    info = engine.info
    report(f"renderer {info.renderer!r}, OpenGL {info.version!r}, float64 offered: "
           f"{routing.has_fp64(engine)}, software: {info.software}")
    check(routing.self_test(engine, fp64=False), "float32 self-test against cdx passes")
    if info.fp64:
        report(f"float64 self-test: {'pass' if routing.self_test(engine, True) else 'FAIL -> not offered'}")

    st = cdx.RenderSettings()
    st.max_iter = 200
    vp = cdx.Viewport(0j, 1.5, 64)
    programs = engine._thread.programs
    plan = routing.escape_plan(M, complex(0.1, 0.2), vp, st, "julia")
    routing.render_on_gpu(engine, Decision("gpu32"), plan, "julia", vp, st)
    n0 = len(programs)
    for a in (complex(-0.5, 0.5), complex(0.3, -0.1)):
        plan = routing.escape_plan(M, a, vp, st, "julia")
        routing.render_on_gpu(engine, Decision("gpu32"), plan, "julia", vp, st)
    edited = cdx.RationalMap.from_expression("1.7*z^2 + 0.3*z + a", "a", {})
    plan = routing.escape_plan(edited, 0.2j, vp, st, "julia")
    routing.render_on_gpu(engine, Decision("gpu32"), plan, "julia", vp, st)
    check(len(programs) == n0, "changing a, or a coefficient, compiles nothing")
    plan = routing.escape_plan(cdx.RationalMap.multibrot(7), 0.2j, vp, st, "julia")
    routing.render_on_gpu(engine, Decision("gpu32"), plan, "julia", vp, st)
    check(len(programs) == n0 + 1, "a new structure (degree 7) compiles one program")

    # A job's pixel mask (Auto's GPU float64 fix-up): every masked pixel is
    # bit-identical to an unmasked render, in every GPU mode and precision.
    # This pins glsl's masked_out design: on Apple's float64 driver every
    # other way of skipping pixels corrupted their computing neighbours.
    rng = np.random.default_rng(7)
    mvp = cdx.Viewport(complex(-0.5, 0.1), 1.4, 96)
    mask = (rng.random((96, 96)) < 0.3).astype(np.uint8)
    sel = mask == 1
    for mode, a in (("julia", complex(-0.12, 0.75)), ("parameter", 0j), ("greens", complex(-0.12, 0.75)),
                    ("parameter_greens", 0j), ("parameter_lyapunov_exponent", 0j)):
        plan = routing.escape_plan(M, a, mvp, st, mode)
        for fp64 in ([False, True] if routing.has_fp64(engine) else [False]):
            full = engine.render(routing.escape_job(plan, mode, mvp, st, fp64))
            part = engine.render(routing.escape_job(plan, mode, mvp, st, fp64, mask=mask))
            bad = int(np.any(part[sel] != full[sel], axis=-1).sum())
            check(bad == 0, f"masked {mode} ({'float64' if fp64 else 'float32'}): every masked pixel "
                            f"identical to the unmasked render ({bad} of {int(sel.sum())} differ)")
    # step 4a's programs (critical points solved per pixel) are new programs
    from app.lyapunov import LyapunovConfig
    from app.targets import TargetRow, TargetsConfig
    cub = cdx.RationalMap.from_expression("z^3 + a*z + 1", "a", {}, "moving cubic")
    quad = cdx.RationalMap.from_expression("z^2 + a*z", "a", {}, "moving quadratic")
    tcfg = TargetsConfig(seed_kind="critical_point", seed_index=1, rows=[TargetRow("inf")])
    for m, mode, extra in ((cub, "parameter", {}), (quad, "parameter_greens", {}),
                           (cub, "parameter_lyapunov_exponent", {}),
                           (cub, "parameter_lyapunov", {"lyapunov": LyapunovConfig(), "critical_index": 0}),
                           (cub, "parameter_period", {"critical_index": 1}),
                           (cub, "parameter_targets", {})):
        plan = routing.escape_plan(m, 0j, mvp, st, mode)
        if mode == "parameter_targets":
            plan = routing.targets_plan(plan, tcfg, 0j, "parameter")
        for fp64 in ([False, True] if routing.has_fp64(engine) else [False]):
            full = engine.render(routing.escape_job(plan, mode, mvp, st, fp64, extra=extra))
            part = engine.render(routing.escape_job(plan, mode, mvp, st, fp64, mask=mask, extra=extra))
            bad = int(np.any(part[sel] != full[sel], axis=-1).sum())
            msg = (f"masked {mode}, moving critical points ({'float64' if fp64 else 'float32'}): "
                   f"every masked pixel identical to the unmasked render ({bad} of {int(sel.sum())} differ)")
            if not fp64:   # Auto renders masked only in float64 (the fix-up)
                report(msg + ("" if bad == 0 else " -- not asserted: Auto never renders float32 masked"))
            elif routing.mode_validated(engine, mode, fp64, True):
                check(bad == 0, msg)
            else:   # never used here: this kernel failed its validation (Apple's GL stack)
                report(msg + " -- not asserted: the kernel failed validation ("
                       + routing.validation_failure(engine, mode, True, True) + "), Auto uses the CPU")

    for mode in ("parameter", "parameter_greens", "parameter_lyapunov_exponent", "parameter_lyapunov",
                 "parameter_period", "parameter_targets"):
        for fp64 in ([False, True] if routing.has_fp64(engine) else [False]):
            ok = routing.mode_validated(engine, mode, fp64, True)
            why = routing.validation_failure(engine, mode, fp64, True)
            report(f"step 4a {mode} ({'float64' if fp64 else 'float32'}): "
                   + ("validated" if ok else f"NOT validated -- {why}"))

    # tiles, progress, cancel
    big = cdx.Viewport(complex(-0.75, 0), 1.5, 1100)
    st.max_iter = 2000
    plan = routing.escape_plan(M, 0j, big, st, "parameter")
    seen = []
    engine._thread.tile_h_hint.clear()
    arr, rep = routing.render_on_gpu(engine, Decision("gpu32"), plan, "parameter", big, st,
                                     progress=lambda d, t: seen.append((d, t)))
    check(arr is not None and rep.tiles > 1 and len(seen) == rep.tiles
          and all(b[0] > a_[0] for a_, b in zip(seen, seen[1:])) and seen[-1][0] == seen[-1][1],
          f"a 1100² render runs in {rep.tiles} tiles with monotone progress to 100 %")
    token = cdx.CancelToken()
    engine._thread.tile_h_hint.clear()
    arr, _ = routing.render_on_gpu(engine, Decision("gpu32"), plan, "parameter", big, st,
                                   cancel=token, progress=lambda d, t: token.cancel())
    check(arr is None, "cancelled between tiles: no image")

    # context loss
    st.max_iter = 200
    plan = routing.escape_plan(M, 0j, vp, st, "parameter")
    ref, _ = routing.render_on_gpu(engine, Decision("gpu32"), plan, "parameter", vp, st)
    engine.simulate_context_loss(1)
    again, _ = routing.render_on_gpu(engine, Decision("gpu32"), plan, "parameter", vp, st)
    check(engine.last_stats.retried and np.array_equal(ref, again) and engine.available,
          "context lost once: recreated, the job rerun, the same image")

    # engine switching through render_map (the app's path) with one cache
    from app.render_cache import RenderCache
    from app.session import render_map
    cache = RenderCache(256 * 1024 * 1024)
    reports = []
    for setting in ("auto", "cpu", "auto", "cpu"):
        r = EngineReport()
        render_map(M, 0j, vp, st, "parameter", cache=cache, engine=setting, gpu=engine, report=r)
        reports.append(r)
    check([r.engine for r in reports] == ["gpu32fix", "cpu", "gpu32fix", "cpu"]
          and [r.cached for r in reports] == [False, False, True, True],
          "Engine Auto -> CPU -> Auto -> CPU: each engine's image cached under its own key")

    engine.simulate_context_loss(2)
    try:
        routing.render_on_gpu(engine, Decision("gpu32"), plan, "parameter", vp, st)
        lost = False
    except GpuUnavailable as exc:
        lost = "context lost" in str(exc)
    check(lost and not engine.available, "context lost twice: the engine gives up")
    r = EngineReport()
    out = render_map(M, 0j, vp, st, "parameter", engine="auto", gpu=engine, report=r)
    check(out.shape == (2, 64, 64) and r.engine == "cpu" and "context lost" in r.reason
          and r.chip_text().startswith("CPU (no usable GPU: GPU context lost)"),
          f"…and render_map renders on the CPU, saying why: {r.chip_text()!r}")


def test_window(app) -> None:
    import tempfile
    from pathlib import Path

    from app import sandbox as sb
    from app import settings as settings_module
    from app.settings import Settings
    print("\nWindow:")
    # As app/test_sandbox.py: never touch ~/.complexdynamics.
    sb.load_settings = lambda: Settings()
    sb.save_settings = lambda settings: None
    fake_library = tempfile.mktemp(suffix="-library.txt")
    sb.library_path = lambda: fake_library
    fake_config = Path(tempfile.mkdtemp(suffix="-config"))
    settings_module.config_dir = lambda: fake_config
    engine = GpuEngine()
    window = sb.SandboxWindow(gpu_engine=engine)
    window.show()

    def settled() -> bool:
        return all(window._render_stage.get(p) is None and p in window._engine_report
                   for p in window.panes)
    t0 = time.time()
    while time.time() - t0 < 120 and not settled():
        app.processEvents()
        time.sleep(0.02)
    texts = [window.engine_status(p) for p in window.panes]
    name = engine.info.short_renderer
    check(settled() and all(t.startswith("GPU float32 + f64 fix-up (") and name in t for t in texts),
          f"both planes rendered by Auto (GPU float32 + f64 fix-up); chips {texts}")
    check(window.render_status()[0] == window.engine_status(), "the idle status bar shows the chip")
    window.close()
    check(engine._thread is None and not engine.available, "closing the window stops the GPU thread")


def fallback_subprocess() -> None:
    """Every render mode through render_map with the GPU forced unavailable."""
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication(sys.argv)
    from app.session import RENDER_MODES, render_map
    engine = GpuEngine()
    st = cdx.RenderSettings()
    st.max_iter = 40
    vp = cdx.Viewport(complex(-0.5, 0), 1.5, 12)
    bad = []
    for mode in RENDER_MODES:
        r = EngineReport()
        out = render_map(M, complex(-0.12, 0.75), vp, st, mode, engine="auto", gpu=engine, report=r)
        if out is None or r.engine != "cpu" or r.reason != "no usable GPU: disabled for testing":
            bad.append((mode, r.engine, r.reason))
    print("FALLBACK_OK" if not bad else f"FALLBACK_BAD {bad}", flush=True)


def exit_subprocess(how: str) -> None:
    """Ends a process holding a GPU engine the ways that once crashed it
    at exit ("Python quit unexpectedly": Qt aborting on a QThread destroyed
    while running, or on GL objects destroyed from the main thread):
    `noshutdown` renders and exits without shutting the engine down;
    `midrender` shuts it down while another thread's long render runs."""
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication(sys.argv)   # noqa: F841 (kept alive)
    engine = GpuEngine()
    if not engine.available:
        print(f"EXIT_SKIP {engine.info.reason}", flush=True)
        return
    st = cdx.RenderSettings()
    st.max_iter = 200
    vp = cdx.Viewport(complex(-0.5, 0), 1.5, 64)
    plan = routing.escape_plan(M, 0j, vp, st, "parameter")
    engine.render(routing.escape_job(plan, "parameter", vp, st, False))
    if how == "midrender":
        import threading
        st.max_iter = 200000
        big = cdx.Viewport(complex(-0.75, 0), 1.5, 2048)
        plan = routing.escape_plan(M, 0j, big, st, "parameter")
        outcome = []

        def long_render():
            try:
                engine.render(routing.escape_job(plan, "parameter", big, st, False))
                outcome.append("finished")
            except GpuUnavailable as exc:
                outcome.append(f"GpuUnavailable: {exc}")
        worker = threading.Thread(target=long_render)
        worker.start()
        time.sleep(1.0)
        t0 = time.perf_counter()
        engine.shutdown()
        worker.join(30)
        print(f"EXIT_MIDRENDER {outcome} shutdown {time.perf_counter() - t0:.2f} s", flush=True)
    print("EXIT_OK", flush=True)


def test_exit() -> None:
    print("\nProcess exit with a GPU engine (subprocesses):")
    for how, what in (("noshutdown", "exiting without shutting the engine down"),
                      ("midrender", "shutting down during a long render")):
        out = subprocess.run([sys.executable, "-m", "app.gpu.test_gpu", "--exit", how],
                             capture_output=True, text=True, timeout=300)
        if "EXIT_SKIP" in out.stdout:
            print(f"  [SKIP] {what}: {out.stdout.strip()}")
            continue
        detail = " ".join(l for l in out.stdout.splitlines() if l.startswith("EXIT_MIDRENDER"))
        check(out.returncode == 0 and "EXIT_OK" in out.stdout and "Destroyed while" not in out.stderr,
              f"{what}: exits cleanly (code {out.returncode}) {detail}"
              + ("" if out.returncode == 0 else f" -- {out.stderr[-400:]}"))


def test_fallback() -> None:
    print("\nCPU fallback (GPU forced unavailable, in a subprocess):")
    env = dict(os.environ, CDX_GPU_FORCE_UNAVAILABLE="1")
    out = subprocess.run([sys.executable, "-m", "app.gpu.test_gpu", "--fallback"], env=env,
                         capture_output=True, text=True, timeout=900)
    from app.session import RENDER_MODES
    check("FALLBACK_OK" in out.stdout,
          f"all {len(RENDER_MODES)} render modes render on the CPU and report "
          f"'no usable GPU: disabled for testing'" + ("" if "FALLBACK_OK" in out.stdout
                                                       else f" -- {out.stdout[-400:]}{out.stderr[-400:]}"))


def main() -> None:
    print("=== GPU engine (step 1: escape / smooth) ===")
    test_routing()
    test_fallback()

    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication(sys.argv)
    engine = GpuEngine()
    if not engine.available:
        msg = f"no usable OpenGL 3.3 core context ({engine.info.reason}): GPU sections skipped"
        if os.environ.get("CDX_GPU_REQUIRE"):
            check(False, msg + " -- but CDX_GPU_REQUIRE is set")
        else:
            print(f"\n  [SKIP] {msg}")
    else:
        print(f"\nParity against cdx ({engine.info.short_renderer}):")
        test_parity(engine)
        test_engine(engine)
        engine.shutdown()
        test_window(app)
        test_exit()

    print(f"\n{'ALL CHECKS PASSED' if failures == 0 else 'SOME CHECKS FAILED'} ({failures} failures)")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    if "--exit" in sys.argv:
        exit_subprocess(sys.argv[sys.argv.index("--exit") + 1])
    elif "--fallback" in sys.argv:
        fallback_subprocess()
    else:
        main()
