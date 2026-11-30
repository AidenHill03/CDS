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
  * AUTO (GPU float32 + float64 fix-up) against cdx, every ported mode, at
    a moderate zoom and just above the float32 threshold: 100 % label
    agreement and smooth relative error < 1e-9 (raw float32 / float64
    figures printed alongside as diagnostics, not asserted);
  * (the older raw-engine criteria, kept as diagnostics:) PARITY against cdx, every ported mode (julia; parameter: unicritical,
    multicritical slowest / fastest / per-critical, non-monic, degree 6),
    at a moderate zoom and just above the float32 threshold:
      labels (the escaped mask) agree on >= 99.5 % of pixels and every
      disagreement lies within 2 px of a label boundary; smooth values agree
      to relative error < 1e-3 on >= 99.9 % of co-labelled pixels -- every
      one for float64; for float32 those whose orbit escapes within 50
      iterations and that lie farther than 2 px from a label boundary, at
      moderate zoom (the all-pixel figure is reported);
    a REPORTED (not asserted) table covers long-dwell views at the Mandelbrot
    boundary, where float32 orbits leave the float64 ones -- see the
    checkpoint notes;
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
class FakeEngine:
    def __init__(self, available=True, fp64=False, beats=False, reason=""):
        self.info = GpuInfo(available, renderer="Fake GPU", fp64=fp64, reason=reason)
        self._self_test = {False: True, True: True}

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
    check(EngineReport("gpu32fix", "Intel UHD 617", 120, fixup_fraction=0.123).chip_text()
          == "GPU float32 + f64 fix-up (12 %) · Intel UHD 617 · 120 ms",
          "chip: 'GPU float32 + f64 fix-up (n %)'")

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
    d = decide("auto", FakeEngine(), "basin", near, None)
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
    check(decide("auto", FakeEngine(fp64=True, beats=True), "parameter", deep, ok_plan)
          == Decision("cpu", "auto: past float32 precision"),
          "auto past float32, even with a fast GPU float64: CPU float64 (GPU float64 is not exact)")
    check(decide("gpu64", FakeEngine(fp64=False), "parameter", near, ok_plan) == Decision("gpu32fix"),
          "GPU float64 chosen but unavailable: behaves as Auto")
    check(decide("gpu32", FakeEngine(), "parameter", near, ok_plan) == Decision("gpu32"),
          "GPU float32 chosen: raw float32, no fix-up")
    check(decide("gpu32", FakeEngine(), "parameter", deep, ok_plan) == Decision("gpu32"),
          "GPU float32 forced: kept even past the limit")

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


AUTO_SMOOTH_REL = 1e-9


def auto_parity(engine, m, a, vp, st, mode, strategy="slowest", index=0):
    """Auto through render_map (the app's path) against cdx: (label agreement,
    max smooth relative error on co-labelled pixels, report)."""
    from app.session import render_map
    r = EngineReport()
    out = render_map(m, a, vp, st, mode, strategy=strategy, critical_index=index, engine="auto",
                     gpu=engine, report=r)
    v, e = cpu_render(m, a, vp, st, mode, strategy, index)
    same = out[1] == e
    rel = np.abs(out[0] - v) / np.maximum(np.abs(v), 1.0)
    return float(np.mean(same)), float(rel[same].max()) if same.any() else 0.0, r


def test_parity(engine) -> None:
    kinds = ["gpu32"] + (["gpu64"] if routing.has_fp64(engine) else [])
    st = cdx.RenderSettings()
    st.max_iter = 500
    res = 192
    print("  Auto (GPU float32 + f64 fix-up) -- asserted: 100 % labels, smooth < 1e-9:")
    for name, m, a, mode, strategy, (center, scale), tcenter in PARITY_CASES:
        index = 1 if strategy == "per_critical" else 0
        for where, vp in (("moderate", cdx.Viewport(center, scale, res)),
                          ("just above the threshold", threshold_viewport(tcenter, res, 1.25))):
            assert not past_float32_precision(vp)
            agree, worst, r = auto_parity(engine, m, a, vp, st, mode, strategy, index)
            check(r.engine == "gpu32fix" and agree == 1.0 and worst < AUTO_SMOOTH_REL,
                  f"{name} · {where}: labels {100 * agree:.3f} %, max rel {worst:.1e}, "
                  f"fix-up {100 * r.fixup_fraction:.1f} %")
            for kind in kinds:   # the raw engines, as diagnostics
                p, _ = gpu_parity(engine, m, a, vp, st, mode, kind, strategy, index)
                report(f"      raw {kind} (not asserted): {p.row()}")

    print("\n  Auto, step-2 modes -- asserted: NaN pattern identical, max rel < 1e-9:")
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
            ("bifurcation, Mandelbrot", M, 0j, "parameter_bifurcation", (complex(-0.75, 0), 1.5),
             complex(0, 1))):
        for where, vp in (("moderate", cdx.Viewport(center, scale, 128)),
                          ("just above the threshold", threshold_viewport(tcenter, 128, 1.25))):
            from app.session import render_map
            r = EngineReport()
            out = render_map(m, a_, vp, st, mode, engine="auto", gpu=engine, report=r)
            cpu = render_map(m, a_, vp, st, mode)
            same_nan = np.array_equal(np.isnan(out), np.isnan(cpu))
            fo, fc = np.nan_to_num(out, nan=0.0), np.nan_to_num(cpu, nan=0.0)
            with np.errstate(invalid="ignore", divide="ignore"):
                rel = np.where((fo == fc), 0.0, np.abs(fo - fc) / np.maximum(np.abs(fc), 1e-300))
            check(r.engine == "gpu32fix" and same_nan and rel.max() < AUTO_SMOOTH_REL,
                  f"{name} · {where}: max rel {rel.max():.1e}, fix-up {100 * r.fixup_fraction:.1f} %")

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
        agree, worst, r = auto_parity(engine, M, 0j, vp, st2, "parameter")
        report(f"      Auto there: labels {100 * agree:.3f} %, max rel {worst:.1e}, "
               f"fix-up {100 * r.fixup_fraction:.1f} %")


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

    print(f"\n{'ALL CHECKS PASSED' if failures == 0 else 'SOME CHECKS FAILED'} ({failures} failures)")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    if "--fallback" in sys.argv:
        fallback_subprocess()
    else:
        main()
