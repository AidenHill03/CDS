"""Which engine renders a request, and what the status chip says about it.

ENGINE SETTING. "auto" (default) | "gpu32" | "gpu64" | "cpu":
  * auto: GPU float32 while float32 resolves the view; past that, GPU
    float64 if this GPU has it AND measured faster than the CPU on this
    machine (see GpuEngine.fp64_beats_cpu), else CPU float64.
  * gpu32 / gpu64: that engine whenever it can run the request (gpu64
    without fp64 behaves as auto). Forcing gpu32 past the precision limit is
    allowed and shows float32 artifacts.
  * cpu: always cdx.

PRECISION LIMIT. float32 has a 24-bit significand. A pixel coordinate is
(centre - scale) + pixel_size * index, so it stays resolved while
pixel_size >= FLOAT32_PIXEL_LIMIT * max(|centre|, scale), i.e. while a
pixel spans about 2^3 float32 ulps of the coordinates in view. That is
where Basin Lab switched (about 1e-6 relative). The dynamical plane uses the
same rule.

Every request the GPU cannot run (mode not ported, rational map, critical
points that move with a, no usable GPU, a lost context, a shader that does
not compile on this driver) renders on the CPU, and the report says why.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

import cdx

from app.gpu import glsl
from app.gpu.engine import GpuEngine, GpuJob, GpuShaderError, GpuUnavailable, Uniforms

ENGINE_CHOICES = ("auto", "gpu32", "gpu64", "cpu")
ENGINE_LABELS = {"auto": "Auto", "gpu32": "GPU float32", "gpu64": "GPU float64", "cpu": "CPU"}

FLOAT32_PIXEL_LIMIT = 2.0 ** -20

# Modes with a GPU kernel (step 1 of prompt C: escape / smooth, both planes).
GPU_MODES = ("julia", "parameter")


def past_float32_precision(viewport: cdx.Viewport) -> bool:
    """True once float32 can no longer resolve neighbouring pixels of
    `viewport` (see FLOAT32_PIXEL_LIMIT)."""
    c = viewport.center
    span = max(abs(c), viewport.scale)
    return viewport.pixel_size < FLOAT32_PIXEL_LIMIT * span


@dataclass
class EngineReport:
    """What actually rendered a request -- the status chip's text."""
    engine: str = "cpu"          # "gpu32" | "gpu64" | "cpu"
    renderer: str = ""           # the GPU's short name when a GPU ran it
    ms: float = 0.0
    reason: str = ""             # why the CPU ran it (empty: the CPU was chosen)
    cached: bool = False
    tiles: int = 0

    def chip_text(self) -> str:
        t = "cached" if self.cached else f"{self.ms:.0f} ms"
        if self.engine == "gpu32":
            return f"GPU float32 · {self.renderer} · {t}"
        if self.engine == "gpu64":
            return f"GPU float64 · {self.renderer} · {t}"
        if self.reason == "auto: past float32 precision":
            return f"CPU float64 ({self.reason}) · {t}"
        if self.reason:
            return f"CPU ({self.reason}) · {t}"
        return f"CPU float64 · {t}"


@dataclass(frozen=True)
class Decision:
    engine: str                  # "gpu32" | "gpu64" | "cpu"
    reason: str = ""


def _strategy_enum(strategy: str):
    return {"slowest": cdx.ParameterStrategy.Slowest, "fastest": cdx.ParameterStrategy.Fastest,
            "per_critical": cdx.ParameterStrategy.PerCritical}.get(strategy, cdx.ParameterStrategy.Slowest)


def escape_plan(rational_map: cdx.RationalMap, param: complex, viewport: cdx.Viewport,
                settings: cdx.RenderSettings, mode: str, strategy: str = "slowest",
                critical_index: int = 0) -> dict:
    r = cdx.Renderer(map=cdx.Map.custom(rational_map, param), viewport=viewport, settings=settings)
    return r.escape_time_plan(mode == "parameter", _strategy_enum(strategy), critical_index)


def decide(setting: str, engine: GpuEngine | None, mode: str, viewport: cdx.Viewport,
           plan: dict | None) -> Decision:
    """Which engine renders this request (see the module docstring)."""
    if setting == "cpu":
        return Decision("cpu")
    if engine is None or not engine.available:
        why = engine.info.reason if engine is not None else "GPU engine not started"
        return Decision("cpu", f"no usable GPU: {why}")
    if mode not in GPU_MODES:
        return Decision("cpu", "mode not on the GPU yet")
    if plan is not None and not plan.get("ok", False):
        return Decision("cpu", f"{plan.get('reason') or 'not on the GPU'}: not on the GPU yet")
    if plan is not None and _too_big(plan, mode):
        return Decision("cpu", "map too large for the GPU kernel")
    if not self_test(engine, fp64=False):
        return Decision("cpu", "no usable GPU: failed its self-test")
    fp64 = has_fp64(engine)
    past = past_float32_precision(viewport)
    if setting == "gpu32":
        return Decision("gpu32")
    if setting == "gpu64" and fp64:
        return Decision("gpu64")
    if not past:
        return Decision("gpu32")
    if fp64 and engine_fp64_beats_cpu(engine):
        return Decision("gpu64")
    return Decision("cpu", "auto: past float32 precision")


def has_fp64(engine: GpuEngine | None) -> bool:
    """GPU float64 is offered: the context has doubles AND they computed
    the right answer (see self_test)."""
    return (engine is not None and engine.available and engine.info.fp64
            and self_test(engine, fp64=True))


def _too_big(plan: dict, mode: str) -> bool:
    if mode == "parameter":
        return (plan["z_terms"] * plan["a_terms"] > glsl.MAX_COEFFS
                or len(plan["seeds"]) > glsl.MAX_SEEDS)
    return len(plan["coeffs"]) > glsl.MAX_COEFFS


class _NoSeeds(ValueError):
    pass


# ---- jobs ---------------------------------------------------------------------------
def _view_uniforms(u: Uniforms, viewport: cdx.Viewport) -> None:
    c = viewport.center
    u.reals["uLeft"] = c.real - viewport.scale
    u.reals["uBottom"] = c.imag - viewport.scale
    u.reals["uPix"] = viewport.pixel_size
    u.ivec2["uTileOrigin"] = (0, 0)


def escape_job(plan: dict, mode: str, viewport: cdx.Viewport, settings: cdx.RenderSettings,
               fp64: bool, strategy: str = "slowest", cancel=None, progress=None) -> GpuJob:
    u = Uniforms()
    _view_uniforms(u, viewport)
    d = int(plan["degree"])
    u.ints["uMaxIter"] = int(settings.max_iter)
    u.floats["uDeg"] = float(d)
    u.floats["uInvLogD"] = 1.0 / math.log(d) if d >= 2 else 0.0
    u.reals["uRUser"] = float(plan["r_user"])
    if mode == "julia":
        coeffs = np.asarray(plan["coeffs"], dtype=np.complex128)
        nz = len(coeffs)
        source = glsl.escape_julia_source(fp64, nz)
        u.complex_arrays["uCoef"] = coeffs
        u.reals["uR2"] = float(plan["R2"])
        u.floats["uOffsetU"] = float(plan["offset"])
        u.floats["uLogLeadU"] = float(plan["log_lead"])
    else:
        nz, na = int(plan["z_terms"]), int(plan["a_terms"])
        s = np.asarray(plan["seeds"], dtype=np.complex128)
        if len(s) == 0:   # no free critical point: honest zeros, as cdx
            raise _NoSeeds()
        source = glsl.escape_parameter_source(fp64, nz, na, len(s))
        u.complex_arrays["uInA"] = np.asarray(plan["coef_in_a"], dtype=np.complex128)
        u.complex_arrays["uSeed"] = s
        u.ints["uStrategy"] = glsl.STRATEGY_CODES.get(strategy, 0)
        u.ints["uUnicritical"] = 1 if plan["unicritical"] else 0
        u.ints["uIndex"] = int(plan["critical_index"])
    res = viewport.resolution
    return GpuJob(source=source, fp64=fp64, uniforms=u, width=res, height=res,
                  cancel=cancel, progress=progress)


def render_on_gpu(engine: GpuEngine, decision: Decision, plan: dict, mode: str,
                  viewport: cdx.Viewport, settings: cdx.RenderSettings, strategy: str = "slowest",
                  cancel=None, progress=None) -> tuple[np.ndarray | None, EngineReport]:
    """Renders on the GPU in the same array layout render_map returns for
    the CPU (julia: (3, H, W) value/escaped/labels; parameter: (2, H, W)).
    None when cancelled. Raises GpuUnavailable / GpuShaderError."""
    fp64 = decision.engine == "gpu64"
    res = viewport.resolution
    if mode == "parameter" and not plan["seeds"]:
        z = np.zeros((2, res, res))
        return z, EngineReport(engine=decision.engine, renderer=engine.info.short_renderer)
    job = escape_job(plan, mode, viewport, settings, fp64, strategy, cancel, progress)
    t0 = time.perf_counter()
    rgba = engine.render(job)
    ms = (time.perf_counter() - t0) * 1000.0
    report = EngineReport(engine=decision.engine, renderer=engine.info.short_renderer, ms=ms,
                          tiles=engine.last_stats.tiles)
    if rgba is None:
        return None, report
    value = rgba[..., 0].astype(np.float64)
    escaped = rgba[..., 1].astype(np.float64)
    if mode == "julia":
        return np.stack([value, escaped, np.zeros_like(value)]), report
    return np.stack([value, escaped]), report


# ---- self-test: believe a computation, not an extension string ----------------------
# Apple's OpenGL 4.1 reports GL_ARB_gpu_shader_fp64 and compiles double
# shaders, but returned zeros from double arrays until the kernels were
# unrolled (see glsl._escape_core). A driver can be wrong in ways a compile
# does not show, so each precision renders a small view against cdx once per
# engine before it is used. float64 is tested at a zoom float32 cannot
# resolve, so a driver that quietly computes doubles in float fails too.
SELF_TEST_RES = 32
SELF_TEST_AGREE = 0.97


def self_test(engine: GpuEngine, fp64: bool) -> bool:
    cache = engine.__dict__.setdefault("_self_test", {})
    if fp64 in cache:
        return cache[fp64]
    ok = False
    try:
        m = cdx.RationalMap.mandelbrot()
        st = cdx.RenderSettings()
        st.max_iter = 300
        if fp64:
            vp = cdx.Viewport(complex(-0.743643887037151, 0.131825904205330), 2e-9, SELF_TEST_RES)
        else:
            vp = cdx.Viewport(complex(-0.75, 0.1), 0.8, SELF_TEST_RES)
        plan = escape_plan(m, 0j, vp, st, "parameter")
        rgba = engine.render(escape_job(plan, "parameter", vp, st, fp64))
        value, mask = cdx.Renderer(map=cdx.Map.custom(m, 0j), viewport=vp,
                                   settings=st).render_parameter()
        agree = float(np.mean((rgba[..., 1] > 0.5) == (mask > 0.5)))
        both = (rgba[..., 1] > 0.5) & (mask > 0.5)
        close = np.abs(rgba[..., 0] - value) <= 1e-2 * np.maximum(np.abs(value), 1.0)
        ok = agree >= SELF_TEST_AGREE and float(np.mean(close[both])) >= SELF_TEST_AGREE \
            if both.any() else agree >= SELF_TEST_AGREE
    except (GpuUnavailable, GpuShaderError):
        ok = False
    cache[fp64] = ok
    return ok


# ---- auto's float64 benchmark ---------------------------------------------------------
FP64_BENCH_RES = 96
FP64_BENCH_ITER = 400


def engine_fp64_beats_cpu(engine: GpuEngine) -> bool:
    """Measured once per engine: is GPU float64 faster than cdx on this
    machine? (Consumer GPUs run doubles at 1/16-1/64 speed -- often still
    faster than the CPU, sometimes not.) A Mandelbrot view at the edge of
    the set, mostly interior, on both."""
    cached = getattr(engine, "_fp64_beats_cpu", None)
    if cached is not None:
        return cached
    result = False
    try:
        m = cdx.RationalMap.mandelbrot()
        vp = cdx.Viewport(complex(-0.75, 0.0), 0.6, FP64_BENCH_RES)
        st = cdx.RenderSettings()
        st.max_iter = FP64_BENCH_ITER
        plan = escape_plan(m, 0j, vp, st, "parameter")
        job = escape_job(plan, "parameter", vp, st, True)
        engine.render(job)                       # compile + warm up
        t0 = time.perf_counter()
        engine.render(escape_job(plan, "parameter", vp, st, True))
        gpu_s = time.perf_counter() - t0
        r = cdx.Renderer(map=cdx.Map.custom(m, 0j), viewport=vp, settings=st)
        t0 = time.perf_counter()
        r.render_parameter()
        cpu_s = time.perf_counter() - t0
        result = gpu_s < cpu_s
    except (GpuUnavailable, GpuShaderError):
        result = False
    engine._fp64_beats_cpu = result
    return result
