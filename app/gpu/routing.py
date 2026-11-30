"""Which engine renders a request, and what the status chip says about it.

ENGINE SETTING. "auto" (default) | "gpu32" | "gpu64" | "cpu":
  * auto: its FINAL image is float64-exact -- the same labels as cdx and
    smooth values to < 1e-9 relative. While float32 resolves the view it is
    "GPU float32 + f64 fix-up": a GPU float32 pass (shown at once as a
    preview), then the CPU recomputes, in float64 with cdx's own per-pixel
    code, every pixel the float32 pass cannot be trusted with (see
    fixup_mask), and the rest keep their float32 value. Past the float32
    limit, CPU float64.
  * gpu32 / gpu64: that engine, RAW -- no fix-up -- labelled as such
    (gpu64 without float64 behaves as auto). Forcing gpu32 past the
    precision limit is allowed and shows float32 artifacts.
  * cpu: always cdx.

WHY THE FIX-UP RUNS ON THE CPU, NOT GPU FLOAT64. GPU float64 agrees with
cdx to ~1e-14 on short orbits, but its rounding is not cdx's (fused
multiply-adds, its own division), and orbits near the boundary amplify a
last-bit difference: measured 3.7e-8 relative at dwell 48 next to a
Misiurewicz point, 1e-3..1e-1 past dwell 250. So no GPU float64 pass meets
the 1e-9 criterion, and Auto never uses one for a final image.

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

from app.gpu import glsl, parity
from app.gpu.engine import GpuEngine, GpuJob, GpuShaderError, GpuUnavailable, Uniforms

ENGINE_CHOICES = ("auto", "gpu32", "gpu64", "cpu")
ENGINE_LABELS = {"auto": "Auto", "gpu32": "GPU float32", "gpu64": "GPU float64", "cpu": "CPU"}

FLOAT32_PIXEL_LIMIT = 2.0 ** -20

# Modes with a GPU kernel (step 1 of prompt C: escape / smooth, both planes).
GPU_MODES = ("julia", "parameter", "greens", "parameter_greens", "parameter_lyapunov_exponent")
# Modes whose pixel is a parameter (the plan is the parameter plane's).
PARAMETER_GPU_MODES = ("parameter", "parameter_greens", "parameter_lyapunov_exponent")


def past_float32_precision(viewport: cdx.Viewport) -> bool:
    """True once float32 can no longer resolve neighbouring pixels of
    `viewport` (see FLOAT32_PIXEL_LIMIT)."""
    c = viewport.center
    span = max(abs(c), viewport.scale)
    return viewport.pixel_size < FLOAT32_PIXEL_LIMIT * span


@dataclass
class EngineReport:
    """What actually rendered a request -- the status chip's text."""
    engine: str = "cpu"          # "gpu32" | "gpu32fix" | "gpu64" | "cpu"
    renderer: str = ""           # the GPU's short name when a GPU ran it
    ms: float = 0.0
    reason: str = ""             # why the CPU ran it (empty: the CPU was chosen)
    cached: bool = False
    tiles: int = 0
    fixup_fraction: float = 0.0  # gpu32fix: the share of pixels recomputed in float64
    keep: object = None          # a GPU pass: pixels whose float32 value is exact (see fixup_mask)
    gpu_ms: float = 0.0          # gpu32fix: the float32 pass
    fixup_ms: float = 0.0        # gpu32fix: the float64 fix-up

    def chip_text(self) -> str:
        t = "cached" if self.cached else f"{self.ms:.0f} ms"
        if self.engine == "gpu32fix":
            return (f"GPU float32 + f64 fix-up ({100 * self.fixup_fraction:.0f} %) · "
                    f"{self.renderer} · {t}")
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
    engine: str                  # "gpu32" | "gpu32fix" | "gpu64" | "cpu"
    reason: str = ""


def _strategy_enum(strategy: str):
    return {"slowest": cdx.ParameterStrategy.Slowest, "fastest": cdx.ParameterStrategy.Fastest,
            "per_critical": cdx.ParameterStrategy.PerCritical}.get(strategy, cdx.ParameterStrategy.Slowest)


def escape_plan(rational_map: cdx.RationalMap, param: complex, viewport: cdx.Viewport,
                settings: cdx.RenderSettings, mode: str, strategy: str = "slowest",
                critical_index: int = 0) -> dict:
    r = cdx.Renderer(map=cdx.Map.custom(rational_map, param), viewport=viewport, settings=settings)
    plan = r.escape_time_plan(mode in PARAMETER_GPU_MODES, _strategy_enum(strategy), critical_index)
    # The plan's `ok` is escape time's; Green's and L(a) on the parameter
    # plane follow their own critical points (see EscapeTimePlan).
    if mode == "parameter_greens":
        fit = plan["z_terms"] > 0
        plan["ok"] = fit and plan["greens_ok"]
        if not plan["ok"]:
            plan["reason"] = plan["reason"] if not fit else "critical point moves with a"
    elif mode == "parameter_lyapunov_exponent":
        fit = plan["z_terms"] > 0
        plan["ok"] = fit and plan["crit_ok"]
        if not plan["ok"]:
            plan["reason"] = plan["reason"] if not fit else "critical points move with a"
    return plan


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
        return Decision("gpu32fix")
    return Decision("cpu", "auto: past float32 precision")


def has_fp64(engine: GpuEngine | None) -> bool:
    """GPU float64 is offered: the context has doubles AND they computed
    the right answer (see self_test)."""
    return (engine is not None and engine.available and engine.info.fp64
            and self_test(engine, fp64=True))


def _too_big(plan: dict, mode: str) -> bool:
    if mode in PARAMETER_GPU_MODES:
        return (plan["z_terms"] * plan["a_terms"] > glsl.MAX_COEFFS
                or len(plan["seeds"]) > glsl.MAX_SEEDS
                or len(plan["all_critical"]) > glsl.MAX_SEEDS)
    return len(plan["coeffs"]) > glsl.MAX_COEFFS


# ---- jobs ---------------------------------------------------------------------------
def _view_uniforms(u: Uniforms, viewport: cdx.Viewport) -> None:
    c = viewport.center
    u.reals["uLeft"] = c.real - viewport.scale
    u.reals["uBottom"] = c.imag - viewport.scale
    u.reals["uPix"] = viewport.pixel_size
    u.ivec2["uTileOrigin"] = (0, 0)


def escape_job(plan: dict, mode: str, viewport: cdx.Viewport, settings: cdx.RenderSettings,
               fp64: bool, strategy: str = "slowest", cancel=None, progress=None) -> GpuJob:
    """The GPU job for `mode` (any of GPU_MODES) from its plan."""
    u = Uniforms()
    _view_uniforms(u, viewport)
    d = int(plan["degree"])
    u.ints["uMaxIter"] = int(settings.max_iter)
    u.floats["uDeg"] = float(d)
    u.reals["uInvLogD"] = 1.0 / math.log(d) if d >= 2 else 0.0
    u.reals["uRUser"] = float(plan["r_user"])
    if mode in ("julia", "greens"):
        coeffs = np.asarray(plan["coeffs"], dtype=np.complex128)
        nz = len(coeffs)
        source = (glsl.escape_julia_source if mode == "julia" else glsl.greens_julia_source)(fp64, nz)
        u.complex_arrays["uCoef"] = coeffs
        u.reals["uR2"] = float(plan["R2"])
        u.reals["uOffsetU"] = float(plan["offset"])
        u.reals["uLogLeadU"] = float(plan["log_lead"])
    else:
        nz, na = int(plan["z_terms"]), int(plan["a_terms"])
        u.complex_arrays["uInA"] = np.asarray(plan["coef_in_a"], dtype=np.complex128)
        if mode == "parameter":
            s = np.asarray(plan["seeds"], dtype=np.complex128)
            source = glsl.escape_parameter_source(fp64, nz, na, len(s))
            u.complex_arrays["uSeed"] = s
            u.ints["uStrategy"] = glsl.STRATEGY_CODES.get(strategy, 0)
            u.ints["uUnicritical"] = 1 if plan["unicritical"] else 0
            u.ints["uIndex"] = int(plan["critical_index"])
        elif mode == "parameter_greens":
            source = glsl.greens_parameter_source(fp64, nz, na)
            u.complex_arrays["uSeed"] = np.asarray([plan["greens_seed"]], dtype=np.complex128)
        else:   # parameter_lyapunov_exponent
            crit = np.asarray(plan["all_critical"], dtype=np.complex128)
            source = glsl.lyapunov_exponent_source(fp64, nz, na, len(crit))
            u.complex_arrays["uCrit"] = crit
            u.ints["uNCrit"] = len(crit)
            u.ints["uDegPlan"] = d
            u.reals["uLogD"] = math.log(d)
            u.ints["uMaxIter"] = max(int(settings.max_iter), 10000)   # as cdx
    res = viewport.resolution
    return GpuJob(source=source, fp64=fp64, uniforms=u, width=res, height=res,
                  cancel=cancel, progress=progress)


def render_on_gpu(engine: GpuEngine, decision: Decision, plan: dict, mode: str,
                  viewport: cdx.Viewport, settings: cdx.RenderSettings, strategy: str = "slowest",
                  cancel=None, progress=None) -> tuple[np.ndarray | None, EngineReport]:
    """Renders on the GPU in the same array layout render_map returns for
    the CPU (julia: (3, H, W) value/escaped/labels; parameter: (2, H, W);
    Green's: (H, W); L(a): (3, H, W) L/std_error/exact). None when
    cancelled. The report's `keep` (L(a) only) marks the pixels whose
    float32 value is exact. Raises GpuUnavailable / GpuShaderError."""
    fp64 = decision.engine == "gpu64"
    res = viewport.resolution
    if mode == "parameter" and not plan["seeds"]:   # no free critical point: honest zeros, as cdx
        return np.zeros((2, res, res)), EngineReport(engine=decision.engine,
                                                     renderer=engine.info.short_renderer)
    job = escape_job(plan, mode, viewport, settings, fp64, strategy, cancel, progress)
    t0 = time.perf_counter()
    rgba = engine.render(job)
    ms = (time.perf_counter() - t0) * 1000.0
    report = EngineReport(engine=decision.engine, renderer=engine.info.short_renderer, ms=ms,
                          tiles=engine.last_stats.tiles)
    if rgba is None:
        return None, report
    value = rgba[..., 0].astype(np.float64) + rgba[..., 2].astype(np.float64)
    flag = rgba[..., 1].astype(np.float64)
    # Pixels whose float32 answer is exact: bounded AND certified on an
    # attracting cycle (glsl converged_cycle) -- see fixup_mask.
    report.keep = (flag < 0.5) & (rgba[..., 3] < -0.5 if mode in ("greens", "parameter_greens")
                                  else rgba[..., 3] > 0.5)
    if mode == "julia":
        return np.stack([value, flag, np.zeros_like(value)]), report
    if mode == "parameter":
        return np.stack([value, flag]), report
    if mode in ("greens", "parameter_greens"):
        n = rgba[..., 3].astype(np.float64)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            g = value / np.power(float(plan["degree"]), n)       # escape_potential, in double
        g = np.where(g > 0.0, g, np.finfo(np.float64).smallest_subnormal)
        return np.where(flag > 0.5, g, 0.0), report
    # parameter_lyapunov_exponent: (L, std_error, exact); d < 2 -> NaN (not ok)
    ok = flag > 0.5
    L = np.where(ok, value, np.nan)
    # Every critical orbit certified bounded: L is log d EXACTLY -- written
    # here in double (float32 cannot hold log 2 to 1e-9), for the plan's d
    # (a pixel whose degree dropped is not kept).
    logd = math.log(int(plan["degree"]))
    keep = ok & (rgba[..., 3] > 0.5) & (np.abs(L - logd) < 1e-6)
    L = np.where(keep, logd, L)
    report.keep = keep
    return np.stack([L, np.zeros_like(L), ok.astype(np.float64)]), report


# ---- Auto: float32 pass + float64 fix-up ---------------------------------------------
# The float32 pass is trusted only where its answer is exact anyway (escape
# time: a pixel it found BOUNDED, value exactly 0 as cdx's) and farther than
# parity.BOUNDARY_PX from any pixel with the other label. Everything else is
# recomputed by cdx in float64, each pixel by cdx's own per-pixel code
# (Renderer.set_pixel_mask):
#   * pixels within 2 px of an escaped/bounded boundary -- labels flip there;
#   * escaped pixels with dwell > FIXUP_DWELL -- long orbits leave float64's;
#   * every other escaped pixel too: a float32 smooth value carries ~1e-7
#     relative error however short the orbit, and Auto promises < 1e-9.
#     These are the cheap pixels (dwell <= 50); the bounded ones the float32
#     pass keeps are the expensive ones (max_iter each).
FIXUP_DWELL = 50


def fixup_mask(mode: str, array: np.ndarray, keep: np.ndarray | None = None) -> np.ndarray:
    """uint8 (row, col): 1 where Auto recomputes `mode`'s float32 pass in
    float64 (see the comment above). The pass may keep a pixel only where
    its value is exact in float32 anyway AND the orbit is CERTIFIED bounded
    -- seen on an attracting cycle (glsl converged_cycle), `keep` -- and no
    pixel within 2 px is otherwise:
      escape (julia/parameter): value 0; Green's: G = 0; L(a): L = log d,
      passed in exactly."""
    if keep is not None:
        keep = np.asarray(keep, dtype=bool)
    else:
        keep = np.zeros(array.shape[-2:], dtype=bool)
    flag = ~keep | parity.near_boundary(keep)
    return flag.astype(np.uint8)


def render_auto_fixup(gpu_pass, cpu_pass, mode: str, cancel=None,
                      on_float32=None) -> tuple[np.ndarray | None, EngineReport]:
    """Auto below the float32 limit. `gpu_pass()` -> (array, EngineReport)
    renders the GPU float32 pass in the CPU's layout; `cpu_pass(mask)` the
    same request on the CPU, computing only where mask != 0.
    `on_float32(array)` receives the float32 pass (the preview)."""
    t0 = time.perf_counter()
    f32, rep = gpu_pass()
    report = EngineReport(engine="gpu32fix", renderer=rep.renderer, tiles=rep.tiles, gpu_ms=rep.ms)
    if f32 is None or (cancel is not None and cancel.is_cancelled):
        return None, report
    if on_float32 is not None:
        on_float32(f32)
    mask = fixup_mask(mode, f32, rep.keep)
    report.fixup_fraction = float(mask.mean())
    t1 = time.perf_counter()
    out = f32
    if mask.any():
        cpu = cpu_pass(mask)
        if cpu is None or (cancel is not None and cancel.is_cancelled):
            return None, report
        sel = mask.astype(bool)
        out = np.array(f32, copy=True)
        if out.ndim == 2:
            out[sel] = cpu[sel]
        else:
            out[:, sel] = cpu[:, sel]
    report.fixup_ms = (time.perf_counter() - t1) * 1000.0
    report.ms = (time.perf_counter() - t0) * 1000.0
    return out, report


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
