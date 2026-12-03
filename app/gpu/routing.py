"""Which engine renders a request, and what the status chip says about it.

ENGINE SETTING. "auto" (default) | "gpu32" | "gpu64" | "cpu":
  * auto: DISPLAY-EXACT. Every label (escaped / bounded, connected, ...)
    is the one float64 gives, and every continuous value is within 1e-4
    relative of float64's, so the painted image differs from Engine = CPU
    by at most one colour level (of 255) almost everywhere (the tests
    assert >= 99.9 % of pixels). While float32 resolves the view it is
    "GPU float32 + f64 fix-up": a GPU float32 pass (shown at once as the
    preview), then the float64 FIX-UP recomputes every pixel whose label
    the float32 pass cannot be sure of (see fixup_mask). Past the float32
    limit it is the fastest float64 engine.
  * gpu32 / gpu64: that engine, RAW -- no fix-up -- labelled as such
    (gpu64 without float64 behaves as auto). Forcing gpu32 past the
    precision limit is allowed and shows float32 artifacts.
  * cpu: always cdx -- bit-for-bit reproducible, the REFERENCE for anyone
    who needs the exact same numbers on every machine.

WHY NOT "BIT-EXACT AGAINST THE CPU". GPU float64 and cdx round differently
(fused multiply-adds, their own division), and an orbit near the boundary
amplifies a last-bit difference: 1e-3..1e-1 relative past dwell 250. Neither
is the true value there to 1e-9; agreeing with one rounding sequence is not
accuracy. Labels, by contrast, are decided long before rounding matters
except right at the boundary, which the fix-up recomputes in float64.

THE FIX-UP ENGINE is the fastest float64 path that passed validation:
GPU float64 when self_test(fp64=True) passed AND it benchmarked faster than
the CPU on this machine (fp64_beats_cpu), else cdx. Near the boundary GPU
float64 labels are as trustworthy as the CPU's.

POINT READOUTS (the Facts panel's L(a), chi and L under the cursor) never
read the image: they are computed in float64 at the point (app/lyapunov.py).
The BIFURCATION MEASURE is a Laplacian of L, which amplifies float32 noise,
so its L is float64 everywhere (decide(..., float64_only=True)).

PRECISION LIMIT. float32 has a 24-bit significand. A pixel coordinate is
(centre - scale) + pixel_size * index, so it stays resolved while
pixel_size >= FLOAT32_PIXEL_LIMIT * max(|centre|, scale), i.e. while a
pixel spans about 2^3 float32 ulps of the coordinates in view. That is
where Basin Lab switched (about 1e-6 relative). The dynamical plane uses the
same rule.

CRITICAL POINTS THAT MOVE WITH a (step 4a, _moving_plan). The parameter
plane needs the free critical points at every pixel. Constant ones are
uniforms. For a polynomial whose f' has degree 1 or 2 in z (degree 2 and 3
maps) the shader solves them in closed form per pixel, in cdx's label
order (glsl._moving_core); its float32 error bound enters the value's.
Everything else that moves -- higher degree, Green's of a cubic (cdx
follows critical_points(a).front(), not a label), a cubic whose other
critical point is pre-fixed -- stays on the CPU.

Every request the GPU cannot run (mode not ported, rational map, critical
points that move with a beyond step 4a, no usable GPU, a lost context, a
shader that does not compile on this driver) renders on the CPU, and the
report says why.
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
# cdx discovery_budget: Period tracks max(max_iter, burn_in + 2 max_period + extended)
PERIOD_BUDGET = 500 + 64 + 500 + 64
PAST_FLOAT32 = "auto: past float32 precision"
FLOAT64_ONLY = "bifurcation: float64 L"

# Modes with a GPU kernel (step 1 of prompt C: escape / smooth, both planes).
GPU_MODES = ("julia", "parameter", "greens", "parameter_greens", "parameter_lyapunov_exponent",
             "lyapunov", "parameter_lyapunov", "targets", "parameter_targets", "basin",
             "parameter_period")
# Modes whose pixel is a parameter (the plan is the parameter plane's).
PARAMETER_GPU_MODES = ("parameter", "parameter_greens", "parameter_lyapunov_exponent",
                       "parameter_lyapunov", "parameter_targets", "parameter_period")
LYAPUNOV_GPU_MODES = ("lyapunov", "parameter_lyapunov")
TARGETS_GPU_MODES = ("targets", "parameter_targets")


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
    fixup_engine: str = ""       # gpu32fix: "GPU" or "CPU" (the fastest validated float64 path)
    labels: object = None        # a GPU pass: its label image (bool: escaped / outside)
    certain: object = None       # a GPU pass: pixels whose label is certain (see fixup_mask)
    mask: object = None          # gpu32fix: the fix-up mask (uint8; 1 = recomputed in float64)
    extra_conflicts: int = 0     # Targets: conflicts among pixels a CPU fix-up recomputed
    gpu_ms: float = 0.0          # gpu32fix: the float32 pass
    fixup_ms: float = 0.0        # gpu32fix: the float64 fix-up

    def chip_text(self) -> str:
        t = "cached" if self.cached else f"{self.ms:.0f} ms"
        if self.engine == "gpu32fix":
            where = f", {self.fixup_engine}" if self.fixup_engine else ""
            return (f"GPU float32 + f64 fix-up ({100 * self.fixup_fraction:.0f} %{where}) · "
                    f"{self.renderer} · {t}")
        if self.engine == "gpu32":
            return f"GPU float32 · {self.renderer} · {t}"
        if self.engine == "gpu64":
            why = f" ({self.reason})" if self.reason else ""
            return f"GPU float64{why} · {self.renderer} · {t}"
        if self.reason in (PAST_FLOAT32, FLOAT64_ONLY):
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
    elif mode in ("parameter_lyapunov", "parameter_targets", "parameter_period"):
        # chi per critical LABEL, in cdx's critical_point_labels order: the
        # GPU needs them constant in a (and finite) to pass them as uniforms
        fit = plan["z_terms"] > 0
        labels = []
        if fit and plan["crit_ok"]:
            l1 = list(rational_map.critical_point_labels(complex(1.0, 0.0)))
            l2 = list(rational_map.critical_point_labels(complex(0.3, -0.2)))
            same = len(l1) == len(l2) and all(abs(x - y) <= 1e-12 * max(1.0, abs(x))
                                              for x, y in zip(l1, l2))
            if same and all(np.isfinite(x.real) and np.isfinite(x.imag) for x in l1):
                labels = l1
            else:
                fit = False
                plan["reason"] = "critical points move with a"
        elif fit:
            fit = False
            plan["reason"] = "critical points move with a"
        plan["ok"] = fit
        plan["lyap_labels"] = labels
        if mode == "parameter_period" and fit and cdx.relaxed_newton_power_n(rational_map) is not None:
            plan["ok"], plan["reason"] = False, "relaxed Newton seeds"
    if not plan["ok"] and plan.get("reason") in MOVING_REASONS and mode in PARAMETER_GPU_MODES:
        _moving_plan(rational_map, plan, mode, critical_index)
    if mode == "basin" and plan["ok"]:
        # the attractors cdx classifies against (session.render_map: complete_attractors)
        pts, ids = [], []
        for cyc in cdx.complete_attractors(rational_map, param):
            for p in cyc.points:
                pts.append(complex(p))
                ids.append(int(cyc.id))
        plan["basin_points"], plan["basin_ids"] = pts, ids
        if len(pts) > 4 * glsl.MAX_SEEDS:
            plan["ok"], plan["reason"] = False, "too many attractor points for the GPU kernel"
    if rational_map.pq_reduction().kind == "moving":
        # P and Q share a factor that moves with a: the CPU divides it out at
        # each a (RationalMap.pq_reduction); no closed form for the kernel
        plan["ok"], plan["reason"] = False, COMMON_FACTOR_MOVES
    return plan


MOVING_REASONS = ("critical point moves with a", "critical points move with a")
COMMON_FACTOR_MOVES = "a common factor of P and Q moves with a"


def _moving_plan(rational_map: cdx.RationalMap, plan: dict, mode: str, critical_index: int) -> None:
    """Step 4a: a polynomial whose critical points move with a goes to the
    GPU when f' has degree 1 or 2 in z (glsl._moving_core solves it per
    pixel). Sets plan["moving"] = {kind, a_star, arg_star, sign,
    collisions} and placeholder seed/label lists of the right length, and
    `ok`; otherwise leaves the plan as it was (CPU, same reason).

    Exactly the critical points cdx would use: every finite critical point
    is free and tracked (critical_label_base has them all), so the
    multicritical path's free list, polynomial_lyapunov_exponent's list and
    the labels are the same points. Green's on the parameter plane follows
    critical_points(a).front(), which is a labelled choice only when there
    is one; a cubic with one free tracked point (the other structurally
    pre-fixed) takes the unicritical path through front() too: both stay on
    the CPU."""
    nz, na = int(plan.get("z_terms", 0)), int(plan.get("a_terms", 0))
    if nz not in (3, 4) or na < 1:
        return
    try:
        base = rational_map.critical_label_base()
    except Exception:
        return
    if base["constant"] or base["closed_form_free"] or len(base["points"]) != nz - 2:
        return
    if mode == "parameter_greens" and nz != 3:
        return
    if mode == "parameter" and bool(plan.get("unicritical")) != (nz == 3):
        return
    coef = np.asarray(plan["coef_in_a"], dtype=np.complex128).reshape(nz, na)
    poly = [np.polynomial.Polynomial(coef[k]) for k in range(nz)]
    a_star = complex(base["a_star"])
    moving = {"kind": glsl.MOVING_LINEAR if nz == 3 else glsl.MOVING_QUADRATIC,
              "a_star": a_star, "arg_star": 0.0, "sign": 1.0, "collisions": []}
    if nz == 4:
        al, be, ga = 3 * poly[3], 2 * poly[2], poly[1]
        disc = be * be - 4 * al * ga
        c = disc.coef.copy()
        scale = max(np.abs(c).max(initial=0.0), 1e-300)
        nzc = np.nonzero(np.abs(c) > 1e-13 * scale)[0]
        if len(nzc) == 0:
            return                               # a double critical point for every a
        c = c[: nzc[-1] + 1]
        coll = list(np.polynomial.Polynomial(c).roots()) if len(c) > 1 else []
        if len(coll) > glsl.MAX_COLLISIONS:
            plan["reason"] = "too many label collisions for the GPU kernel"
            return
        d_star = complex(np.polynomial.Polynomial(c)(a_star))
        w0 = np.sqrt(d_star)
        A, B, G = complex(al(a_star)), complex(be(a_star)), complex(ga(a_star))
        p0, p1 = complex(base["points"][0]), complex(base["points"][1])
        rp, rm = (-B + w0) / (2 * A), (-B - w0) / (2 * A)
        sign = 1.0 if abs(rp - p0) <= abs(rm - p0) else -1.0
        other = rm if sign > 0 else rp
        if not abs(other - p1) <= 1e-6 * max(1.0, abs(p1)):
            return                               # not the label base we can reproduce
        moving.update(arg_star=float(np.angle(d_star)), sign=sign,
                      collisions=[complex(x) for x in coll])
    n = nz - 2
    plan["moving"] = moving
    plan["seeds"] = [0j] * n
    plan["all_critical"] = [0j] * n
    plan["lyap_labels"] = [0j] * n
    plan["critical_index"] = min(max(int(critical_index), 0), n - 1)
    plan["unicritical"] = nz == 3
    plan["ok"], plan["reason"] = True, ""
    if mode == "parameter_period" and cdx.relaxed_newton_power_n(rational_map) is not None:
        plan["ok"], plan["reason"] = False, "relaxed Newton seeds"


def _expr_value(expr, a: complex) -> complex:
    try:
        return complex(expr(0j, a))
    except Exception:
        return complex(float("nan"), 0.0)


def _classify_value(v: complex) -> str:
    if v.real != v.real or v.imag != v.imag:
        return "nan"
    if not (math.isfinite(v.real) and math.isfinite(v.imag)):
        return "inf"
    return "finite"


TARGETS_PROBE = (complex(1.0, 0.0), complex(0.3, -0.2), complex(-0.7, 0.45))
INFINITY_WORDS = ("inf", "infinity", "\u221e", "+inf")


def targets_plan(plan: dict, targets, param: complex, plane: str) -> dict:
    """Adds Targets' rows and seed to `plan` (a julia or parameter plan):
    rows = ((match, kind), ...) -- the kernel's structure -- and their
    values (uniforms). On the parameter plane every target value and an
    expression seed must be constant in a (probed at TARGETS_PROBE): the
    GPU has no expression evaluator, and GLSL no double transcendentals to
    build one on. A critical seed uses the constant critical labels."""
    if not plan.get("ok"):
        return plan
    rows, values = [], []
    probes = (param,) if plane == "julia" else TARGETS_PROBE
    for value, match in targets.engine_targets():
        m = "lands" if match.strip().lower().startswith("land") else "converges"
        if value.strip().lower() in INFINITY_WORDS:
            rows.append((m, "inf"))
            values.append(0j)
            continue
        e = cdx.Expr()
        try:
            e.compile(value)
        except ValueError:
            rows.append((m, "nan"))
            values.append(0j)
            continue
        vs = [_expr_value(e, a) for a in probes]
        if any(not (abs(v - vs[0]) <= 1e-12 * max(1.0, abs(vs[0]))) for v in vs[1:]
               if _classify_value(v) == "finite"):
            plan["ok"], plan["reason"] = False, "targets depend on a"
            return plan
        kind = _classify_value(vs[0])
        rows.append((m, kind))
        values.append(vs[0] if kind == "finite" else 0j)
    if len(rows) > glsl.MAX_SEEDS:
        plan["ok"], plan["reason"] = False, "too many targets for the GPU kernel"
        return plan
    plan["target_rows"] = tuple(rows)
    plan["target_values"] = values
    plan["target_tol"] = float(targets.tolerance)
    if plane == "parameter":
        kind = targets.seed_kind
        plan["seed_kind"] = glsl.TARGET_SEEDS.get(kind, 0)
        if kind == "expression":
            e = cdx.Expr()
            try:
                e.compile(targets.seed)
            except ValueError:
                plan["ok"], plan["reason"] = False, "seed does not compile"
                return plan
            vs = [_expr_value(e, a) for a in TARGETS_PROBE]
            if any(not (abs(v - vs[0]) <= 1e-12 * max(1.0, abs(vs[0]))) for v in vs[1:]) \
                    or _classify_value(vs[0]) != "finite":
                plan["ok"], plan["reason"] = False, "seed depends on a"
                return plan
            plan["target_seed"] = vs[0]
        else:
            labels = plan.get("lyap_labels") or []
            if not labels:
                plan["ok"] = False
                plan["reason"] = plan.get("reason") or "critical points move with a"
                return plan
            idx = targets.seed_index
            if not 0 <= idx < len(labels):
                plan["ok"], plan["reason"] = False, "no such critical point"
                return plan
            plan["target_seed"] = labels[idx]
            plan["target_seed_index"] = idx
    return plan


def decide(setting: str, engine: GpuEngine | None, mode: str, viewport: cdx.Viewport,
           plan: dict | None, float64_only: bool = False) -> Decision:
    """Which engine renders this request (see the module docstring).
    `float64_only`: the request must be float64 whatever the setting (the
    bifurcation measure's L) -- GPU float64 when chosen explicitly or when
    it is the faster validated float64 path, else the CPU."""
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
    moving = bool(plan and plan.get("moving"))
    fp64_ok = mode_validated(engine, mode, True, moving)  # this kernel, in float64, here
    fast64 = fp64_ok and fp64_beats_cpu(engine)
    if float64_only:
        if setting == "gpu64" and fp64_ok:
            return Decision("gpu64")
        return Decision("gpu64", FLOAT64_ONLY) if fast64 else Decision("cpu", FLOAT64_ONLY)
    if not self_test(engine, fp64=False):
        return Decision("cpu", "no usable GPU: failed its self-test")
    if not mode_validated(engine, mode, False, moving):
        return Decision("cpu", "this mode failed its GPU self-test")
    if setting == "gpu32":
        return Decision("gpu32")
    if setting == "gpu64" and fp64_ok:
        return Decision("gpu64")
    if not past_float32_precision(viewport):
        return Decision("gpu32fix")
    return Decision("gpu64", PAST_FLOAT32) if fast64 else Decision("cpu", PAST_FLOAT32)


def has_fp64(engine: GpuEngine | None) -> bool:
    """GPU float64 is offered: the context has doubles AND they computed
    the right answer (see self_test)."""
    return (engine is not None and engine.available and engine.info.fp64
            and self_test(engine, fp64=True))


FP64_BENCH_RES = 256


def fp64_beats_cpu(engine: GpuEngine | None) -> bool:
    """GPU float64 is validated (has_fp64) AND faster than cdx's threaded
    CPU code on this machine: a Mandelbrot view at FP64_BENCH_RES², best
    of two after a warm-up, once per engine. This picks Auto's float64
    path (the fix-up, and the whole image past the float32 limit)."""
    if not has_fp64(engine):
        return False
    cache = engine.__dict__.setdefault("_self_test", {})
    if "fp64_faster" in cache:
        return cache["fp64_faster"]
    faster = False
    try:
        m = cdx.RationalMap.mandelbrot()
        st = cdx.RenderSettings()
        st.max_iter = 500
        vp = cdx.Viewport(complex(-0.75, 0.0), 1.5, FP64_BENCH_RES)
        plan = escape_plan(m, 0j, vp, st, "parameter")
        job = lambda: escape_job(plan, "parameter", vp, st, True)   # noqa: E731
        engine.render(job())
        gpu = cpu = float("inf")
        r = cdx.Renderer(map=cdx.Map.custom(m, 0j), viewport=vp, settings=st)
        for _ in range(2):
            t0 = time.perf_counter()
            engine.render(job())
            gpu = min(gpu, time.perf_counter() - t0)
            t0 = time.perf_counter()
            r.render_parameter()
            cpu = min(cpu, time.perf_counter() - t0)
        faster = gpu < cpu
        cache["fp64_times"] = (gpu, cpu)
    except (GpuUnavailable, GpuShaderError):
        faster = False
    cache["fp64_faster"] = faster
    return faster


def _too_big(plan: dict, mode: str) -> bool:
    if mode in PARAMETER_GPU_MODES:
        return (plan["z_terms"] * plan["a_terms"] > glsl.MAX_COEFFS
                or len(plan["seeds"]) > glsl.MAX_SEEDS
                or len(plan["all_critical"]) > glsl.MAX_SEEDS
                or len(plan.get("lyap_labels", ())) > glsl.MAX_SEEDS)
    return len(plan["coeffs"]) > glsl.MAX_COEFFS


# ---- jobs ---------------------------------------------------------------------------
def _view_uniforms(u: Uniforms, viewport: cdx.Viewport) -> None:
    c = viewport.center
    u.reals["uLeft"] = c.real - viewport.scale
    u.reals["uBottom"] = c.imag - viewport.scale
    u.reals["uPix"] = viewport.pixel_size
    u.ivec2["uTileOrigin"] = (0, 0)


def escape_job(plan: dict, mode: str, viewport: cdx.Viewport, settings: cdx.RenderSettings,
               fp64: bool, strategy: str = "slowest", cancel=None, progress=None,
               mask: np.ndarray | None = None, extra: dict | None = None) -> GpuJob:
    """The GPU job for `mode` (any of GPU_MODES) from its plan. `extra`:
    the Lyapunov modes' {"lyapunov": LyapunovConfig, "critical_index": k}."""
    extra = extra or {}
    u = Uniforms()
    if mode in LYAPUNOV_GPU_MODES:
        cfg = extra.get("lyapunov")
        u.ints["uBurn"] = int(getattr(cfg, "burn_in", 100))
        u.ints["uN"] = int(getattr(cfg, "n", 1000))
        u.ints["uMetric"] = glsl.LYAP_METRIC.get(getattr(cfg, "metric", "spherical"), 0)
        u.ints["uExact"] = 1 if getattr(cfg, "exact", True) else 0
    _view_uniforms(u, viewport)
    d = int(plan["degree"])
    u.ints["uMaxIter"] = int(settings.max_iter)
    u.floats["uDeg"] = float(d)
    u.reals["uInvLogD"] = 1.0 / math.log(d) if d >= 2 else 0.0
    u.reals["uRUser"] = float(plan["r_user"])
    if mode == "basin":
        pts = plan["basin_points"]
        u.reals["uTolOU"] = float(settings.tol)
        for k, (p, i) in enumerate(zip(pts, plan["basin_ids"])):
            u.complex_arrays[f"uAtt{k}"] = np.asarray([p if np.isfinite(p) else 0j], dtype=np.complex128)
            u.floats[f"uAttId{k}"] = float(i)
    if mode == "parameter_period":
        u.ints["uMaxIter"] = max(int(settings.max_iter), PERIOD_BUDGET)
    if mode in TARGETS_GPU_MODES:
        u.ints["uDegP"] = int(plan["degree"])
        u.reals["uTolTU"] = float(plan["target_tol"])
        u.reals["uTolOU"] = float(settings.tol)
        for j, v in enumerate(plan["target_values"]):
            u.complex_arrays[f"uTgt{j}"] = np.asarray([v], dtype=np.complex128)
    if mode in ("julia", "greens", "lyapunov", "targets", "basin"):
        coeffs = np.asarray(plan["coeffs"], dtype=np.complex128)
        nz = len(coeffs)
        if mode == "basin":
            source = glsl.basin_source(fp64, nz, tuple(not np.isfinite(p) for p in plan["basin_points"]))
        elif mode == "targets":
            source = glsl.targets_julia_source(fp64, nz, plan["target_rows"])
        else:
            source = {"julia": glsl.escape_julia_source, "greens": glsl.greens_julia_source,
                      "lyapunov": glsl.lyapunov_julia_source}[mode](fp64, nz)
        u.complex_arrays["uCoef"] = coeffs
        u.reals["uR2"] = float(plan["R2"])
        u.reals["uOffsetU"] = float(plan["offset"])
        u.reals["uLogLeadU"] = float(plan["log_lead"])
    else:
        nz, na = int(plan["z_terms"]), int(plan["a_terms"])
        u.complex_arrays["uInA"] = np.asarray(plan["coef_in_a"], dtype=np.complex128)
        mv = plan.get("moving")
        kind, ncoll = (mv["kind"], len(mv["collisions"])) if mv else (glsl.MOVING_NONE, 0)
        if mv:
            u.complex_arrays["uAStar"] = np.asarray([mv["a_star"]], dtype=np.complex128)
            if ncoll:
                u.complex_arrays["uColl"] = np.asarray(mv["collisions"], dtype=np.complex128)
            u.floats["uArgStar"] = float(mv["arg_star"])
            u.floats["uMovSign"] = float(mv["sign"])
        if mode == "parameter":
            s = np.asarray(plan["seeds"], dtype=np.complex128)
            source = glsl.escape_parameter_source(fp64, nz, na, len(s), kind, ncoll)
            u.complex_arrays["uSeed"] = s
            u.ints["uStrategy"] = glsl.STRATEGY_CODES.get(strategy, 0)
            u.ints["uUnicritical"] = 1 if plan["unicritical"] else 0
            u.ints["uIndex"] = int(plan["critical_index"])
        elif mode == "parameter_period":
            labels = np.asarray(plan["lyap_labels"], dtype=np.complex128)
            source = glsl.period_source(fp64, nz, na, len(labels), kind, ncoll)
            u.complex_arrays["uLab"] = labels
            u.ints["uIndex"] = min(max(int(extra.get("critical_index", 0)), 0), max(len(labels) - 1, 0))
        elif mode == "parameter_targets":
            source = glsl.targets_parameter_source(fp64, nz, na, plan["target_rows"], plan["seed_kind"],
                                                   kind, ncoll)
            u.complex_arrays["uSeed"] = np.asarray([plan["target_seed"]], dtype=np.complex128)
            u.ints["uSeedIdx"] = int(plan.get("target_seed_index", 0))
        elif mode == "parameter_lyapunov":
            labels = np.asarray(plan["lyap_labels"], dtype=np.complex128)
            source = glsl.lyapunov_parameter_source(fp64, nz, na, len(labels), kind, ncoll)
            u.complex_arrays["uLab"] = labels
            cfg = extra.get("lyapunov")
            u.ints["uCombine"] = glsl.LYAP_COMBINE.get(getattr(cfg, "strategy", "max"), 0)
            u.ints["uIndex"] = min(max(int(extra.get("critical_index", 0)), 0), max(len(labels) - 1, 0))
        elif mode == "parameter_greens":
            source = glsl.greens_parameter_source(fp64, nz, na, kind)
            u.complex_arrays["uSeed"] = np.asarray([plan["greens_seed"]], dtype=np.complex128)
        else:   # parameter_lyapunov_exponent
            crit = np.asarray(plan["all_critical"], dtype=np.complex128)
            source = glsl.lyapunov_exponent_source(fp64, nz, na, len(crit), kind, ncoll)
            u.complex_arrays["uCrit"] = crit
            u.ints["uNCrit"] = len(crit)
            u.ints["uDegPlan"] = d
            u.reals["uLogD"] = math.log(d)
            u.ints["uMaxIter"] = max(int(settings.max_iter), 10000)   # as cdx
    res = viewport.resolution
    return GpuJob(source=source, fp64=fp64, uniforms=u, width=res, height=res,
                  cancel=cancel, progress=progress, mask=mask)


def render_on_gpu(engine: GpuEngine, decision: Decision, plan: dict, mode: str,
                  viewport: cdx.Viewport, settings: cdx.RenderSettings, strategy: str = "slowest",
                  cancel=None, progress=None, mask: np.ndarray | None = None,
                  extra: dict | None = None) -> tuple[np.ndarray | None, EngineReport]:
    """Renders on the GPU in the same array layout render_map returns for
    the CPU (julia: (3, H, W) value/escaped/labels; parameter: (2, H, W);
    Green's: (H, W); L(a): (3, H, W) L/std_error/exact). None when
    cancelled. `mask` (uint8, row 0 at the bottom): compute only where
    nonzero; elsewhere the output is meaningless. The report carries the pass's `labels` and
    which of them are `certain` (see fixup_mask). Raises GpuUnavailable /
    GpuShaderError."""
    fp64 = decision.engine == "gpu64"
    res = viewport.resolution
    zeros = np.zeros((res, res), dtype=bool)
    if mode == "parameter" and not plan["seeds"]:   # no free critical point: honest zeros, as cdx
        return np.zeros((2, res, res)), EngineReport(engine=decision.engine,
                                                     renderer=engine.info.short_renderer,
                                                     labels=zeros, certain=~zeros)
    if mode == "parameter_period" and not plan["lyap_labels"]:   # undetermined everywhere, as cdx
        z_ = np.zeros((res, res))
        return (np.stack([z_, np.ones((res, res)), z_, z_]),
                EngineReport(engine=decision.engine, renderer=engine.info.short_renderer,
                             labels=zeros, certain=~zeros))
    if mode == "basin" and not plan["basin_points"]:   # no attractor: all 0, as cdx
        return (np.zeros((2, res, res)), EngineReport(engine=decision.engine,
                                                      renderer=engine.info.short_renderer,
                                                      labels=zeros, certain=~zeros))
    if mode == "parameter_lyapunov" and not plan["lyap_labels"]:   # undefined everywhere, as cdx
        nan = np.full((res, res), np.nan)
        return (np.stack([nan, np.full((res, res), 3.0), np.zeros((res, res)), np.full((res, res), -1.0)]),
                EngineReport(engine=decision.engine, renderer=engine.info.short_renderer,
                             labels=zeros, certain=~zeros))
    job = escape_job(plan, mode, viewport, settings, fp64, strategy, cancel, progress, mask, extra)
    t0 = time.perf_counter()
    rgba = engine.render(job)
    ms = (time.perf_counter() - t0) * 1000.0
    report = EngineReport(engine=decision.engine, renderer=engine.info.short_renderer, ms=ms,
                          tiles=engine.last_stats.tiles)
    if rgba is None:
        return None, report
    # channel B: float64's low part, or the float32 pass's error bound (glsl pack_out)
    value = rgba[..., 0].astype(np.float64)
    if fp64:
        value = value + rgba[..., 2].astype(np.float64)
        err = np.zeros_like(value)
    else:
        err = rgba[..., 2].astype(np.float64)
    flag = rgba[..., 1].astype(np.float64)
    a3 = rgba[..., 3]
    # labels and how sure the pass is of each (fixup_mask): an escaped
    # pixel by its dwell AND its error bound, a bounded one by its
    # certificate (glsl converged_cycle: on an attracting cycle, confirmed
    # a period later).
    if mode in LYAPUNOV_GPU_MODES:
        return _decode_lyapunov(mode, value, err, flag, a3, report)
    if mode in TARGETS_GPU_MODES:
        return _decode_targets(value, err, flag, a3, report)
    if mode == "basin":
        label = rgba[..., 0].astype(np.float64)
        steps = rgba[..., 1].astype(np.float64)
        report.labels = label
        report.certain = a3 > 0.0
        return np.stack([label, steps]), report
    if mode == "parameter_period":
        period = rgba[..., 0].astype(np.float64)
        flags = np.rint(rgba[..., 1]).astype(np.int64)
        und, inf, mixed = flags % 2, (flags // 2) % 2, (flags // 4) % 2
        report.labels = period.astype(np.int64) * 8 + flags
        report.certain = a3 > 0.0
        return np.stack([period, und.astype(np.float64), inf.astype(np.float64),
                         mixed.astype(np.float64)]), report
    with np.errstate(invalid="ignore"):
        if mode in ("julia", "parameter"):
            labels = flag > 0.5
            sure = (value <= FIXUP_DWELL) & (err <= KEEP_REL * np.maximum(np.abs(value), 1.0))
            certain = np.where(labels, sure, a3 > 0.5)
        elif mode in ("greens", "parameter_greens"):
            labels = flag > 0.5
            sure = (a3 <= FIXUP_DWELL) & (err <= KEEP_REL * np.abs(value))   # G's relative error
            certain = np.where(labels, sure, a3 < -0.5)
        else:   # L(a): a3 = -1 certified connected, else the latest escape step (1e9: bounded, unsure)
            labels = (a3 > -0.5) & (a3 < 1e8)
            # app.lyapunov.color_L stretches the image's own range [lo, hi]
            # over the palette, so a kept L must also be within a tenth of a
            # colour level of that range -- at a deep zoom the range is so
            # small that float32's last bits would show (measured: 0.2 % of
            # pixels off by more than a level just above the threshold).
            fin = np.isfinite(value) & (flag > 0.5)
            span = float(value[fin].max() - value[fin].min()) if fin.any() else 0.0
            tol = np.minimum(KEEP_REL * np.abs(value), span * L_RANGE_FRACTION)
            sure = (a3 <= FIXUP_DWELL) & (err <= tol)
            certain = np.where(labels, sure, a3 < -0.5)
    report.labels, report.certain = labels, certain
    if mode == "julia":
        return np.stack([value, flag, np.zeros_like(value)]), report
    if mode == "parameter":
        return np.stack([value, flag]), report
    if mode in ("greens", "parameter_greens"):
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            g = value / np.power(float(plan["degree"]), a3.astype(np.float64))   # in double
        g = np.where(g > 0.0, g, np.finfo(np.float64).smallest_subnormal)
        return np.where(flag > 0.5, g, 0.0), report
    # parameter_lyapunov_exponent: (L, std_error, exact); d < 2 -> NaN (not ok)
    ok = flag > 0.5
    L = np.where(ok, value, np.nan)
    # Every critical orbit certified bounded: L is log d EXACTLY -- written
    # here in double (float32 rounds log 2), for the plan's d (a pixel whose
    # degree dropped keeps its own).
    logd = math.log(int(plan["degree"]))
    L = np.where(ok & (a3 < -0.5) & (np.abs(L - logd) < 1e-6), logd, L)
    return np.stack([L, np.zeros_like(L), ok.astype(np.float64)]), report


def _decode_lyapunov(mode, value, err, flag, a3, report):
    """(chi, kind, period, critical) as cdx's LyapunovImages, from the
    kernel's (chi, kind + 8 period, B, +-(critical + 2)). Labels for the
    fix-up: kind, period and (parameter plane) which critical point. A
    pixel is certain when the float32 kernel was sure of every decision
    (glsl track / pixel_lyapunov) and its bound on chi is within KEEP_REL of
    max(|chi|, 1) -- chi is shown on a diverging scale clamped at +-L, so
    its error matters absolutely near 0."""
    code = np.rint(flag).astype(np.int64)
    kind = (code % 8).astype(np.float64)
    period = (code // 8).astype(np.float64)
    crit = (np.abs(np.rint(a3)) - 2).astype(np.float64) if mode == "parameter_lyapunov" \
        else np.full(value.shape, -1.0)
    chi = np.where(kind == 2, -np.inf, np.where(kind == 3, np.nan, value))
    period = np.where(kind == 3, 0.0, period)
    report.labels = (code * 64 + (crit + 1).astype(np.int64))
    with np.errstate(invalid="ignore"):
        sure = (a3 > 0.0) & ((kind == 2) | (err <= KEEP_REL * np.maximum(np.abs(value), 1.0)))
    report.certain = sure & (kind != 0) & (kind != 3)
    return np.stack([chi, kind, period, crit]), report


def _decode_targets(value, err, flag, a3, report):
    """(labels, smooth, period, conflict) -- cdx's TargetsResult with a
    per-pixel conflict layer (session.render_map turns it into a
    TargetsPayload and its count) -- from (smooth, label + 2 + 32 conflict
    + 64 period, B, +-1 sure). Fix-up labels: the label and the period."""
    code = np.rint(flag).astype(np.int64)
    label = (code % 32) - 2
    conflict = (code // 32) % 2
    period = code // 64
    report.labels = label * 4096 + period
    with np.errstate(invalid="ignore"):
        report.certain = (a3 > 0.0) & (err <= KEEP_REL * np.maximum(np.abs(value), 1.0))
    return np.stack([label.astype(np.float64), value, period.astype(np.float64),
                     conflict.astype(np.float64)]), report


# ---- Auto: float32 pass + float64 fix-up ---------------------------------------------
# DISPLAY-EXACT (module docstring). The float32 pass keeps a pixel when its
# LABEL is certain, its value is within KEEP_REL, and it is not near a label
# boundary. A pixel is certain when:
#   * escaped (or outside, for L(a)) at dwell <= FIXUP_DWELL, AND the pass's
#     own forward error bound on the value (glsl orbit_log_error: the |f'|
#     chain times float32's roundoff, from the pixel coordinate's rounding
#     on) is within KEEP_REL -- relative, and for the smooth count relative
#     to max(|nu|, 1), as it is a count. Short orbits are not enough: next
#     to a Misiurewicz parameter a repelling cycle amplifies a float32
#     coordinate's rounding (5 % of a pixel at the threshold) to 25 % of
#     the value within 30 steps (measured);
#   * bounded and CERTIFIED: seen on an attracting cycle (glsl
#     converged_cycle). "Bounded for N steps" alone is not a proof: a
#     float32 orbit near the boundary stayed bounded where cdx's escaped at
#     step 34 (measured, L(a)).
# Everything else -- long escapes, uncertified bounded orbits, and every
# pixel within parity.BOUNDARY_PX of a label boundary -- is recomputed by
# the fix-up engine in float64.
FIXUP_DWELL = glsl.FIXUP_DWELL
KEEP_REL = 1e-4      # the 1e-4 display budget: the bound overestimates by ~10x (measured)
L_RANGE_FRACTION = 1.0 / 2550.0   # L(a): a tenth of one colour level of the image's range


def fixup_mask(labels: np.ndarray, certain: np.ndarray) -> np.ndarray:
    """uint8 (row, col): 1 where Auto recomputes the float32 pass in float64
    -- the label is not certain, or a pixel within 2 px has another label."""
    labels = np.asarray(labels, dtype=bool)
    certain = np.asarray(certain, dtype=bool)
    return (~certain | parity.near_boundary(labels)).astype(np.uint8)


def render_auto_fixup(gpu_pass, fix_pass, cancel=None, on_float32=None,
                      fixup_engine: str = "CPU") -> tuple[np.ndarray | None, EngineReport]:
    """Auto below the float32 limit. `gpu_pass()` -> (array, EngineReport)
    renders the GPU float32 pass in the CPU's layout; `fix_pass(mask)` the
    same request in float64 (GPU or CPU: `fixup_engine` names it for the
    chip), computing only where mask != 0. `on_float32(array)` receives the
    float32 pass (the preview)."""
    t0 = time.perf_counter()
    f32, rep = gpu_pass()
    report = EngineReport(engine="gpu32fix", renderer=rep.renderer, tiles=rep.tiles, gpu_ms=rep.ms,
                          fixup_engine=fixup_engine)
    if f32 is None or (cancel is not None and cancel.is_cancelled):
        return None, report
    if on_float32 is not None:
        on_float32(f32)
    mask = fixup_mask(rep.labels, rep.certain)
    report.mask = mask
    report.fixup_fraction = float(mask.mean())
    t1 = time.perf_counter()
    out = f32
    if mask.any():
        fixed = fix_pass(mask)
        if fixed is None or (cancel is not None and cancel.is_cancelled):
            return None, report
        sel = mask.astype(bool)
        out = np.array(f32, copy=True)
        if out.ndim == 2:
            out[sel] = fixed[sel]
        else:
            k = min(out.shape[0], fixed.shape[0])
            out[:k, sel] = np.asarray(fixed)[:k, sel]
            if k < out.shape[0]:
                # the CPU's Targets fix-up carries its conflicts as a count
                # over the recomputed pixels, not a layer
                out[k:, sel] = 0.0
                report.extra_conflicts = int(getattr(fixed, "conflicts", 0))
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


# ---- per-mode validation: every kernel family, every precision -------------------------
# The escape self-test alone is not enough. On Apple's OpenGL 4.1 float64
# (Intel UHD 617), the larger kernels -- the orbit tracker's Targets smooth
# value -- came out wrong in pixels whose SIMD neighbours took other paths:
# a double comparison inside divergent control flow picked the wrong branch
# (log 0.9434 as log 0.5; measured), while the same pixel rendered alone was
# right. No rewrite of one function fixed it. So each kernel FAMILY renders a
# small view with mixed outcomes against cdx, once per engine and precision,
# and a family that fails is not offered in that precision: its fix-up runs
# on the CPU, and "GPU float64" chosen for it behaves as Auto.
MODE_FAMILY = {"julia": "escape", "parameter": "escape", "greens": "greens",
               "parameter_greens": "greens", "parameter_lyapunov_exponent": "L",
               "parameter_bifurcation": "L", "lyapunov": "lyapunov",
               "parameter_lyapunov": "lyapunov", "targets": "targets",
               "parameter_targets": "targets", "basin": "basin", "parameter_period": "period"}
MODE_TEST_RES = 48
# float64 must agree to (nearly) cdx's own digits on (nearly) every pixel;
# float32 to its own precision -- a broken kernel misses either by far
# float64 to 1e-12: Mesa llvmpipe's float64 passed a 1e-6 test while its
# L(a) was 4e-8 off cdx's (CI) -- invisible in most views, but color_L
# stretches a narrow range and the bifurcation measure divides by h^2.
MODE_TEST_REL = {True: 1e-12, False: 2e-2}
MODE_TEST_AGREE = {True: 0.99, False: 0.95}


def _mode_test_case(family: str, moving: bool = False):
    from app.lyapunov import LyapunovConfig
    from app.targets import TargetRow, TargetsConfig
    if moving:   # step 4a's kernels: critical points solved per pixel
        cubic = cdx.RationalMap.from_expression("z^3 + a*z + 1", "a", {}, "moving cubic")
        if family == "greens":
            quad = cdx.RationalMap.from_expression("z^2 + a*z", "a", {}, "moving quadratic")
            return quad, 0j, "parameter_greens", complex(1.0, 0.2), 2.6, {}
        if family == "targets":
            return (cubic, 0j, "parameter_targets", complex(0.0, 0.1), 2.2,
                    {"targets": TargetsConfig(seed_kind="critical_point", seed_index=1,
                                              rows=[TargetRow("inf")])})
        tmode = {"escape": "parameter", "L": "parameter_lyapunov_exponent",
                 "lyapunov": "parameter_lyapunov", "period": "parameter_period"}[family]
        kw = {"lyapunov": LyapunovConfig(strategy="per_critical")} if family == "lyapunov" else {}
        return cubic, 0j, tmode, complex(0.0, 0.1), 2.2, kw
    m = cdx.RationalMap.mandelbrot()
    if family == "greens":
        return m, complex(-0.12, 0.75), "greens", 0j, 1.5, {}
    if family == "L":
        return m, 0j, "parameter_lyapunov_exponent", complex(-0.75, 0.1), 1.4, {}
    if family == "lyapunov":
        return m, 0j, "parameter_lyapunov", complex(-0.75, 0.1), 1.4, {"lyapunov": LyapunovConfig()}
    if family == "basin":
        return m, complex(-1.0, 0.0), "basin", 0j, 1.8, {}
    if family == "period":
        return m, 0j, "parameter_period", complex(-0.75, 0.1), 1.4, {}
    # Targets: the basilica's 2-cycle and infinity -- cycle pixels exercise
    # the smooth value that broke
    return (m, complex(-1.0, 0.0), "targets", 0j, 1.8,
            {"targets": TargetsConfig(rows=[TargetRow("inf"), TargetRow("0")])})


def _mode_test_views(family: str, center: complex, scale: float):
    """The views a family is tested on: a moderate one, and for L(a) also
    one just above the float32 threshold near c = i (where llvmpipe's
    float64 showed)."""
    views = [cdx.Viewport(center, scale, MODE_TEST_RES)]
    if family == "L":
        c = complex(0.0, 1.0)
        pix = 1.25 * FLOAT32_PIXEL_LIMIT * abs(c)
        views.append(cdx.Viewport(c, pix * (MODE_TEST_RES - 1) / 2, MODE_TEST_RES))
    return views


def mode_validated(engine: GpuEngine | None, mode: str, fp64: bool, moving: bool = False) -> bool:
    """`mode`'s kernel family computed the right answer in this precision
    on this engine (see above); escape time is self_test's. `moving`: the
    family's step-4a variant (critical points solved per pixel), validated
    on its own -- Apple's float64 bug depends on the exact program."""
    if engine is None or not engine.available:
        return False
    if fp64 and not has_fp64(engine):
        return False
    family = MODE_FAMILY.get(mode, "escape")
    if family == "escape" and not moving:
        return self_test(engine, fp64)
    if moving and family == "basin":
        return False
    if moving and not self_test(engine, fp64):
        return False
    cache = engine.__dict__.setdefault("_self_test", {})
    key = (family, fp64, "moving") if moving else (family, fp64)
    if key in cache:
        return cache[key]
    ok, why = False, ""
    try:
        m, a, tmode, center, scale, kw = _mode_test_case(family, moving)
        st = cdx.RenderSettings()
        st.max_iter = 300
        for vp in _mode_test_views(family, center, scale):
            why = _mode_view_fails(engine, family, m, a, tmode, vp, st, kw, fp64)
            if why:
                break
        ok = not why
    except (GpuUnavailable, GpuShaderError) as exc:
        ok, why = False, f"{type(exc).__name__}: {str(exc)[:300]}"
    cache[key] = ok
    cache[("why",) + key] = why
    return ok


def validation_failure(engine: GpuEngine | None, mode: str, fp64: bool, moving: bool = False) -> str:
    """Why mode_validated said no ("" when it said yes or never ran the
    family's test case): for reports and the test suite."""
    if engine is None:
        return ""
    family = MODE_FAMILY.get(mode, "escape")
    key = (family, fp64, "moving") if moving else (family, fp64)
    return engine.__dict__.get("_self_test", {}).get(("why",) + key, "")


def _mode_view_fails(engine, family, m, a, tmode, vp, st, kw, fp64) -> str:
    """"" when the GPU kernel matches cdx on this view, else why not. In
    float64 the kernel must also be mask-exact (every masked pixel as the
    unmasked render): float64 is the precision Auto's fix-up renders
    masked, and Apple's GL stack has been seen breaking that per program."""
    from app.session import render_map
    cpu = render_map(m, a, vp, st, tmode, **kw)
    plan = escape_plan(m, a, vp, st, tmode)
    if not plan.get("ok"):
        return f"no GPU plan: {plan.get('reason')}"
    extra = {}
    if family == "targets":
        plan = targets_plan(plan, kw["targets"], a,
                            "parameter" if tmode == "parameter_targets" else "julia")
    if family == "lyapunov":
        extra = {"lyapunov": kw["lyapunov"], "critical_index": 0}
    dec = Decision("gpu64" if fp64 else "gpu32")
    out, _ = render_on_gpu(engine, dec, plan, tmode, vp, st, extra=extra)
    if fp64:
        n = vp.resolution
        mask = (np.random.default_rng(11).random((n, n)) < 0.3).astype(np.uint8)
        part, _ = render_on_gpu(engine, dec, plan, tmode, vp, st, mask=mask, extra=extra)
        sel = mask == 1
        full_l = np.moveaxis(np.asarray(out), 0, -1) if np.ndim(out) == 3 else np.asarray(out)[..., None]
        part_l = np.moveaxis(np.asarray(part), 0, -1) if np.ndim(part) == 3 else np.asarray(part)[..., None]
        diff = ~((full_l == part_l) | (np.isnan(full_l) & np.isnan(part_l)))
        bad = int(np.any(diff, axis=-1)[sel].sum())
        if bad:
            return f"masked render differs on {bad} of {int(sel.sum())} pixels"
    if family in ("basin", "period"):   # labels only (the basin's step count is one)
        lo = out[0] * 1e6 + out[1] if family == "basin" else out[0] * 8 + out[1] + 2 * out[2] + 4 * out[3]
        lc = cpu[0] * 1e6 + cpu[1] if family == "basin" else cpu[0] * 8 + cpu[1] + 2 * cpu[2] + 4 * cpu[3]
        vo = vc = np.zeros(lo.shape)
    elif family == "greens":
        lo, lc, vo, vc = out > 0, cpu > 0, out, cpu
    elif family == "escape":
        lo, lc = out[1], np.asarray(cpu)[1]
        vo, vc = out[0], np.asarray(cpu)[0]
    elif family == "L":
        lo = lc = None
        vo, vc = out[0], cpu[0]
    elif family == "lyapunov":
        lo, lc = out[1] * 4096 + out[2], cpu[1] * 4096 + cpu[2]
        vo, vc = out[0], cpu[0]
    else:
        lo, lc = out[0] * 4096 + out[2], np.asarray(cpu)[0] * 4096 + np.asarray(cpu)[2]
        vo, vc = out[1], np.asarray(cpu)[1]
    same = np.ones(vo.shape, bool) if lo is None else (lo == lc)
    with np.errstate(invalid="ignore", divide="ignore"):
        rel = np.abs(vo - vc) / np.maximum(np.abs(vc), 1.0)
    rel = np.where((vo == vc) | (np.isnan(vo) & np.isnan(vc)), 0.0, rel)
    close = (rel <= MODE_TEST_REL[fp64]) & same
    agree_same, agree_close = float(np.mean(same)), float(np.mean(close))
    if agree_same >= MODE_TEST_AGREE[fp64] and agree_close >= MODE_TEST_AGREE[fp64]:
        return ""
    worst = float(np.nanmax(np.where(same, rel, np.nan))) if same.any() else float("nan")
    return (f"view {vp.center} scale {vp.scale:.3g}: labels agree {100 * agree_same:.2f} %, "
            f"values within {MODE_TEST_REL[fp64]:g} {100 * agree_close:.2f} % (need "
            f"{100 * MODE_TEST_AGREE[fp64]:.0f} %), worst rel {worst:.2e}, "
            f"{int(np.isnan(vo).sum())} NaN on the GPU vs {int(np.isnan(vc).sum())} on cdx")
