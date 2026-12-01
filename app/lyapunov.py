"""app/lyapunov.py -- the Lyapunov exponent chi: the render modes' settings
and colouring, and the readouts.

chi at a point is cdx's pixel_lyapunov (cdx/lyapunov.hpp): the orbit tracker
runs first, and where it resolves an attracting cycle of period p with
multiplier lambda the value is the exact (1/p) log|lambda| ("exact
(cycle)"); otherwise it is the finite-time mean of log f#(z_k) (spherical
metric, the default) or log|f'(z_k)| (Euclidean) over k = B .. N-1.

ONE PATH for every surface: the render modes ("lyapunov" and
"parameter_lyapunov", through cdx.Renderer.render_*_lyapunov) and the
readouts (point_chi: the same render on a one-pixel viewport), so the Info
chip under the cursor and the orbit strip always agree with the image.

Pure Python, no Qt.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

import cdx

METRICS = ("spherical", "euclidean")
STRATEGIES = ("max", "min", "per_critical")
LYAPUNOV_MODES = ("lyapunov", "parameter_lyapunov")

SPHERICAL_TOOLTIP = (
    "Lyapunov exponent χ: the average of log f#(zₖ) along the orbit, with the "
    "spherical derivative f#, or exactly (1/p) log|λ| where the orbit settles on an "
    "attracting p-cycle with multiplier λ. Under the spherical metric an orbit tending "
    "to a superattracting point (∞ for a polynomial) has χ = −∞: that is correct, not "
    "a failure. Switch the metric to Euclidean (Rendering ▸ Lyapunov) for log|f′|, "
    "which is positive in the escaping region.")
EUCLIDEAN_TOOLTIP = (
    "Lyapunov exponent χ: the average of log|f′(zₖ)| along the orbit (Euclidean "
    "metric), or exactly (1/p) log|λ| on an attracting p-cycle in the plane. An orbit "
    "that reaches ∞ or a pole stops there; the average is over the steps before it.")

KIND_FINITE, KIND_EXACT, KIND_SUPERATTRACTING, KIND_UNDEFINED = 0, 1, 2, 3
_KIND_NAMES = {KIND_FINITE: "finite", KIND_EXACT: "exact",
               KIND_SUPERATTRACTING: "superattracting", KIND_UNDEFINED: "undefined"}


def chi_tooltip(metric: str) -> str:
    return EUCLIDEAN_TOOLTIP if metric == "euclidean" else SPHERICAL_TOOLTIP


def chi_note(metric: str) -> str:
    """One line for under the Info chip (chi_tooltip is the full text)."""
    if metric == "euclidean":
        return "Euclidean metric: log|f′|; an orbit stops at ∞ or a pole."
    return "Spherical metric: −∞ on a superattracting basin (∞ for a polynomial) is correct."


@dataclass(frozen=True)
class LyapunovConfig:
    """What a Lyapunov render COMPUTES (so all of it is in the render cache
    key). The colours (lyapunov_clamp, lyapunov_colormap) are not: changing
    them recolours the cached chi image without rendering."""
    burn_in: int = 100
    n: int = 1000
    metric: str = "spherical"
    strategy: str = "max"     # parameter plane: max | min | per_critical
    exact: bool = True

    @classmethod
    def from_settings(cls, settings) -> "LyapunovConfig":
        return cls(settings.lyapunov_burn_in, settings.lyapunov_n, settings.lyapunov_metric,
                   settings.lyapunov_strategy)

    def key(self) -> tuple:
        return (self.burn_in, self.n, self.metric, self.strategy, self.exact)


@dataclass(frozen=True)
class Chi:
    """value: -inf when superattracting, NaN when undefined.
    kind: "exact" (an attracting cycle's (1/p) log|lambda|), "finite" (the
    finite-time average), "superattracting", or "undefined"."""
    value: float
    kind: str
    n: int
    period: int | None = None

    def text(self) -> str:
        if self.kind == "superattracting":
            return "Lyapunov χ = −∞ (superattracting)"
        if self.kind == "undefined" or not math.isfinite(self.value):
            return "Lyapunov χ undefined"
        v = format_chi(self.value)
        if self.kind == "exact":
            return f"Lyapunov χ = {v} · exact (cycle)"
        return f"Lyapunov χ = {v} · finite-time, N = {self.n}"


def format_chi(x: float) -> str:
    if x == -math.inf:
        return "−∞"
    return f"{x:.4f}".replace("-", "−")


def chi_from_engine(value: float, kind: float, period: float, n: int) -> Chi:
    k = _KIND_NAMES.get(int(kind), "undefined")
    return Chi(float(value), k, n, int(period) or None)


def point_chi(rational_map: cdx.RationalMap, a: complex, w: complex, plane: str,
              render_settings: cdx.RenderSettings, cfg: LyapunovConfig,
              critical_index: int = 0) -> tuple[Chi, int]:
    """chi at one point, through the render path itself (a one-pixel
    viewport, whose pixel IS its centre at scale 1e-300): `w` is z on the
    dynamical plane (at parameter a) or a on the parameter plane. Returns
    (chi, the free critical point's label it came from -- -1 off the
    parameter plane or when there is none)."""
    rs = cdx.RenderSettings(render_settings.max_iter, render_settings.escape_radius,
                            render_settings.tol, 1)
    view = cdx.Viewport(w, 1e-300, 1)
    if plane == "parameter":
        r = cdx.Renderer(map=cdx.Map.custom(rational_map, w), viewport=view, settings=rs)
        chi, kind, period, crit = r.render_parameter_lyapunov(
            cfg.burn_in, cfg.n, cfg.metric, cfg.strategy, critical_index, cfg.exact)
        return chi_from_engine(chi[0, 0], kind[0, 0], period[0, 0], cfg.n), int(crit[0, 0])
    r = cdx.Renderer(map=cdx.Map.custom(rational_map, a), viewport=view, settings=rs)
    chi, kind, period = r.render_julia_lyapunov(cfg.burn_in, cfg.n, cfg.metric, cfg.exact)
    return chi_from_engine(chi[0, 0], kind[0, 0], period[0, 0], cfg.n), -1


def describe_pixel(value: float, kind: float, period: float, critical: float | None = None) -> str:
    """The cursor readout's sampled field for a Lyapunov image."""
    k = int(kind)
    if k == KIND_SUPERATTRACTING:
        text = "χ = −∞ (superattracting)"
    elif k == KIND_UNDEFINED or not math.isfinite(value):
        text = "χ undefined"
    elif k == KIND_EXACT:
        text = f"χ = {format_chi(value)} (exact, period {int(period)})"
    else:
        text = f"χ = {format_chi(value)} (finite-time)"
    if critical is not None and critical >= 0:
        text += f" · critical #{int(critical)}"
    return text


# ---- colour: diverging, centred at 0, clamped at ±L ----------------------------------
# Stops at t = chi/L in [-1, 1]. -1 is the darkest end (where -inf goes);
# 0 is a deliberately distinct, light neutral (|chi| < epsilon snaps to it).
# RGB triples (app/test_theme.py keeps colour literals out of UI source).
COLORMAPS: dict[str, tuple[tuple[float, tuple[int, int, int]], ...]] = {
    "dusk": ((-1.0, (7, 11, 36)), (-0.55, (31, 63, 143)), (-0.15, (127, 167, 224)), (0.0, (243, 236, 214)),
             (0.15, (246, 194, 122)), (0.55, (232, 103, 47)), (1.0, (163, 16, 31))),
    "orchid": ((-1.0, (18, 5, 31)), (-0.55, (94, 42, 134)), (-0.15, (195, 155, 217)), (0.0, (241, 239, 230)),
               (0.15, (169, 216, 160)), (0.55, (63, 154, 82)), (1.0, (12, 74, 36))),
}
COLORMAP_NAMES = tuple(COLORMAPS)
UNDEFINED_RGB = (88, 88, 96)
NEUTRAL_FRACTION = 0.005   # epsilon = NEUTRAL_FRACTION * L


def color_lyapunov(chi: np.ndarray, clamp: float = 2.0, colormap: str = "dusk") -> np.ndarray:
    """(H, W) chi -> (H, W, 3) uint8. Diverging about 0, clamped at ±clamp;
    -inf takes the darkest end, NaN (undefined) a flat grey, and the
    neutral band |chi| < NEUTRAL_FRACTION * clamp exactly the midpoint."""
    stops = COLORMAPS.get(colormap, COLORMAPS["dusk"])
    ts = np.array([t for t, _ in stops])
    cols = np.array([c for _, c in stops], dtype=float)
    chi = np.asarray(chi, dtype=float)
    L = clamp if clamp > 0 and math.isfinite(clamp) else 2.0
    nan = np.isnan(chi)
    t = np.clip(np.where(nan, 0.0, chi) / L, -1.0, 1.0)   # -inf -> -1, +inf -> 1
    t = np.where(np.abs(chi) < NEUTRAL_FRACTION * L, 0.0, t)
    rgb = np.stack([np.interp(t, ts, cols[:, k]) for k in range(3)], axis=-1)
    rgb[nan] = UNDEFINED_RGB
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)


# ==== L(a): the Lyapunov exponent of the maximal-entropy measure (Part 3) ============
# L(f) = integral of log f# d(mu_f); its Laplacian in a is the bifurcation
# measure mu_bif = (1/2pi) Delta L. Polynomials: exact (log d + the critical
# points' Green's function, cdx.polynomial_lyapunov_exponent); rational
# maps: estimated along a random backward orbit (cdx.estimate_lyapunov_
# exponent), with the SAME random stream at every pixel of a render.
L_MODES = ("parameter_lyapunov_exponent", "parameter_bifurcation")
L_BURN_IN = 50


@dataclass(frozen=True)
class LExponentConfig:
    """What an L(a) / bifurcation render computes (the cache key's part):
    the estimator's samples M, and the resolution divisor for an estimated
    (rational) family -- each pixel there is M backward steps, each a root
    solve, so it renders 1/divisor of the pixels per side, scaled up."""
    samples: int = 2000
    rational_divisor: int = 16

    @classmethod
    def from_settings(cls, settings) -> "LExponentConfig":
        return cls(settings.lyapunov_L_samples, settings.lyapunov_L_rational_divisor)

    def key(self) -> tuple:
        return (self.samples, self.rational_divisor)


def lyapunov_exponent(rational_map: cdx.RationalMap, a: complex, samples: int = 2000):
    """L(f_a): exact for a polynomial at a, else the estimate (cdx.LyapunovExponent)."""
    if cdx.polynomial_escape_certified(rational_map):
        exact = cdx.polynomial_lyapunov_exponent(rational_map, a)
        if exact.ok:
            return exact
    return cdx.estimate_lyapunov_exponent(rational_map, a, samples, L_BURN_IN)


def L_text(L) -> str:
    """'0.7336 · exact' or '1.2157 ± 0.0018 · estimated, M = 2000'."""
    if not L.ok or not math.isfinite(L.value):
        return "undefined"
    v = f"{L.value:.4f}".replace("-", "−")
    if L.exact:
        return f"{v} · exact"
    return f"{v} ± {L.std_error:.4f} · estimated, M = {L.samples}"


def bifurcation_density(L: np.ndarray, h: float) -> np.ndarray:
    """(1/2pi) of the 5-point Laplacian of L on a grid of spacing h: the
    bifurcation measure's density per unit area. NaN on the outer ring
    (no neighbours) and wherever L is NaN. Summing density * h^2 over a
    region is its mass (the interior sum telescopes to the boundary flux)."""
    L = np.asarray(L, dtype=float)
    out = np.full(L.shape, np.nan)
    if L.shape[0] < 3 or L.shape[1] < 3 or not h > 0:
        return out
    lap = L[2:, 1:-1] + L[:-2, 1:-1] + L[1:-1, 2:] + L[1:-1, :-2] - 4.0 * L[1:-1, 1:-1]
    out[1:-1, 1:-1] = lap / (2.0 * math.pi * h * h)
    return out


def pixel_spacing(viewport) -> float:
    return 2.0 * viewport.scale / max(viewport.resolution - 1, 1)


def mass_in_view(density: np.ndarray, buffer_viewport, view_center: complex, view_scale: float) -> float:
    """The bifurcation mass inside the square view_center ± view_scale, from
    a density image rendered over buffer_viewport (row 0 at the bottom)."""
    res = density.shape[0]   # may be below buffer_viewport.resolution (an estimated family)
    h = 2.0 * buffer_viewport.scale / max(res - 1, 1)
    coords = buffer_viewport.center.real - buffer_viewport.scale + h * np.arange(res)
    ycoords = buffer_viewport.center.imag - buffer_viewport.scale + h * np.arange(res)
    cols = np.abs(coords - view_center.real) <= view_scale
    rows = np.abs(ycoords - view_center.imag) <= view_scale
    block = density[np.ix_(rows, cols)]
    return float(np.nansum(block) * h * h)


def color_L(L: np.ndarray, palette: str = "viridis") -> np.ndarray:
    """L(a), sequential: the image's own finite range mapped onto the palette; NaN grey."""
    from app.color import PALETTES, _apply_palette
    L = np.asarray(L, dtype=float)
    ok = np.isfinite(L)
    if not ok.any():
        return np.full(L.shape + (3,), UNDEFINED_RGB, dtype=np.uint8)
    lo, hi = float(L[ok].min()), float(L[ok].max())
    t = np.where(ok, (L - lo) / (hi - lo) if hi > lo else 0.0, 0.0)
    return _apply_palette(t, ok, PALETTES.get(palette, PALETTES["viridis"]), UNDEFINED_RGB).astype(np.uint8)


BIFURCATION_DECADES = 5.0   # the log colour scale spans this many decades below the maximum


def color_bifurcation(density: np.ndarray, palette: str = "viridis") -> np.ndarray:
    """log10 of the density over BIFURCATION_DECADES below its maximum; zero,
    negative (discretisation/estimator noise) and the NaN rim at the bottom."""
    from app.color import PALETTES, _apply_palette
    d = np.asarray(density, dtype=float)
    pos = np.isfinite(d) & (d > 0)
    t = np.zeros(d.shape)
    if pos.any():
        top = math.log10(float(d[pos].max()))
        with np.errstate(divide="ignore"):
            t = np.where(pos, np.clip((np.log10(np.where(pos, d, 1.0)) - top) / BIFURCATION_DECADES + 1.0,
                                      0.0, 1.0), 0.0)
    return _apply_palette(t, np.ones(d.shape, dtype=bool),
                          PALETTES.get(palette, PALETTES["viridis"]), UNDEFINED_RGB).astype(np.uint8)


def describe_L_pixel(mode: str, payload, row: int, col: int, point=None) -> str:
    """The cursor readout's sampled field in the L(a) / bifurcation modes.
    Payload: stacked (L, std_error, exact[, density]). `point`, when given,
    is L computed in float64 AT the cursor (lyapunov_exponent) and is what
    the readout shows -- never the image's value, which may come from a GPU
    float32 pass (app/gpu/routing.py); the density is the image's."""
    if point is not None:
        L = point.value if point.ok else math.nan
        se, exact = point.std_error, point.exact
    else:
        L, se, exact = payload[0][row, col], payload[1][row, col], payload[2][row, col]
    if not math.isfinite(L):
        return "L undefined"
    text = f"L = {L:.4f}" + (" (exact)" if exact else f" ± {se:.4f} (estimated)")
    if mode == "parameter_bifurcation":
        d = payload[3][row, col]
        text = (f"μ_bif density = {d:.3g} · " if math.isfinite(d) else "") + text
    return text
