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
