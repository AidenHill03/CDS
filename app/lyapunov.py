"""app/lyapunov.py -- the orbit Lyapunov exponent chi for the readouts.

chi_N(z0) is cdx.lyapunov_orbit: the mean of log f#(z_k) (spherical metric,
the default) or log|f'(z_k)| (Euclidean) over k = B .. N-1. See
cdx/lyapunov.hpp for the charts and the clamping.

When the orbit's end z_N sits on an attracting cycle the engine discovered
(cdx.dynamical_facts -- the same discovery and chordal tolerance as the
orbit strip's classification), the value reported is the exact
(1/p) log|lambda| instead, marked "exact (cycle)". The multiplier is a
conjugacy invariant, so this is the same in both metrics -- except for a
cycle through infinity under the Euclidean metric, where log|f'| is not
the chart-free quantity; the finite-time value is kept there.

Pure Python, no Qt.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cdx

METRICS = ("spherical", "euclidean")

SPHERICAL_TOOLTIP = (
    "Lyapunov exponent χ: the average of log f#(zₖ) along the orbit, with the "
    "spherical derivative f#. Under the spherical metric an orbit tending to a "
    "superattracting point (∞ for a polynomial) has χ = −∞: that is correct, not "
    "a failure. Switch the metric to Euclidean (Rendering ▸ Lyapunov) for "
    "log|f′|, which is positive in the escaping region.")
EUCLIDEAN_TOOLTIP = (
    "Lyapunov exponent χ: the average of log|f′(zₖ)| along the orbit (Euclidean "
    "metric). An orbit that reaches ∞ or a pole stops there; the average is over "
    "the steps before it.")


def chi_tooltip(metric: str) -> str:
    return EUCLIDEAN_TOOLTIP if metric == "euclidean" else SPHERICAL_TOOLTIP


def chi_note(metric: str) -> str:
    """One line for under the Info chip (chi_tooltip is the full text)."""
    if metric == "euclidean":
        return "Euclidean metric: log|f′|; an orbit stops at ∞ or a pole."
    return "Spherical metric: −∞ on a superattracting basin (∞ for a polynomial) is correct."


@dataclass(frozen=True)
class Chi:
    """value: -inf when superattracting, NaN when undefined.
    kind: "exact" (an attracting cycle's (1/p) log|lambda|), "finite" (the
    finite-time average), "superattracting", or "undefined"."""
    value: float
    kind: str
    n: int
    period: int | None = None
    escaped: bool = False

    def text(self) -> str:
        if self.kind == "superattracting":
            return "Lyapunov χ = −∞ (superattracting)"
        if self.kind == "undefined" or not math.isfinite(self.value):
            return "Lyapunov χ undefined"
        v = format_chi(self.value)
        if self.kind == "exact":
            return f"Lyapunov χ = {v} · exact (cycle)"
        return f"Lyapunov χ = {v} · finite-time, N = {self.n}" + (" (escaped)" if self.escaped else "")


def format_chi(x: float) -> str:
    if x == -math.inf:
        return "−∞"
    return f"{x:.4f}".replace("-", "−")


def _cycle_through_infinity(cycle) -> bool:
    return any(not (math.isfinite(p.real) and math.isfinite(p.imag)) for p in cycle.points)


def orbit_chi(rational_map: cdx.RationalMap, a: complex, z0: complex, burn_in: int, n: int,
              metric: str, attracting_cycles=(), tol: float = 1e-6) -> Chi:
    """chi for z0's orbit; exact when the orbit ends on one of
    `attracting_cycles` (cdx.dynamical_facts(map, a).attracting_cycles)."""
    r = cdx.lyapunov_orbit(rational_map, a, z0, burn_in, n, metric)
    if r.nan:
        return Chi(math.nan, "undefined", n)
    if r.superattracting:
        return Chi(-math.inf, "superattracting", n)
    end = r.last
    for cycle in attracting_cycles:
        if metric == "euclidean" and _cycle_through_infinity(cycle):
            continue
        if any(cdx.chordal_distance(end, p) < tol for p in cycle.points):
            lam = abs(cycle.multiplier)
            if lam == 0.0:
                return Chi(-math.inf, "superattracting", n, cycle.period)
            return Chi(math.log(lam) / cycle.period, "exact", n, cycle.period)
    if not math.isfinite(r.value):
        return Chi(r.value, "undefined", n)
    return Chi(r.value, "finite", n, escaped=r.escaped)


def critical_chi(rational_map: cdx.RationalMap, a: complex, burn_in: int, n: int, metric: str,
                 tol: float = 1e-6, facts=None) -> tuple[Chi, int] | None:
    """The largest chi over the free critical orbits at a (the parameter
    plane's readout), with the index of the critical point it came from;
    None when the map has no free critical point there."""
    try:
        crits = list(rational_map.free_critical_points(a))
    except Exception:   # a degenerate map at this a
        return None
    if not crits:
        return None
    if facts is None:
        facts = cdx.dynamical_facts(rational_map, a)
    best: tuple[Chi, int] | None = None
    for i, c in enumerate(crits):
        chi = orbit_chi(rational_map, a, c, burn_in, n, metric, facts.attracting_cycles, tol)
        key = chi.value if not math.isnan(chi.value) else -math.inf
        if best is None or key > (best[0].value if not math.isnan(best[0].value) else -math.inf):
            best = (chi, i)
    return best
