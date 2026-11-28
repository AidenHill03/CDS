"""app/detection.py -- the app side of the engine's finders (cdx/detection.hpp).

  FoundPoint      one centre / bifurcation point / root / Misiurewicz point,
                  with how it was obtained (its `certainty` text)
  FoundStore      the found points, per family (keyed by the map's formula),
                  until "Clear found"; saved with the session
  PreimageState   the pre-images currently shown on the dynamical plane

No Qt here (Session imports this); the job that runs a finder off the UI
thread is app.sandbox.FinderTask. Drawing goes through the overlay registry (app.sandbox.OVERLAY_LAYERS): the
layers there read Session.found / Session.preimages through the providers
at the bottom of this module.

Every result is checked before it is kept: a finder that did not converge,
or converged to a point already in the list (chordal distance < 1e-10), is
not shown as found -- the caller gets a message instead.
"""

from __future__ import annotations

import cmath
import dataclasses
import math

import cdx

DUPLICATE_CHORDAL = 1e-10
PREIMAGE_DEPTH_DEFAULT = 2
PREIMAGE_DEPTH_MAX = 6
PREIMAGE_MAX_POINTS = 4096
# The bond points "Mark all to q <= 6" finds: every p/q in lowest terms.
MARK_ALL_MAX_Q = 6
# The Bifurcation menu's first entries (the rest are under "More…").
BIFURCATION_DEFAULT_ANGLES = [(1, 2), (1, 3), (2, 3), (1, 4), (2, 5)]


def chordal(z: complex, w: complex) -> float:
    zi, wi = not cmath.isfinite(z), not cmath.isfinite(w)
    if zi and wi:
        return 0.0
    if zi:
        return 2.0 / math.sqrt(1.0 + abs(w) ** 2)
    if wi:
        return 2.0 / math.sqrt(1.0 + abs(z) ** 2)
    return 2.0 * abs(z - w) / math.sqrt((1.0 + abs(z) ** 2) * (1.0 + abs(w) ** 2))


def all_angles(max_q: int = MARK_ALL_MAX_Q) -> list[tuple[int, int]]:
    return [(p, q) for q in range(2, max_q + 1) for p in range(1, q) if math.gcd(p, q) == 1]


def format_value(z: complex, digits: int = 4) -> str:
    """'−0.1226 + 0.7449i' (real minus signs), the readout style."""
    if not cmath.isfinite(z):
        return "∞"
    re_part = f"{z.real:.{digits}f}".replace("-", "−")
    sign = "−" if z.imag < 0 else "+"
    return f"{re_part} {sign} {abs(z.imag):.{digits}f}i"


@dataclasses.dataclass
class FoundPoint:
    kind: str                  # "centre" | "bifurcation" | "root" | "misiurewicz"
    a: complex
    period: int = 0
    preperiod: int = 0
    p: int = 0
    q: int = 1
    critical_index: int = 0
    multiplier: complex = 0j
    certainty: str = ""
    z: complex = 0j

    @classmethod
    def from_result(cls, r) -> "FoundPoint":
        return cls(kind=r.kind, a=complex(r.a), period=r.period, preperiod=r.preperiod, p=r.p,
                   q=r.q, critical_index=r.critical_index, multiplier=complex(r.multiplier),
                   certainty=r.certainty, z=complex(r.z))

    # ---- display ------------------------------------------------------------------
    def label(self) -> str:
        """'Centre, period 3', 'Bifurcation 1/3', 'Root, period 3', 'Misiurewicz (2,2)'."""
        if self.kind == "centre":
            return f"Centre, period {self.period}"
        if self.kind == "bifurcation":
            return f"Bifurcation {self.p}/{self.q}"
        if self.kind == "root":
            return f"Root, period {self.period}"
        return f"Misiurewicz ({self.preperiod},{self.period})"

    def short_label(self) -> str:
        """The label painted beside the point on the plane."""
        if self.kind == "centre":
            return f"centre · {self.period}"
        if self.kind == "bifurcation":
            return f"{self.p}/{self.q}"
        if self.kind == "root":
            return "root"
        return f"M({self.preperiod},{self.period})"

    def color_token(self) -> str:
        return {"centre": "amber", "bifurcation": "teal", "root": "teal"}.get(self.kind, "text")

    def tooltip(self) -> str:
        lines = [f"{self.label()} on critical point #{self.critical_index}",
                 f"a = {self.a.real!r} + {self.a.imag!r}i", self.certainty]
        if self.kind == "misiurewicz":
            lines.append(f"pre-period {self.preperiod} counted from the critical point itself; "
                         f"lands on a repelling {self.period}-cycle, |λ| = {abs(self.multiplier):.4g}")
        elif self.kind in ("bifurcation", "root"):
            lines.append(f"multiplier of the {self.period}-cycle: {self.multiplier:.6g}")
        return "\n".join(lines)

    # ---- persistence ------------------------------------------------------------------
    def to_dict(self) -> dict:
        return {"kind": self.kind, "a": [self.a.real, self.a.imag], "period": self.period,
                "preperiod": self.preperiod, "p": self.p, "q": self.q,
                "critical_index": self.critical_index,
                "multiplier": [self.multiplier.real, self.multiplier.imag],
                "certainty": self.certainty, "z": [self.z.real, self.z.imag]}

    @classmethod
    def from_dict(cls, d: dict) -> "FoundPoint":
        kind = d["kind"]
        if kind not in ("centre", "bifurcation", "root", "misiurewicz"):
            raise ValueError(f"unknown found-point kind {kind!r}")
        return cls(kind=kind, a=complex(*d["a"]), period=int(d.get("period", 0)),
                   preperiod=int(d.get("preperiod", 0)), p=int(d.get("p", 0)), q=int(d.get("q", 1)),
                   critical_index=int(d.get("critical_index", 0)),
                   multiplier=complex(*d.get("multiplier", [0.0, 0.0])),
                   certainty=str(d.get("certainty", "")), z=complex(*d.get("z", [0.0, 0.0])))


class FoundStore:
    """Found points per family, keyed by the family's formula."""

    def __init__(self) -> None:
        self._by_family: dict[str, list[FoundPoint]] = {}

    @staticmethod
    def family_key(rational_map: cdx.RationalMap) -> str:
        return rational_map.to_formula()

    def points(self, family: str) -> list[FoundPoint]:
        return list(self._by_family.get(family, []))

    def add(self, family: str, point: FoundPoint) -> FoundPoint | None:
        """Adds `point` unless one already in the list is within
        DUPLICATE_CHORDAL of it; returns the existing duplicate (and adds
        nothing) in that case, else None."""
        for existing in self._by_family.get(family, []):
            if chordal(existing.a, point.a) < DUPLICATE_CHORDAL:
                return existing
        self._by_family.setdefault(family, []).append(point)
        return None

    def clear(self, family: str) -> None:
        self._by_family.pop(family, None)

    def last_centre(self, family: str) -> FoundPoint | None:
        return next((p for p in reversed(self._by_family.get(family, [])) if p.kind == "centre"), None)

    def to_dict(self) -> dict:
        return {fam: [p.to_dict() for p in pts] for fam, pts in self._by_family.items() if pts}

    @classmethod
    def from_dict(cls, data) -> "FoundStore":
        store = cls()
        if not isinstance(data, dict):
            raise ValueError("found points must be an object keyed by family")
        for fam, pts in data.items():
            store._by_family[str(fam)] = [FoundPoint.from_dict(p) for p in pts]
        return store


@dataclasses.dataclass
class PreimageState:
    """The pre-images shown on the dynamical plane: of `source`, at
    parameter `param` of the family `family`, `depth` levels deep."""
    family: str
    param: complex
    source: complex
    depth: int
    levels: list[list[complex]]
    capped: bool = False

    def total(self) -> int:
        return sum(len(lvl) for lvl in self.levels)


# ---- overlay providers (see app.sandbox.OVERLAY_LAYERS) --------------------------------------
# A styled point: (point, rgba, style, radius, label). Styles: "ring" (an
# outline only), "dot" (filled, no outline), "circle"/"square"/"diamond"
# (filled with the black outline every marker has).
def preimage_points(session, violet: tuple[int, int, int, int]):
    state = getattr(session, "preimages", None)
    if state is None or state.family != FoundStore.family_key(session.map) or state.param != session.param:
        return []
    out = []
    for depth, level in enumerate(state.levels, start=1):
        if depth == 1:
            out.extend((z, violet, "ring", 5.0, "") for z in level)
        else:
            alpha = max(70, int(violet[3] * (0.85 ** (depth - 1))))
            radius = max(1.6, 3.4 - 0.4 * (depth - 2))
            out.extend((z, (*violet[:3], alpha), "dot", radius, "") for z in level)
    return out


def found_points(session, kinds: tuple[str, ...], color, style: str, radius: float):
    family = FoundStore.family_key(session.map)
    return [(p.a, color, style, radius, p.short_label())
            for p in session.found.points(family) if p.kind in kinds]


def boundary_points(session):
    state = getattr(session, "component_boundary", None)
    if not state or state[0] != FoundStore.family_key(session.map):
        return []
    return list(state[1])
