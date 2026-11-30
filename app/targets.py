"""app/targets.py -- the Targets ("fate") render mode's settings, presets and
colouring.

Targets iterates a seed and colours each pixel by WHICH of an ordered list of
targets the orbit reaches (cdx.Renderer.render_parameter_targets /
render_julia_targets). In the parameter plane the seed is an expression in a
(or a free critical point / critical value, by critical_index); in the
dynamical plane it is the pixel z.

The settings split in two, and the split is what keeps recolouring free:
  * COMPUTE: seed, the targets' values and match rules, the tolerance (plus
    max_iter, which lives in RenderSettings). TargetsConfig.compute_key()
    is part of the render-cache key; changing any of it re-renders.
  * DISPLAY: colours, labels, other/undecided colours, shading. Applied by
    color_targets at paint time to the cached label image, never a render.

With both "other" and "undecided" black and flat shading, the legacy preset
(0 -> 1 white, infinity blue, else black) reproduces the old picture exactly;
keeping the two separate is what makes "neither" honest when you want it to
be.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field

import numpy as np

import cdx
from app.color import scale_log1p

MATCH_CHOICES = ("converges", "lands")
MATCH_LABELS = {"converges": "converges to", "lands": "lands on"}
MATCH_TOOLTIPS = {
    "converges": "The orbit settles onto an attracting cycle with a point within tolerance of "
                 "the target (∞: the orbit escapes). A target that is not attracting at this a "
                 "cannot match this way.",
    "lands": "Some iterate z_n (1 ≤ n ≤ max_iter) comes within tolerance of the target, "
             "attracting or not. In floating point this only shows the measure-zero landing "
             "set plus a tolerance halo -- use it with the Misiurewicz finder.",
}
SEED_KINDS = ("expression", "critical_point", "critical_value")
SHADING_CHOICES = ("flat", "speed")
SHADING_LABELS = {"flat": "flat", "speed": "by speed"}
DEFAULT_TOLERANCE = 1e-8
INFINITY_SPELLINGS = ("inf", "infinity", "∞", "+inf")

def rgb_hex(r: int, g: int, b: int) -> str:
    """The stored form of a target colour (#rrggbb). Image colours, like
    app.color's palettes, are data written as RGB, not UI theme colours."""
    return f"#{r:02x}{g:02x}{b:02x}"


BLACK = rgb_hex(0, 0, 0)
WHITE = rgb_hex(255, 255, 255)
LEGACY_BLUE = rgb_hex(47, 111, 224)
# Distinct colours for rows a preset fills in.
ROW_PALETTE = tuple(rgb_hex(*c) for c in (
    (242, 242, 242), (47, 111, 224), (224, 112, 47), (63, 174, 90), (192, 69, 155),
    (227, 194, 58), (47, 181, 192), (138, 92, 214), (181, 82, 58), (127, 156, 46)))


def is_infinity(value: str) -> bool:
    return value.strip().lower() in INFINITY_SPELLINGS


@dataclass
class TargetRow:
    value: str = "0"            # an expression in a, or ∞ / inf
    color: str = WHITE         # rrggbb, see rgb_hex
    label: str = ""
    match: str = "converges"    # "converges" | "lands"
    # Set by the Attractors preset when the value it filled in moves with a.
    warning: str = ""

    def display_label(self) -> str:
        if self.label:
            return self.label
        return "→ ∞" if is_infinity(self.value) else f"→ {self.value.strip()}"

    def to_dict(self) -> dict:
        d = {"value": self.value, "color": self.color, "label": self.label, "match": self.match}
        if self.warning:
            d["warning"] = self.warning
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "TargetRow":
        row = cls(value=str(d["value"]), color=str(d.get("color", WHITE)),
                  label=str(d.get("label", "")), match=str(d.get("match", "converges")),
                  warning=str(d.get("warning", "")))
        if row.match not in MATCH_CHOICES:
            raise ValueError(f"unknown match {row.match!r}")
        _check_color(row.color)
        return row


@dataclass
class TargetsConfig:
    seed: str = "0"
    seed_kind: str = "expression"   # see SEED_KINDS
    seed_index: int = 0             # critical_index, for the two critical kinds
    rows: list[TargetRow] = field(default_factory=list)
    other_color: str = BLACK
    undecided_color: str = BLACK
    shading: str = "flat"
    tolerance: float = DEFAULT_TOLERANCE

    # ---- compute vs display ----------------------------------------------------
    def compute_key(self, plane: str) -> tuple:
        """What changes the label image (the render-cache key's share). The
        seed is a parameter-plane-only setting."""
        targets = tuple((r.value.strip(), r.match) for r in self.rows)
        seed = (self.seed_kind, self.seed.strip() if self.seed_kind == "expression" else self.seed_index)
        return (seed if plane == "parameter" else None, targets, float(self.tolerance))

    def engine_targets(self) -> list[tuple[str, str]]:
        return [("inf" if is_infinity(r.value) else r.value.strip(), r.match) for r in self.rows]

    def copy(self) -> "TargetsConfig":
        return copy.deepcopy(self)

    # ---- validation ------------------------------------------------------------
    def errors(self) -> dict[str, str]:
        """Field -> message for everything the engine would reject: "seed",
        "row<i>" (0-based), "tolerance"."""
        out: dict[str, str] = {}
        if self.seed_kind not in SEED_KINDS:
            out["seed"] = f"unknown seed kind {self.seed_kind!r}"
        elif self.seed_kind == "expression":
            msg = expression_error(self.seed)
            if msg:
                out["seed"] = msg
        elif not 0 <= self.seed_index <= 63:
            out["seed"] = "critical index must be 0-63"
        for i, r in enumerate(self.rows):
            if not is_infinity(r.value):
                msg = expression_error(r.value)
                if msg:
                    out[f"row{i}"] = msg
        if not (self.tolerance > 0.0 and self.tolerance < 1.0 and math.isfinite(self.tolerance)):
            out["tolerance"] = "tolerance must be in (0, 1)"
        return out

    # ---- persistence -----------------------------------------------------------
    def to_dict(self) -> dict:
        return {"seed": self.seed, "seed_kind": self.seed_kind, "seed_index": self.seed_index,
                "rows": [r.to_dict() for r in self.rows], "other_color": self.other_color,
                "undecided_color": self.undecided_color, "shading": self.shading,
                "tolerance": self.tolerance}

    @classmethod
    def from_dict(cls, d: dict) -> "TargetsConfig":
        if not isinstance(d, dict):
            raise ValueError("targets settings must be an object")
        cfg = cls(seed=str(d.get("seed", "0")), seed_kind=str(d.get("seed_kind", "expression")),
                  seed_index=int(d.get("seed_index", 0)),
                  rows=[TargetRow.from_dict(r) for r in d.get("rows", [])],
                  other_color=str(d.get("other_color", BLACK)),
                  undecided_color=str(d.get("undecided_color", BLACK)),
                  shading=str(d.get("shading", "flat")),
                  tolerance=float(d.get("tolerance", DEFAULT_TOLERANCE)))
        if cfg.shading not in SHADING_CHOICES:
            raise ValueError(f"unknown shading {cfg.shading!r}")
        _check_color(cfg.other_color)
        _check_color(cfg.undecided_color)
        errors = cfg.errors()
        if errors:
            raise ValueError("; ".join(f"{k}: {v}" for k, v in errors.items()))
        return cfg

    def seed_text(self) -> str:
        if self.seed_kind == "critical_point":
            return f"free critical point #{self.seed_index}"
        if self.seed_kind == "critical_value":
            return f"critical value #{self.seed_index}"
        return self.seed.strip()


def _check_color(c: str) -> None:
    if not (isinstance(c, str) and len(c) == 7 and c[0] == "#"):
        raise ValueError(f"colour must be rrggbb with a leading hash, got {c!r}")
    int(c[1:], 16)


def expression_error(source: str) -> str:
    """'' if `source` compiles as an expression in a, else why not. `z` is
    refused: a target or seed is a point, not a function of the orbit."""
    if not source.strip():
        return "empty"
    e = cdx.Expr()
    try:
        e.compile(source)
    except ValueError as exc:
        return str(exc)
    if not e.valid:
        return "does not parse"
    # z is bound to 0 by the engine; a formula using it is almost surely a mistake.
    try:
        if e(complex(0.3, 0.7), 0.1) != e(0.0, 0.1):
            return "uses z -- a target is an expression in a only"
    except (ValueError, ZeroDivisionError):
        pass
    return ""


def hex_to_rgb(c: str) -> tuple[int, int, int]:
    return int(c[1:3], 16), int(c[3:5], 16), int(c[5:7], 16)


# ---- presets ----------------------------------------------------------------------
def legacy_preset() -> TargetsConfig:
    """0 -> 1 white, 0 -> infinity blue, else black, flat."""
    return TargetsConfig(seed="0", rows=[TargetRow("1", WHITE, "→ 1"),
                                         TargetRow("∞", LEGACY_BLUE, "→ ∞")])


def _format_point(z: complex) -> str:
    def num(x: float) -> str:
        s = f"{x:.12g}"
        return s
    if math.isinf(z.real) or math.isinf(z.imag):
        return "∞"
    re_, im_ = z.real, z.imag
    if abs(im_) < 1e-13 * max(1.0, abs(re_)):
        return num(re_)
    if abs(re_) < 1e-13 * max(1.0, abs(im_)):
        return f"{num(im_)}*i"
    sign = "+" if im_ >= 0 else "-"
    return f"({num(re_)}{sign}{num(abs(im_))}*i)"


def attractors_preset(rational_map: cdx.RationalMap, a: complex,
                      base: TargetsConfig | None = None) -> TargetsConfig:
    """One row per attracting cycle at THIS a (its first point), distinct
    colours. The values are constants -- they say what attracts here. A row
    whose point moves with a (recomputed at a + 1e-3) is flagged: enter it as
    an expression instead."""
    cfg = (base or TargetsConfig()).copy()
    here = cdx.complete_attractors(rational_map, a)
    try:
        nearby = cdx.complete_attractors(rational_map, a + 1e-3)
    except Exception:   # a degenerate map nearby: no movement check
        nearby = []
    near_pts = [p for c in nearby for p in c.points]
    rows: list[TargetRow] = []
    for i, cyc in enumerate(here):
        if not cyc.points:
            continue
        z = cyc.points[0]
        value = _format_point(z)
        period = len(cyc.points)
        label = ("→ ∞" if value == "∞" else
                 f"→ {value}" if period == 1 else f"→ {period}-cycle ∋ {value}")
        moves = bool(near_pts) and value != "∞" and min(
            (_chordal(z, w) for w in near_pts), default=0.0) > 1e-9
        rows.append(TargetRow(value, ROW_PALETTE[i % len(ROW_PALETTE)], label, "converges",
                              "moves with a — enter it as an expression instead" if moves else ""))
    cfg.rows = rows
    return cfg


def _chordal(z: complex, w: complex) -> float:
    zi = math.isinf(z.real) or math.isinf(z.imag)
    wi = math.isinf(w.real) or math.isinf(w.imag)
    if zi and wi:
        return 0.0
    if zi:
        return 2.0 / math.sqrt(1.0 + abs(w) ** 2)
    if wi:
        return 2.0 / math.sqrt(1.0 + abs(z) ** 2)
    return 2.0 * abs(z - w) / math.sqrt((1.0 + abs(z) ** 2) * (1.0 + abs(w) ** 2))


# Built-in families' own presets (saved families keep theirs in the family
# sidecar, app.family_views.stored_targets_preset).
def _newton3() -> TargetsConfig:
    return TargetsConfig(seed="0", rows=[
        TargetRow("1", ROW_PALETTE[2], "→ 1"),
        TargetRow("-0.5+0.866025403784439*i", ROW_PALETTE[3], "→ e^(2πi/3)"),
        TargetRow("-0.5-0.866025403784439*i", ROW_PALETTE[1], "→ e^(-2πi/3)"),
    ])


BUILTIN_FAMILY_PRESETS = {"newton3": _newton3}


def family_preset(name: str) -> TargetsConfig | None:
    if name in BUILTIN_FAMILY_PRESETS:
        return BUILTIN_FAMILY_PRESETS[name]()
    from app.family_views import stored_targets_preset
    return stored_targets_preset(name)


# ---- payload and colouring --------------------------------------------------------
class TargetsPayload(np.ndarray):
    """The stacked (labels, smooth, period) render result, carrying the
    render's conflict count (pixels where two rows matched) as an attribute
    so it travels through the render cache with the image."""
    conflicts: int = 0

    def __array_finalize__(self, obj):
        self.conflicts = getattr(obj, "conflicts", 0)


def make_payload(labels, smooth, period, conflicts: int) -> TargetsPayload:
    out = np.stack([labels, smooth, period]).view(TargetsPayload)
    out.conflicts = int(conflicts)
    return out


def color_targets(labels: np.ndarray, smooth: np.ndarray, config: TargetsConfig,
                  max_iter: int) -> np.ndarray:
    """RGB (uint8) for a label image (see cdx's TargetsResult: row index,
    -1 other attractor, -2 undecided). Shading "speed" darkens each target's
    colour by its smooth iteration count (the basin shading's curve: fast is
    bright, never below 15 %); other/undecided stay flat."""
    labels = np.asarray(labels)
    rgb = np.empty(labels.shape + (3,), dtype=float)
    rgb[...] = hex_to_rgb(config.undecided_color)
    rgb[labels == -1] = hex_to_rgb(config.other_color)
    matched = labels >= 0
    for i, row in enumerate(config.rows):
        rgb[labels == i] = hex_to_rgb(row.color)
    # A label past the table (a stale image during an edit) reads as undecided.
    if config.shading == "speed" and np.any(matched):
        t = scale_log1p(np.asarray(smooth), max_iter)
        brightness = 0.15 + 0.85 * (1.0 - t)
        rgb[matched] *= brightness[matched][:, None]
    return rgb.round().clip(0, 255).astype(np.uint8)


def describe_pixel(label: float, period: float, config: TargetsConfig) -> str:
    """The fate readout for one pixel: "→ 1", "→ ∞", "other: 2-cycle",
    "undecided"."""
    k = int(label)
    if k >= 0:
        return config.rows[k].display_label() if k < len(config.rows) else f"target {k + 1}"
    if k == -1:
        p = int(period)
        return f"other: {p}-cycle" if p > 1 else "other: fixed point" if p == 1 else "other"
    return "undecided"
