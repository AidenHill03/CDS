"""app/forms.py -- the three forms of a rational map, for display and building.

    Expression         what the f(z) field holds (the typed text)
    Factored           k · ∏ (z − ζᵢ)^mᵢ / ∏ (z − πⱼ)^nⱼ
    Partial fractions  P(z) + Σⱼ Σₛ r_{j,s} / (z − πⱼ)^s   (Mittag-Leffler)

Qt-free. The numbers come from the engine (cdx.factored_form /
cdx.partial_fractions, cdx/forms.hpp), always AT ONE PARAMETER VALUE: a
family's zeros, poles and residues move with a, so a computed form is
labelled "at a = …" wherever it is shown.

BUILT FORMS STAY SYMBOLIC. A map made with "From zeros & poles…" or "From
poles & residues…" carries the user's own table as a FormSpec (JSON in
RationalMap.authored_form). Its entries may be expressions in a ("a",
"2a+1"); shown in the form it was built in, the map is displayed from that
spec -- symbolically, exactly as entered -- not re-derived as numbers. The
OTHER form is computed at the current a and says so.

The map itself is always built from expression text (FormSpec.expression())
through cdx.RationalMap.from_expression: the term builders (add_poly /
add_pole) cannot hold a zero, a principal part with more than its top
term at one pole, or a location other than exactly a.

DISPLAY. At most MAX_SHOWN factors (per numerator / denominator) or terms,
then "… (+n more)"; numbers to 6 significant figures. form_display returns
the truncated AST for the view, the untruncated text for its tooltip, and
a caption listing every value at full precision.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field

import cdx
from app.mathdisplay import Bin, Note, Paren, parse_display

FORMS = ("expression", "factored", "partial")
FORM_LABELS = {"expression": "Expression", "factored": "Factored", "partial": "Partial fractions"}
MAX_SHOWN = 6
SIG = 6
MAX_ORDER = 12          # builders: highest multiplicity / pole order offered
MINUS = "−"


class FormError(ValueError):
    pass


# =================================================================================================
# Numbers
# =================================================================================================
def snap(z: complex, rel: float = 1e-12) -> complex:
    """Rounds away parts that are rounding noise relative to |z|."""
    z = complex(z)
    s = max(1.0, abs(z)) * rel
    re_, im_ = z.real, z.imag
    if abs(re_) < s:
        re_ = 0.0
    if abs(im_) < s:
        im_ = 0.0
    return complex(re_ + 0.0, im_ + 0.0)


def _real_text(x: float, sig: int) -> str:
    t = f"{x:.{sig}g}"
    if "e" in t:
        mant, exp = t.split("e")
        t = f"{mant}e{int(exp)}"
    return t


def number_text(z: complex, sig: int = SIG) -> str:
    """z in the parser's grammar, `sig` significant figures: "1.5", "-2i",
    "0.3-1.2i", "1e-7". Rounding noise is dropped first."""
    z = snap(z)
    re_, im_ = z.real, z.imag
    if im_ == 0.0:
        return _real_text(re_, sig)

    def imag(v: float) -> str:
        t = _real_text(abs(v), sig)
        body = "i" if t == "1" else (f"{t}*i" if "e" in t else f"{t}i")
        return body

    if re_ == 0.0:
        return ("-" if im_ < 0 else "") + imag(im_)
    return f"{_real_text(re_, sig)}{'-' if im_ < 0 else '+'}{imag(im_)}"


def full_text(z: complex) -> str:
    """Every digit (17 significant figures), for the tooltip."""
    return number_text(z, 17).replace("-", MINUS).replace("*i", "i")


def _is_compound(t: str) -> bool:
    """Does `t` need brackets as a factor or a numerator: anything with a
    binary + or - (not just a leading sign)."""
    return bool(re.search(r"(?<=[^eE(])[+-]", t.strip())) or "/" in t


# =================================================================================================
# Text of factors and terms (parser grammar)
# =================================================================================================
def _negate_text(t: str) -> str | None:
    """The text of -t when that is simple to write (a number or a name),
    else None."""
    t = t.strip()
    if t.startswith("-") and not _is_compound(t[1:]) and t[1:]:
        return t[1:]
    if not _is_compound(t) and not t.startswith("-"):
        return "-" + t
    return None


def _linear(loc: str) -> str:
    """'z - loc' written the way a person would: z, z - 1, z + 2, z - a,
    z + a, z - 1.5 + 0.3i, z - (2a + 1)."""
    loc = loc.strip()
    if loc in ("0", "0.0", "-0"):
        return "z"
    neg = _negate_text(loc)
    if neg is not None:
        return f"z+{loc[1:]}" if loc.startswith("-") else f"z-{loc}"
    # A complex number "re±imi" (from number_text): distribute the sign.
    m = re.fullmatch(r"(-?[0-9.eE]+(?:e-?\d+)?)([+-])([0-9.eE]+(?:e-?\d+)?\*?i|i)", loc)
    if m:
        re_part, sign, im_part = m.groups()
        first = f"z+{re_part[1:]}" if re_part.startswith("-") else f"z-{re_part}"
        return first + ("+" if sign == "-" else "-") + im_part
    return f"z-({loc})"


def factor_text(loc: str, power: int) -> str:
    lin = _linear(loc)
    if lin == "z":
        return "z" if power == 1 else f"z^{power}"
    return f"({lin})" if power == 1 else f"({lin})^{power}"


def _coef_times(coef: str, rest: str) -> str | None:
    """coef·rest as a signed term: ("+", body) style text with the sign
    separated, or None when coef is zero."""
    c = coef.strip()
    if _is_zero_text(c):
        return None
    if rest == "":
        return c if not _is_compound(c) else f"({c})"
    if c in ("1", "1.0"):
        return rest
    if c in ("-1", "-1.0"):
        return f"-1*{rest}"
    if _is_compound(c):
        return f"({c})*{rest}"
    return f"{c}*{rest}"


def _is_zero_text(t: str) -> bool:
    try:
        return complex(t.replace("i", "j")) == 0
    except ValueError:
        return False


def _join_terms(terms: list[str]) -> str:
    """Sum of term texts; a term starting with '-' (and simple after it) is
    written as a subtraction."""
    out = ""
    for t in terms:
        if not out:
            out = t
        elif t.startswith("-") and not t.startswith("-1*"):
            out += f" - {t[1:]}"
        else:
            out += f" + {t}"
    return out or "0"


def _poly_term(coef: str, k: int) -> str | None:
    zk = "" if k == 0 else ("z" if k == 1 else f"z^{k}")
    return _coef_times(coef, zk)


def _principal_term(res: str, loc: str, s: int) -> str | None:
    r = res.strip()
    if _is_zero_text(r):
        return None
    den = factor_text(loc, s)
    num = f"({r})" if _is_compound(r) else r
    return f"{num}/{den}"


# =================================================================================================
# Specs: what the builders hold, and what a built map remembers
# =================================================================================================
def entry_value(text: str, a: complex) -> complex:
    """The value of one table entry (a number or an expression in a)."""
    P, Q = cdx.parse_rational_coefficients(f"({text})", {"a": complex(a)})
    return (P[0] if P else 0j) / Q[0]


def check_entry(text: str, what: str) -> None:
    """Raises FormError unless `text` is a number or an expression in a."""
    t = text.strip()
    if not t:
        raise FormError(f"{what} is empty")
    try:
        info = cdx.parse_rational_info(f"({t})")
    except ValueError as e:
        raise FormError(f"{what}: {str(e).rsplit(' (at character', 1)[0]}") from None
    others = [p for p in info["parameters"] if p != "a"]
    if others:
        raise FormError(f"{what}: only a may appear (found {', '.join(others)})")
    if info["degree_p"] > 0 or info["degree_q"] > 0:
        raise FormError(f"{what} must not contain z")


@dataclass
class FactoredSpec:
    k: str = "1"
    zeros: list[tuple[str, int]] = field(default_factory=list)   # (location, multiplicity)
    poles: list[tuple[str, int]] = field(default_factory=list)   # (location, order)
    form: str = "factored"

    def validate(self) -> None:
        check_entry(self.k, "k")
        for i, (loc, m) in enumerate(self.zeros, 1):
            check_entry(loc, f"zero {i}")
            if not 1 <= int(m) <= MAX_ORDER:
                raise FormError(f"zero {i}: multiplicity must be 1–{MAX_ORDER}")
        for j, (loc, n) in enumerate(self.poles, 1):
            check_entry(loc, f"pole {j}")
            if not 1 <= int(n) <= MAX_ORDER:
                raise FormError(f"pole {j}: order must be 1–{MAX_ORDER}")
        if not self.zeros and not self.poles and _is_zero_text(self.k):
            raise FormError("the map is identically zero")

    def numerator_texts(self) -> list[str]:
        return [factor_text(loc, int(m)) for loc, m in self.zeros]

    def denominator_texts(self) -> list[str]:
        return [factor_text(loc, int(n)) for loc, n in self.poles]

    def expression(self) -> str:
        self.validate()
        return _factored_text(self.k, self.numerator_texts(), self.denominator_texts())

    def is_symbolic(self) -> bool:
        return any("a" in t for t in [self.k] + [z for z, _ in self.zeros] + [p for p, _ in self.poles])

    def to_json(self) -> str:
        return json.dumps({"form": "factored", "k": self.k, "zeros": [[l, int(m)] for l, m in self.zeros],
                           "poles": [[l, int(n)] for l, n in self.poles]}, separators=(",", ":"))


@dataclass
class PartialSpec:
    poly: list[str] = field(default_factory=list)                 # c0, c1, ... (ascending)
    poles: list[tuple[str, list[str]]] = field(default_factory=list)   # (location, [r1 .. rn])
    form: str = "partial"

    def validate(self) -> None:
        for k, c in enumerate(self.poly):
            check_entry(c, f"coefficient of z^{k}" if k else "constant term")
        for j, (loc, res) in enumerate(self.poles, 1):
            check_entry(loc, f"pole {j}")
            if not 1 <= len(res) <= MAX_ORDER:
                raise FormError(f"pole {j}: order must be 1–{MAX_ORDER}")
            for s, r in enumerate(res, 1):
                check_entry(r, f"pole {j}: r{s}")
            if _is_zero_text(res[-1]):
                raise FormError(f"pole {j}: r{len(res)} is 0, so the pole is not of order {len(res)}")
        if not self.expression_terms():
            raise FormError("the map is identically zero")

    def expression_terms(self) -> list[str]:
        """Descending powers of z, then the principal parts pole by pole."""
        terms = [t for k in range(len(self.poly) - 1, -1, -1)
                 if (t := _poly_term(self.poly[k], k)) is not None]
        for loc, res in self.poles:
            for s, r in enumerate(res, 1):
                t = _principal_term(r, loc, s)
                if t is not None:
                    terms.append(t)
        return terms

    def expression(self) -> str:
        self.validate()
        return _join_terms(self.expression_terms())

    def is_symbolic(self) -> bool:
        return any("a" in t for t in self.poly + [l for l, _ in self.poles]
                   + [r for _, rs in self.poles for r in rs])

    def to_json(self) -> str:
        return json.dumps({"form": "partial", "poly": list(self.poly),
                           "poles": [[l, list(rs)] for l, rs in self.poles]}, separators=(",", ":"))


def spec_from_json(text: str) -> FactoredSpec | PartialSpec | None:
    """The spec a built map remembers, or None ('' or not ours)."""
    if not text:
        return None
    try:
        d = json.loads(text)
        if d.get("form") == "factored":
            return FactoredSpec(str(d.get("k", "1")), [(str(l), int(m)) for l, m in d.get("zeros", [])],
                                [(str(l), int(n)) for l, n in d.get("poles", [])])
        if d.get("form") == "partial":
            return PartialSpec([str(c) for c in d.get("poly", [])],
                               [(str(l), [str(r) for r in rs]) for l, rs in d.get("poles", [])])
    except (ValueError, TypeError, AttributeError):
        return None
    return None


def build_map(spec: FactoredSpec | PartialSpec, name: str = "built") -> cdx.RationalMap:
    """The map a spec describes, remembering the spec. Raises FormError."""
    text = spec.expression()
    try:
        params = cdx.parse_rational_parameters(text)
        m = cdx.RationalMap.from_expression(text, "a" if params else "", {}, name)
    except ValueError as e:
        raise FormError(str(e)) from None
    m.authored_form = spec.to_json()
    return m


def _factored_text(k: str, num: list[str], den: list[str]) -> str:
    knum = k.strip()
    if num:
        body = "*".join(num)
        if knum in ("1", "1.0"):
            top = body
        elif knum in ("-1", "-1.0"):
            top = f"-1*{body}"
        else:
            top = f"({knum})*{body}" if _is_compound(knum) else f"{knum}*{body}"
    else:
        top = f"({knum})" if _is_compound(knum) and den else knum
    if not den:
        return top
    bottom = den[0] if len(den) == 1 else "(" + "*".join(den) + ")"
    if num and (len(num) > 1 or knum not in ("1", "1.0")):
        top = f"({top})"
    return f"{top}/{bottom}"


# =================================================================================================
# Forms at a: numbers from the engine
# =================================================================================================
def factored_spec_at(F: cdx.FactoredForm) -> FactoredSpec:
    return FactoredSpec(number_text(F.k), [(number_text(r.point), r.multiplicity) for r in F.zeros],
                        [(number_text(r.point), r.multiplicity) for r in F.poles])


def partial_spec_at(P: cdx.PartialFractions) -> PartialSpec:
    poly = [number_text(c) for c in P.poly]
    while poly and _is_zero_text(poly[-1]):
        poly.pop()
    return PartialSpec(poly, [(number_text(p.pole), [number_text(r) for r in p.r]) for p in P.parts])


# =================================================================================================
# Display
# =================================================================================================
@dataclass
class FormDisplay:
    form: str
    node: object | None          # the truncated AST (None: nothing to show)
    key: str                     # the (truncated) text, for the view's caches
    full_source: str             # every factor/term, for the tooltip
    caption: str                 # every value at full precision (tooltip)
    at_a: str = ""               # "at a = 0.3 + 0.1i" when computed at a; "" when exact/symbolic
    note: str = ""               # cancellation, or why the form is unavailable
    symbolic: bool = False       # shown from the user's own spec
    shown: int = 0               # factors/terms shown ...
    total: int = 0               # ... of


def _more(n: int) -> Note:
    return Note(f"… (+{n} more)")


def _product_node(texts: list[str], limit: int):
    shown = texts[:limit]
    node = parse_display("*".join(shown)) if shown else None
    if len(texts) > limit:
        more = _more(len(texts) - limit)
        node = Bin("*", node, more) if node is not None else more
    return node


def _factored_node(spec: FactoredSpec, limit: int):
    num_t, den_t = spec.numerator_texts(), spec.denominator_texts()
    k = spec.k.strip()
    num = _product_node(num_t, limit)
    if k not in ("1", "1.0") or num is None:
        knode = parse_display(f"({k})" if _is_compound(k) else k) if k not in ("-1", "-1.0") else parse_display("-1")
        num = knode if num is None else Bin("*", knode, num)
    if not den_t:
        return num
    den = _product_node(den_t, limit)
    wrap = lambda x: Paren(x) if isinstance(x, Bin) else x   # noqa: E731
    return Bin("/", wrap(num), wrap(den))


def _sum_node(terms: list[str], limit: int):
    shown = terms[:limit]
    node = parse_display(_join_terms(shown))
    if len(terms) > limit:
        node = Bin("+", node, _more(len(terms) - limit))
    return node


def _factored_caption(F: cdx.FactoredForm | None, spec: FactoredSpec) -> str:
    if F is None:
        lines = [f"k = {spec.k}"]
        lines += [f"zero {spec_loc} (×{m})" for spec_loc, m in spec.zeros]
        lines += [f"pole {spec_loc} (order {n})" for spec_loc, n in spec.poles]
        return "\n".join(lines)
    lines = [f"k = {full_text(F.k)}"]
    lines += [f"zero {full_text(r.point)}" + (f"  (×{r.multiplicity})" if r.multiplicity > 1 else "")
              for r in F.zeros]
    lines += [f"pole {full_text(r.point)}" + (f"  (order {r.multiplicity})" if r.multiplicity > 1 else "")
              for r in F.poles]
    return "\n".join(lines)


def _partial_caption(P: cdx.PartialFractions | None, spec: PartialSpec) -> str:
    if P is None:
        lines = []
        if spec.poly:
            lines.append("P(z) coefficients (z⁰ first): " + ", ".join(spec.poly))
        for loc, res in spec.poles:
            lines.append(f"pole {loc}: " + ", ".join(f"r{s} = {r}" for s, r in enumerate(res, 1)))
        return "\n".join(lines)
    lines = []
    poly = [snap(c) for c in P.poly]
    while poly and poly[-1] == 0:
        poly.pop()
    if poly:
        lines.append("P(z) coefficients (z⁰ first): " + ", ".join(full_text(c) for c in poly))
    for part in P.parts:
        lines.append(f"pole {full_text(part.pole)}: "
                     + ", ".join(f"r{s} = {full_text(r)}" for s, r in enumerate(part.r, 1)))
    return "\n".join(lines)


def pretty_number(z: complex, sig: int = SIG) -> str:
    """number_text for people: "0.3 + 0.1i", "−1.5", "2 × 10⁻⁷" is left as 2e−7."""
    t = number_text(z, sig).replace("*i", "i")
    t = re.sub(r"(?<=[0-9i])([+-])(?=[0-9i])", r" \1 ", t)
    return t.replace("-", MINUS)


def _a_text(a: complex) -> str:
    return pretty_number(a)


def spec_display(spec: FactoredSpec | PartialSpec, limit: int = MAX_SHOWN) -> FormDisplay:
    """A spec shown as entered (symbolic in a; no "at a" label). Raises
    FormError when an entry is invalid."""
    spec.validate()
    if spec.form == "factored":
        n = len(spec.zeros) + len(spec.poles)
        shown = min(len(spec.zeros), limit) + min(len(spec.poles), limit)
        key = _factored_text(spec.k, spec.numerator_texts()[:limit], spec.denominator_texts()[:limit])
        return FormDisplay("factored", _factored_node(spec, limit), f"{key}#{n}", spec.expression(),
                           _factored_caption(None, spec), "", "", True, shown, n)
    terms = spec.expression_terms()
    return FormDisplay("partial", _sum_node(terms, limit), f"{_join_terms(terms[:limit])}#{len(terms)}",
                       spec.expression(), _partial_caption(None, spec), "", "", True,
                       min(len(terms), limit), len(terms))


def form_display(rational_map: cdx.RationalMap, a: complex, form: str,
                 limit: int = MAX_SHOWN) -> FormDisplay:
    """What the Equation tab shows for `form` ("factored" / "partial"):
    from the map's own built spec when it was built in that form (exact,
    symbolic in a), else computed at `a`."""
    spec = spec_from_json(rational_map.authored_form)
    if spec is not None and spec.form == form:
        return spec_display(spec, limit)

    a = complex(a)
    F = cdx.factored_form(rational_map, a)
    at_a = f"at a = {_a_text(a)}" if rational_map.has_parameter() else ""
    if F.is_zero():
        return FormDisplay(form, parse_display("0"), "0", "0", "", at_a, "The map is identically 0.")
    note = reduction_note(rational_map, a)   # P and Q shared a factor (reduced in the engine)
    if F.cancelled and not note:
        common = " · ".join(factor_text(number_text(r.point), r.multiplicity) for r in F.cancelled)
        common = common.replace("-", MINUS).replace("*i", "i")
        note = f"N and D share {common}: cancelled, showing the reduced map (degree {F.degree()})."
    if form == "factored":
        fs = factored_spec_at(F)
        n = len(fs.zeros) + len(fs.poles)
        shown = min(len(fs.zeros), limit) + min(len(fs.poles), limit)
        key = _factored_text(fs.k, fs.numerator_texts()[:limit], fs.denominator_texts()[:limit]) + f"#{n}"
        return FormDisplay(form, _factored_node(fs, limit), key,
                           _factored_text(fs.k, fs.numerator_texts(), fs.denominator_texts()),
                           _factored_caption(F, fs), at_a, note, False, shown, n)
    P = cdx.partial_fractions(F)
    ps = partial_spec_at(P)
    terms = ps.expression_terms()
    if not terms:
        terms = ["0"]
    return FormDisplay(form, _sum_node(terms, limit), _join_terms(terms[:limit]) + f"#{len(terms)}",
                       _join_terms(terms), _partial_caption(P, ps), at_a, note, False,
                       min(len(terms), limit), len(terms))


def default_form(rational_map: cdx.RationalMap) -> str:
    """The form a map is shown in when it is loaded: the one it was built in."""
    spec = spec_from_json(rational_map.authored_form)
    return spec.form if spec is not None else "expression"


# =================================================================================================
# Common factors of P and Q (cdx RationalMap.pq_reduction)
# =================================================================================================
_SUPERSCRIPT = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")


def _pretty_math(text: str) -> str:
    """Parser text for people: z^2 → z², spaced + and −, no '*'."""
    text = re.sub(r"\^(\d+)", lambda m: m.group(1).translate(_SUPERSCRIPT), text)
    text = text.replace("*i", "i").replace("*", "·")
    text = re.sub(r"(?<=[0-9a-zA-Z)²³⁴⁵⁶⁷⁸⁹¹⁰])([+-])(?=[0-9a-zA-Z(])", r" \1 ", text)
    return text.replace("-", MINUS)


def _reduced_text(F: cdx.FactoredForm) -> str:
    """The reduced map as k·∏(z−ζ)^m / ∏(z−π)^n, a 1/n constant written as
    a division: (z+1)²/4 rather than 0.25·(z+1)²."""
    fs = factored_spec_at(F)
    k = snap(F.k)
    inv = 1.0 / k if k != 0 else 0
    n = round(inv.real) if isinstance(inv, complex) and inv.imag == 0 else None
    num, den = fs.numerator_texts(), fs.denominator_texts()
    if n is not None and abs(n) >= 2 and abs(inv.real - n) < 1e-12 * abs(n) and num:
        top = "*".join(num)
        if n < 0:
            top, n = f"-{top}" if len(num) == 1 else f"-({top})", -n
        bottom = f"{n}" if not den else f"({n}*{'*'.join(den)})"
        return _pretty_math(f"{top}/{bottom}")
    text = _factored_text(fs.k, num, den)
    if len(num) == 1 and not den and text == num[0] and text.startswith("(") and text.endswith(")") \
            and "^" not in text:
        text = text[1:-1]   # one plain factor: z + 1, not (z + 1)
    return _pretty_math(text)


def reduction_note(rational_map: cdx.RationalMap, a: complex) -> str:
    """'Reduced: common factor (z − 1)² cancels → f = (z + 1)²/4, degree 2'
    when P and Q share a factor (empty otherwise). The formula as typed is
    never changed; this says what the engine analyses instead."""
    red = rational_map.pq_reduction()
    if red.failure:
        return f"Not reduced: {red.failure}."
    if red.kind == "none":
        return ""
    a = complex(a)
    common = rational_map.pq_common_factor(a)
    factor = " · ".join(factor_text(number_text(r.point), r.multiplicity) for r in common)
    F = cdx.factored_form(rational_map, a)
    where = ""
    if red.kind == "moving":
        where = f" (the factor moves with a; at a = {_a_text(a)})"
    elif rational_map.has_parameter():
        where = f" (at a = {_a_text(a)})"
    return (f"Reduced: common factor {_pretty_math(factor) or 'of P and Q'} cancels{where} → "
            f"f = {_reduced_text(F)}, degree {rational_map.degree(a)}")
