"""prescribed.py -- prescribed fixed points (and multipliers) for r = M o F^n o S.

The user gives points p_i, each with an optional multiplier lambda_i, and asks
for r(p_i) = p_i and, when lambda_i is given, r'(p_i) = lambda_i.

LINEAR IN S. The poles p_k of S(z) = c + sum res_k/(z - p_k) stay where the
quadrature put them, so S is linear in (c, res). With u_i = M^-1(p_i) and a
chosen w_i with F^n(w_i) = u_i:

    r(p_i) = p_i         <=>  S(p_i)  = w_i
    r'(p_i) = lambda_i   <=>  S'(p_i) = lambda_i / (scale * (F^n)'(w_i))

-- both linear in the change delta = (dc, dres). Which of the d^n pre-images
w_i is used decides how big the change is, so w_i is pulled back through F
one step at a time, ranking the roots of F(w) = target at each step by their
distance to the corresponding point of the CURRENT forward orbit of S(p_i)
(a beam of the nearest, not just one -- see pull_back): the branch S(p_i) is
already on, as nearly as the constraint allows.

THE CORRECTION is the minimum-norm solution of A delta = b in a weighted norm
that stands for the size of delta S where the certificate needs S accurate:
the image's pixel centres and the trap centres. ||delta S||^2 over those
samples is approximated by its diagonal (weight of res_k = sum over samples
of 1/|z - p_k|^2; of c, the number of samples), so

    delta = W^-1 A^H (A W^-1 A^H)^-1 b,

and the actual sup |delta S| over the samples is measured afterwards and
reported. A system with condition number > 1e10 (two points nearly equal, a
point on top of a pole) is refused, naming the constraints involved.

CERTIFICATION is not assumed to survive: the caller reruns the whole
certificate on the corrected S at the same n (see construction.image_to_basins)
and reports "still certified" or "certificate lost (...)". Never the old one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

COND_LIMIT = 1e10
SAMPLE_LIMIT = 4000


class ConstraintError(ValueError):
    """The prescribed fixed points cannot be imposed (conflict, ill-conditioned)."""


@dataclass
class Constraint:
    p: complex
    lam: complex | None = None


def parse_fixed_points(value) -> list[Constraint]:
    """[(p, lambda or None), ...] or [p, ...] -> Constraints. Raises ValueError."""
    if value is None:
        return []
    out = []
    for item in value:
        if isinstance(item, Constraint):
            out.append(item)
            continue
        if isinstance(item, (tuple, list)):
            if len(item) not in (1, 2):
                raise ValueError(f"fixed point {item!r}: expected (p, lambda or None)")
            p = complex(item[0])
            lam = None if len(item) == 1 or item[1] is None else complex(item[1])
        else:
            p, lam = complex(item), None
        if not (math.isfinite(p.real) and math.isfinite(p.imag)):
            raise ValueError(f"fixed point {item!r}: p must be finite")
        if lam is not None and not (math.isfinite(lam.real) and math.isfinite(lam.imag)):
            raise ValueError(f"fixed point {item!r}: lambda must be finite")
        out.append(Constraint(p, lam))
    return out


# ---- the model map F(u) = u^d / (1 + c u^(d-1)), c = d/(d-1) -----------------------------------
def model(u, d):
    c = d / (d - 1)
    return u ** d / (1 + c * u ** (d - 1))


def model_deriv(u, d):
    """F'(u) = d u^(d-1) (1 + (c-1) u^(d-1)) / (1 + c u^(d-1))^2."""
    c = d / (d - 1)
    v = u ** (d - 1)
    return d * v * (1 + (c - 1) * v) / (1 + c * v) ** 2


def preimages(t, d):
    """The d roots of F(w) = t: w^d - t c w^(d-1) - t = 0."""
    c = d / (d - 1)
    coeffs = np.zeros(d + 1, dtype=complex)
    coeffs[0] = 1
    coeffs[1] = -t * c
    coeffs[-1] = -t
    return np.roots(coeffs)


BEAM = 256


def pull_back(u, s0, d, n, beam: int = BEAM):
    """w with F^n(w) = u on the branch nearest s0 = the current S(p).
    Returns (w, orbit of w: w, F(w), ..., F^(n-1)(w)).

    Pulled back one step at a time; at level k the candidates are ranked by
    their distance to F^k(s0), the corresponding point of s0's forward orbit.
    Keeping only the single nearest at every level (a greedy pull-back) can
    miss: on disk.png it picked |w - S(p)| = 0.032 where 0.0053 exists. So
    the `beam` nearest are kept at each level and the one nearest s0 wins at
    the end -- exact whenever d^n <= beam, never worse than greedy."""
    orbit = [complex(s0)]
    for _ in range(n - 1):
        orbit.append(complex(model(orbit[-1], d)))
    level = np.array([complex(u)])
    for k in range(n - 1, -1, -1):
        cand = np.concatenate([preimages(t, d) for t in level])
        ref = orbit[k] if np.isfinite(orbit[k]) else 0j
        if cand.size > beam:
            cand = cand[np.argsort(np.abs(cand - ref))[:beam]]
        level = cand
    w = complex(level[np.argmin(np.abs(level - complex(s0)))])
    path = [w]
    for _ in range(n - 1):
        path.append(complex(model(path[-1], d)))
    return w, path


def iterate_deriv(w, d, n):
    """(F^n)'(w) by the chain rule along the orbit."""
    v, u = 1 + 0j, complex(w)
    for _ in range(n):
        v *= model_deriv(u, d)
        u = model(u, d)
    return v


# ---- the correction -----------------------------------------------------------------------------
@dataclass
class Correction:
    shift_delta: complex
    residue_delta: np.ndarray
    rows: list            # per constraint: dict(w, correction, sigma)
    condition: float
    sup_delta_S: float    # measured over the samples
    sample_count: int


def _sample_points(x_edges, y_edges, centers):
    xc = (x_edges[:-1] + x_edges[1:]) / 2
    yc = (y_edges[:-1] + y_edges[1:]) / 2
    Z = (xc[None, :] + 1j * yc[:, None]).ravel()
    if Z.size > SAMPLE_LIMIT:
        step = int(math.ceil(Z.size / SAMPLE_LIMIT))
        Z = Z[::step]
    return np.concatenate([Z, np.asarray(centers, complex)])


def solve(constraints, S_derivs, poles, d, n, origin, scale, x_edges, y_edges, centers,
          moments: int = 0) -> Correction:
    """The minimum-norm change to (c, res) imposing every constraint.
    S_derivs(z) -> (S, S', ...) of the CURRENT S at an array. Raises
    ConstraintError for conflicting or ill-conditioned constraints.

    `moments`: keep sum dres_k p_k^j = 0 for j < moments. The quadrature makes
    those moments of S vanish (S - S(Inf) vanishes at infinity to that order,
    which the critical-point count relies on -- dynamics.infinity_data); the
    correction must not undo it. They are imposed exactly, by projecting the
    user's constraints onto their orthogonal complement, so the condition
    check is about the user's constraints alone."""
    poles = np.asarray(poles, complex)
    m = poles.size
    # Duplicates first: the commonest conflict, and the clearest message.
    for i in range(len(constraints)):
        for j in range(i + 1, len(constraints)):
            a, b = constraints[i], constraints[j]
            if abs(a.p - b.p) <= 1e-12 * max(1.0, abs(a.p)):
                if a.lam is not None and b.lam is not None and abs(a.lam - b.lam) > 1e-12 * max(1.0, abs(a.lam)):
                    raise ConstraintError(f"fixed points {i + 1} and {j + 1} are the same point "
                                          f"with different multipliers")
                raise ConstraintError(f"fixed points {i + 1} and {j + 1} are the same point")
    for i, c in enumerate(constraints):
        dist = float(np.min(np.abs(poles - c.p)))
        if dist <= 1e-12 * max(1.0, abs(c.p)):
            raise ConstraintError(f"fixed point {i + 1} is a pole of S")

    ps = np.array([c.p for c in constraints], complex)
    vals = S_derivs(ps)
    S0, dS0 = np.asarray(vals[0]), np.asarray(vals[1])
    A, b, rows, labels = [], [], [], []
    for i, c in enumerate(constraints):
        u = (c.p - origin) / scale
        w, _ = pull_back(u, S0[i], d, n)
        inv = 1.0 / (c.p - poles)
        A.append(np.concatenate([[1.0], inv]))
        b.append(w - S0[i])
        labels.append(f"r({i + 1})")
        row = dict(w=w, correction=abs(w - S0[i]), sigma=None, dFn=iterate_deriv(w, d, n))
        if c.lam is not None:
            dFn = row["dFn"]
            if dFn == 0 or not np.isfinite(dFn):
                raise ConstraintError(f"fixed point {i + 1}: (F^n)' vanishes or overflows at its pre-image, "
                                      f"so no multiplier can be prescribed there")
            sigma = c.lam / (scale * dFn)
            A.append(np.concatenate([[0.0], -inv ** 2]))
            b.append(sigma - dS0[i])
            labels.append(f"r'({i + 1})")
            row["sigma"] = sigma
        rows.append(row)
    A = np.array(A, complex)
    b = np.array(b, complex)

    samples = _sample_points(x_edges, y_edges, centers)
    weight = np.empty(m + 1)
    weight[0] = samples.size
    # sum_s 1/|z_s - p_k|^2, in chunks (m can be 10^4-10^5).
    acc = np.zeros(m)
    for s in range(0, samples.size, 256):
        acc += np.sum(1.0 / np.abs(samples[s:s + 256, None] - poles[None, :]) ** 2, axis=0)
    weight[1:] = acc
    half = 1.0 / np.sqrt(weight)          # x = W^(1/2) delta: minimise |x|
    At = A * half[None, :]

    # The moment rows (centred, scaled powers: a Vandermonde in monomials is
    # hopeless), orthonormalised; the user's rows are projected off them.
    if moments > 0:
        centre = (poles.real.min() + poles.real.max()) / 2 + 0.5j * (poles.imag.min() + poles.imag.max())
        q = poles - centre
        q = q / max(np.max(np.abs(q)), 1e-300)
        C = np.zeros((moments, m + 1), complex)
        power = np.ones(m, complex)
        for j in range(moments):
            C[j, 1:] = power
            power = power * q
        Ct = C * half[None, :]
        Q, R = np.linalg.qr(Ct.conj().T)
        keep = np.abs(np.diag(R)) > 1e-12 * np.max(np.abs(np.diag(R)))
        Q = Q[:, keep]
        At = At - (At @ Q) @ Q.conj().T

    norms = np.linalg.norm(At, axis=1)
    if np.any(norms == 0):
        k = int(np.argmin(norms))
        raise ConstraintError(f"constraint {labels[k]} cannot be met without moving the poles")
    U, sv, Vh = np.linalg.svd(At / norms[:, None], full_matrices=False)
    cond = float(sv[0] / sv[-1]) if sv[-1] > 0 else math.inf
    if not math.isfinite(cond) or cond > COND_LIMIT:
        # Which constraints: the ones loading the weakest singular direction.
        weak = U[:, -1]
        involved = [labels[k] for k in np.argsort(-np.abs(weak)) if abs(weak[k]) > 0.2]
        close = []
        for i in range(len(constraints)):
            for j in range(i + 1, len(constraints)):
                dist = abs(constraints[i].p - constraints[j].p)
                if dist < 1e-3:
                    close.append(f"{i + 1} and {j + 1} are {dist:.1e} apart")
        why = f" (points {'; '.join(close)})" if close else ""
        raise ConstraintError(f"the constraints conflict: condition number {cond:.1e} > 1e10, "
                              f"involving {', '.join(involved)}{why}")
    # Minimum-norm x with At x = b: x = Vh^H diag(1/sv) U^H (b / norms).
    x = Vh.conj().T @ ((U.conj().T @ (b / norms)) / sv)
    delta = half * x
    dS = np.empty(samples.size, complex)
    for s in range(0, samples.size, 500):
        dS[s:s + 500] = delta[0] + (1.0 / (samples[s:s + 500, None] - poles[None, :])) @ delta[1:]
    return Correction(complex(delta[0]), delta[1:], rows, cond, float(np.max(np.abs(dS))), int(samples.size))


# ---- what each point turned out to be ------------------------------------------------------------
def region_at(p, x_edges, y_edges, target_labels):
    """The target label of the pixel containing p (0: boundary pixel, None:
    outside the image)."""
    col = np.searchsorted(x_edges, p.real) - 1
    row = np.searchsorted(-y_edges, -p.imag) - 1
    H, W = target_labels.shape
    if not (0 <= row < H and 0 <= col < W):
        return None
    return int(target_labels[row, col])


def classify_point(cm, constraint, region, own_fixed_point):
    """dict(r_minus_p, r_prime, kind, warning) for one prescribed point,
    from the composed map's own eval/deriv."""
    p = constraint.p
    rp = complex(cm.eval(p))
    drp = complex(cm.deriv(p))
    a = abs(drp)
    kind = "attracting" if a < 1 - 1e-9 else "repelling" if a > 1 + 1e-9 else "neutral"
    warning = ""
    if kind == "attracting" and region is not None and region > 0:
        if own_fixed_point is None or abs(own_fixed_point - p) > 1e-6 * max(1.0, abs(p)):
            warning = (f"attracting fixed point inside region {region}: an extra attractor in that basin, "
                       f"which contradicts the approximation")
    return dict(r_minus_p=abs(rp - p), r_value=rp, r_prime=drp, kind=kind, warning=warning)
