// =============================================================================
// cdx/detection.hpp -- finding special points of a one-parameter family f_a.
//
//   preimages            the level-k pre-images of a point w (dynamical plane)
//   find_centre          a with f_a^n(c(a)) = c(a)                 (parameter plane)
//   find_bifurcation     a where the n-cycle has multiplier e^(2 pi i p/q)
//                        (a bond point; p/q = 0/1 is the component's root)
//   find_misiurewicz     a with f^(k+p)(c) = f^k(c), exact pre-period k and
//                        period p, landing on a repelling cycle
//   component_boundary   the curve |lambda(a)| = 1 of one component
//
// THE CRITICAL POINT. c(a) is one FREE critical point, chosen by its label
// (RationalMap::critical_point_labels -- the Per-critical labelling, so
// "critical point #k" means the same thing here as in the parameter plane's
// Per-critical render). choose_critical_index picks one when the user has
// not: the free critical point whose orbit is slowest to escape (a
// non-escaping orbit beats every escaping one). Only FINITE, simple
// critical points can be followed in a (infinity and pole copies are fixed
// in closed form and are reported as unsupported). While Newton moves a,
// c(a) is followed by Newton on f_z(c, a) = 0 from its previous position --
// small steps, so it stays the same labelled point -- and
// c'(a) = -f_za / f_zz (implicit differentiation of f_z(c(a), a) = 0).
//
// DERIVATIVES IN a. Forward mode along the orbit:
//     z_{k+1} = f(z_k, a),   z'_{k+1} = f_z(z_k, a) z'_k + f_a(z_k, a),
// from z_0 = c(a), z'_0 = c'(a), with f_a from RationalMap::jet -- exact for
// both representations (term maps: every PolyTerm/PoleTerm has an explicit
// param_power; P/Q maps: the coefficients are expression trees in a). A
// central difference is never needed; `method` still names what was used,
// so a future map type without an exact f_a reports it honestly.
//
// CERTAINTY. Every result carries how it was obtained ("Newton, residual
// 3e-15, 7 its"). A result that did not converge has converged == false and
// a message saying why; the caller must not show it as found. Deduplication
// against points already found is the caller's (it holds the list).
//
// CANCELLATION. Every finder takes the same const std::atomic<bool>* the
// renderers do and checks it between Newton iterations / continuation
// steps; a cancelled result has cancelled == true and converged == false.
// =============================================================================
#pragma once

#include <atomic>
#include <complex>
#include <string>
#include <vector>

#include "cdx/rational.hpp"

namespace cdx {

// ---- pre-images ------------------------------------------------------------
struct PreimageResult {
    // levels[j] = the level-(j+1) pre-images (distinct points). Infinity, when
    // it is a pre-image, appears once (as complex(inf, 0)) at the first
    // level where it occurs and is never iterated from.
    std::vector<std::vector<Cplx>> levels;
    int  total = 0;
    bool capped = false;          // stopped at max_points
    bool cancelled = false;
    double max_residual = 0.0;    // max chordal |f(z) - parent| over the finite points
};

// The pre-images of w (finite, or infinity as complex(inf, 0)) under f_a,
// `depth` levels deep: f = N/D, so z solves N(z) - w D(z) = 0 (w = inf: the
// poles, D(z) = 0), found with the engine's Aberth root-finder (cdx::roots)
// and polished with two Newton steps on f(z) - w. Infinity is a pre-image
// when that polynomial's degree drops below the map's degree. At most
// `max_points` points in total; `capped` says when that cut a level short.
PreimageResult preimages(const RationalMap& map, Cplx a, Cplx w, int depth, int max_points = 4096,
                         const std::atomic<bool>* cancel = nullptr);

// ---- parameter-plane finders -----------------------------------------------
struct FinderResult {
    bool converged = false;
    bool cancelled = false;
    std::string kind;        // "centre", "bifurcation", "root", "misiurewicz"
    Cplx a{0.0, 0.0};        // the parameter found
    Cplx z{0.0, 0.0};        // bifurcation: the cycle point; others: c(a)
    int  critical_index = 0; // which free critical point (label order)
    int  period = 0;         // n (centre, bifurcation) or p (misiurewicz)
    int  preperiod = 0;      // k (misiurewicz), counted from the critical point itself
    int  p = 0, q = 1;       // bifurcation angle p/q (0/1: the root, lambda = 1)
    Cplx multiplier{0.0, 0.0};  // bifurcation: of the n-cycle; misiurewicz: of the cycle landed on
    int  iterations = 0;     // Newton iterations (continuation: total over all steps)
    double residual = 0.0;   // |g(a)| (bifurcation: max of the two equations)
    std::string method;      // "Newton" (or "Newton, central-difference df/da")
    std::string message;     // why it failed, or a note ("" when nothing to say)
    // "Newton, residual 3e-15, 7 its" -- what the UI shows beside the point.
    std::string certainty() const;
};

// The free critical point (label index) whose orbit at `a` is slowest to
// escape -- the default when the user has selected none. Orbits that never
// escape tie; among those, the one closest to its own attracting cycle
// wins (near a centre: the critical point on the cycle).
int choose_critical_index(const RationalMap& map, Cplx a, int budget = 500);

// The minimal period of the attracting cycle the critical orbit #index lands
// on at `a` (the Brent-anchored detection of critical_orbits.hpp), or 0 when
// it lands on infinity or nothing is detected.
int detected_period(const RationalMap& map, Cplx a, int critical_index, int budget = 2000);

// Newton in a on g(a) = f_a^n(c(a)) - c(a) from a0; then checks n is
// minimal (no proper divisor m with f^m(c) = c).
FinderResult find_centre(const RationalMap& map, Cplx a0, int period, int critical_index,
                         const std::atomic<bool>* cancel = nullptr);

// The point of the component with centre `centre` (period n) where its
// n-cycle has multiplier lambda = e^(2 pi i p/q); p = 0, q = 1 gives the
// root (lambda = 1). Solves f^n(z, a) - z = 0, (f^n)'(z, a) - lambda = 0 in
// (z, a) by continuation from the centre (z = c, lambda = 0) along
// lambda = t e^(2 pi i p/q), t: 0 -> 1 in ~32 steps, each with a Newton
// correction; the last steps shrink (halving down to 1e-4) because the
// Jacobian is singular at a parabolic root.
FinderResult find_bifurcation(const RationalMap& map, Cplx centre, int period, int p, int q,
                              int critical_index, const std::atomic<bool>* cancel = nullptr);

// Newton in a on h(a) = f^(k+p)(c) - f^k(c) from a0. A root of h with a
// smaller type (pre-period < k, period a proper divisor of p, or a centre)
// is rejected and Newton restarts from a perturbed start, at most 8 tries.
// The result is verified: exact pre-period k, exact period p, and the cycle
// it lands on repelling (|lambda| > 1).
FinderResult find_misiurewicz(const RationalMap& map, Cplx a0, int preperiod, int period,
                              int critical_index, const std::atomic<bool>* cancel = nullptr);

// Points of the curve |lambda(a)| = 1 of the component with this centre,
// at `samples` angles theta in [0, 2 pi), each by the same continuation as
// find_bifurcation. Angles where it fails are left out.
std::vector<Cplx> component_boundary(const RationalMap& map, Cplx centre, int period,
                                     int critical_index, int samples = 128,
                                     const std::atomic<bool>* cancel = nullptr);

}  // namespace cdx
