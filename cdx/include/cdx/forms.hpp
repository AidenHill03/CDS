// =============================================================================
// cdx/forms.hpp -- the factored and partial-fraction forms of a rational map.
//
//   factored          f(z) = k * prod (z - zeta_i)^m_i / prod (z - pi_j)^n_j
//   partial fraction  f(z) = P(z) + sum_j sum_{s=1}^{n_j} r_{j,s} / (z - pi_j)^s
//                     (Mittag-Leffler: P is the polynomial part, the inner
//                     sums are the principal parts at the poles)
//
// Both are NUMBERS AT ONE PARAMETER VALUE: a map's zeros, poles and
// residues move with a, so every form here is computed from the map's N/D at
// a given a (RationalMap::fraction). Keeping a family symbolic in a is the
// caller's job (the app keeps the user's own entries for that).
//
// ROOTS AND MULTIPLICITY. The roots of N and D come from the engine's
// Aberth solver (cdx::roots), which returns a k-fold root as k estimates
// scattered around it by ~eps^(1/k). They are merged into one root of
// multiplicity k when they are within rel_tol (1e-8) relative of each other
// OR their Newton inclusion disks |z - r| <= deg * |p(r)/p'(r)| overlap
// (each such disk is guaranteed to contain a root, and is ~eps small at a
// simple root, so it never merges two distinct simple roots; at a k-fold
// root the k estimates' disks always overlap). rel_tol alone cannot merge a
// triple root, whose estimates are typically ~1e-5 apart. The merged root is
// the estimates' centroid (accurate to ~eps: the scatter is symmetric),
// polished by Newton on p^(k-1), of which it is a simple root.
//
// CANCELLATION. A zero and a pole closer than the same tolerance are a
// common factor of N and D. It is taken out of both -- min(m, n) times --
// and REPORTED in `cancelled`, never removed silently: the parser does not
// reduce P/Q, so "(z^2 - 1)/(z - 1)" arrives with the factor (z - 1) in both.
//
// RESIDUES are computed exactly from the factored form, not by numerical
// differentiation. For a pole pi of order n write
//     g(z) = (z - pi)^n f(z) = k prod (z - zeta)^m / prod_{other} (z - pi_j)^n_j ;
// then r_{n-s} = g^(s)(pi) / s! = the s-th Taylor coefficient of g at pi.
// Those come from the logarithmic derivative g'/g = sum m/(z - zeta) -
// sum n_j/(z - pi_j), whose Taylor coefficients at pi are closed-form
// (L_t = -sum m/(zeta - pi)^(t+1) + sum n_j/(pi_j - pi)^(t+1)), and the
// recurrence s g_s = sum_{t<s} L_t g_{s-1-t}. For a simple pole this is
// r = g(pi) = N(pi)/D'(pi).
// =============================================================================
#pragma once

#include <complex>
#include <vector>

namespace cdx {

using Cplx = std::complex<double>;
class RationalMap;

// One root with its multiplicity. `spread` is how far the solver's raw
// estimates were from `point` (0 for a simple root) -- a measure of how well
// a multiple root is determined, not an error bar on `point` itself.
struct RootCluster {
    Cplx   point{0.0, 0.0};
    int    multiplicity = 1;
    double spread = 0.0;
};

// The distinct roots of p (coefficients ascending), with multiplicity.
std::vector<RootCluster> root_clusters(const std::vector<Cplx>& coeffs, double rel_tol = 1e-8);

struct FactoredForm {
    Cplx k{0.0, 0.0};                    // lead(N) / lead(D)
    std::vector<RootCluster> zeros;      // of the REDUCED map
    std::vector<RootCluster> poles;      // finite poles of the reduced map
    std::vector<RootCluster> cancelled;  // common factors taken out of N and D
                                         // (multiplicity = how many times)
    double rel_tol = 1e-8;
    // The reduced N and D as COEFFICIENTS (ascending) when this came from
    // factor_fraction: the input divided by the cancelled factors, not
    // re-expanded from the roots -- so the polynomial part keeps the input's
    // exact coefficients (z^20 + a/(z-1)^3 has P = z^20 exactly, where
    // re-multiplying 24 computed roots leaves ~1e-12 in every coefficient).
    // Empty for a form built by hand; expand() is used then.
    std::vector<Cplx> N, D;
    // The largest remainder of those divisions, relative to the largest
    // coefficient of the polynomial divided: ~eps when the cancelled
    // factors really divide N and D, larger when they only nearly do.
    double residual = 0.0;

    bool is_zero() const { return k == Cplx(0.0, 0.0); }
    int numerator_degree() const;        // sum of zero multiplicities
    int denominator_degree() const;      // sum of pole orders
    int degree() const;                  // max of the two: the map's degree
    Cplx eval(Cplx z) const;             // the product itself
    // N = k prod (z - zeta)^m, D = prod (z - pi)^n (monic), ascending.
    void expand(std::vector<Cplx>& N, std::vector<Cplx>& D) const;
};

// N/D (ascending coefficients) -> factored form. A zero numerator gives
// k = 0 and no zeros; D must not be identically zero.
FactoredForm factor_fraction(const std::vector<Cplx>& N, const std::vector<Cplx>& D,
                             double rel_tol = 1e-8);

struct PrincipalPart {
    Cplx pole{0.0, 0.0};
    std::vector<Cplx> r;   // r[s-1] multiplies 1/(z - pole)^s, s = 1 .. order
    int order() const { return static_cast<int>(r.size()); }
};

struct PartialFractions {
    std::vector<Cplx> poly;              // the polynomial part P, ascending (empty: P = 0)
    std::vector<PrincipalPart> parts;
    Cplx eval(Cplx z) const;             // the sum itself
    // Multiplied out over the common denominator prod (z - pole)^order.
    void expand(std::vector<Cplx>& N, std::vector<Cplx>& D) const;
};

// The partial-fraction form of a (reduced) factored form: P by dividing N
// by D (the form's own coefficients when it has them, else expand()), the principal parts by the Taylor recurrence above.
PartialFractions partial_fractions(const FactoredForm& f);

// Convenience: both forms of map at parameter a (map.fraction(a, N, D)).
FactoredForm factored_form(const RationalMap& map, Cplx a, double rel_tol = 1e-8);
PartialFractions partial_fraction_form(const RationalMap& map, Cplx a, double rel_tol = 1e-8);

}  // namespace cdx
