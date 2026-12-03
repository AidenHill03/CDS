// =============================================================================
// cdx/rational.cpp -- term-based rational map builder.
// =============================================================================
#include "cdx/rational.hpp"
#include "cdx/forms.hpp"

#include "cdx/roots.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>

namespace cdx {

namespace {

// -----------------------------------------------------------------------------
// Polynomial-algebra helpers for critical_points(). Plain ascending-order
// coefficient vectors (same convention as cdx::Polynomial), independent of
// RationalMap's term types so they work equally on R's own terms or on a
// transformed term list (e.g. the derivative's).
// -----------------------------------------------------------------------------

std::vector<Cplx> poly_mul(const std::vector<Cplx>& a, const std::vector<Cplx>& b) {
    if (a.empty() || b.empty()) return {};
    std::vector<Cplx> out(a.size() + b.size() - 1, Cplx(0.0, 0.0));
    for (std::size_t i = 0; i < a.size(); ++i)
        for (std::size_t j = 0; j < b.size(); ++j)
            out[i + j] += a[i] * b[j];
    return out;
}

std::vector<Cplx> poly_add(const std::vector<Cplx>& a, const std::vector<Cplx>& b) {
    std::vector<Cplx> out(std::max(a.size(), b.size()), Cplx(0.0, 0.0));
    for (std::size_t i = 0; i < a.size(); ++i) out[i] += a[i];
    for (std::size_t i = 0; i < b.size(); ++i) out[i] += b[i];
    return out;
}

std::vector<Cplx> poly_negate(std::vector<Cplx> a) {
    for (Cplx& v : a) v = -v;
    return a;
}

// Multiply by (z - p), growing the degree by one.
std::vector<Cplx> mul_linear(const std::vector<Cplx>& c, Cplx p) {
    std::vector<Cplx> out(c.size() + 1, Cplx(0.0, 0.0));
    for (std::size_t k = 0; k < c.size(); ++k) {
        out[k + 1] += c[k];
        out[k]     -= p * c[k];
    }
    return out;
}

std::vector<Cplx> linear_power(Cplx p, int m) {
    std::vector<Cplx> c = {Cplx(1.0, 0.0)};
    for (int i = 0; i < m; ++i) c = mul_linear(c, p);
    return c;
}

// Multiply by z^k: prepend k zero coefficients.
std::vector<Cplx> poly_shift(const std::vector<Cplx>& a, int k) {
    std::vector<Cplx> out(a.size() + static_cast<std::size_t>(k), Cplx(0.0, 0.0));
    for (std::size_t i = 0; i < a.size(); ++i) out[i + static_cast<std::size_t>(k)] = a[i];
    return out;
}

// A term c*z^e (already evaluated at the bound parameter, already filtered
// for `enabled`) contributing to a polynomial sum.
struct Monomial {
    Cplx coeff;
    int  exponent;   // may be negative
};

// A pole term s/(z-p)^m (already evaluated, already filtered), contributing
// to the same sum.
struct PoleFactor {
    Cplx location;
    int  order;
    Cplx strength;
};

struct ClearedFraction {
    std::vector<Cplx> numerator;
    std::vector<Cplx> denominator;
};

// N(z)/D(z) of SUM(monomials) + SUM(poles), where D(z) = z^origin_order *
// prod_j (z - poles[j].location)^order and origin_order absorbs any
// negative monomial exponents. This is a valid (not necessarily reduced)
// common denominator: if two pole factors share a location, D just carries
// that factor twice, which is still algebraically correct -- any spurious
// extra root that introduces at that location gets filtered out by
// critical_points()'s pole-exclusion pass regardless of the order computed
// there, and any redundant common factor affects N and D equally, so it
// cancels out of degree DIFFERENCES (which is all critical_points() needs
// D for) even without actually reducing the fraction.
ClearedFraction clear_denominators(const std::vector<Monomial>& monomials,
                                   const std::vector<PoleFactor>& poles) {
    int min_neg = 0;
    for (const auto& m : monomials)
        if (m.exponent < min_neg) min_neg = m.exponent;
    const int origin_order = -min_neg;

    std::vector<Cplx> pole_product = {Cplx(1.0, 0.0)};
    for (const auto& f : poles)
        pole_product = poly_mul(pole_product, linear_power(f.location, f.order));

    int max_shifted = origin_order;
    for (const auto& m : monomials)
        max_shifted = std::max(max_shifted, m.exponent + origin_order);
    std::vector<Cplx> shifted_monomials(static_cast<std::size_t>(max_shifted) + 1,
                                        Cplx(0.0, 0.0));
    for (const auto& m : monomials) {
        const int idx = m.exponent + origin_order;   // always >= 0 by construction
        shifted_monomials[static_cast<std::size_t>(idx)] += m.coeff;
    }
    std::vector<Cplx> numerator = poly_mul(shifted_monomials, pole_product);

    for (std::size_t j = 0; j < poles.size(); ++j) {
        std::vector<Cplx> excl = {Cplx(1.0, 0.0)};
        for (std::size_t l = 0; l < poles.size(); ++l) {
            if (l == j) continue;
            excl = poly_mul(excl, linear_power(poles[l].location, poles[l].order));
        }
        excl = poly_shift(excl, origin_order);
        for (Cplx& v : excl) v *= poles[j].strength;
        numerator = poly_add(numerator, excl);
    }

    std::vector<Cplx> denominator = poly_shift(pole_product, origin_order);
    return {numerator, denominator};
}

// R's own numerator/denominator (not the derivative's, not any other
// transform): the extraction critical_points(), fixed_points() and
// pole_orders() all need as their starting point.
ClearedFraction own_fraction(const std::vector<PolyTerm>& poly, const std::vector<PoleTerm>& pole,
                             Cplx a) {
    std::vector<Monomial> monomials;
    for (const auto& t : poly) {
        if (!t.enabled) continue;
        monomials.push_back({t.effective_coeff(a), t.exponent});
    }
    std::vector<PoleFactor> pole_factors;
    for (const auto& t : pole) {
        if (!t.enabled) continue;
        pole_factors.push_back({t.effective_location(a), t.order, t.effective_strength(a)});
    }
    return clear_denominators(monomials, pole_factors);
}

// Divides c(z) by (z - p): returns the quotient (degree one less than c)
// and the remainder c(p). Ascending-order synthetic division.
struct Division {
    std::vector<Cplx> quotient;
    Cplx remainder;
};

Division divide_by_linear(const std::vector<Cplx>& c, Cplx p) {
    const int n = static_cast<int>(c.size()) - 1;
    if (n < 0) return {{}, Cplx(0.0, 0.0)};
    if (n == 0) return {{}, c[0]};

    std::vector<Cplx> q(static_cast<std::size_t>(n), Cplx(0.0, 0.0));
    q[static_cast<std::size_t>(n - 1)] = c[static_cast<std::size_t>(n)];
    for (int k = n - 1; k >= 1; --k) {
        q[static_cast<std::size_t>(k - 1)] =
            c[static_cast<std::size_t>(k)] + p * q[static_cast<std::size_t>(k)];
    }
    const Cplx r = c[0] + p * q[0];
    return {q, r};
}

// Multiplicity of p as a root of c: repeated synthetic division by (z - p)
// until the remainder is no longer negligible relative to the (deflating)
// polynomial's own scale. Used to find the TRUE local order of a pole --
// summing each contributing term's nominal order would overcount when
// multiple terms share a location (their dominant orders do not simply
// add), and would not notice a numerator that happens to also vanish there
// (a removable singularity, or -- concretely -- a McMullen-style pole whose
// strength is exactly zero for the parameter in play).
constexpr double kVanishingRelTol = 1e-9;

int vanishing_order(std::vector<Cplx> c, Cplx p) {
    int order = 0;
    while (c.size() > 1) {
        double maxabs = 0.0;
        for (const Cplx& v : c) maxabs = std::max(maxabs, std::abs(v));
        if (maxabs == 0.0) break;   // identically zero: nothing further to extract

        const Division d = divide_by_linear(c, p);
        if (std::abs(d.remainder) > kVanishingRelTol * maxabs) break;
        ++order;
        c = d.quotient;
    }
    return order;
}

// Roots within this fraction of a pole's own magnitude are treated as
// artifacts of clearing denominators rather than genuine critical points.
// Matches RenderSettings::tol's default -- both are "how close counts as
// the same point" thresholds at the same natural scale for this project.
constexpr double kPoleExclRelTol = 1e-6;

// Shared by critical_points()/fixed_points()'s own cold pole-exclusion
// filtering AND continuation's success path (Stage 2) -- one place, so a
// point discovered via cdx::newton_refine is held to EXACTLY the same
// "does this coincide with a pole" standard as one discovered via cdx::
// roots(), not a second hand-copied check that could drift out of sync.
std::vector<Cplx> exclude_pole_coincident(const std::vector<Cplx>& candidates,
                                          const std::vector<Cplx>& poles) {
    std::vector<Cplx> out;
    for (Cplx z : candidates) {
        bool at_pole = false;
        for (Cplx p : poles) {
            const double scale = std::max(1.0, std::abs(p));
            if (std::abs(z - p) < kPoleExclRelTol * scale) { at_pole = true; break; }
        }
        if (!at_pole) out.push_back(z);
    }
    return out;
}

// Continuation's own "did a root collapse onto another one" guard (Stage
// 2) -- two refined points landing within rel_tol of each other means a
// predicted root was actually double-counted or two genuine roots merged
// between the predictor's own pixel and this one (a real structural event
// near a bifurcation/discriminant locus), either way something continuation
// cannot safely report as-is; see distinct_critical_points_continued's own
// doc comment for why this triggers a full cold fallback rather than a
// silent dedup the way distinct_critical_points() itself would.
bool has_collapsed_pair(const std::vector<Cplx>& pts, double rel_tol) {
    for (std::size_t i = 0; i < pts.size(); ++i) {
        for (std::size_t j = i + 1; j < pts.size(); ++j) {
            const double scale = std::max(1.0, std::max(std::abs(pts[i]), std::abs(pts[j])));
            if (std::abs(pts[i] - pts[j]) < rel_tol * scale) return true;
        }
    }
    return false;
}

// distinct_critical_points()'s own dedup loop, shared with Stage 2's
// continuation entry point so both build the "distinct" list the exact
// same way regardless of how the underlying candidates were found.
std::vector<Cplx> dedup_points(const std::vector<Cplx>& all, double rel_tol) {
    std::vector<Cplx> out;
    for (Cplx z : all) {
        const bool z_inf = std::isinf(z.real()) || std::isinf(z.imag());
        bool found = false;
        for (Cplx existing : out) {
            const bool existing_inf = std::isinf(existing.real()) || std::isinf(existing.imag());
            if (z_inf != existing_inf) continue;   // one finite, one infinite: distinct
            if (z_inf) { found = true; break; }     // both infinite: the same point
            const double scale = std::max(1.0, std::max(std::abs(z), std::abs(existing)));
            if (std::abs(z - existing) < rel_tol * scale) { found = true; break; }
        }
        if (!found) out.push_back(z);
    }
    return out;
}

Cplx ipow(Cplx b, int n) {
    if (n == 0) return Cplx(1.0, 0.0);
    const bool inv = n < 0;
    if (inv) n = -n;
    Cplx acc(1.0, 0.0);
    while (n) {
        if (n & 1) acc *= b;
        b *= b;
        n >>= 1;
    }
    return inv ? Cplx(1.0, 0.0) / acc : acc;
}

std::string fmt(Cplx v) {
    std::ostringstream o;
    o.precision(10);
    if (v.imag() == 0.0) { o << v.real(); }
    else {
        o << '(' << v.real() << (v.imag() < 0 ? "" : "+") << v.imag() << "i)";
    }
    return o.str();
}

// -----------------------------------------------------------------------------
// P/Q-backed helpers (Stage 2). A P/Q map's coefficients are ParamExpr
// trees (rational_parser.hpp) in AT MOST one parameter; resolving each one
// against a single (name -> value) binding turns a PolyZ into a plain
// ascending-order std::vector<Cplx> -- at that point it is EXACTLY the same
// shape clear_denominators' own numerator/denominator already are, so
// every polynomial op below this point (poly_mul, poly_add, poly_negate,
// poly_shift, vanishing_order, mul_linear, roots(), effective_degree())
// applies unchanged. A P/Q map needs no "clear denominators" step at all --
// P and Q already ARE the numerator and denominator, not a term list to
// combine into one.
// -----------------------------------------------------------------------------
std::map<std::string, Cplx> pq_binding(const std::string& param_name, Cplx a) {
    if (param_name.empty()) return {};
    return {{param_name, a}};
}

std::vector<Cplx> eval_coeffs(const PolyZ& p, const std::map<std::string, Cplx>& params) {
    std::vector<Cplx> out;
    out.reserve(p.coeffs.size());
    for (const auto& c : p.coeffs) out.push_back(c->eval(params));
    return out;
}

}  // namespace

// -----------------------------------------------------------------------------
Cplx PolyTerm::effective_coeff(Cplx a) const {
    return param_power == 0 ? coeff : coeff * ipow(a, param_power);
}

Cplx PoleTerm::effective_strength(Cplx a) const {
    return param_power == 0 ? strength : strength * ipow(a, param_power);
}

Cplx PoleTerm::effective_location(Cplx a) const {
    return location_is_param ? a : location;
}

// -----------------------------------------------------------------------------
// P/Q-backed construction (Stage 2 + Stage 3).
// -----------------------------------------------------------------------------
void RationalMap::set_pq_backing(CanonicalRational cr) {
    if (cr.parameters.size() > 1) {
        throw std::invalid_argument(
            "RationalMap::from_canonical: '" + cr.source + "' has " +
            std::to_string(cr.parameters.size()) + " parameters (" +
            [&] { std::string s; for (std::size_t i = 0; i < cr.parameters.size(); ++i) {
                      if (i) s += ", "; s += cr.parameters[i]; } return s; }() +
            "); this engine is single-active-parameter -- select which one plays that "
            "role and substitute the rest as constants before calling from_canonical "
            "(see its own doc comment)");
    }
    pq_param_ = cr.parameters.empty() ? std::string() : cr.parameters[0];
    reduce_common_factors(cr);   // before anything is derived from P and Q
    pq_dP_ = poly_deriv(cr.P);
    pq_dQ_ = poly_deriv(cr.Q);
    // Defaults for the authored-form fields (Stage 3): correct as-is for a
    // map built directly through from_canonical (source and active
    // parameter both come straight from `cr`, nothing was substituted);
    // from_expression overwrites all three with the true pre-substitution
    // values once this call returns.
    pq_original_source_ = cr.source;
    pq_active_param_ = pq_param_;
    pq_fixed_params_.clear();
    pq_ = std::make_shared<const CanonicalRational>(std::move(cr));

    // Poles that cannot move: when no coefficient of Q references the active
    // parameter, Q -- and so pole_locations(a) -- is the same for every `a`.
    // Solve for them once here instead of on every call. MEASURED (bench/
    // bench_newton.py, relaxed Newton n=8, Parameter_basin): pole_locations
    // was 38% of a parameter-plane render, 5-6 Aberth solves per pixel of the
    // same Q = n z^(n-1), whose (n-1)-fold root at the origin is the slow case
    // for Aberth. The stored vector is exactly what the solve below returns
    // for any `a`, so nothing a caller sees changes.
    pq_poles_constant_ = false;
    pq_constant_poles_.clear();
    bool q_constant = true;
    for (const auto& c : pq_->Q.coeffs) {
        if (!pq_param_.empty() && references_param(c, pq_param_)) { q_constant = false; break; }
    }
    if (q_constant) {
        pq_constant_poles_ = pole_locations(Cplx(0.0, 0.0));   // flag still false: the real solve
        pq_poles_constant_ = true;
    }
}

// -----------------------------------------------------------------------------
// Common factors of P and Q (PQReduction).
//
// The parser keeps the fraction as typed, so a common factor of P and Q
// survives into every analysis built on them: ((z^2-1)/(2z-2))^2 reports
// degree 4, critical points at the cancelled root, and P - zQ = (z-1)^4,
// whose 4-fold root the root finder can only place to eps^(1/4) ~ 1e-4 --
// four scattered "fixed points", two attracting and two repelling, where the
// map has one parabolic fixed point.
//
// factor_fraction (forms.cpp) finds the common roots (each one the polished
// mean of its cluster: a k-fold root's estimates are only good to
// eps^(1/k), their mean to O(eps)). At 3 sample parameter values:
//   * the same roots at all three -> Kind::Constant: (z - r)^m is divided
//     out of P and Q SYMBOLICALLY (the coefficients stay expressions in a),
//     once, and the reduced P/Q is what the map stores;
//   * a common factor at all three that is not the same -> Kind::Moving:
//     analysis reduces at its own a (pq_analysis_coeffs);
//   * otherwise nothing: a cancellation at isolated a only (Kim at a = -1)
//     is a degenerate parameter and is left as one.
// A factor whose division leaves a remainder above kReduceResidual (it only
// nearly divides) is not taken out; pq_reduction_.failure says so.
// -----------------------------------------------------------------------------
namespace {

constexpr double kReduceResidual = 1e-9;     // relative remainder a true factor leaves (~eps)
constexpr double kSameRootRel = 1e-7;        // the "same" common root at two sample a

const Cplx kReductionSamples[3] = {Cplx(0.6180339887498949, 0.3819660112501051),
                                   Cplx(-0.7071067811865476, 0.4142135623730951),
                                   Cplx(0.2357022603955158, -1.1180339887498949)};

// A root computed to ~eps: snap it to the nearest multiple of 2^-10 when it
// is within rounding of one, so (z - 1) is divided out as exactly (z - 1).
double snap_coordinate(double x, double scale) {
    const double grid = 1024.0;
    const double s = std::round(x * grid) / grid;
    return std::abs(s - x) <= 64.0 * std::numeric_limits<double>::epsilon() * scale ? s : x;
}

Cplx snap_root(Cplx r) {
    const double scale = std::max(1.0, std::abs(r));
    return {snap_coordinate(r.real(), scale), snap_coordinate(r.imag(), scale)};
}

double max_abs(const std::vector<Cplx>& v) {
    double m = 0.0;
    for (const Cplx& c : v) m = std::max(m, std::abs(c));
    return m;
}

}  // namespace

void RationalMap::reduce_common_factors(CanonicalRational& cr) {
    pq_reduction_ = PQReduction{};
    const int samples = pq_param_.empty() ? 1 : 3;
    std::vector<std::vector<RootCluster>> found(samples);
    int original_degree = 0;
    bool reduced_polynomial = true;
    for (int s = 0; s < samples; ++s) {
        const auto params = pq_binding(pq_param_, kReductionSamples[s]);
        const std::vector<Cplx> N = eval_coeffs(cr.P, params), D = eval_coeffs(cr.Q, params);
        if (max_abs(D) == 0.0 || max_abs(N) == 0.0) return;
        original_degree = std::max(original_degree, std::max(effective_degree(Polynomial{N}),
                                                             effective_degree(Polynomial{D})));
        const FactoredForm F = factor_fraction(N, D);
        found[s] = F.cancelled;
        if (found[s].empty()) return;   // none at a generic a: nothing to reduce
        reduced_polynomial = reduced_polynomial && F.poles.empty() && F.numerator_degree() >= 2;
    }
    pq_reduction_.original_degree = original_degree;

    // The roots common to every sample (the same root, cancelling at least
    // m times at each): the factor that does not move with a.
    std::vector<Cplx> roots;
    std::vector<int> mults;
    int moving_mult = 0;
    for (const RootCluster& c : found[0]) {
        int m = c.multiplicity;
        Cplx sum = c.point;
        bool everywhere = true;
        for (int s = 1; s < samples && everywhere; ++s) {
            const RootCluster* hit = nullptr;
            for (const RootCluster& o : found[s])
                if (std::abs(o.point - c.point) <= kSameRootRel * std::max(1.0, std::abs(c.point))) hit = &o;
            if (!hit) { everywhere = false; break; }
            m = std::min(m, hit->multiplicity);
            sum += hit->point;
        }
        if (everywhere) {
            roots.push_back(snap_root(sum / static_cast<double>(samples)));
            mults.push_back(m);
            moving_mult += c.multiplicity - m;
        } else {
            moving_mult += c.multiplicity;
        }
    }

    if (!roots.empty()) {
        PolyZ P = cr.P, Q = cr.Q;
        double worst = 0.0;
        for (std::size_t i = 0; i < roots.size(); ++i)
            for (int t = 0; t < mults[i]; ++t)
                for (PolyZ* poly : {&P, &Q}) {
                    ParamExprPtr rem;
                    PolyZ q = poly_div_linear(*poly, roots[i], &rem);
                    for (int s = 0; s < samples; ++s) {
                        const auto params = pq_binding(pq_param_, kReductionSamples[s]);
                        const double big = max_abs(eval_coeffs(*poly, params));
                        if (big > 0.0) worst = std::max(worst, std::abs(rem->eval(params)) / big);
                    }
                    *poly = std::move(q);
                }
        if (worst <= kReduceResidual) {
            cr.P = std::move(P);
            cr.Q = std::move(Q);
            pq_reduction_.kind = PQReduction::Kind::Constant;
            pq_reduction_.roots = roots;
            pq_reduction_.multiplicities = mults;
        } else {
            std::ostringstream os;
            os << "a common factor of P and Q was found, but dividing it out leaves a remainder "
               << worst << " (relative): not reduced";
            pq_reduction_.failure = os.str();
            return;
        }
    }
    if (samples > 1 && moving_mult > 0) {
        // Every sample had more cancellation than the constant factor: a
        // factor that moves with a. (Present at all three generic samples,
        // so not an isolated degenerate parameter.)
        bool all = true;
        for (int s = 1; s < samples; ++s) {
            int total = 0;
            for (const RootCluster& c : found[s]) total += c.multiplicity;
            int constant = 0;
            for (int m : mults) constant += m;
            if (total - constant <= 0) all = false;
        }
        if (all && pq_reduction_.kind == PQReduction::Kind::None) {
            pq_reduction_.kind = PQReduction::Kind::Moving;
            pq_reduction_.reduced_polynomial = reduced_polynomial;
        }
        else if (all)
            pq_reduction_.failure = "a further common factor moves with a: not reduced per a "
                                    "on top of the constant one";
    }
}

namespace {
// The per-a reduction of a Kind::Moving map, memoized per thread for the
// last (map, a): analysis calls at one a (degree, poles, critical and fixed
// points) all ask for it, and a render's pixels each ask at their own a.
struct MovingCache {
    const void* key = nullptr;
    Cplx a{std::numeric_limits<double>::quiet_NaN(), 0.0};
    std::vector<Cplx> P, Q;
};
thread_local MovingCache tl_moving_cache;

std::vector<Cplx> numeric_deriv(const std::vector<Cplx>& c) {
    std::vector<Cplx> d;
    for (std::size_t k = 1; k < c.size(); ++k) d.push_back(c[k] * static_cast<double>(k));
    return d;
}
}  // namespace

std::vector<RootCluster> RationalMap::pq_common_factor(Cplx a) const {
    std::vector<RootCluster> out;
    if (!pq_) return out;
    if (pq_reduction_.kind == PQReduction::Kind::Constant) {
        for (std::size_t i = 0; i < pq_reduction_.roots.size(); ++i)
            out.push_back({pq_reduction_.roots[i], pq_reduction_.multiplicities[i], 0.0});
    } else if (pq_reduction_.kind == PQReduction::Kind::Moving) {
        const auto params = pq_binding(pq_param_, a);
        out = factor_fraction(eval_coeffs(pq_->P, params), eval_coeffs(pq_->Q, params)).cancelled;
    }
    return out;
}

void RationalMap::pq_analysis_coeffs(Cplx a, std::vector<Cplx>& P, std::vector<Cplx>& Q,
                                     std::vector<Cplx>* dP, std::vector<Cplx>* dQ) const {
    const auto params = pq_binding(pq_param_, a);
    if (pq_reduction_.kind != PQReduction::Kind::Moving) {
        P = eval_coeffs(pq_->P, params);
        Q = eval_coeffs(pq_->Q, params);
        if (dP) *dP = eval_coeffs(pq_dP_, params);
        if (dQ) *dQ = eval_coeffs(pq_dQ_, params);
        return;
    }
    MovingCache& c = tl_moving_cache;
    if (c.key != pq_.get() || !(c.a == a)) {
        std::vector<Cplx> N = eval_coeffs(pq_->P, params), D = eval_coeffs(pq_->Q, params);
        const FactoredForm f = factor_fraction(N, D);
        if (!f.cancelled.empty() && f.residual <= kReduceResidual && !f.N.empty() && !f.D.empty()) {
            N = f.N;
            D = f.D;
        }
        c.key = pq_.get();
        c.a = a;
        c.P = std::move(N);
        c.Q = std::move(D);
    }
    P = c.P;
    Q = c.Q;
    if (dP) *dP = numeric_deriv(P);
    if (dQ) *dQ = numeric_deriv(Q);
}

RationalMap RationalMap::from_canonical(CanonicalRational cr, std::string name) {
    RationalMap m(std::move(name));
    m.set_pq_backing(std::move(cr));
    return m;
}

RationalMap RationalMap::from_expression(const std::string& source, const std::string& active_param,
                                         const std::map<std::string, Cplx>& fixed_values,
                                         std::string name) {
    CanonicalRational cr;
    std::string error;
    // The caller's own parameter names are declared: a multi-letter one
    // ("ab", from a saved family or the parameter table) stays one name
    // under implicit multiplication instead of splitting into a*b.
    ParseOptions options;
    if (!active_param.empty()) options.declared.push_back(active_param);
    for (const auto& kv : fixed_values) options.declared.push_back(kv.first);
    if (!parse_rational(source, cr, error, options)) {
        throw std::invalid_argument("RationalMap::from_expression: " + error);
    }

    std::string active = active_param;
    if (cr.parameters.empty()) {
        if (!active.empty()) {
            throw std::invalid_argument(
                "RationalMap::from_expression: '" + source + "' has no parameters, but "
                "active_param='" + active + "' was given");
        }
    } else if (cr.parameters.size() == 1) {
        if (active.empty()) {
            active = cr.parameters[0];   // exactly one parameter -> auto-active
        } else if (active != cr.parameters[0]) {
            throw std::invalid_argument(
                "RationalMap::from_expression: active_param='" + active + "' doesn't match "
                "'" + source + "'s own single parameter '" + cr.parameters[0] + "'");
        }
    } else {
        if (active.empty()) {
            throw std::invalid_argument(
                "RationalMap::from_expression: '" + source + "' has " +
                std::to_string(cr.parameters.size()) + " parameters; active_param must "
                "name which one is active (there is no default when the choice is "
                "genuinely ambiguous)");
        }
        if (std::find(cr.parameters.begin(), cr.parameters.end(), active) == cr.parameters.end()) {
            throw std::invalid_argument(
                "RationalMap::from_expression: active_param='" + active + "' is not one of "
                "'" + source + "'s own parameters");
        }
    }

    PolyZ reduced_P = cr.P, reduced_Q = cr.Q;
    std::map<std::string, Cplx> used_fixed;
    for (const auto& pname : cr.parameters) {
        if (pname == active) continue;
        auto it = fixed_values.find(pname);
        if (it == fixed_values.end()) {
            throw std::invalid_argument(
                "RationalMap::from_expression: '" + source + "' references parameter '" +
                pname + "', which is not the active parameter ('" + active + "') and has "
                "no fixed value in fixed_values");
        }
        reduced_P = substitute_param(reduced_P, pname, it->second);
        reduced_Q = substitute_param(reduced_Q, pname, it->second);
        used_fixed[pname] = it->second;
    }

    CanonicalRational reduced;
    reduced.P = std::move(reduced_P);
    reduced.Q = std::move(reduced_Q);
    reduced.parameters = active.empty() ? std::vector<std::string>{}
                                        : std::vector<std::string>{active};
    reduced.source = source;   // placeholder -- pq_original_source_ below is authoritative

    RationalMap m(std::move(name));
    m.set_pq_backing(std::move(reduced));
    m.pq_original_source_ = source;
    m.pq_active_param_ = active;
    m.pq_fixed_params_ = std::move(used_fixed);
    return m;
}

const std::string& RationalMap::pq_source() const {
    static const std::string kEmpty;
    return pq_ ? pq_original_source_ : kEmpty;
}

const std::string& RationalMap::pq_active_param() const {
    static const std::string kEmpty;
    return pq_ ? pq_active_param_ : kEmpty;
}

const std::map<std::string, Cplx>& RationalMap::pq_fixed_params() const {
    static const std::map<std::string, Cplx> kEmpty;
    return pq_ ? pq_fixed_params_ : kEmpty;
}

namespace {
// "(z - location)", or "(z + |location|)" when location is a negative
// real -- matches to_formula()'s own term-based sign convention (see its
// pole-factor printing below) so a P/Q map's formula reads the same way a
// term-based one's does.
std::string fmt_linear_factor(Cplx location) {
    if (location.imag() == 0.0 && location.real() < 0) return "(z+" + fmt(-location) + ")";
    return "(z-" + fmt(location) + ")";
}
}  // namespace

void RationalMap::set_authored_form(std::string f) {
    for (char& c : f)
        if (c == '\n' || c == '\r') c = ' ';
    authored_form_ = std::move(f);
}

void RationalMap::add_pole_at(Cplx location) {
    authored_form_.clear();
    if (!pq_) {
        throw std::logic_error(
            "RationalMap::add_pole_at: only valid for a P/Q-backed map (is_pq_backed()) -- "
            "use add_pole for a term-based one");
    }
    // Preserved explicitly: set_pq_backing's own defaults would otherwise
    // wipe the substitution record for a map built via from_expression --
    // multiplying Q by a plain (z-location) factor doesn't touch any
    // parameter, fixed or active, so there is nothing here that should
    // change about it.
    const std::map<std::string, Cplx> saved_fixed = pq_fixed_params_;

    CanonicalRational cr = *pq_;
    PolyZ factor;
    factor.coeffs = {param_const(-location), param_const(Cplx(1.0, 0.0))};   // z - location
    cr.Q = poly_mul(cr.Q, factor);
    cr.source = "(" + pq_original_source_ + ") / " + fmt_linear_factor(location);

    set_pq_backing(std::move(cr));
    pq_fixed_params_ = saved_fixed;
}

void RationalMap::add_zero_at(Cplx location) {
    authored_form_.clear();
    if (!pq_) {
        throw std::logic_error(
            "RationalMap::add_zero_at: only valid for a P/Q-backed map (is_pq_backed()) -- "
            "use add_poly for a term-based one");
    }
    const std::map<std::string, Cplx> saved_fixed = pq_fixed_params_;

    CanonicalRational cr = *pq_;
    PolyZ factor;
    factor.coeffs = {param_const(-location), param_const(Cplx(1.0, 0.0))};   // z - location
    cr.P = poly_mul(cr.P, factor);
    cr.source = "(" + pq_original_source_ + ") * " + fmt_linear_factor(location);

    set_pq_backing(std::move(cr));
    pq_fixed_params_ = saved_fixed;
}

// -----------------------------------------------------------------------------
// 1e-12 absolute, matching pole_locations()'s own "same point" tolerance
// (rational.cpp's pole_locations, push_unique) -- this check exists to
// catch the SAME location told twice, not to reject a genuinely distinct
// nearby pole, so it stays exactly as tight as that existing convention.
constexpr double kPoleLocationSameTol = 1e-12;

bool RationalMap::pole_location_conflict(Cplx location) const {
    for (const auto& t : pole_) {
        if (!t.enabled || t.location_is_param) continue;
        if (std::abs(t.location - location) < kPoleLocationSameTol) return true;
    }
    if (std::abs(location) < kPoleLocationSameTol) {
        for (const auto& t : poly_) {
            if (t.enabled && t.exponent < 0) return true;
        }
    }
    return false;
}

std::size_t RationalMap::add_poly(Cplx coeff, int exponent, int param_power,
                                  std::string label) {
    if (exponent < 0) {
        throw std::invalid_argument(
            "poly terms cannot have a negative exponent (that represents a pole at the "
            "origin) -- use add_pole instead, so a pole has exactly one representation");
    }
    PolyTerm t;
    t.coeff = coeff;
    t.exponent = exponent;
    t.param_power = param_power;
    t.label = std::move(label);
    poly_.push_back(t);
    return poly_.size() - 1;
}

std::size_t RationalMap::add_pole(Cplx location, Cplx strength, int order,
                                  int param_power, std::string label) {
    if (pole_location_conflict(location)) {
        throw std::invalid_argument(
            "a pole already exists at " + fmt(location) + "; edit it instead of adding "
            "a duplicate");
    }
    PoleTerm t;
    t.location = location;
    t.strength = strength;
    t.order = order < 1 ? 1 : order;
    t.param_power = param_power;
    t.label = std::move(label);
    pole_.push_back(t);
    return pole_.size() - 1;
}

void RationalMap::remove_poly(std::size_t i) {
    if (i < poly_.size()) poly_.erase(poly_.begin() + static_cast<long>(i));
}
void RationalMap::remove_pole(std::size_t i) {
    if (i < pole_.size()) pole_.erase(pole_.begin() + static_cast<long>(i));
}
void RationalMap::clear() { poly_.clear(); pole_.clear(); }

// -----------------------------------------------------------------------------
namespace {
Cplx horner_c(const std::vector<Cplx>& c, Cplx z) {
    Cplx v(0.0, 0.0);
    for (std::size_t i = c.size(); i-- > 0;) v = v * z + c[i];
    return v;
}
}  // namespace

Cplx RationalMap::eval(Cplx z, Cplx a) const {
    if (pq_ && pq_reduction_.kind == PQReduction::Kind::Moving) {   // reduced at a: see pq_analysis_coeffs
        std::vector<Cplx> P, Q;
        pq_analysis_coeffs(a, P, Q);
        const Cplx den = horner_c(Q, z);
        if (den == Cplx(0.0, 0.0)) return Cplx(1e300, 0.0);
        return horner_c(P, z) / den;
    }
    if (pq_) {
        const auto params = pq_binding(pq_param_, a);
        const Cplx num = pq_->P.eval(z, params);
        const Cplx den = pq_->Q.eval(z, params);
        if (den == Cplx(0.0, 0.0)) return Cplx(1e300, 0.0);
        return num / den;
    }

    Cplx sum(0.0, 0.0);

    for (const auto& t : poly_) {
        if (!t.enabled) continue;
        sum += t.effective_coeff(a) * ipow(z, t.exponent);
    }
    for (const auto& t : pole_) {
        if (!t.enabled) continue;
        const Cplx d = z - t.effective_location(a);
        // A point exactly at a pole maps to infinity; signal it with a huge
        // value so the caller's escape test fires rather than producing NaN.
        if (d == Cplx(0.0, 0.0)) return Cplx(1e300, 0.0);
        sum += t.effective_strength(a) / ipow(d, t.order);
    }
    return sum;
}

Cplx RationalMap::deriv(Cplx z, Cplx a) const {
    if (pq_ && pq_reduction_.kind == PQReduction::Kind::Moving) {
        std::vector<Cplx> P, Q, dP, dQ;
        pq_analysis_coeffs(a, P, Q, &dP, &dQ);
        const Cplx q = horner_c(Q, z);
        if (q == Cplx(0.0, 0.0)) return Cplx(1e300, 0.0);
        return (horner_c(dP, z) * q - horner_c(P, z) * horner_c(dQ, z)) / (q * q);
    }
    if (pq_) {
        // (P'Q - PQ') / Q^2, closed form -- pq_dP_/pq_dQ_ are precomputed
        // once (set_pq_backing), not rebuilt symbolically on every call.
        const auto params = pq_binding(pq_param_, a);
        const Cplx P = pq_->P.eval(z, params);
        const Cplx Q = pq_->Q.eval(z, params);
        if (Q == Cplx(0.0, 0.0)) return Cplx(1e300, 0.0);
        const Cplx Pp = pq_dP_.eval(z, params);
        const Cplx Qp = pq_dQ_.eval(z, params);
        return (Pp * Q - P * Qp) / (Q * Q);
    }

    Cplx sum(0.0, 0.0);

    // d/dz [c z^e] = c e z^(e-1)
    for (const auto& t : poly_) {
        if (!t.enabled || t.exponent == 0) continue;
        sum += t.effective_coeff(a) * static_cast<double>(t.exponent) *
               ipow(z, t.exponent - 1);
    }
    // d/dz [s (z-p)^-m] = -m s (z-p)^-(m+1)
    for (const auto& t : pole_) {
        if (!t.enabled) continue;
        const Cplx d = z - t.effective_location(a);
        if (d == Cplx(0.0, 0.0)) return Cplx(1e300, 0.0);
        sum -= static_cast<double>(t.order) * t.effective_strength(a) /
               ipow(d, t.order + 1);
    }
    return sum;
}

// -----------------------------------------------------------------------------
// Forward-mode (dual-number) evaluation of a P/Q coefficient in the active
// parameter: (value, d value / d name). Exact -- a coefficient is a sum of
// products of parameters and constants (see ParamExpr).
namespace {
std::pair<Cplx, Cplx> dual_eval(const ParamExpr& e, const std::map<std::string, Cplx>& params,
                                const std::string& name) {
    using K = ParamExpr::Kind;
    switch (e.kind) {
        case K::Const: return {e.value, Cplx(0.0, 0.0)};
        case K::Param: {
            auto it = params.find(e.name);
            const Cplx v = it == params.end() ? Cplx(0.0, 0.0) : it->second;
            return {v, (!name.empty() && e.name == name) ? Cplx(1.0, 0.0) : Cplx(0.0, 0.0)};
        }
        case K::Add: {
            auto l = dual_eval(*e.lhs, params, name), r = dual_eval(*e.rhs, params, name);
            return {l.first + r.first, l.second + r.second};
        }
        case K::Sub: {
            auto l = dual_eval(*e.lhs, params, name), r = dual_eval(*e.rhs, params, name);
            return {l.first - r.first, l.second - r.second};
        }
        case K::Mul: {
            auto l = dual_eval(*e.lhs, params, name), r = dual_eval(*e.rhs, params, name);
            return {l.first * r.first, l.first * r.second + l.second * r.first};
        }
        case K::Neg: {
            auto l = dual_eval(*e.lhs, params, name);
            return {-l.first, -l.second};
        }
    }
    return {Cplx(0.0, 0.0), Cplx(0.0, 0.0)};
}

// p, p', p'' at z for ascending coefficients c (Horner).
void horner2(const std::vector<Cplx>& c, Cplx z, Cplx& p, Cplx& dp, Cplx& ddp) {
    p = dp = ddp = Cplx(0.0, 0.0);
    for (std::size_t k = c.size(); k-- > 0;) {
        ddp = ddp * z + 2.0 * dp;
        dp = dp * z + p;
        p = p * z + c[k];
    }
}
}  // namespace

MapJet RationalMap::jet(Cplx z, Cplx a) const {
    MapJet j;
    if (pq_) {
        std::vector<Cplx> P, Pa, Q, Qa;
        if (pq_reduction_.kind == PQReduction::Kind::Moving) {
            // Reduced at a; d/da by a central difference of the reduced
            // coefficients (the cancelled root moves with a, so there is no
            // single symbolic P/Q to differentiate). ~1e-10 relative.
            const double h = 1e-6 * std::max(1.0, std::abs(a));
            std::vector<Cplx> Pp, Qp, Pm, Qm;
            pq_analysis_coeffs(a + h, Pp, Qp);
            pq_analysis_coeffs(a - h, Pm, Qm);
            pq_analysis_coeffs(a, P, Q);
            if (Pp.size() != P.size() || Pm.size() != P.size() || Qp.size() != Q.size()
                || Qm.size() != Q.size())
                return j;
            for (std::size_t k = 0; k < P.size(); ++k) Pa.push_back((Pp[k] - Pm[k]) / (2.0 * h));
            for (std::size_t k = 0; k < Q.size(); ++k) Qa.push_back((Qp[k] - Qm[k]) / (2.0 * h));
        } else {
            const auto params = pq_binding(pq_param_, a);
            for (const auto& c : pq_->P.coeffs) {
                auto d = dual_eval(*c, params, pq_param_);
                P.push_back(d.first);
                Pa.push_back(d.second);
            }
            for (const auto& c : pq_->Q.coeffs) {
                auto d = dual_eval(*c, params, pq_param_);
                Q.push_back(d.first);
                Qa.push_back(d.second);
            }
        }
        Cplx p, p1, p2, q, q1, q2, pa, pa1, pa2, qa, qa1, qa2;
        horner2(P, z, p, p1, p2);
        horner2(Q, z, q, q1, q2);
        horner2(Pa, z, pa, pa1, pa2);
        horner2(Qa, z, qa, qa1, qa2);
        if (q == Cplx(0.0, 0.0)) return j;
        const Cplx q_2 = q * q, q_3 = q_2 * q;
        const Cplx num1 = p1 * q - p * q1;          // f_z  = num1 / q^2
        const Cplx num_a = pa * q - p * qa;         // f_a  = num_a / q^2
        j.f = p / q;
        j.fz = num1 / q_2;
        j.fzz = (p2 * q - p * q2) / q_2 - 2.0 * q1 * num1 / q_3;
        j.fa = num_a / q_2;
        j.fza = (pa1 * q + pa * q1 - p1 * qa - p * qa1) / q_2 - 2.0 * q1 * num_a / q_3;
        j.ok = true;
        return j;
    }
    Cplx f(0.0, 0.0), fz(0.0, 0.0), fzz(0.0, 0.0), fa(0.0, 0.0), fza(0.0, 0.0);
    // c a^q z^e: C = c a^q, C' = q c a^(q-1)
    for (const auto& t : poly_) {
        if (!t.enabled) continue;
        const Cplx C = t.effective_coeff(a);
        const Cplx Ca = t.param_power == 0 ? Cplx(0.0, 0.0)
                        : t.coeff * static_cast<double>(t.param_power) * ipow(a, t.param_power - 1);
        const double e = static_cast<double>(t.exponent);
        if (t.exponent < 0 && z == Cplx(0.0, 0.0)) return j;
        const Cplx ze = ipow(z, t.exponent);
        const Cplx ze1 = t.exponent == 0 ? Cplx(0.0, 0.0) : ipow(z, t.exponent - 1);
        const Cplx ze2 = (t.exponent == 0 || t.exponent == 1) ? Cplx(0.0, 0.0) : ipow(z, t.exponent - 2);
        f += C * ze;
        fz += C * e * ze1;
        fzz += C * e * (e - 1.0) * ze2;
        fa += Ca * ze;
        fza += Ca * e * ze1;
    }
    // S (z - L)^-m: S = s a^r, L = location or a.
    for (const auto& t : pole_) {
        if (!t.enabled) continue;
        const Cplx S = t.effective_strength(a);
        const Cplx Sa = t.param_power == 0 ? Cplx(0.0, 0.0)
                        : t.strength * static_cast<double>(t.param_power) * ipow(a, t.param_power - 1);
        const Cplx La = t.location_is_param ? Cplx(1.0, 0.0) : Cplx(0.0, 0.0);
        const Cplx u = z - t.effective_location(a);
        if (u == Cplx(0.0, 0.0)) return j;
        const double m = static_cast<double>(t.order);
        const Cplx um = ipow(u, -t.order), um1 = um / u, um2 = um1 / u;
        f += S * um;
        fz += -m * S * um1;
        fzz += m * (m + 1.0) * S * um2;
        fa += Sa * um + m * S * La * um1;
        fza += -m * Sa * um1 - m * (m + 1.0) * S * La * um2;
    }
    j = {f, fz, fzz, fa, fza, true};
    return j;
}

bool RationalMap::has_parameter() const {
    if (pq_) {
        if (pq_param_.empty()) return false;
        for (const auto* poly : {&pq_->P, &pq_->Q})
            for (const auto& c : poly->coeffs)
                if (references_param(c, pq_param_)) return true;
        return false;
    }
    for (const auto& t : poly_)
        if (t.enabled && t.param_power != 0) return true;
    for (const auto& t : pole_)
        if (t.enabled && (t.param_power != 0 || t.location_is_param)) return true;
    return false;
}

void RationalMap::fraction(Cplx a, std::vector<Cplx>& N, std::vector<Cplx>& D) const {
    if (pq_) {
        pq_analysis_coeffs(a, N, D);
        return;
    }
    const ClearedFraction frac = own_fraction(poly_, pole_, a);
    N = frac.numerator;
    D = frac.denominator;
}

// -----------------------------------------------------------------------------
bool RationalMap::pq_coefficients(Cplx a, std::vector<Cplx>& P, std::vector<Cplx>& Q) const {
    if (!pq_) return false;
    pq_analysis_coeffs(a, P, Q);
    return true;
}

CompiledMap RationalMap::compile(Cplx a) const {
    if (pq_ && pq_reduction_.kind == PQReduction::Kind::Moving) {
        CompiledMap c;
        compile_into(a, c);
        return c;
    }
    if (pq_) {
        CompiledMap c;
        c.is_pq_ = true;
        const auto params = pq_binding(pq_param_, a);
        c.pr_.reserve(pq_->P.coeffs.size());
        c.pi_.reserve(pq_->P.coeffs.size());
        for (const auto& coeff : pq_->P.coeffs) {
            const Cplx v = coeff->eval(params);
            c.pr_.push_back(v.real());
            c.pi_.push_back(v.imag());
        }
        c.qr_.reserve(pq_->Q.coeffs.size());
        c.qi_.reserve(pq_->Q.coeffs.size());
        for (const auto& coeff : pq_->Q.coeffs) {
            const Cplx v = coeff->eval(params);
            c.qr_.push_back(v.real());
            c.qi_.push_back(v.imag());
        }
        return c;
    }

    CompiledMap c;
    c.poly_.reserve(poly_.size());
    for (const auto& t : poly_) {
        if (!t.enabled) continue;
        const Cplx coeff = t.effective_coeff(a);
        c.poly_.push_back({coeff.real(), coeff.imag(), t.exponent});
    }
    c.pole_.reserve(pole_.size());
    for (const auto& t : pole_) {
        if (!t.enabled) continue;
        const Cplx loc = t.effective_location(a);
        const Cplx str = t.effective_strength(a);
        c.pole_.push_back({loc.real(), loc.imag(), str.real(), str.imag(), t.order});
    }
    return c;
}

// -----------------------------------------------------------------------------
// CompiledMap cold-path companions -- see the header.
// -----------------------------------------------------------------------------
namespace {
Cplx horner(const std::vector<double>& re, const std::vector<double>& im, Cplx z, Cplx* d) {
    Cplx v(0.0, 0.0), dv(0.0, 0.0);
    for (std::size_t k = re.size(); k-- > 0;) {
        dv = dv * z + v;
        v = v * z + Cplx(re[k], im[k]);
    }
    if (d) *d = dv;
    return v;
}
int top_nonzero(const std::vector<double>& re, const std::vector<double>& im) {
    for (std::size_t k = re.size(); k-- > 0;) if (re[k] != 0.0 || im[k] != 0.0) return static_cast<int>(k);
    return -1;
}
}  // namespace

Cplx CompiledMap::eval_c(Cplx z) const {
    double zr = z.real(), zi = z.imag();
    step(zr, zi);
    return {zr, zi};
}

Cplx CompiledMap::deriv_c(Cplx z) const {
    if (is_pq_) {
        Cplx dp, dq;
        const Cplx p = horner(pr_, pi_, z, &dp);
        const Cplx q = horner(qr_, qi_, z, &dq);
        if (q == Cplx(0.0, 0.0)) return {std::numeric_limits<double>::infinity(), 0.0};
        return (dp * q - p * dq) / (q * q);
    }
    Cplx d(0.0, 0.0);
    for (const auto& t : poly_) {
        if (t.exponent == 0) continue;
        d += Cplx(t.cr, t.ci) * static_cast<double>(t.exponent) *
             std::pow(z, static_cast<double>(t.exponent - 1));
    }
    for (const auto& t : pole_) {
        const Cplx w = z - Cplx(t.lr, t.li);
        if (w == Cplx(0.0, 0.0)) return {std::numeric_limits<double>::infinity(), 0.0};
        d -= Cplx(t.sr, t.si) * static_cast<double>(t.order) / std::pow(w, t.order + 1);
    }
    return d;
}

void CompiledMap::infinity_shape(bool& fixed, int& local_degree, Cplx& multiplier,
                                 Cplx& image) const {
    fixed = false;
    local_degree = 1;
    multiplier = Cplx(1.0, 0.0);
    image = Cplx(0.0, 0.0);
    int k;                // deg P - deg Q (f ~ c z^k at infinity)
    Cplx lead_ratio;      // c
    if (is_pq_) {
        const int dp = top_nonzero(pr_, pi_), dq = top_nonzero(qr_, qi_);
        if (dp < 0 || dq < 0) return;
        k = dp - dq;
        lead_ratio = Cplx(pr_[static_cast<std::size_t>(dp)], pi_[static_cast<std::size_t>(dp)]) /
                     Cplx(qr_[static_cast<std::size_t>(dq)], qi_[static_cast<std::size_t>(dq)]);
    } else {
        // Pole terms vanish at infinity; the highest-exponent poly terms decide.
        k = std::numeric_limits<int>::min();
        Cplx c(0.0, 0.0);
        for (const auto& t : poly_) {
            if (t.cr == 0.0 && t.ci == 0.0) continue;
            if (t.exponent > k) { k = t.exponent; c = Cplx(t.cr, t.ci); }
            else if (t.exponent == k) c += Cplx(t.cr, t.ci);
        }
        if (k == std::numeric_limits<int>::min() || c == Cplx(0.0, 0.0)) return;
        lead_ratio = c;
    }
    if (k >= 2) { fixed = true; local_degree = k; multiplier = Cplx(0.0, 0.0); return; }
    if (k == 1) { fixed = true; local_degree = 1; multiplier = Cplx(1.0, 0.0) / lead_ratio; return; }
    image = k == 0 ? lead_ratio : Cplx(0.0, 0.0);
}

void RationalMap::compile_into(Cplx a, CompiledMap& c) const {
    c.poly_.clear();
    c.pole_.clear();
    c.pr_.clear();
    c.pi_.clear();
    c.qr_.clear();
    c.qi_.clear();
    if (pq_ && pq_reduction_.kind == PQReduction::Kind::Moving) {   // reduced at a: see pq_analysis_coeffs
        c.is_pq_ = true;
        std::vector<Cplx> P, Q;
        pq_analysis_coeffs(a, P, Q);
        for (const Cplx& v : P) { c.pr_.push_back(v.real()); c.pi_.push_back(v.imag()); }
        for (const Cplx& v : Q) { c.qr_.push_back(v.real()); c.qi_.push_back(v.imag()); }
        return;
    }
    if (pq_) {
        c.is_pq_ = true;
        thread_local std::map<std::string, Cplx> params;
        if (pq_param_.empty()) params.clear();
        else if (params.size() != 1 || params.begin()->first != pq_param_) params = {{pq_param_, a}};
        else params.begin()->second = a;
        for (const auto& coeff : pq_->P.coeffs) {
            const Cplx v = coeff->eval(params);
            c.pr_.push_back(v.real());
            c.pi_.push_back(v.imag());
        }
        for (const auto& coeff : pq_->Q.coeffs) {
            const Cplx v = coeff->eval(params);
            c.qr_.push_back(v.real());
            c.qi_.push_back(v.imag());
        }
        return;
    }
    c.is_pq_ = false;
    for (const auto& t : poly_) {
        if (!t.enabled) continue;
        const Cplx coeff = t.effective_coeff(a);
        c.poly_.push_back({coeff.real(), coeff.imag(), t.exponent});
    }
    for (const auto& t : pole_) {
        if (!t.enabled) continue;
        const Cplx loc = t.effective_location(a);
        const Cplx str = t.effective_strength(a);
        c.pole_.push_back({loc.real(), loc.imag(), str.real(), str.imag(), t.order});
    }
}

// -----------------------------------------------------------------------------
int RationalMap::degree(Cplx a) const {
    if (pq_) {
        std::vector<Cplx> P, Q;
        pq_analysis_coeffs(a, P, Q);
        return std::max(effective_degree(Polynomial{P}), effective_degree(Polynomial{Q}));
    }

    // Clearing denominators: the denominator is the product of (z-p_j)^m_j
    // together with z^{|min negative exponent|}. The numerator degree is the
    // largest positive exponent plus the full denominator degree.
    int den_deg = 0;
    int min_neg = 0;
    for (const auto& t : poly_) {
        if (!t.enabled) continue;
        if (t.exponent < min_neg) min_neg = t.exponent;
    }
    den_deg += -min_neg;
    for (const auto& t : pole_) {
        if (t.enabled) den_deg += t.order;
    }

    int max_pos = 0;
    for (const auto& t : poly_) {
        if (t.enabled && t.exponent > max_pos) max_pos = t.exponent;
    }

    const int num_deg = max_pos + den_deg;
    (void)a;
    return std::max(num_deg, den_deg);
}

bool RationalMap::is_polynomial_structurally() const {
    if (pq_) {
        // Q is a nonzero constant (degree 0, i.e. at most one coefficient
        // -- PolyZ trims structurally-zero trailing entries, so an empty
        // or single-entry Q means no z-dependence at all) and P's
        // STRUCTURAL degree (coefficient count - 1) is >= 2. Both are
        // parameter-independent: which coefficient SLOTS exist doesn't
        // depend on evaluating any of them.
        // A factor that moves with a cancels per a (pq_analysis_coeffs);
        // whether what is left is a polynomial was settled from the
        // generic samples when it was detected.
        if (pq_reduction_.kind == PQReduction::Kind::Moving) return pq_reduction_.reduced_polynomial;
        if (pq_->Q.coeffs.size() > 1) return false;
        return pq_->P.coeffs.size() >= 3;
    }
    for (const auto& t : pole_) {
        if (t.enabled) return false;
    }
    for (const auto& t : poly_) {
        if (t.enabled && t.exponent < 0) return false;   // implies a pole at the origin
    }
    return degree(Cplx(0.0, 0.0)) >= 2;
}

std::vector<Cplx> RationalMap::pole_locations(Cplx a) const {
    if (pq_) {
        if (pq_poles_constant_) return pq_constant_poles_;   // see set_pq_backing
        std::vector<Cplx> Pa, Qa;
        pq_analysis_coeffs(a, Pa, Qa);
        const std::vector<Cplx> raw = roots(Polynomial{Qa});
        // roots() returns WITH multiplicity (a double pole comes back as
        // two numerically-close, not necessarily bit-identical, estimates
        // -- same Aberth-Ehrlich degradation distinct_critical_points()'s
        // own comment documents), but pole_locations() is DEDUPLICATED,
        // one entry per distinct location, with pole_orders() reporting
        // each one's own order (see its own contract). A RELATIVE
        // tolerance, matching distinct_critical_points()'s own default
        // (not the term-based path's 1e-12 absolute below, which exists
        // to catch an EXACT declared location told twice, not a
        // root-finder's own estimate spread).
        std::vector<Cplx> out;
        for (Cplx p : raw) {
            bool dup = false;
            for (Cplx q : out) {
                const double scale = std::max(1.0, std::max(std::abs(p), std::abs(q)));
                if (std::abs(p - q) < 1e-4 * scale) { dup = true; break; }
            }
            if (!dup) out.push_back(p);
        }
        return out;
    }

    std::vector<Cplx> out;
    auto push_unique = [&out](Cplx p) {
        for (const auto& q : out) if (std::abs(p - q) < 1e-12) return;
        out.push_back(p);
    };
    for (const auto& t : pole_) {
        if (t.enabled) push_unique(t.effective_location(a));
    }
    for (const auto& t : poly_) {
        if (t.enabled && t.exponent < 0) { push_unique(Cplx(0.0, 0.0)); break; }
    }
    return out;
}

std::vector<int> RationalMap::pole_orders(Cplx a) const {
    if (pq_) {
        std::vector<Cplx> P, Q;
        pq_analysis_coeffs(a, P, Q);
        std::vector<int> out;
        for (Cplx p : pole_locations(a)) {
            const int d_order = vanishing_order(Q, p);
            const int n_order = vanishing_order(P, p);
            out.push_back(std::max(0, d_order - n_order));
        }
        return out;
    }

    const ClearedFraction frac = own_fraction(poly_, pole_, a);
    std::vector<int> out;
    for (Cplx p : pole_locations(a)) {
        const int d_order = vanishing_order(frac.denominator, p);
        const int n_order = vanishing_order(frac.numerator, p);
        out.push_back(std::max(0, d_order - n_order));
    }
    return out;
}

// P'Q - PQ' (pq_-backed) or the term-based derivative's cleared numerator
// -- the ONE polynomial whose roots are the ordinary (non-pole,
// non-infinity) critical points at `a`. Factored out of critical_points()
// so Stage 2's distinct_critical_points_continued can build the SAME
// polynomial a continuation attempt needs to Newton-refine against,
// without duplicating this construction a second time.
std::vector<Cplx> RationalMap::deriv_numerator_poly(Cplx a) const {
    if (pq_) {
        std::vector<Cplx> P, Q, dP, dQ;
        pq_analysis_coeffs(a, P, Q, &dP, &dQ);
        return poly_add(poly_mul(dP, Q), poly_negate(poly_mul(P, dQ)));
    }

    // Transform the term lists into the derivative's: d/dz[c z^e] = c e
    // z^(e-1); d/dz[s (z-p)^-m] = -m s (z-p)^-(m+1). Same shape deriv() uses.
    std::vector<Monomial> dpolys;
    for (const auto& t : poly_) {
        if (!t.enabled || t.exponent == 0) continue;
        dpolys.push_back({t.effective_coeff(a) * static_cast<double>(t.exponent),
                          t.exponent - 1});
    }
    std::vector<PoleFactor> dpoles;
    for (const auto& t : pole_) {
        if (!t.enabled) continue;
        dpoles.push_back({t.effective_location(a), t.order + 1,
                          -static_cast<double>(t.order) * t.effective_strength(a)});
    }
    const ClearedFraction dfrac = clear_denominators(dpolys, dpoles);
    return dfrac.numerator;
}

// Appends the pole-copy and infinity contributions to `ordinary` (the
// already-found, already-pole-excluded zeros of deriv_numerator_poly(a)) --
// both closed-form/deterministic, never root-found, so both the cold
// critical_points() path and Stage 2's continuation path recompute them
// fresh every call and share this one assembly step rather than each
// re-deriving pole/infinity multiplicity bookkeeping independently.
std::vector<Cplx> RationalMap::assemble_critical_points(Cplx a,
                                                        const std::vector<Cplx>& ordinary) const {
    std::vector<Cplx> out = ordinary;
    const std::vector<Cplx> poles = pole_locations(a);

    if (pq_) {
        std::vector<Cplx> P, Q;
        pq_analysis_coeffs(a, P, Q);

        // ---- each pole of TRUE local order m contributes multiplicity m-1 --
        for (Cplx p : poles) {
            const int d_order = vanishing_order(Q, p);
            const int n_order = vanishing_order(P, p);
            const int true_order = d_order - n_order;
            for (int k = 1; k < true_order; ++k) out.push_back(p);
        }

        // ---- infinity contributes multiplicity |p-q|-1 when |p-q| >= 2 -----
        const int p_deg = effective_degree(Polynomial{P});
        const int q_deg = effective_degree(Polynomial{Q});
        if (p_deg >= 0 && q_deg >= 0) {
            const int diff = std::abs(p_deg - q_deg);
            if (diff >= 2) {
                const Cplx infinity(std::numeric_limits<double>::infinity(), 0.0);
                for (int k = 1; k < diff; ++k) out.push_back(infinity);
            }
        }
        return out;
    }

    // R's own numerator/denominator (not the derivative's) drive both
    // remaining sources: a pole is a critical point in its own right, and
    // whether infinity is critical depends on their degrees.
    const ClearedFraction frac = own_fraction(poly_, pole_, a);

    // ---- each pole of TRUE local order m contributes multiplicity m-1 --------
    // TRUE order, not the nominal order(s) of whichever term(s) happen to be
    // at that location: found from the actual constructed N(z)/D(z), so it
    // is correct even when multiple terms share a location (their orders do
    // not simply add) or when a pole's strength happens to vanish at this
    // particular `a` (no pole there at all, for this parameter value).
    for (Cplx p : poles) {
        const int d_order = vanishing_order(frac.denominator, p);
        const int n_order = vanishing_order(frac.numerator, p);
        const int true_order = d_order - n_order;
        for (int k = 1; k < true_order; ++k) out.push_back(p);
    }

    // ---- infinity contributes multiplicity |p-q|-1 when |p-q| >= 2 -----------
    // p, q = numerator/denominator degree after clearing denominators; a
    // shared spurious factor (as clear_denominators can introduce) affects
    // both equally, so the DIFFERENCE is correct even without reducing.
    const int p_deg = effective_degree(Polynomial{frac.numerator});
    const int q_deg = effective_degree(Polynomial{frac.denominator});
    if (p_deg >= 0 && q_deg >= 0) {
        const int diff = std::abs(p_deg - q_deg);
        if (diff >= 2) {
            const Cplx infinity(std::numeric_limits<double>::infinity(), 0.0);
            for (int k = 1; k < diff; ++k) out.push_back(infinity);
        }
    }

    return out;
}

std::vector<Cplx> RationalMap::critical_points(Cplx a) const {
    const std::vector<Cplx> poles = pole_locations(a);
    const std::vector<Cplx> candidates = roots(Polynomial{deriv_numerator_poly(a)});
    return assemble_critical_points(a, exclude_pole_coincident(candidates, poles));
}

std::vector<Cplx> RationalMap::distinct_critical_points(Cplx a, double rel_tol) const {
    return dedup_points(critical_points(a), rel_tol);
}

// -----------------------------------------------------------------------------
// Stage 2: spatial continuation.
// -----------------------------------------------------------------------------
ContinuedCriticalPoints RationalMap::distinct_critical_points_continued(
    Cplx a, const std::vector<Cplx>& predictor, double rel_tol) const {
    constexpr double kCollapseRelTol = 1e-9;   // "did two refined roots merge" -- a tight,
                                               // numerical-noise-only tolerance, deliberately
                                               // NOT rel_tol (distinct_critical_points' own
                                               // dedup radius, which is meant to be loose
                                               // enough to catch a genuine multiple root)

    const std::vector<Cplx> deriv_num = deriv_numerator_poly(a);
    const Polynomial deriv_poly{deriv_num};
    const int expected_n = effective_degree(deriv_poly);

    auto cold = [&]() -> ContinuedCriticalPoints {
        const std::vector<Cplx> ordinary =
            expected_n <= 0 ? std::vector<Cplx>{}
                            : exclude_pole_coincident(roots(deriv_poly), pole_locations(a));
        return {dedup_points(assemble_critical_points(a, ordinary), rel_tol), ordinary, false};
    };

    if (expected_n <= 0 || static_cast<int>(predictor.size()) != expected_n) return cold();

    std::vector<Cplx> refined;
    refined.reserve(predictor.size());
    for (Cplx guess : predictor) {
        const NewtonRefineResult r = newton_refine(deriv_poly, guess);
        if (!r.converged) return cold();
        refined.push_back(r.z);
    }
    if (has_collapsed_pair(refined, kCollapseRelTol)) return cold();

    const std::vector<Cplx> poles = pole_locations(a);
    const std::vector<Cplx> surviving = exclude_pole_coincident(refined, poles);
    if (surviving.size() != refined.size()) return cold();   // a refined root landed on a pole

    return {dedup_points(assemble_critical_points(a, refined), rel_tol), refined, true};
}

bool RationalMap::critical_points_constant() const {
    if (pq_) {
        if (pq_param_.empty()) return true;   // no free parameter at all
        // Q must not reference the parameter anywhere: a pole is a
        // critical point in its own right, so its location/order moving
        // with `a` disqualifies it outright (mirrors the term-based
        // path's own pole check below).
        for (const auto& c : pq_->Q.coeffs) {
            if (references_param(c, pq_param_)) return false;
        }
        // P must not reference the parameter EXCEPT possibly its degree-0
        // (constant) coefficient, and only when Q is a constant: then
        // f = P/Q is a sum whose constant term never reaches f' -- the
        // term-based path's exponent==0 exemption. With a non-constant Q
        // that coefficient DOES reach the derivative numerator P'Q - PQ'
        // (through -P Q'): z^2 + a/z = (z^3 + a)/z has critical points
        // (a/2)^(1/3), which move with a.
        bool q_is_constant = true;
        for (std::size_t k = 1; k < pq_->Q.coeffs.size(); ++k) {
            if (!pq_->Q.coeffs[k]->is_zero_literal()) { q_is_constant = false; break; }
        }
        for (std::size_t k = q_is_constant ? 1 : 0; k < pq_->P.coeffs.size(); ++k) {
            if (references_param(pq_->P.coeffs[k], pq_param_)) return false;
        }
        return true;
    }
    // Only terms that survive into the derivative (exponent != 0) can move
    // an ordinary critical point; a param-dependent exponent==0 term (e.g.
    // mandelbrot()'s "+ a") never reaches it. See the header comment for the
    // (deliberate, narrow) degenerate case this doesn't cover.
    for (const auto& t : poly_) {
        if (!t.enabled) continue;
        if (t.exponent != 0 && t.param_power != 0) return false;
    }
    // A pole is a critical point in its own right (critical_points()'s
    // second source), so its location moving with `a` -- or its TRUE order
    // changing because its strength does -- both disqualify it outright.
    for (const auto& t : pole_) {
        if (!t.enabled) continue;
        if (t.param_power != 0 || t.location_is_param) return false;
    }
    return true;
}

// -----------------------------------------------------------------------------
// Free vs structurally pre-fixed critical points -- see FreeCriticalStructure
// in the header for the rule this implements.
// -----------------------------------------------------------------------------
namespace {
// Three parameter values with no special meaning: irrational-looking,
// spread over the unit disc, none on the real axis, none a root of unity.
// A property that holds at all three is (generically) structural.
const Cplx kGenericParams[3] = {Cplx(0.3711, 0.2179), Cplx(-0.5813, 0.4417),
                                Cplx(0.2269, -0.7351)};

bool finite_cplx(Cplx z) { return std::isfinite(z.real()) && std::isfinite(z.imag()); }

double chordal_dist(Cplx z, Cplx w) {
    const bool zi = !finite_cplx(z), wi = !finite_cplx(w);
    if (zi && wi) return 0.0;
    if (zi) return 2.0 / std::sqrt(1.0 + std::norm(w));
    if (wi) return 2.0 / std::sqrt(1.0 + std::norm(z));
    return 2.0 * std::abs(z - w) / std::sqrt((1.0 + std::norm(z)) * (1.0 + std::norm(w)));
}

bool near_rel(Cplx z, Cplx w, double rel_tol) {
    return std::abs(z - w) < rel_tol * std::max(1.0, std::max(std::abs(z), std::abs(w)));
}
}  // namespace

FreeCriticalStructure RationalMap::free_critical_structure() const {
    // static: used inside a non-capturing lambda below, which MSVC (C3493)
    // only allows for a variable with static storage duration.
    static constexpr double kSameLocation = 1e-6;   // relative; a multiple root's estimates spread ~1e-5..1e-6
    constexpr double kFixedTol     = 1e-7;   // chordal; "f(w) == w"

    FreeCriticalStructure s;
    std::vector<Cplx> crit[3];
    std::vector<Cplx> poles[3];
    bool inf_fixed[3] = {false, false, false};
    for (int i = 0; i < 3; ++i) {
        crit[i] = distinct_critical_points(kGenericParams[i]);
        poles[i] = pole_locations(kGenericParams[i]);
        for (const FixedPoint& fp : fixed_points(kGenericParams[i])) {
            if (!finite_cplx(fp.point)) inf_fixed[i] = true;
        }
    }
    const bool inf_fixed_all = inf_fixed[0] && inf_fixed[1] && inf_fixed[2];
    s.exclude_infinity = inf_fixed_all;
    s.exclude_poles = inf_fixed_all;

    auto is_pole = [](Cplx z, const std::vector<Cplx>& ps) {
        for (Cplx p : ps) if (near_rel(z, p, kSameLocation)) return true;
        return false;
    };

    // Finite, non-pole candidates from the first generic parameter; each must
    // reappear at the same location at the other two, pre-fixed onto the
    // same target every time.
    for (Cplx c : crit[0]) {
        if (!finite_cplx(c) || is_pole(c, poles[0])) continue;
        bool excluded = true;
        Cplx target0(0.0, 0.0);
        for (int i = 0; i < 3 && excluded; ++i) {
            const Cplx a = kGenericParams[i];
            bool present = false;
            for (Cplx ci : crit[i]) if (finite_cplx(ci) && near_rel(c, ci, kSameLocation)) present = true;
            if (!present) { excluded = false; break; }

            const Cplx w = eval(c, a);
            bool prefixed;
            if (!finite_cplx(w) || std::abs(w) > 1e12) {
                prefixed = inf_fixed[i];
            } else {
                prefixed = chordal_dist(eval(w, a), w) < kFixedTol;
            }
            if (!prefixed) { excluded = false; break; }
            const Cplx target = finite_cplx(w) && std::abs(w) <= 1e12
                                    ? w : Cplx(std::numeric_limits<double>::infinity(), 0.0);
            if (i == 0) target0 = target;
            else if (chordal_dist(target, target0) > kFixedTol) excluded = false;
        }
        if (excluded) s.excluded_finite.push_back(c);
    }

    for (int i = 0; i < 3; ++i) {
        const int n = static_cast<int>(free_critical_points(kGenericParams[i], crit[i], s).size());
        s.generic_free_count = std::max(s.generic_free_count, n);
    }
    return s;
}

std::vector<Cplx> RationalMap::free_critical_points(Cplx a, const std::vector<Cplx>& distinct,
                                                    const FreeCriticalStructure& s) const {
    constexpr double kMatch = 1e-4;   // distinct_critical_points' own dedup radius
    std::vector<Cplx> poles;
    if (s.exclude_poles && !is_polynomial_structurally()) poles = pole_locations(a);

    std::vector<Cplx> out;
    out.reserve(distinct.size());
    for (Cplx z : distinct) {
        if (!finite_cplx(z)) {
            if (!s.exclude_infinity) out.push_back(z);
            continue;
        }
        bool drop = false;
        for (Cplx p : poles) if (near_rel(z, p, 1e-6)) { drop = true; break; }
        for (Cplx e : s.excluded_finite) if (!drop && near_rel(z, e, kMatch)) { drop = true; break; }
        if (!drop) out.push_back(z);
    }
    return out;
}

// -----------------------------------------------------------------------------
// Critical-point labelling -- see CriticalLabelBase in the header for the
// convention this implements.
// -----------------------------------------------------------------------------
namespace {
constexpr double kLabelCollapse = 1e-9;   // relative: "two tracked points merged"

double round9(double v) { return std::round(v * 1e9) / 1e9; }

void sort_re_im(std::vector<Cplx>& v) {
    std::stable_sort(v.begin(), v.end(), [](Cplx x, Cplx y) {
        const bool xi = !finite_cplx(x), yi = !finite_cplx(y);
        if (xi != yi) return yi;              // finite before infinite
        if (xi) return false;
        const double xr = round9(x.real()), yr = round9(y.real());
        if (xr != yr) return xr < yr;
        return round9(x.imag()) < round9(y.imag());
    });
}

// Plain Newton on an ascending coefficient vector; converged iff the last
// correction is below 1e-13 relative within `iters` steps.
bool newton_poly(const std::vector<Cplx>& c, Cplx& z, int iters) {
    for (int it = 0; it < iters; ++it) {
        Cplx v(0.0, 0.0), dv(0.0, 0.0);
        for (std::size_t k = c.size(); k-- > 0;) {
            dv = dv * z + v;
            v = v * z + c[k];
        }
        if (std::abs(dv) < 1e-300) return false;
        const Cplx dz = v / dv;
        z -= dz;
        if (!finite_cplx(z)) return false;
        if (std::abs(dz) <= 1e-13 * std::max(1.0, std::abs(z))) return true;
    }
    return false;
}

double min_separation(const std::vector<Cplx>& pts, std::size_t i) {
    double m = std::numeric_limits<double>::infinity();
    for (std::size_t j = 0; j < pts.size(); ++j) {
        if (j != i) m = std::min(m, std::abs(pts[i] - pts[j]));
    }
    return m;
}
}  // namespace

void PolyCoeffsInA::eval(Cplx a, std::vector<Cplx>& out) const {
    out.resize(static_cast<std::size_t>(z_terms));
    for (int k = 0; k < z_terms; ++k) {
        const Cplx* c = &coef[static_cast<std::size_t>(k * a_terms)];
        Cplx v(0.0, 0.0);
        for (int j = a_terms - 1; j >= 0; --j) v = v * a + c[j];   // Horner in a
        out[static_cast<std::size_t>(k)] = v;
    }
}

namespace {
// Fits sample(a) -- a coefficient vector in z whose entries are polynomials
// in a -- from 16 samples on |a| = 1, and accepts the fit only if it
// reproduces sample() at four other parameters (|a| up to ~4) to 1e-10
// relative. See PolyCoeffsInA.
template <typename Sample>
PolyCoeffsInA fit_coeffs_in_a(Sample&& sample) {
    constexpr int M = 16;
    PolyCoeffsInA f;
    std::vector<std::vector<Cplx>> samples(M);
    std::size_t zt = 0;
    const double two_pi = 2.0 * std::acos(-1.0);
    for (int m = 0; m < M; ++m) {
        if (!sample(std::polar(1.0, two_pi * m / M), samples[static_cast<std::size_t>(m)])) return f;
        zt = std::max(zt, samples[static_cast<std::size_t>(m)].size());
    }
    if (zt == 0) return f;
    for (auto& v : samples) v.resize(zt, Cplx(0.0, 0.0));

    // Discrete Fourier inversion on the unit circle: c_j = (1/M) sum_m f(w^m) w^{-jm}.
    std::vector<Cplx> coef(zt * M, Cplx(0.0, 0.0));
    int a_terms = 1;
    for (std::size_t k = 0; k < zt; ++k) {
        double scale = 0.0;
        for (int j = 0; j < M; ++j) {
            Cplx acc(0.0, 0.0);
            for (int m = 0; m < M; ++m) {
                acc += samples[static_cast<std::size_t>(m)][k] * std::polar(1.0, -two_pi * j * m / M);
            }
            coef[k * M + static_cast<std::size_t>(j)] = acc / static_cast<double>(M);
            scale = std::max(scale, std::abs(acc) / M);
        }
        for (int j = 0; j < M; ++j) {   // round-off from the transform is not a coefficient
            Cplx& c = coef[k * M + static_cast<std::size_t>(j)];
            if (std::abs(c) <= 1e-13 * scale) c = Cplx(0.0, 0.0);   // <=: an all-zero row has scale 0
            else a_terms = std::max(a_terms, j + 1);
        }
    }
    if (a_terms >= M) return f;   // degree in a too high to have been captured: not polynomial
    f.z_terms = static_cast<int>(zt);
    f.a_terms = a_terms;
    f.coef.resize(zt * static_cast<std::size_t>(a_terms));
    for (std::size_t k = 0; k < zt; ++k)
        for (int j = 0; j < a_terms; ++j)
            f.coef[k * static_cast<std::size_t>(a_terms) + static_cast<std::size_t>(j)] =
                coef[k * M + static_cast<std::size_t>(j)];

    // Verify away from the sampling circle, including |a| ~ 4.
    const Cplx checks[4] = {Cplx(0.0, 0.0), Cplx(0.3711, 0.2179), Cplx(2.3, -1.7), Cplx(-4.1, 0.6)};
    std::vector<Cplx> got, want;
    for (const Cplx& a : checks) {
        if (!sample(a, want)) { f.valid = false; return f; }
        want.resize(zt, Cplx(0.0, 0.0));
        f.valid = true;
        f.eval(a, got);
        double mx = 1.0;
        for (const Cplx& w : want) mx = std::max(mx, std::abs(w));
        for (std::size_t k = 0; k < zt; ++k) {
            if (!(std::abs(got[k] - want[k]) <= 1e-10 * mx)) { f.valid = false; return f; }
        }
    }
    return f;
}
}  // namespace

DerivNumeratorInA RationalMap::compile_deriv_numerator_in_a() const {
    return fit_coeffs_in_a([this](Cplx a, std::vector<Cplx>& out) {
        out = deriv_numerator_poly(a);
        return true;
    });
}

PolyCoeffsInA RationalMap::compile_polynomial_coefficients_in_a() const {
    if (!is_polynomial_structurally()) return {};
    return fit_coeffs_in_a([this](Cplx a, std::vector<Cplx>& out) {
        return polynomial_coefficients(a, out);
    });
}

CriticalLabelBase RationalMap::critical_label_base() const {
    CriticalLabelBase b;
    b.fast = compile_deriv_numerator_in_a();
    b.free_s = free_critical_structure();
    b.constant = critical_points_constant();
    b.closed_form_free = !b.free_s.exclude_infinity ||
                         (!b.free_s.exclude_poles && !is_polynomial_structurally());

    // Free tracked points at a candidate base: ordinary roots of the
    // derivative numerator, deduplicated, minus pole-coincident and
    // structurally pre-fixed ones.
    auto tracked_at = [this, &b](Cplx a, int& deg) {
        const std::vector<Cplx> num = deriv_numerator_poly(a);
        deg = effective_degree(Polynomial{num});
        std::vector<Cplx> ord = deg > 0 ? exclude_pole_coincident(roots(Polynomial{num}),
                                                                  pole_locations(a))
                                        : std::vector<Cplx>{};
        ord = dedup_points(ord, 1e-4);
        std::vector<Cplx> out;
        for (Cplx z : ord) {
            bool excluded = false;
            for (Cplx e : b.free_s.excluded_finite) if (near_rel(z, e, 1e-4)) excluded = true;
            if (!excluded) out.push_back(z);
        }
        return out;
    };

    Cplx a = b.a_star;
    int best_n = -1;   // keeps the best-separated candidate if all 40 fail (never seen)
    for (int attempt = 0; attempt < 40; ++attempt) {
        int deg = 0;
        std::vector<Cplx> pts = tracked_at(a, deg);
        bool separated = true;
        for (std::size_t i = 0; i < pts.size() && separated; ++i) {
            for (std::size_t j = i + 1; j < pts.size(); ++j) {
                if (near_rel(pts[i], pts[j], 1e-6)) { separated = false; break; }
            }
        }
        if (separated && static_cast<int>(pts.size()) > best_n) {
            best_n = static_cast<int>(pts.size());
            b.a_star = a;
            b.points = pts;
            b.expected_degree = deg;
        }
        if (separated) break;   // nothing near-collided here: this is a*
        a += Cplx(0.0, 0.0137);
    }
    sort_re_im(b.points);
    return b;
}

bool RationalMap::continue_critical_labels(const CriticalLabelBase& base, Cplx from_a,
                                           const std::vector<Cplx>& from_pts, Cplx to_a,
                                           std::vector<Cplx>& out) const {
    if (from_pts.empty()) { out.clear(); return true; }
    const Cplx delta = to_a - from_a;
    std::vector<Cplx> pts = from_pts, prev_pts, next;
    double t = 0.0, prev_h = 0.0;
    double h = std::abs(delta) > 0.0 ? 1.0 : 0.0;
    if (h == 0.0) { out = pts; return true; }
    int guard = 0;
    Polynomial numpoly;                 // reused buffer: no allocation per step
    std::vector<Cplx>& num = numpoly.coeffs;
    std::vector<Cplx> num_p, num_m;                       // velocity guard, below
    std::vector<double> speed(pts.size());
    auto eval_num = [&](Cplx at, std::vector<Cplx>& out) {
        if (base.fast.valid) base.fast.eval(at, out);
        else out = deriv_numerator_poly(at);
    };
    auto horner = [](const std::vector<Cplx>& c, Cplx z, Cplx& v, Cplx& dv) {
        v = Cplx(0.0, 0.0); dv = Cplx(0.0, 0.0);
        for (std::size_t k = c.size(); k-- > 0;) { dv = dv * z + v; v = v * z + c[k]; }
    };
    bool speed_valid = false;
    while (t < 1.0) {
        if (++guard > 4000 || h < 1e-7) return false;
        const double t1 = std::min(1.0, t + h);
        const double step = t1 - t;
        const Cplx at = from_a + delta * t1;

        // VELOCITY GUARD. The end-of-step check below (a point may not move
        // more than a quarter of its separation) only sees where a step
        // LANDS: one long step can pass a collision and land each point on
        // the other's root, close enough to its own old position to pass
        // (z^3 + a^2 z + a, a* -> -1.13 a*: the whole segment in ONE step,
        // labels swapped over a wedge no cut ray explains). So the first-
        // order movement |dz/dt| * step, dz/dt = -delta * N_a(z) / N_z(z) at
        // the step's start, must also stay within that quarter: steps shrink
        // with the separation as the segment passes a collision.
        if (!speed_valid) {
            const Cplx a0 = from_a + delta * t;
            const double eps = 1e-6 * std::max(1.0, std::abs(a0));
            eval_num(a0 + eps, num_p);
            eval_num(a0 - eps, num_m);
            eval_num(a0, num);
            for (std::size_t i = 0; i < pts.size(); ++i) {
                Cplx vp, dvp, vm, dvm, v0, dv0;
                horner(num_p, pts[i], vp, dvp);
                horner(num_m, pts[i], vm, dvm);
                horner(num, pts[i], v0, dv0);
                const Cplx na = (vp - vm) / (2.0 * eps);
                speed[i] = std::abs(dv0) > 0.0 ? std::abs(delta * na / dv0)
                                               : std::numeric_limits<double>::infinity();
            }
            speed_valid = true;
        }
        bool slow = true;
        for (std::size_t i = 0; i < pts.size() && slow; ++i) {
            const double sep = min_separation(pts, i);
            if (std::isfinite(sep) && !(speed[i] * step <= 0.25 * sep)) slow = false;
        }
        if (!slow) { h *= 0.5; continue; }

        eval_num(at, num);
        if (effective_degree(numpoly) != base.expected_degree) return false;

        next.resize(pts.size());
        bool ok = true;
        for (std::size_t i = 0; i < pts.size() && ok; ++i) {
            Cplx z = pts[i];
            if (prev_h > 0.0) z += (pts[i] - prev_pts[i]) * (step / prev_h);   // secant predictor
            if (!newton_poly(num, z, 8)) { ok = false; break; }
            // No jumping to a neighbouring root: the corrected point must stay
            // within a quarter of this point's distance to its nearest neighbour.
            const double sep = min_separation(pts, i);
            if (std::isfinite(sep) && std::abs(z - pts[i]) > 0.25 * sep) ok = false;
            next[i] = z;
        }
        if (ok) {
            for (std::size_t i = 0; i < next.size() && ok; ++i) {
                for (std::size_t j = i + 1; j < next.size(); ++j) {
                    if (near_rel(next[i], next[j], kLabelCollapse)) { ok = false; break; }
                }
            }
        }
        if (!ok) { h *= 0.5; continue; }
        prev_pts.swap(pts);
        prev_h = step;
        pts.swap(next);
        t = t1;
        speed_valid = false;
        h = std::min(0.5, 2.0 * h);
    }
    out = std::move(pts);
    return true;
}

std::vector<Cplx> RationalMap::assemble_labels(Cplx a, const CriticalLabelBase& base,
                                               std::vector<Cplx> tracked, bool sort_tracked) const {
    if (sort_tracked) sort_re_im(tracked);
    if (!base.closed_form_free) return tracked;
    std::vector<Cplx> extra = free_critical_points(
        a, dedup_points(assemble_critical_points(a, {}), 1e-4), base.free_s);
    sort_re_im(extra);
    tracked.insert(tracked.end(), extra.begin(), extra.end());
    return tracked;
}

std::vector<Cplx> RationalMap::critical_point_labels(Cplx a, const CriticalLabelBase& base) const {
    if (base.constant) return assemble_labels(a, base, base.points, false);
    std::vector<Cplx> tracked;
    if (continue_critical_labels(base, base.a_star, base.points, a, tracked)) {
        return assemble_labels(a, base, std::move(tracked), false);
    }
    // Fallback (the pixel is on a cut, or the root count changed): the base
    // rule applied at `a` itself.
    std::vector<Cplx> ord = exclude_pole_coincident(roots(Polynomial{deriv_numerator_poly(a)}),
                                                    pole_locations(a));
    ord = dedup_points(ord, 1e-4);
    std::vector<Cplx> free_ord;
    for (Cplx z : ord) {
        bool excluded = false;
        for (Cplx e : base.free_s.excluded_finite) if (near_rel(z, e, 1e-4)) excluded = true;
        if (!excluded) free_ord.push_back(z);
    }
    return assemble_labels(a, base, std::move(free_ord), true);
}

std::vector<Cplx> RationalMap::critical_point_labels(Cplx a) const {
    return critical_point_labels(a, critical_label_base());
}

bool RationalMap::polynomial_coefficients(Cplx a, std::vector<Cplx>& out) const {
    if (!is_polynomial_structurally()) return false;
    std::vector<Cplx> c;
    if (pq_) {
        std::vector<Cplx> Q;
        pq_analysis_coeffs(a, c, Q);
        const Cplx q0 = Q.empty() ? Cplx(1.0, 0.0) : Q[0];
        if (q0 != Cplx(1.0, 0.0)) for (Cplx& v : c) v /= q0;
    } else {
        for (const auto& t : poly_) {
            if (!t.enabled) continue;
            const std::size_t k = static_cast<std::size_t>(t.exponent);
            if (c.size() <= k) c.resize(k + 1, Cplx(0.0, 0.0));
            c[k] += t.effective_coeff(a);
        }
    }
    while (!c.empty() && c.back() == Cplx(0.0, 0.0)) c.pop_back();
    out = std::move(c);
    return true;
}

// P(z) - z*Q(z) (pq_-backed) or N(z) - z*D(z) after clearing denominators
// (term-based) -- the ONE polynomial whose roots are the finite fixed-point
// candidates at `a`. Factored out of fixed_points() for the same reason as
// deriv_numerator_poly above: Stage 2's fixed_points_continued needs the
// SAME polynomial to Newton-refine against.
std::vector<Cplx> RationalMap::fixed_point_poly(Cplx a) const {
    if (pq_) {
        std::vector<Cplx> P, Q;
        pq_analysis_coeffs(a, P, Q);
        return poly_add(P, poly_negate(poly_shift(Q, 1)));
    }
    const ClearedFraction frac = own_fraction(poly_, pole_, a);
    return poly_add(frac.numerator, poly_negate(poly_shift(frac.denominator, 1)));
}

// Appends {z, deriv(z,a)} for each already-pole-excluded finite candidate,
// then the infinity fixed point (closed-form/deterministic, never root-
// found) when R(infinity) == infinity -- shared by the cold fixed_points()
// path and Stage 2's fixed_points_continued for the same reason
// assemble_critical_points is shared above.
namespace {
// A k-fold fixed point comes back from the root finder as k estimates about
// eps^(1/k) apart. Report it once: its polished cluster point (root_clusters,
// forms.cpp), multiplicity k, multiplier exactly 1 (f(z) - z has a multiple
// root iff f'(z) = 1). Only within kMultipleBound * eps^(1/k): distinct
// near-parabolic fixed points farther apart than that are real and stay
// separate. Candidates are left untouched (bit-identical) unless two lie
// within 1e-2 of each other, so a generic map pays nothing for this.
constexpr double kMultipleBound = 16.0;

void merge_multiple_fixed_points(const std::vector<Cplx>& fixed_poly, std::vector<FixedPoint>& pts) {
    bool close = false;
    for (std::size_t i = 0; i < pts.size() && !close; ++i)
        for (std::size_t j = i + 1; j < pts.size(); ++j) {
            const double scale = std::max(1.0, std::max(std::abs(pts[i].point), std::abs(pts[j].point)));
            if (std::abs(pts[i].point - pts[j].point) < 1e-2 * scale) { close = true; break; }
        }
    if (!close) return;
    const double eps = std::numeric_limits<double>::epsilon();
    for (const RootCluster& c : root_clusters(fixed_poly)) {
        if (c.multiplicity < 2) continue;
        const double bound = kMultipleBound * std::pow(eps, 1.0 / c.multiplicity)
                             * std::max(1.0, std::abs(c.point));
        std::vector<std::pair<double, std::size_t>> near;
        for (std::size_t i = 0; i < pts.size(); ++i) {
            if (pts[i].multiplicity != 1) continue;
            const double d = std::abs(pts[i].point - c.point);
            if (d <= bound) near.push_back({d, i});
        }
        if (static_cast<int>(near.size()) < c.multiplicity) continue;
        std::sort(near.begin(), near.end());
        near.resize(static_cast<std::size_t>(c.multiplicity));
        std::size_t first = pts.size();
        for (const auto& n : near) first = std::min(first, n.second);
        std::vector<FixedPoint> merged;
        for (std::size_t i = 0; i < pts.size(); ++i) {
            bool gone = false;
            for (const auto& n : near) if (n.second == i) gone = true;
            if (i == first) merged.push_back({c.point, Cplx(1.0, 0.0), c.multiplicity});
            else if (!gone) merged.push_back(pts[i]);
        }
        pts = std::move(merged);
    }
}
}  // namespace

std::vector<FixedPoint> RationalMap::assemble_fixed_points(
    Cplx a, const std::vector<Cplx>& finite_candidates) const {
    std::vector<FixedPoint> out;
    for (Cplx z : finite_candidates) out.push_back({z, deriv(z, a)});
    if (out.size() >= 2) merge_multiple_fixed_points(fixed_point_poly(a), out);

    // Infinity is fixed iff R(infinity) == infinity, i.e. the numerator
    // degree p exceeds the denominator degree q after clearing
    // denominators. Its multiplier comes from the w=1/z chart: writing
    // R(z) ~ (N_lead/D_lead) z^(p-q) for large z, R~(w) = 1/R(1/w) ~
    // (D_lead/N_lead) w^(p-q), so R~'(0) is 0 when p-q >= 2 (matching
    // critical_points()'s infinity rule -- consistent, since a fixed point
    // with multiplier 0 is by definition also critical) and D_lead/N_lead
    // when p-q == 1 (an ordinary, non-critical fixed point at infinity).
    if (pq_) {
        std::vector<Cplx> P, Q;
        pq_analysis_coeffs(a, P, Q);
        const int p_deg = effective_degree(Polynomial{P});
        const int q_deg = effective_degree(Polynomial{Q});
        if (p_deg > q_deg) {
            const int diff = p_deg - q_deg;
            const Cplx multiplier = diff >= 2
                ? Cplx(0.0, 0.0)
                : Q[static_cast<std::size_t>(q_deg)] / P[static_cast<std::size_t>(p_deg)];
            out.push_back({Cplx(std::numeric_limits<double>::infinity(), 0.0), multiplier});
        }
        return out;
    }

    const ClearedFraction frac = own_fraction(poly_, pole_, a);
    const int p_deg = effective_degree(Polynomial{frac.numerator});
    const int q_deg = effective_degree(Polynomial{frac.denominator});
    if (p_deg > q_deg) {
        const int diff = p_deg - q_deg;
        const Cplx multiplier = diff >= 2
            ? Cplx(0.0, 0.0)
            : frac.denominator[static_cast<std::size_t>(q_deg)] /
              frac.numerator[static_cast<std::size_t>(p_deg)];
        out.push_back({Cplx(std::numeric_limits<double>::infinity(), 0.0), multiplier});
    }
    return out;
}

std::vector<FixedPoint> RationalMap::fixed_points(Cplx a) const {
    // Same reasoning as critical_points()'s pole exclusion: an unreduced
    // denominator (redundant same-location terms) can make a genuine pole
    // look, algebraically, like it solves N(z)-zD(z)=0 too. A true pole is
    // never actually a fixed point (R is not defined there), so filter it
    // out the same way.
    const std::vector<Cplx> poles = pole_locations(a);
    const std::vector<Cplx> candidates = roots(Polynomial{fixed_point_poly(a)});
    return assemble_fixed_points(a, exclude_pole_coincident(candidates, poles));
}

ContinuedFixedPoints RationalMap::fixed_points_continued(Cplx a,
                                                         const std::vector<Cplx>& predictor) const {
    constexpr double kCollapseRelTol = 1e-9;   // see distinct_critical_points_continued's own note

    const Polynomial poly{fixed_point_poly(a)};
    const int expected_n = effective_degree(poly);

    auto cold = [&]() -> ContinuedFixedPoints {
        const std::vector<Cplx> finite =
            expected_n <= 0 ? std::vector<Cplx>{}
                            : exclude_pole_coincident(roots(poly), pole_locations(a));
        return {assemble_fixed_points(a, finite), finite, false};
    };

    if (expected_n <= 0 || static_cast<int>(predictor.size()) != expected_n) return cold();

    std::vector<Cplx> refined;
    refined.reserve(predictor.size());
    for (Cplx guess : predictor) {
        const NewtonRefineResult r = newton_refine(poly, guess);
        if (!r.converged) return cold();
        refined.push_back(r.z);
    }
    if (has_collapsed_pair(refined, kCollapseRelTol)) return cold();

    const std::vector<Cplx> poles = pole_locations(a);
    const std::vector<Cplx> surviving = exclude_pole_coincident(refined, poles);
    if (surviving.size() != refined.size()) return cold();   // a refined root landed on a pole

    return {assemble_fixed_points(a, refined), refined, true};
}

// -----------------------------------------------------------------------------
std::string RationalMap::to_formula() const {
    // The user's own ORIGINAL authored text, verbatim -- not a
    // reconstruction, and not the reduced single-parameter form
    // from_expression actually computes with (see pq_source's own
    // comment). A later stage may want a normalized/pretty form instead;
    // nothing is more correct than what the user actually typed.
    if (pq_) return pq_original_source_;

    std::ostringstream o;
    bool first = true;
    auto sep = [&]() { if (!first) o << " + "; first = false; };

    for (const auto& t : poly_) {
        if (!t.enabled) continue;
        sep();
        const bool unit = (t.coeff == Cplx(1.0, 0.0));
        if (!unit || (t.param_power == 0 && t.exponent == 0)) o << fmt(t.coeff);
        if (t.param_power != 0) {
            if (!unit) o << "*";
            o << "a";
            if (t.param_power != 1) o << "^" << t.param_power;
        }
        if (t.exponent != 0) {
            if (!unit || t.param_power != 0) o << "*";
            o << "z";
            if (t.exponent != 1) o << "^" << t.exponent;
        }
    }
    for (const auto& t : pole_) {
        if (!t.enabled) continue;
        sep();
        const bool unit = (t.strength == Cplx(1.0, 0.0));
        if (!unit) o << fmt(t.strength);
        if (!unit || t.param_power != 0) { /* separator added below */ }
        if (t.param_power != 0) {
            o << "a";
            if (t.param_power != 1) o << "^" << t.param_power;
        }
        const Cplx L = t.effective_location({0.0, 0.0});
        const bool at_origin = !t.location_is_param && L == Cplx(0.0, 0.0);
        const bool has_lead = (!unit || t.param_power != 0);
        if (at_origin) {
            // pole at the origin prints as a/z^m rather than a*1/(z)^m
            o << (has_lead ? "/z" : "1/z");
            if (t.order != 1) o << "^" << t.order;
        } else {
            o << (has_lead ? "/(z" : "1/(z");
            if (t.location_is_param) o << "-a";
            else if (L.imag() == 0.0 && L.real() < 0) o << "+" << fmt(-L);
            else o << "-" << fmt(L);
            o << ")";
            if (t.order != 1) o << "^" << t.order;
        }
    }
    if (first) o << "0";
    return o.str();
}

// -----------------------------------------------------------------------------
// Serialization: one directive per line. Deliberately plain text so saved
// families are diffable in git and editable by hand.
// -----------------------------------------------------------------------------
std::string RationalMap::serialize() const {
    std::ostringstream o;
    o.precision(17);
    o << "map " << name_ << "\n";
    if (!notes_.empty()) o << "notes " << notes_ << "\n";
    if (!authored_form_.empty()) o << "form " << authored_form_ << "\n";
    if (pq_) {
        // "pq2": full authored-form fidelity (Stage 3) -- the ORIGINAL,
        // possibly multi-parameter source text, which parsed parameter is
        // active ("-" for none), and one "pqfixed" line per substituted
        // parameter. deserialize() reconstructs via from_expression,
        // exactly reproducing the substitution this instance itself was
        // built with -- not just a map that happens to compute the same
        // way right now.
        o << "pq2 " << (pq_active_param_.empty() ? "-" : pq_active_param_) << ' '
          << pq_original_source_ << "\n";
        for (const auto& [pname, pval] : pq_fixed_params_) {
            o << "pqfixed " << pname << ' ' << pval.real() << ' ' << pval.imag() << "\n";
        }
        o << "end\n";
        return o.str();
    }
    for (const auto& t : poly_) {
        o << "poly " << t.coeff.real() << ' ' << t.coeff.imag() << ' '
          << t.exponent << ' ' << t.param_power << ' ' << (t.enabled ? 1 : 0)
          << '\n';
    }
    for (const auto& t : pole_) {
        o << "pole " << t.location.real() << ' ' << t.location.imag() << ' '
          << t.strength.real() << ' ' << t.strength.imag() << ' '
          << t.order << ' ' << t.param_power << ' ' << (t.enabled ? 1 : 0)
          << ' ' << (t.location_is_param ? 1 : 0) << '\n';
    }
    o << "end\n";
    return o.str();
}

bool RationalMap::deserialize(const std::string& text, RationalMap& out,
                              std::string& error) {
    std::istringstream in(text);
    std::string line;
    out = RationalMap();
    bool saw_map = false;
    // "pq2"/"pqfixed" (Stage 3): buffered until "end", since from_expression
    // needs the full picture (source, active parameter, EVERY fixed value)
    // at once, not incrementally the way poly/pole lines build up out.poly_/
    // pole_ directly.
    bool has_pq2 = false;
    std::string pq2_active_token, pq2_source;
    std::map<std::string, Cplx> pq2_fixed;

    while (std::getline(in, line)) {
        std::istringstream ls(line);
        std::string kind;
        if (!(ls >> kind)) continue;

        if (kind == "map") {
            std::string n;
            std::getline(ls, n);
            if (!n.empty() && n[0] == ' ') n.erase(0, 1);
            out.set_name(n.empty() ? "untitled" : n);
            saw_map = true;
        } else if (kind == "notes") {
            std::string n;
            std::getline(ls, n);
            if (!n.empty() && n[0] == ' ') n.erase(0, 1);
            out.set_notes(n);
        } else if (kind == "form") {
            std::string f;
            std::getline(ls, f);
            if (!f.empty() && f[0] == ' ') f.erase(0, 1);
            out.set_authored_form(f);
        } else if (kind == "poly") {
            PolyTerm t; double re, im; int en;
            if (!(ls >> re >> im >> t.exponent >> t.param_power >> en)) {
                error = "malformed poly line: " + line; return false;
            }
            t.coeff = Cplx(re, im);
            t.enabled = (en != 0);
            out.poly_.push_back(t);
        } else if (kind == "pole") {
            PoleTerm t; double lr, li, sr, si; int en, lp;
            if (!(ls >> lr >> li >> sr >> si >> t.order >> t.param_power >> en >> lp)) {
                error = "malformed pole line: " + line; return false;
            }
            t.location = Cplx(lr, li);
            t.strength = Cplx(sr, si);
            t.enabled = (en != 0);
            t.location_is_param = (lp != 0);
            out.pole_.push_back(t);
        } else if (kind == "pq") {
            std::string src;
            std::getline(ls, src);
            if (!src.empty() && src[0] == ' ') src.erase(0, 1);
            CanonicalRational cr;
            std::string parse_error;
            // The pre-pq2 format predates implicit multiplication: parse it
            // with the grammar it was written in.
            ParseOptions legacy;
            legacy.implicit_multiplication = false;
            if (!parse_rational(src, cr, parse_error, legacy)) {
                error = "malformed pq line ('" + src + "'): " + parse_error;
                return false;
            }
            // set_pq_backing itself throws std::invalid_argument for >1
            // parameter -- shouldn't happen for a line THIS class's own
            // serialize() wrote (from_canonical already enforced it before
            // the map existed to serialize), but a hand-edited save file
            // is exactly the kind of input this should report as a clean
            // error rather than let escape as an exception.
            try {
                out.set_pq_backing(std::move(cr));
            } catch (const std::invalid_argument& e) {
                error = e.what();
                return false;
            }
        } else if (kind == "pq2") {
            // Full authored-form fidelity (Stage 3) -- see serialize()'s
            // own comment for the format. "-" (a token, not the empty
            // string, since >> can't read an empty token) means no active
            // parameter.
            if (!(ls >> pq2_active_token)) {
                error = "malformed pq2 line (missing active-parameter token): " + line;
                return false;
            }
            std::string src;
            std::getline(ls, src);
            if (!src.empty() && src[0] == ' ') src.erase(0, 1);
            has_pq2 = true;
            pq2_source = src;
        } else if (kind == "pqfixed") {
            std::string pname;
            double re, im;
            if (!(ls >> pname >> re >> im)) {
                error = "malformed pqfixed line: " + line; return false;
            }
            pq2_fixed[pname] = Cplx(re, im);
        } else if (kind == "end") {
            break;
        }
    }
    if (!saw_map) { error = "no 'map' header found"; return false; }
    if (has_pq2) {
        const std::string active = pq2_active_token == "-" ? std::string() : pq2_active_token;
        // from_expression returns a FRESH RationalMap -- reassigning `out`
        // to it would silently drop the name_/notes_ already set above by
        // the "map"/"notes" lines, so carry them across explicitly.
        const std::string saved_name = out.name_;
        const std::string saved_notes = out.notes_;
        const std::string saved_form = out.authored_form_;
        try {
            out = RationalMap::from_expression(pq2_source, active, pq2_fixed, saved_name);
        } catch (const std::invalid_argument& e) {
            error = e.what();
            return false;
        }
        out.notes_ = saved_notes;
        out.authored_form_ = saved_form;
    }
    error.clear();
    return true;
}

// -----------------------------------------------------------------------------
// Presets -- every classical family expressed in the term representation.
// -----------------------------------------------------------------------------
RationalMap RationalMap::mandelbrot() {
    RationalMap m("mandelbrot");
    m.set_notes("z^2 + a  -- the quadratic family");
    m.add_poly({1, 0}, 2, 0, "z^2");
    m.add_poly({1, 0}, 0, 1, "a");     // coefficient a, exponent 0
    return m;
}

RationalMap RationalMap::multibrot(int n) {
    RationalMap m("multibrot" + std::to_string(n));
    m.set_notes("z^" + std::to_string(n) + " + a");
    m.add_poly({1, 0}, n, 0);
    m.add_poly({1, 0}, 0, 1, "a");
    return m;
}

RationalMap RationalMap::mcmullen(int n) {
    RationalMap m("mcmullen" + std::to_string(n));
    m.set_notes("z^" + std::to_string(n) + " + a/z^" + std::to_string(n) +
                "  -- pole of order " + std::to_string(n) + " at the origin");
    m.add_poly({1, 0}, n, 0);
    m.add_pole({0, 0}, {1, 0}, n, 1, "a/z^n");
    return m;
}

RationalMap RationalMap::newton_cubic() {
    // N(z) = z - (z^3-1)/(3z^2) = (2/3) z + (1/3) z^-2. The second term is a
    // pole of order 2 at the origin -- routed through add_pole, not a
    // negative-exponent add_poly (which would now throw; see add_poly's own
    // comment), so this preset has exactly one representation for it.
    RationalMap m("newton3");
    m.set_notes("Newton map of z^3-1, simplified to (2/3)z + (1/3)z^-2");
    m.add_poly({2.0 / 3.0, 0}, 1, 0, "(2/3)z");
    m.add_pole({0.0, 0.0}, {1.0 / 3.0, 0.0}, 2, 0, "1/(3z^2)");
    return m;
}

// -----------------------------------------------------------------------------
// FamilyLibrary
// -----------------------------------------------------------------------------
void FamilyLibrary::add(const RationalMap& m) {
    for (auto& e : maps_) {
        if (e.name() == m.name()) { e = m; return; }   // replace by name
    }
    maps_.push_back(m);
}

bool FamilyLibrary::remove(const std::string& name) {
    for (auto it = maps_.begin(); it != maps_.end(); ++it) {
        if (it->name() == name) { maps_.erase(it); return true; }
    }
    return false;
}

const RationalMap* FamilyLibrary::find(const std::string& name) const {
    for (const auto& m : maps_) if (m.name() == name) return &m;
    return nullptr;
}

std::vector<std::string> FamilyLibrary::names() const {
    std::vector<std::string> out;
    out.reserve(maps_.size());
    for (const auto& m : maps_) out.push_back(m.name());
    return out;
}

std::string FamilyLibrary::serialize() const {
    std::ostringstream o;
    o << "cdx-library 1\n";
    for (const auto& m : maps_) o << m.serialize();
    return o.str();
}

bool FamilyLibrary::deserialize(const std::string& text, FamilyLibrary& out,
                                std::string& error) {
    out = FamilyLibrary();
    std::istringstream in(text);
    std::string line, block;
    bool in_block = false;

    while (std::getline(in, line)) {
        if (line.rfind("map ", 0) == 0) {
            if (in_block) {
                RationalMap m;
                if (!RationalMap::deserialize(block, m, error)) return false;
                out.add(m);
            }
            block = line + "\n";
            in_block = true;
        } else if (in_block) {
            block += line + "\n";
            if (line.rfind("end", 0) == 0) {
                RationalMap m;
                if (!RationalMap::deserialize(block, m, error)) return false;
                out.add(m);
                in_block = false;
                block.clear();
            }
        }
    }
    if (in_block && !block.empty()) {
        RationalMap m;
        if (!RationalMap::deserialize(block, m, error)) return false;
        out.add(m);
    }
    error.clear();
    return true;
}

FamilyLibrary FamilyLibrary::with_defaults() {
    FamilyLibrary lib;
    lib.add(RationalMap::mandelbrot());
    lib.add(RationalMap::multibrot(3));
    lib.add(RationalMap::multibrot(5));
    lib.add(RationalMap::mcmullen(2));
    lib.add(RationalMap::mcmullen(3));
    lib.add(RationalMap::newton_cubic());
    return lib;
}

}  // namespace cdx
