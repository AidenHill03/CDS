// =============================================================================
// cdx/renderer.cpp -- implementation of the Complex Dynamics core.
// =============================================================================
#include "cdx/renderer.hpp"

#include "cdx/analysis.hpp"   // polynomial_escape_certified -- see Map::escape_certified below
#include "cdx/critical_orbits.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <thread>

namespace cdx {

namespace {
constexpr double kInf     = std::numeric_limits<double>::infinity();
constexpr double kHuge    = 1e300;
constexpr double kTinyDen = 1e-300;
inline bool is_bad(double v) { return !(v == v); }   // NaN test
}  // namespace

// -----------------------------------------------------------------------------
// Family names
// -----------------------------------------------------------------------------
std::string to_string(Family f) {
    switch (f) {
        case Family::Quadratic: return "quadratic";
        case Family::Cubic:     return "cubic";
        case Family::Quintic:   return "quintic";
        case Family::McMullen2: return "mcmullen2";
        case Family::McMullen3: return "mcmullen3";
        case Family::Newton3:   return "newton3";
        case Family::Custom:    return "custom";
        case Family::Composed:  return "composed";
    }
    return "unknown";
}

// Custom is deliberately not parseable here: it needs an actual RationalMap
// payload, which a bare name string cannot carry. Construct it via
// Map::custom() instead.
bool family_from_string(const std::string& s, Family& out) {
    if (s == "quadratic" || s == "mandelbrot") { out = Family::Quadratic; return true; }
    if (s == "cubic"     || s == "multibrot3") { out = Family::Cubic;     return true; }
    if (s == "quintic"   || s == "multibrot5") { out = Family::Quintic;   return true; }
    if (s == "mcmullen2")                      { out = Family::McMullen2; return true; }
    if (s == "mcmullen3")                      { out = Family::McMullen3; return true; }
    if (s == "newton3")                        { out = Family::Newton3;   return true; }
    return false;
}

namespace {
bool close_enough(Cplx a, Cplx b) {
    return std::abs(a - b) < 1e-9 * std::max(1.0, std::abs(b));
}
}  // namespace

// -----------------------------------------------------------------------------
// recognize_family -- see the doc comment in the header. Each shape below
// mirrors the exact terms its RationalMap:: preset factory constructs (see
// rational.cpp's mandelbrot/multibrot/mcmullen/newton_cubic), restricted to
// ENABLED terms only. A tolerance-based coefficient comparison (not exact
// ==) is deliberate: a map that round-tripped through
// RationalMap::serialize()/deserialize() loses some precision (fmt() prints
// 10 significant digits, not the ~17 a double needs to round-trip exactly),
// and a bit-exact requirement would silently stop recognizing a SAVED
// mandelbrot() after one save/load cycle. 1e-9 relative is tight enough
// that no plausible deliberately-DIFFERENT coefficient could pass it by
// accident, and loose enough to absorb that round-trip.
//
// P/Q-BACKED MAPS (Stage 2 of the P/Q milestone) are never recognized --
// this reads poly_terms()/pole_terms() directly, and a P/Q-backed map has
// no term list to read (is_pq_backed()). Correct either way: a P/Q map
// that happens to BE shaped like z^2+a still renders correctly, just
// through the general/compiled path instead of the hardcoded Family fast
// path (up to ~10% slower per the P5a.1 benchmark, never wrong) -- a
// representation-aware structural match against each of the shapes below,
// done directly on P and Q instead of terms, is future work if that gap
// ever matters in practice, not required for correctness now.
// -----------------------------------------------------------------------------
std::optional<Family> recognize_family(const RationalMap& m) {
    if (m.is_pq_backed()) return std::nullopt;

    std::vector<PolyTerm> polys;
    for (const auto& t : m.poly_terms()) if (t.enabled) polys.push_back(t);
    std::vector<PoleTerm> poles;
    for (const auto& t : m.pole_terms()) if (t.enabled) poles.push_back(t);

    // z^n + a: exactly one "+a" term (exponent 0, param_power 1, coeff 1)
    // and one z^n term (param_power 0, coeff 1), no poles -- see
    // RationalMap::multibrot. Order-independent: RationalMap does not
    // guarantee term insertion order survives a round trip.
    if (polys.size() == 2 && poles.empty()) {
        auto is_a_term = [](const PolyTerm& t) {
            return t.exponent == 0 && t.param_power == 1 && close_enough(t.coeff, Cplx(1, 0));
        };
        auto is_zn_term = [](const PolyTerm& t) {
            return t.param_power == 0 && close_enough(t.coeff, Cplx(1, 0));
        };
        const PolyTerm* zn = nullptr;
        if (is_a_term(polys[0]) && is_zn_term(polys[1])) zn = &polys[1];
        else if (is_a_term(polys[1]) && is_zn_term(polys[0])) zn = &polys[0];
        if (zn) {
            switch (zn->exponent) {
                case 2: return Family::Quadratic;
                case 3: return Family::Cubic;
                case 5: return Family::Quintic;
                default: break;
            }
        }
    }

    // z^n + a/z^n: one z^n poly term (param_power 0, coeff 1) plus one pole
    // of order n at the origin whose strength scales with a (coeff 1,
    // param_power 1) -- see RationalMap::mcmullen. Newton's method of
    // z^3-1, simplified to (2/3)z + (1/3)z^-2, has the SAME shape (one
    // poly term, one pole at the origin -- see RationalMap::newton_cubic,
    // whose z^-2 term is now a PoleTerm rather than a negative-exponent
    // PolyTerm, per add_poly's own restriction) but different values: a
    // linear (not degree-n) poly term with a FIXED coefficient (2/3, not
    // 1) and NO parameter dependence anywhere (param_power 0 throughout,
    // not the pole strength scaling as a^1 the way McMullen's does).
    if (polys.size() == 1 && poles.size() == 1) {
        const PolyTerm& zn = polys[0];
        const PoleTerm& p  = poles[0];
        if (zn.param_power == 0 && close_enough(zn.coeff, Cplx(1, 0)) &&
            !p.location_is_param && close_enough(p.location, Cplx(0, 0)) &&
            p.param_power == 1 && close_enough(p.strength, Cplx(1, 0)) &&
            p.order == zn.exponent) {
            if (zn.exponent == 2) return Family::McMullen2;
            if (zn.exponent == 3) return Family::McMullen3;
        }
        if (zn.exponent == 1 && zn.param_power == 0 &&
            close_enough(zn.coeff, Cplx(2.0 / 3.0, 0.0)) &&
            !p.location_is_param && close_enough(p.location, Cplx(0, 0)) &&
            p.order == 2 && p.param_power == 0 &&
            close_enough(p.strength, Cplx(1.0 / 3.0, 0.0))) {
            return Family::Newton3;
        }
    }

    return std::nullopt;
}

// -----------------------------------------------------------------------------
// relaxed_newton_power_n -- see the header. Evaluation-based rather than a
// term/P-Q pattern match, so "z - a*(z^n-1)/(n*z^(n-1))" and
// "((n-a)*z^n + a)/(n*z^(n-1))" (and a term-based build) all qualify.
// -----------------------------------------------------------------------------
std::optional<int> relaxed_newton_power_n(const RationalMap& m) {
    const Cplx as[3] = {Cplx(0.3711, 0.2179), Cplx(1.4183, -0.6127), Cplx(-0.5813, 0.4417)};
    const Cplx zs[3] = {Cplx(0.8123, 0.3391), Cplx(-0.4417, 1.1309), Cplx(1.7071, -0.9133)};
    const int n = m.degree(as[0]);
    if (n < 2) return std::nullopt;
    for (const Cplx& a : as) {
        if (m.degree(a) != n) return std::nullopt;
        for (const Cplx& z : zs) {
            const Cplx zn1 = std::pow(z, n - 1);
            const Cplx want = ((static_cast<double>(n) - a) * zn1 * z + a) /
                              (static_cast<double>(n) * zn1);
            const Cplx got = m.eval(z, a);
            if (!(std::abs(got - want) <= 1e-9 * std::max(1.0, std::abs(want)))) return std::nullopt;
        }
    }
    return n;
}

// -----------------------------------------------------------------------------
// Map
// -----------------------------------------------------------------------------
Map Map::composed(ComposedMap m) {
    Map out;
    out.family_ = Family::Composed;
    out.composed_ = std::make_shared<const ComposedMap>(std::move(m));
    return out;
}

Map Map::custom(RationalMap m, Cplx param) {
    Map out;
    out.family_ = Family::Custom;
    out.param_ = param;
    out.custom_ = std::make_shared<const RationalMap>(std::move(m));
    return out;
}

int Map::degree() const {
    if (family_ == Family::Custom) return custom_->degree(param_);
    if (family_ == Family::Composed) {
        const double d = composed_->degree();
        return d >= static_cast<double>(std::numeric_limits<int>::max())
                   ? std::numeric_limits<int>::max() : static_cast<int>(d);
    }
    switch (family_) {
        case Family::Quadratic: return 2;
        case Family::Cubic:     return 3;
        case Family::Quintic:   return 5;
        case Family::McMullen2: return 4;   // z^2 + a/z^2 has degree 2n = 4
        case Family::McMullen3: return 6;   // z^3 + a/z^3 has degree 2n = 6
        case Family::Newton3:   return 3;
        case Family::Custom:    break;      // handled above
        case Family::Composed:  break;      // handled above
    }
    return 2;
}

bool Map::escape_certified() const {
    if (family_ == Family::Custom) return polynomial_escape_certified(*custom_);
    // A composed map always takes the sphere-aware rational paths: a fixed
    // escape radius is not a certified trap for it in general, and the
    // classification against caller-supplied Cycles is what it is built for.
    if (family_ == Family::Composed) return false;
    switch (family_) {
        case Family::Quadratic: return true;    // z^2+a
        case Family::Cubic:     return true;    // z^3+a
        case Family::Quintic:   return true;    // z^5+a
        case Family::McMullen2: return false;   // z^2+a/z^2 -- a pole at the origin
        case Family::McMullen3: return false;   // z^3+a/z^3 -- a pole at the origin
        case Family::Newton3:   return false;   // (2/3)z + (1/3)z^-2 -- a pole at the origin
        case Family::Custom:    break;          // handled above
        case Family::Composed:  break;          // handled above
    }
    return true;
}

void Map::step_with(Family f, double pr, double pi, double& zr, double& zi) {
    const double a = zr, b = zi;
    const double a2 = a * a, b2 = b * b;

    switch (f) {
        case Family::Quadratic:
            zr = a2 - b2 + pr;
            zi = 2.0 * a * b + pi;
            return;

        case Family::Cubic:
            zr = a * (a2 - 3.0 * b2) + pr;
            zi = b * (3.0 * a2 - b2) + pi;
            return;

        case Family::Quintic:
            zr = a * (a2 * a2 - 10.0 * a2 * b2 + 5.0 * b2 * b2) + pr;
            zi = b * (5.0 * a2 * a2 - 10.0 * a2 * b2 + b2 * b2) + pi;
            return;

        case Family::McMullen2: {
            const double sr = a2 - b2, si = 2.0 * a * b;      // z^2
            const double den = sr * sr + si * si;
            if (den < kTinyDen) { zr = kHuge; zi = 0.0; return; }
            zr = sr + (pr * sr + pi * si) / den;
            zi = si + (pi * sr - pr * si) / den;
            return;
        }

        case Family::McMullen3: {
            const double cr = a * (a2 - 3.0 * b2);            // z^3
            const double ci = b * (3.0 * a2 - b2);
            const double den = cr * cr + ci * ci;
            if (den < kTinyDen) { zr = kHuge; zi = 0.0; return; }
            zr = cr + (pr * cr + pi * ci) / den;
            zi = ci + (pi * cr - pr * ci) / den;
            return;
        }

        case Family::Newton3: {
            const double cr = a * (a2 - 3.0 * b2);            // z^3
            const double ci = b * (3.0 * a2 - b2);
            const double nr = cr - 1.0, ni = ci;              // z^3 - 1
            const double sr = 3.0 * (a2 - b2), si = 6.0 * a * b;  // 3 z^2
            const double den = sr * sr + si * si;
            if (den < kTinyDen) { zr = kHuge; zi = 0.0; return; }
            zr = a - (nr * sr + ni * si) / den;
            zi = b - (ni * sr - nr * si) / den;
            return;
        }

        // Unreachable in normal use: Map::step()/step_with_param() intercept
        // Custom before it ever reaches this static, family-keyed function,
        // since a Custom map's formula lives on the RationalMap instance,
        // not in the enum value. No-op rather than corrupt zr/zi.
        case Family::Custom:
        case Family::Composed:
            return;
    }
}

void Map::step(double& zr, double& zi) const {
    if (family_ == Family::Composed) {
        composed_->step(zr, zi);
        return;
    }
    if (family_ == Family::Custom) {
        const Cplx z = custom_->eval(Cplx(zr, zi), param_);
        zr = z.real();
        zi = z.imag();
        return;
    }
    step_with(family_, param_.real(), param_.imag(), zr, zi);
}

Cplx Map::critical_point(Family f, Cplx param) {
    switch (f) {
        case Family::Quadratic:
        case Family::Cubic:
        case Family::Quintic:
            return {0.0, 0.0};                 // only critical point of z^n + a

        case Family::McMullen2: {              // z^4 = a
            const double m = std::pow(std::abs(param), 0.25);
            const double t = std::arg(param) * 0.25;
            return {m * std::cos(t), m * std::sin(t)};
        }
        case Family::McMullen3: {              // z^6 = a
            const double m = std::pow(std::abs(param), 1.0 / 6.0);
            const double t = std::arg(param) / 6.0;
            return {m * std::cos(t), m * std::sin(t)};
        }
        case Family::Newton3:
            return {0.0, 0.0};                 // parameter-independent

        // Unreachable in normal use; see the comment on the Custom case in
        // step_with. Use critical_point_at for a Custom map.
        case Family::Custom:
        case Family::Composed:
            return {0.0, 0.0};
    }
    return {0.0, 0.0};
}

Cplx Map::critical_point_at(Cplx p) const {
    // No critical points are computed for a composed map (see Map::composed);
    // the parameter-plane modes that would call this return early for it.
    if (family_ == Family::Composed) return {0.0, 0.0};
    if (family_ == Family::Custom) {
        const std::vector<Cplx> cps = custom_->critical_points(p);
        return cps.empty() ? Cplx(0.0, 0.0) : cps.front();
    }
    return critical_point(family_, p);
}

void Map::step_with_param(Cplx p, double& zr, double& zi) const {
    if (family_ == Family::Composed) {   // parameters are bound inside the composition
        composed_->step(zr, zi);
        return;
    }
    if (family_ == Family::Custom) {
        const Cplx z = custom_->eval(Cplx(zr, zi), p);
        zr = z.real();
        zi = z.imag();
        return;
    }
    step_with(family_, p.real(), p.imag(), zr, zi);
}

// -----------------------------------------------------------------------------
// Chordal metric
// -----------------------------------------------------------------------------
double chordal_distance(double zr, double zi, double wr, double wi) {
    const bool z_inf = std::isinf(zr) || std::isinf(zi) ||
                       is_bad(zr) || is_bad(zi) || (zr * zr + zi * zi) > kHuge;
    const bool w_inf = std::isinf(wr) || std::isinf(wi);

    if (z_inf && w_inf) return 0.0;
    if (w_inf) return 2.0 / std::sqrt(1.0 + zr * zr + zi * zi);
    if (z_inf) return 2.0 / std::sqrt(1.0 + wr * wr + wi * wi);

    const double dr = zr - wr, di = zi - wi;
    const double num = 2.0 * std::sqrt(dr * dr + di * di);
    const double den = std::sqrt((1.0 + zr * zr + zi * zi) *
                                 (1.0 + wr * wr + wi * wi));
    return num / den;
}

// -----------------------------------------------------------------------------
// Renderer helpers
// -----------------------------------------------------------------------------
void Renderer::zoom(Cplx target, double factor) {
    if (factor <= 0.0) return;
    view_.center = target;
    view_.scale /= factor;
}

double Renderer::precision_floor() const {
    // Neighbouring grid points must remain distinct doubles. The spacing is
    // 2*scale/(res-1); it must exceed the ULP at the centre's magnitude.
    const double mag = std::max(1.0, std::abs(view_.center));
    return mag * std::numeric_limits<double>::epsilon() * view_.resolution;
}

template <typename F>
void Renderer::parallel_columns(F body, const std::atomic<bool>* cancel) const {
    const int cols = view_.resolution;
    unsigned n = settings_.threads > 0
                     ? static_cast<unsigned>(settings_.threads)
                     : std::thread::hardware_concurrency();
    if (n == 0) n = 1;
    n = std::min<unsigned>(n, static_cast<unsigned>(std::max(1, cols)));

    // relaxed: this is a plain "has someone asked us to stop" poll, not
    // synchronizing access to any other data -- the caller only ever reads
    // the (discarded, on cancellation) partial Image after every worker
    // thread has been joined below, which is itself a full synchronization
    // point regardless of this load's memory order.
    if (n == 1) {
        for (int c = 0; c < cols; ++c) {
            if (cancel && cancel->load(std::memory_order_relaxed)) return;
            body(c);
        }
        return;
    }

    std::vector<std::thread> pool;
    pool.reserve(n);
    const int chunk = (cols + static_cast<int>(n) - 1) / static_cast<int>(n);
    for (unsigned t = 0; t < n; ++t) {
        const int lo = static_cast<int>(t) * chunk;
        const int hi = std::min(cols, lo + chunk);
        if (lo >= hi) break;
        pool.emplace_back([&body, lo, hi, cancel] {
            for (int c = lo; c < hi; ++c) {
                if (cancel && cancel->load(std::memory_order_relaxed)) return;
                body(c);
            }
        });
    }
    for (auto& th : pool) th.join();
}

namespace {
// Resolves, ONCE PER RENDER, how render_julia/render_basin/render_greens
// should advance a pixel's orbit for the CURRENT map -- shared so the
// three-way "not Custom / Custom-but-recognized / Custom-and-compiled"
// dispatch (see recognize_family/CompiledMap) is written once instead of
// once per render mode. render_parameter does NOT use this: there `a` is
// the PIXEL, not map_.param(), so its plan has to be resolved per pixel
// instead of per render -- see its own comment.
struct StepPlan {
    const ComposedMap* composed = nullptr;   // non-null for Family::Composed
    bool use_compiled = false;
    Family family = Family::Quadratic;   // valid when !use_compiled
    double pr = 0.0, pi = 0.0;           // valid when !use_compiled
    CompiledMap compiled;                // valid when use_compiled

    inline void step(double& zr, double& zi) const {
        if (composed) composed->step(zr, zi);
        else if (use_compiled) compiled.step(zr, zi);
        else Map::step_with(family, pr, pi, zr, zi);
    }
};

StepPlan make_step_plan(const Map& m) {
    if (m.composed_map()) {
        StepPlan plan;
        plan.composed = m.composed_map();
        plan.family = Family::Composed;
        return plan;
    }
    const RationalMap* custom = m.custom_map();
    const std::optional<Family> recognized = custom ? recognize_family(*custom) : std::nullopt;
    StepPlan plan;
    plan.use_compiled = custom && !recognized;
    plan.family = recognized.value_or(m.family());
    plan.pr = m.param().real();
    plan.pi = m.param().imag();
    if (plan.use_compiled) plan.compiled = custom->compile(m.param());
    return plan;
}

// -----------------------------------------------------------------------------
// Shared sphere-aware orbit classifier -- the SAME chordal-distance-against-
// found-attractors loop render_julia_rational (Stage 2) and render_greens'/
// render_parameter_greens' rational paths (Stage 3) all need, written once.
// `step` is templated (not std::function) so it inlines exactly like a
// direct StepPlan::step call would -- render_julia/render_greens pass a
// per-render-fixed StepPlan, render_parameter_greens passes a per-PIXEL
// closure (its step formula depends on the pixel's own parameter value; see
// its own comment), and both cost nothing extra here.
// -----------------------------------------------------------------------------
struct OrbitFate {
    bool   resolved  = false;
    int    label     = 0;
    double nu        = 0.0;    // pragmatic smooth chordal approach-rate (0 if unresolved)
    int    n         = 0;      // iterations taken to resolve (1-based; 0 if unresolved)
    double d_curr    = 0.0;    // chordal distance to the reached attractor at iteration n
    double d_prev    = 0.0;    // ...at iteration n-1, valid iff have_prev
    bool   have_prev = false;
};

template <typename Step>
OrbitFate classify_rational_orbit(double zr, double zi, Step&& step,
                                  const std::vector<double>& ar, const std::vector<double>& ai,
                                  const std::vector<int>& aid, double tol, int max_iter) {
    OrbitFate fate;
    const double log_tol = std::log(tol);
    const int nattr = static_cast<int>(ar.size());

    int prev_attractor = -1;
    double prev_dist = 0.0;
    bool have_prev = false;

    for (int n = 0; n < max_iter; ++n) {
        step(zr, zi);
        if (is_bad(zr) || is_bad(zi)) break;   // genuine overflow -- stays unresolved

        int closest = -1;
        double closest_dist = kHuge;
        for (int k = 0; k < nattr; ++k) {
            const double d = chordal_distance(zr, zi, ar[k], ai[k]);
            if (d < closest_dist) { closest_dist = d; closest = k; }
        }

        if (closest_dist < tol) {
            fate.resolved = true;
            fate.label = aid[closest];
            fate.n = n + 1;
            fate.d_curr = closest_dist;

            double nu = static_cast<double>(n + 1);
            if (have_prev && prev_attractor == closest && prev_dist > closest_dist &&
                closest_dist > 0.0) {
                fate.d_prev = prev_dist;
                fate.have_prev = true;
                const double log_prev = std::log(prev_dist);
                const double log_curr = std::log(closest_dist);
                const double denom = log_curr - log_prev;
                if (denom < 0.0 && std::isfinite(denom)) {
                    const double interpolated =
                        static_cast<double>(n - 1) + (log_tol - log_prev) / denom;
                    if (std::isfinite(interpolated)) nu = interpolated;
                }
            }
            fate.nu = nu;
            return fate;
        }

        prev_attractor = closest;
        prev_dist = closest_dist;
        have_prev = true;
    }
    return fate;   // unresolved: default-constructed (resolved=false)
}

// A finite critical-point seed that IS a pole of `map` (a pole of order >= 2
// is itself a sphere-critical point -- see RationalMap::critical_points)
// can't be STEPPED meaningfully starting exactly at the pole: the very
// first step lands on CompiledMap::step's own escape sentinel (see its
// comment), and the step after THAT overflows to NaN -- classify_rational_
// orbit then reports "unresolved" for an orbit that may well have been
// genuinely, cleanly attracted to infinity, exactly the same failure mode
// find_attractors_from_seeds' own identically-named nudge (analysis.cpp)
// exists to avoid for its map.eval()-based iteration. Mirrors that nudge
// exactly (same tolerance, same offset) so a Custom map's critical point
// that happens to sit on its own pole -- a structurally common case for
// Newton-like families, not a freak edge hit -- classifies the same way
// discovery already does, rather than poisoning every pixel that seeds
// from it (see render_parameter_rational's own comment for a measured
// case: Nova's z=0 critical point is also its own order-2 pole).
Cplx nudge_seed_off_pole(Cplx z, const RationalMap& map, Cplx a) {
    if (!std::isfinite(z.real()) || !std::isfinite(z.imag())) return z;
    for (const Cplx& p : map.pole_locations(a)) {
        if (std::abs(z - p) < 1e-9) return z + Cplx(1e-4, 3.7e-5);
    }
    return z;
}

// -----------------------------------------------------------------------------
// Stage 3's Conformal potential, log|phi(z)| for the Boettcher (super-
// attracting) or Koenigs (geometrically attracting) coordinate at the
// attractor an OrbitFate resolved to, estimated numerically from ONLY the
// last two chordal distances straddling tol (fate.d_prev, fate.d_curr) and
// the integer step count (fate.n) -- no extra iteration, reusing exactly
// what classify_rational_orbit already computed.
//
// SUPERATTRACTING (incl. polynomial infinity, where this literally reduces
// to the certified-polynomial path's own log|z_n|/d^n -- see render_greens'
// own comment): near a superattracting point p of local degree k, the
// Boettcher coordinate is a genuine local biholomorphism with phi_p(p) = 0,
// phi_p(f(z)) = phi_p(z)^k, so phi_p(z) ~ C*(z-p) to leading order and
// d(z_n, p) ~ C' * d(z_{n-1}, p)^k locally -- k is estimated from the
// log-log ratio log(d_curr)/log(d_prev) (both logs negative for d<1),
// accepted only when it lands close to an integer >= 2 AND d_prev is
// already small enough (log_prev < -1.2, i.e. d_prev < ~0.3) for the
// leading-order approximation to be trustworthy. G_p(z) = -log(d_curr) /
// k^n follows from the functional equation G_p(f^n(z)) = k^n * G_p(z) with
// G_p(z_n) ~= -log(C*d(z_n,p)) ~= -log(d(z_n,p)) for z_n already close to p
// -- vanishes at the basin boundary (n -> large), diverges at p itself
// (n -> small), same sign convention as the certified-polynomial formula.
//
// GEOMETRIC (0 < |lambda| < 1): the Koenigs coordinate psi(z) with
// psi(f(z)) = lambda*psi(z) linearizes f near p; |lambda| is estimated
// directly as d_curr/d_prev (a genuine linear ratio, no log-log needed).
// log|psi(z)| ~= log(d_curr) - n*log(|lambda|) follows the same way. UNLIKE
// the superattracting case, this is NOT sign-determinate against the same
// "0 at boundary, diverges at p" convention -- psi is only defined up to an
// arbitrary nonzero multiplicative normalization (no k-power self-map to
// pin it down the way Boettcher's does), so this value can run either
// direction. That is a genuine, acknowledged modeling limitation, not a
// bug: it is still a perfectly good scalar for palette/equipotential-band
// coloring (color_scalar_field only needs a scalar field, not a
// particular sign), just not one that reduces to the Boettcher convention.
//
// PARABOLIC / AMBIGUOUS (|lambda| ~= 1, or no reliable local-rate data at
// all): the true Fatou-coordinate potential is hard and NOT attempted here
// -- returns exact=false so the caller falls back to the Pragmatic value.
// -----------------------------------------------------------------------------
struct ConformalPotential {
    double value = 0.0;
    bool   exact = false;
};

ConformalPotential conformal_potential(const OrbitFate& fate) {
    if (!fate.resolved || !fate.have_prev || fate.d_prev <= 0.0 || fate.d_curr <= 0.0)
        return {};

    const double log_prev = std::log(fate.d_prev);
    const double log_curr = std::log(fate.d_curr);
    if (!std::isfinite(log_prev) || !std::isfinite(log_curr) || log_prev >= 0.0) return {};
    const double n = static_cast<double>(fate.n);

    const double ratio_log = log_curr / log_prev;
    const double k_round = std::round(ratio_log);
    if (log_prev < -1.2 && k_round >= 2.0 && std::abs(ratio_log - k_round) < 0.2) {
        const double g = -log_curr / std::pow(k_round, n);
        if (std::isfinite(g)) return {g, true};
    }

    const double lambda_est = fate.d_curr / fate.d_prev;
    if (lambda_est > 1e-6 && lambda_est < 0.98) {
        const double g = log_curr - n * std::log(lambda_est);
        if (std::isfinite(g)) return {g, true};
    }

    return {};   // parabolic or too ambiguous to classify -- caller falls back to Pragmatic
}
}  // namespace

namespace {
// Per-parameter escape data for a CERTIFIED polynomial (B2): R2 is the
// squared escape radius max(rho(p), settings.escape_radius)^2 -- rho is
// polynomial_escape_radius, a proof that |z| > R escapes -- and `offset`
// is log|a_d| / (d - 1), the Boettcher-coordinate correction that keeps the
// smooth value and Green's function right for a non-unit leading
// coefficient (G(z) ~ (log|z_n| + offset) / d^n). Monic maps get offset
// exactly 0.0, and x + 0.0 == x, so their arithmetic is bit-for-bit
// unchanged.
struct PolyEscape {
    double R2 = 4.0;
    double offset = 0.0;
    double log_lead = 0.0;   // log|a_d| (0 for a monic map): the overflow estimate's constant
};

// `fit` (optional): the map's coefficients as polynomials in a, compiled
// ONCE per render (RationalMap::compile_polynomial_coefficients_in_a). With
// it, a parameter-plane pixel costs a Horner pass per coefficient instead of
// a trip through the expression evaluator -- that trip made typed z^2 + a
// ~40% slower than before the certified radius existed.
PolyEscape poly_escape(const Map& map, const std::optional<Family>& recognized, Cplx p,
                       double r_user, const PolyCoeffsInA* fit = nullptr,
                       std::vector<Cplx>* scratch = nullptr) {
    PolyEscape out;
    const RationalMap* custom = map.custom_map();
    std::optional<Family> fam = recognized;
    if (!custom) fam = map.family();
    if (fam) {   // z^d + p: |coeffs| = [|p|, 0, ..., 0, 1]
        const int d = Map(*fam, Cplx(0.0, 0.0)).degree();
        double c[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (d >= 2 && d < 8) {
            c[0] = std::abs(p);
            c[d] = 1.0;
            const double R = polynomial_escape_radius_abs(c, d, r_user);
            out.R2 = R * R;
            return out;
        }
        out.R2 = r_user * r_user;
        return out;
    }
    std::vector<Cplx> local;
    std::vector<Cplx>& coeffs = scratch ? *scratch : local;
    if (fit && fit->valid) {
        fit->eval(p, coeffs);
        while (!coeffs.empty() && coeffs.back() == Cplx(0.0, 0.0)) coeffs.pop_back();
    } else if (!custom->polynomial_coefficients(p, coeffs)) {
        coeffs.clear();
    }
    if (coeffs.size() < 3) {
        out.R2 = r_user * r_user;
        return out;
    }
    const int d = static_cast<int>(coeffs.size()) - 1;
    double stack[16];
    std::vector<double> heap;
    double* c = stack;
    if (d >= 16) { heap.resize(static_cast<std::size_t>(d) + 1); c = heap.data(); }
    // sqrt(norm), not std::abs: hypot's overflow care costs ~20 ns a call,
    // paid per coefficient per parameter pixel, and |a_k|^2 cannot overflow
    // for any coefficient a polynomial escape test could use anyway.
    for (int k = 0; k <= d; ++k) c[k] = std::sqrt(std::norm(coeffs[static_cast<std::size_t>(k)]));
    const double R = polynomial_escape_radius_abs(c, d, r_user);
    out.R2 = R * R;
    const double lead = c[d];
    out.offset = lead == 1.0 ? 0.0 : std::log(lead) / static_cast<double>(d - 1);
    out.log_lead = lead == 1.0 ? 0.0 : std::log(lead);
    return out;
}
}  // namespace

namespace {
// The smooth escape value for a certified polynomial of degree d, at the
// first (1-based) iteration n with |z_n| > R:
//     nu = n + 1 - log_d( (log|z_n| + offset) / log R )
// (offset = log|a_d|/(d-1), 0 for a monic map -- see PolyEscape). Because
// log|z_{n+1}| ~ d log|z_n| far out, nu is continuous across escape-
// iteration boundaries for every d; the old base-2 form was continuous only
// for d = 2 and banded by log2(d) - 1 elsewhere (0.58 for z^3 + a, 1.32 for
// z^5 + a). nu is NOT positive in general: an orbit that starts far outside
// R gets nu < 1 and, far enough out, nu < 0 (as it already could in base
// 2). Degenerate log R <= 0 (a user radius below 1 with a
// certified radius of ~1) normalises by log 2 instead -- a constant shift,
// still continuous.
//
// FAR-OUT EVALUATION. The formula is exactly continuous only if
// log|z_{n+1}| = d log|z_n|, i.e. in the limit |z| -> inf. At |z| ~ R = 2
// the lower-order terms are not negligible (z^3 + a at |a| ~ 2: |a^3 + a|
// ranges over [6, 10]), which left a seam of up to 0.14 on the first band.
// So escape is DECIDED at R (certified), but nu is EVALUATED after
// iterating on until |z| > kSmoothFar (at most kSmoothExtra more steps,
// stopping early if the next step would overflow), with n counting those
// steps too. Same formula; its error falls like |a|/|z|^d. The extra steps
// cost a handful of iterations on escaping pixels only.
constexpr double kSmoothFar2  = 1e16;   // |z| > 1e8
constexpr int    kSmoothExtra = 16;

// From log|z_n| directly (see escape_log_mod for where that comes from when
// z_n itself overflowed). A non-finite result falls back to the integer n.
inline double smooth_escape_log(int n, double log_mod, const PolyEscape& esc, double inv_log_d) {
    double log_R = 0.5 * std::log(esc.R2);
    if (!(log_R > 0.0)) log_R = std::log(2.0);
    const double nu = static_cast<double>(n) + 1.0 -
                      std::log((log_mod + esc.offset) / log_R) * inv_log_d;
    return std::isfinite(nu) ? nu : static_cast<double>(n);
}

inline double smooth_escape(int n, double m2, const PolyEscape& esc, double inv_log_d) {
    return smooth_escape_log(n, std::log(std::sqrt(m2)), esc, inv_log_d);
}

// OVERFLOW. |z_n|^2 > kHuge (or inf/NaN): z_n is no longer representable,
// which happens only for the very fastest escapes (z^5 + a at |z_0| ~ 1e62).
// Reading that as "did not escape", or as nu = -inf / G = +inf, puts the
// fastest escapes in the wrong place. log|z_n| is instead estimated from the
// last finite iterate, log|z_n| ~ d log|z_{n-1}| + log|a_d| -- the leading
// term, exact to ~|z_{n-1}|^-1 relative, and |z_{n-1}| is astronomically
// large whenever this branch is reached from an orbit already past R.
inline bool overflowed(double m2) { return !(m2 <= kHuge); }
inline double escape_log_mod(double prev_r, double prev_i, double d, const PolyEscape& esc) {
    return d * std::log(std::hypot(prev_r, prev_i)) + esc.log_lead;   // hypot: |z_{n-1}|^2 may overflow too
}

// G = (log|z_n| + offset) / d^n, never exactly 0 for an escaped orbit: G == 0
// means "in the filled set", and d^n overflowing (2^1075 for d = 2, i.e.
// max_iter > 1074) used to underflow G to exactly 0 -- an escaped pixel
// reading as filled. Floored at the smallest positive double instead.
inline double escape_potential(int n, double log_mod, double d, const PolyEscape& esc) {
    const double g = (log_mod + esc.offset) / std::pow(d, static_cast<double>(n));
    return g > 0.0 ? g : std::numeric_limits<double>::denorm_min();   // also catches NaN
}

// smooth_escape after the far-out continuation above. (zr, zi) is z_n, the
// first iterate past R; `step` advances it in place.
template <typename Step>
inline double smooth_escape_far(int n, double zr, double zi, double m2, Step&& step,
                                const PolyEscape& esc, double inv_log_d) {
    for (int k = 0; k < kSmoothExtra && m2 <= kSmoothFar2; ++k) {
        double nr = zr, ni = zi;
        step(nr, ni);
        const double nm2 = nr * nr + ni * ni;
        if (is_bad(nm2) || nm2 > kHuge) break;   // keep the last finite iterate
        zr = nr; zi = ni; m2 = nm2; ++n;
    }
    return smooth_escape(n, m2, esc, inv_log_d);
}
}  // namespace

// -----------------------------------------------------------------------------
// Julia
// -----------------------------------------------------------------------------
// The pre-Stage-2 escape-time path, UNCHANGED, extracted so
// Renderer::render_julia's own dispatch reads as "certified -> this;
// rational -> the chordal path below" rather than one function trying to
// be both. escape_radius-based; correct and fast for a CERTIFIED
// polynomial (see Map::escape_certified/polynomial_escape_certified's own
// doc comments for why that certification is what makes it correct, not
// just conventional).
Image Renderer::render_julia_polynomial(Image& escaped, const std::atomic<bool>* cancel) const {
    const int  res  = view_.resolution;
    escaped = Image(res, res);
    const RationalMap* jcustom = map_.custom_map();
    const PolyEscape esc = poly_escape(
        map_, jcustom ? recognize_family(*jcustom) : std::nullopt, map_.param(),
        settings_.escape_radius);
    const double R2 = esc.R2;
    const double jdeg = static_cast<double>(map_.degree());
    const double inv_log_d = 1.0 / std::log(jdeg);
    Image img(res, res);

    // `a` = map_.param() is fixed for the WHOLE render, so the step plan --
    // native step_with formula for a built-in family or a recognized
    // Custom shape, else compile(a) once -- is resolved once here rather
    // than per pixel or per iteration. See StepPlan/make_step_plan above.
    const StepPlan plan = make_step_plan(map_);

    parallel_columns([&](int col) {
        for (int row = 0; row < res; ++row) {
            if (masked_out(col, row)) continue;   // a fix-up pass: unselected pixels stay 0
            const Cplx c = view_.coord(col, row);
            double zr = c.real(), zi = c.imag();
            double out = 0.0;
            bool esc_px = false;
            double prev_r = zr, prev_i = zi;

            for (int n = 0; n < settings_.max_iter; ++n) {
                plan.step(zr, zi);
                const double m2 = zr * zr + zi * zi;

                if (overflowed(m2)) {                // see escape_log_mod
                    out = smooth_escape_log(n + 1, escape_log_mod(prev_r, prev_i, jdeg, esc), esc,
                                            inv_log_d);
                    esc_px = true;
                    break;
                }
                if (m2 > R2) {                       // per-pixel early exit
                    out = smooth_escape_far(n + 1, zr, zi, m2,
                                            [&](double& r, double& i) { plan.step(r, i); },
                                            esc, inv_log_d);
                    esc_px = true;
                    break;
                }
                prev_r = zr; prev_i = zi;
            }
            img.at(col, row) = out;
            escaped.at(col, row) = esc_px ? 1.0 : 0.0;
        }
    }, cancel);
    return img;
}

// The Stage-2 sphere-aware path for a map WITH poles -- structured like
// Renderer::render_basin (chordal_distance to each found attractor,
// including infinity as an ordinary point when it's one of `cycles`), but
// producing a SMOOTH value per pixel instead of just a discrete iteration
// count, the rational analog of render_julia_polynomial's own smooth
// escape-time nu. NO escape_radius anywhere here -- see render_julia's
// own header doc comment.
//
// SMOOTHING: once a pixel's chordal distance to its eventual attractor
// drops below tol at iteration n, its LOCAL contraction rate is estimated
// from the ratio of the last two distances straddling tol (d at n-1, d at
// n) via the same log-log interpolation idea render_julia_polynomial's
// own double-log formula uses for escape, just in "distance shrinking
// toward a point" space instead of "modulus growing away from one":
// treating d_k ~= C * |lambda|^k locally, log|lambda| is estimated as
// log(d_n) - log(d_{n-1}), and the fractional iteration n* where d
// crosses tol solves out to (n-1) + (log(tol) - log(d_{n-1})) /
// (log(d_n) - log(d_{n-1})). This needs the PREVIOUS iteration's distance
// to the SAME attractor the pixel eventually reaches -- if the closest
// attractor changed between n-1 and n (rare, near a boundary between two
// basins), there is no valid local rate to interpolate from, so the pixel
// falls back to the plain integer count n+1 (matching
// render_julia_polynomial's own is_bad/degenerate-case fallback
// philosophy: punt to something reasonable rather than propagate a NaN
// from a near-zero or negative log-ratio).
Image Renderer::render_julia_rational(const std::vector<Cycle>& cycles, Image* labels,
                                      Image& escaped, const std::atomic<bool>* cancel) const {
    const int res = view_.resolution;
    Image img(res, res);
    escaped = Image(res, res);
    if (labels) *labels = Image(res, res);
    if (cycles.empty()) return img;   // nothing to classify against -- every pixel unresolved

    // Flatten to parallel arrays, same reasoning as render_basin's own.
    std::vector<double> ar, ai;
    std::vector<int>    aid;
    for (const auto& cyc : cycles) {
        for (const auto& pt : cyc.points) {
            ar.push_back(pt.real());
            ai.push_back(pt.imag());
            aid.push_back(cyc.id);
        }
    }
    const double tol = settings_.tol;

    const StepPlan plan = make_step_plan(map_);

    parallel_columns([&](int col) {
        for (int row = 0; row < res; ++row) {
            const Cplx c = view_.coord(col, row);
            const OrbitFate fate = classify_rational_orbit(
                c.real(), c.imag(), [&](double& zr, double& zi) { plan.step(zr, zi); },
                ar, ai, aid, tol, settings_.max_iter);

            img.at(col, row) = fate.resolved ? fate.nu : 0.0;
            escaped.at(col, row) = fate.resolved ? 1.0 : 0.0;
            if (labels) labels->at(col, row) = fate.resolved ? static_cast<double>(fate.label) : 0.0;
        }
    }, cancel);
    return img;
}

Image Renderer::render_julia(const std::atomic<bool>* cancel, const std::vector<Cycle>& cycles,
                             Image* labels, Image* escaped) const {
    Image local;
    Image& esc = escaped ? *escaped : local;
    if (map_.escape_certified()) {
        if (labels) *labels = Image(view_.resolution, view_.resolution);
        return render_julia_polynomial(esc, cancel);
    }
    return render_julia_rational(cycles, labels, esc, cancel);
}

// -----------------------------------------------------------------------------
// Parameter plane
// -----------------------------------------------------------------------------
// escape_radius-based escape-TIME -- see render_parameter's own header doc
// comment for why this mode stays escape_radius-based (a visualization
// knob, not a set-membership invariant) even after Stage 2/3's sphere-
// aware, escape-radius-free treatment of Julia/Green's, and for why a
// brief Stage 4 detour into a multi-critical, escape-radius-free rational
// path here was retired in favour of Parameter_basin as its own dedicated
// mode.
// Pre-Stage-1 form, UNCHANGED -- extracted verbatim so render_parameter's own
// dispatch reads the same "certified -> this; rational -> the sphere-aware
// path below" shape every other mode already has. escape_radius-based;
// correct here because a CERTIFIED polynomial's infinity is ALWAYS
// superattracting, so a fixed |z| > escape_radius test is a provably
// forward-invariant trap (same reasoning as render_julia_polynomial's own).
Image Renderer::render_parameter_polynomial_unicritical(Image& escaped,
                                                       const std::atomic<bool>* cancel) const {
    const int    res = view_.resolution;
    Image img(res, res);
    escaped = Image(res, res);

    // The parameter here is the PIXEL, not map_.param() -- everything below
    // is computed once per PIXEL, not once per render, unlike the other
    // three modes. Three paths, cheapest first:
    //   * not Custom: unchanged, step_with_param's existing behaviour.
    //   * recognized (see recognize_family): the map IS structurally a
    //     built-in shape, so its critical point is the O(1) native formula
    //     (Map::critical_point -- exact for all six shapes, including
    //     McMullen's genuinely parameter-dependent z^(2n)=a) and each
    //     iteration is step_with's native formula. No compile() at all.
    //   * otherwise: critical_points_constant() decides whether the
    //     critical point can be computed once for the whole render instead
    //     of once per pixel (see that method's doc comment -- normally the
    //     dominant cost of rendering a Custom map's parameter plane), and
    //     compile(p) still happens once per pixel, since `a` = p varies
    //     pixel to pixel here unlike the other three render_* modes.
    const RationalMap* custom = map_.custom_map();
    const std::optional<Family> recognized = custom ? recognize_family(*custom) : std::nullopt;

    const bool cp_fixed = !recognized && custom && custom->critical_points_constant();
    const Cplx fixed_c0 = cp_fixed ? map_.critical_point_at(Cplx(1.0, 0.0)) : Cplx(0.0, 0.0);
    const PolyCoeffsInA esc_fit =
        (custom && !recognized) ? custom->compile_polynomial_coefficients_in_a() : PolyCoeffsInA{};
    const int degree = recognized ? Map(*recognized, Cplx(0.0, 0.0)).degree()
                                  : custom ? custom->degree(Cplx(0.0, 0.0)) : map_.degree();
    const double inv_log_d = 1.0 / std::log(static_cast<double>(degree));

    parallel_columns([&](int col) {
        std::vector<Cplx> scratch;
        CompiledMap compiled;   // refilled per pixel, buffers reused
        for (int row = 0; row < res; ++row) {
            if (masked_out(col, row)) continue;   // a fix-up pass: unselected pixels stay 0
            const Cplx p = view_.coord(col, row);      // the PIXEL is the parameter
            Cplx c0;
            if (recognized) c0 = Map::critical_point(*recognized, p);
            else if (cp_fixed) c0 = fixed_c0;
            else c0 = map_.critical_point_at(p);
            double zr = c0.real(), zi = c0.imag();
            double out = 0.0;
            bool esc_px = false;

            if (custom && !recognized) custom->compile_into(p, compiled);
            const PolyEscape esc = poly_escape(map_, recognized, p, settings_.escape_radius,
                                               &esc_fit, &scratch);
            const double R2 = esc.R2;
            double prev_r = zr, prev_i = zi;

            for (int n = 0; n < settings_.max_iter; ++n) {
                if (recognized) {
                    Map::step_with(*recognized, p.real(), p.imag(), zr, zi);
                } else if (custom) {
                    compiled.step(zr, zi);
                } else {
                    map_.step_with_param(p, zr, zi);
                }
                const double m2 = zr * zr + zi * zi;

                if (overflowed(m2)) {   // see escape_log_mod
                    out = smooth_escape_log(n + 1, escape_log_mod(prev_r, prev_i, degree, esc), esc,
                                            inv_log_d);
                    esc_px = true;
                    break;
                }
                if (m2 > R2) {
                    out = smooth_escape_far(n + 1, zr, zi, m2, [&](double& r, double& i) {
                        if (recognized) Map::step_with(*recognized, p.real(), p.imag(), r, i);
                        else if (custom) compiled.step(r, i);
                        else map_.step_with_param(p, r, i);
                    }, esc, inv_log_d);
                    esc_px = true;
                    break;
                }
                prev_r = zr; prev_i = zi;
            }
            img.at(col, row) = out;
            escaped.at(col, row) = esc_px ? 1.0 : 0.0;
        }
    }, cancel);
    return img;
}


// -----------------------------------------------------------------------------
// Several free critical points (B1). Every free critical orbit is iterated
// per pixel and combined with the SAME ParameterStrategy semantics the
// rational path uses -- see ParameterStrategy's own doc comment:
//   Slowest     0 iff SOME free orbit stays bounded, else the largest smooth
//               escape value (the slowest orbit to leave);
//   Fastest     0 iff NO free orbit escapes (the connectedness locus), else
//               the smallest smooth escape value;
//   PerCritical the orbit critical_index selects (clamped into range).
// Critical points are continued down each column (warm-started Newton on
// the derivative numerator, as render_parameter_rational does), or computed
// once when they do not move at all (critical_points_constant()).
//
// Smooth value: smooth_escape, n + 1 - log_d((log|z_n| + offset)/log R) at
// the first n with |z_n| > R, R the certified radius (see PolyEscape) --
// the same formula as the unicritical path.
// -----------------------------------------------------------------------------
Image Renderer::render_parameter_polynomial_multicritical(
    ParameterStrategy strategy, int critical_index, const FreeCriticalStructure& free_s,
    Image& escaped_img, const std::atomic<bool>* cancel) const {
    const int res = view_.resolution;
    Image img(res, res);
    escaped_img = Image(res, res);
    const RationalMap* custom = map_.custom_map();

    const double mdeg = static_cast<double>(custom->degree(Cplx(0.0, 0.0)));
    const double inv_log_d = 1.0 / std::log(mdeg);

    const bool cp_fixed = custom->critical_points_constant();
    const std::vector<Cplx> fixed_free =
        cp_fixed ? custom->free_critical_points(Cplx(1.0, 0.0),
                                                custom->distinct_critical_points(Cplx(1.0, 0.0)),
                                                free_s)
                 : std::vector<Cplx>{};
    // PerCritical needs the labelled order (see CriticalLabelBase); the
    // symmetric strategies do not, and keep the cheaper continued solve.
    const bool per_critical = strategy == ParameterStrategy::PerCritical;
    const CriticalLabelBase label_base =
        per_critical ? custom->critical_label_base() : CriticalLabelBase{};

    // One orbit: 0 if it stays bounded for max_iter steps, else its smooth
    // escape value (see smooth_escape -- not necessarily > 0).
    auto escape_value = [&](const CompiledMap& compiled, const PolyEscape& esc, Cplx c0,
                            bool& escaped) {
        const double R2 = esc.R2;
        double zr = c0.real(), zi = c0.imag();
        double prev_r = zr, prev_i = zi;
        escaped = false;
        for (int n = 0; n < settings_.max_iter; ++n) {
            compiled.step(zr, zi);
            const double m2 = zr * zr + zi * zi;
            if (overflowed(m2)) {   // see escape_log_mod
                escaped = true;
                return smooth_escape_log(n + 1, escape_log_mod(prev_r, prev_i, mdeg, esc), esc, inv_log_d);
            }
            if (m2 > R2) {
                escaped = true;
                return smooth_escape_far(n + 1, zr, zi, m2,
                                         [&](double& r, double& i) { compiled.step(r, i); },
                                         esc, inv_log_d);
            }
            prev_r = zr; prev_i = zi;
        }
        return 0.0;
    };

    const PolyCoeffsInA esc_fit = custom->compile_polynomial_coefficients_in_a();

    parallel_columns([&](int col) {
        std::vector<Cplx> prev_ordinary;
        std::vector<Cplx> scratch;
        CompiledMap compiled;   // refilled per pixel, buffers reused
        for (int row = 0; row < res; ++row) {
            if (masked_out(col, row)) continue;   // a fix-up pass: unselected pixels stay 0
            const Cplx p = view_.coord(col, row);      // the PIXEL is the parameter

            std::vector<Cplx> crit;
            if (per_critical) {
                crit = custom->critical_point_labels(p, label_base);
            } else if (cp_fixed) {
                crit = fixed_free;
            } else {
                const ContinuedCriticalPoints cc =
                    custom->distinct_critical_points_continued(p, prev_ordinary);
                prev_ordinary = cc.ordinary_raw;
                crit = custom->free_critical_points(p, cc.distinct, free_s);
            }
            if (crit.empty()) { img.at(col, row) = 0.0; continue; }

            custom->compile_into(p, compiled);
            const PolyEscape esc = poly_escape(map_, std::nullopt, p, settings_.escape_radius,
                                               &esc_fit, &scratch);
            // Escape status is tracked as a flag, never inferred from the
            // value: smooth values can be <= 0 (see smooth_escape), so a 0
            // sentinel inside the combiners would misread fast escapes.
            double out = 0.0;
            bool px_escaped = false;
            bool escaped = false;
            switch (strategy) {
                case ParameterStrategy::Slowest: {   // escaped iff EVERY free orbit escaped
                    double worst = -std::numeric_limits<double>::infinity();
                    px_escaped = true;
                    for (const Cplx& c0 : crit) {
                        const double v = escape_value(compiled, esc, c0, escaped);
                        if (!escaped) { px_escaped = false; break; }   // a bounded orbit decides it
                        worst = std::max(worst, v);
                    }
                    out = px_escaped ? worst : 0.0;
                    break;
                }
                case ParameterStrategy::Fastest: {   // escaped iff ANY free orbit escaped
                    double best = std::numeric_limits<double>::infinity();
                    for (const Cplx& c0 : crit) {
                        const double v = escape_value(compiled, esc, c0, escaped);
                        if (escaped) { px_escaped = true; best = std::min(best, v); }
                    }
                    out = px_escaped ? best : 0.0;
                    break;
                }
                case ParameterStrategy::PerCritical: {
                    const int idx = std::clamp(critical_index, 0, static_cast<int>(crit.size()) - 1);
                    out = escape_value(compiled, esc, crit[static_cast<std::size_t>(idx)], escaped);
                    px_escaped = escaped;
                    break;
                }
            }
            img.at(col, row) = out;
            escaped_img.at(col, row) = px_escaped ? 1.0 : 0.0;
        }
    }, cancel);
    return img;
}

// Dispatch for a certified polynomial. A recognised built-in shape, or a
// map with at most ONE free critical point (z^d + a, any
// critical_points_constant() unicritical map, z^2 + a z, ...), keeps the
// single-orbit path unchanged; several free critical points take the
// multi-critical path above.
Image Renderer::render_parameter_polynomial(ParameterStrategy strategy, int critical_index,
                                            Image& escaped, const std::atomic<bool>* cancel) const {
    const RationalMap* custom = map_.custom_map();
    if (!custom || recognize_family(*custom)) return render_parameter_polynomial_unicritical(escaped, cancel);
    const FreeCriticalStructure free_s = custom->free_critical_structure();
    if (free_s.generic_free_count <= 1) return render_parameter_polynomial_unicritical(escaped, cancel);
    return render_parameter_polynomial_multicritical(strategy, critical_index, free_s, escaped,
                                                     cancel);
}

// -----------------------------------------------------------------------------
// GPU port: see EscapeTimePlan. Mirrors render_julia_polynomial and
// render_parameter_polynomial's dispatch decision for decision.
// -----------------------------------------------------------------------------
EscapeTimePlan Renderer::escape_time_plan(bool parameter_plane, ParameterStrategy strategy,
                                          int critical_index) const {
    EscapeTimePlan plan;
    plan.r_user = settings_.escape_radius;
    if (map_.family() == Family::Composed) { plan.reason = "composed map"; return plan; }
    if (!map_.escape_certified()) { plan.reason = "rational map"; return plan; }
    const RationalMap* custom = map_.custom_map();
    const std::optional<Family> recognized = custom ? recognize_family(*custom) : std::nullopt;
    const std::optional<Family> fam = custom ? recognized : std::optional<Family>(map_.family());

    // f's coefficients at one parameter, ascending, trailing zeros trimmed.
    auto coeffs_at = [&](Cplx p, std::vector<Cplx>& out) {
        out.clear();
        if (custom) {
            if (!custom->polynomial_coefficients(p, out)) out.clear();
        } else {   // built-in z^d + p
            const int d = map_.degree();
            out.assign(static_cast<std::size_t>(d) + 1, Cplx(0.0, 0.0));
            out[0] = p;
            out[static_cast<std::size_t>(d)] = Cplx(1.0, 0.0);
        }
        while (!out.empty() && out.back() == Cplx(0.0, 0.0)) out.pop_back();
    };

    if (!parameter_plane) {
        plan.degree = map_.degree();
        coeffs_at(map_.param(), plan.coeffs);
        if (plan.coeffs.size() < 3) { plan.reason = "degree below 2"; return plan; }
        const PolyEscape esc = poly_escape(map_, recognized, map_.param(), settings_.escape_radius);
        plan.R2 = esc.R2;
        plan.offset = esc.offset;
        plan.log_lead = esc.log_lead;
        plan.ok = true;
        return plan;
    }

    // Parameter plane: the coefficients as polynomials in a.
    if (custom) {
        const PolyCoeffsInA fit = custom->compile_polynomial_coefficients_in_a();
        if (!fit.valid) { plan.reason = "coefficients not polynomial in a"; return plan; }
        plan.z_terms = fit.z_terms;
        plan.a_terms = fit.a_terms;
        plan.coef_in_a = fit.coef;
    } else {
        const int d = map_.degree();
        plan.z_terms = d + 1;
        plan.a_terms = 2;
        plan.coef_in_a.assign(static_cast<std::size_t>(2 * (d + 1)), Cplx(0.0, 0.0));
        plan.coef_in_a[1] = Cplx(1.0, 0.0);                                      // a^1 z^0
        plan.coef_in_a[static_cast<std::size_t>(2 * d)] = Cplx(1.0, 0.0);        // a^0 z^d
    }

    // Green's and L(a) seeds (see EscapeTimePlan).
    const bool cp_constant = fam || custom->critical_points_constant();
    if (cp_constant) {
        plan.greens_ok = true;
        plan.greens_seed = fam ? Map::critical_point(*fam, Cplx(0.0, 0.0))
                               : map_.critical_point_at(Cplx(1.0, 0.0));
        const RationalMap rm = custom ? *custom : RationalMap::multibrot(map_.degree());
        for (const Cplx& c : rm.critical_points(Cplx(1.0, 0.0)))
            if (std::isfinite(c.real()) && std::isfinite(c.imag())) plan.all_critical.push_back(c);
        plan.crit_ok = true;
    }

    // Same split as render_parameter_polynomial.
    FreeCriticalStructure free_s;
    if (custom && !recognized) free_s = custom->free_critical_structure();
    plan.unicritical = !custom || recognized || free_s.generic_free_count <= 1;
    if (plan.unicritical) {
        plan.degree = fam ? Map(*fam, Cplx(0.0, 0.0)).degree() : custom->degree(Cplx(0.0, 0.0));
        if (fam) {
            plan.seeds = {Map::critical_point(*fam, Cplx(0.0, 0.0))};   // z^d + a: 0 for every a
        } else if (custom->critical_points_constant()) {
            plan.seeds = {map_.critical_point_at(Cplx(1.0, 0.0))};
        } else {
            plan.reason = "critical point moves with a";
            return plan;
        }
        plan.ok = true;
        return plan;
    }
    plan.degree = custom->degree(Cplx(0.0, 0.0));
    if (strategy == ParameterStrategy::PerCritical) {
        const CriticalLabelBase base = custom->critical_label_base();
        if (!base.constant) { plan.reason = "critical points move with a"; return plan; }
        plan.seeds = base.points;
    } else {
        if (!custom->critical_points_constant()) { plan.reason = "critical points move with a"; return plan; }
        plan.seeds = custom->free_critical_points(
            Cplx(1.0, 0.0), custom->distinct_critical_points(Cplx(1.0, 0.0)), free_s);
    }
    if (!plan.seeds.empty())
        plan.critical_index = std::clamp(critical_index, 0, static_cast<int>(plan.seeds.size()) - 1);
    plan.ok = true;
    return plan;
}

// -----------------------------------------------------------------------------
// Sphere-aware, multi-critical, escape-radius-free rational path -- see
// render_parameter's own header doc comment for the full derivation and the
// git-history context (the reverted "AllCaptured/FastestCapture/PerCritical"
// attempt this generalizes correctly).
//
// Custom map: every FREE critical point (RationalMap::free_critical_points
// -- the one shared rule, FreeCriticalStructure; Bug C) is classified
// against complete_attractors_from_seeds' own discovery, which still seeds
// from EVERY distinct critical point. Classifying the structurally pre-fixed
// ones too was Bug C: for z^n + a/z^n the list holds 0 (a double pole,
// f(0) = inf) and inf (superattracting, fixed) for every a. Under Slowest an
// unresolved orbit through the pole blanked every pixel; under Fastest inf
// resolved at the same speed everywhere and made the plane constant. With
// zero free critical points (a has no effect on any critical orbit) every
// pixel is 0 -- the same honest uniform plane the app already reports as
// "a has no effect". Discovery runs at that SAME seed list -- one extra find_attractors
// pass per pixel beyond what render_parameter_basin already pays, since the
// two methods answer different questions (a count vs a per-critical smooth
// rate) and neither can be derived from the other's own return shape alone.
//
// Non-Custom built-in rational family (McMullen2/McMullen3/Newton3 -- the
// only Family values that ever reach this method, since Quadratic/Cubic/
// Quintic are escape_certified and dispatch to render_parameter_polynomial
// instead): there is no RationalMap for complete_attractors_from_seeds to
// call eval()/deriv()/fixed_points() on, so ONE is synthesized once per
// render (RationalMap::mcmullen/newton_cubic -- the exact same closed-form
// shape Map::step_with already hard-codes, just also available as a
// RationalMap for discovery's sake) purely as that discovery target. The
// TRACKED seed stays Map::critical_point's single representative (per
// ParameterStrategy's own doc comment: every finite critical point of one
// of these three specific families shares escape/capture behaviour by
// symmetry, so nothing is lost by not also calling the synthesized map's
// own distinct_critical_points here).
Image Renderer::render_parameter_rational(ParameterStrategy strategy, int critical_index,
                                          Image& escaped, const std::atomic<bool>* cancel) const {
    if (!reconciled_parameter_path_)
        return render_parameter_rational_orbits(strategy, critical_index, escaped, cancel);
    const int res = view_.resolution;
    Image img(res, res);
    escaped = Image(res, res);

    const RationalMap* custom = map_.custom_map();
    const std::optional<Family> recognized = custom ? recognize_family(*custom) : std::nullopt;
    const bool cp_fixed = !recognized && custom && custom->critical_points_constant();
    const std::vector<Cplx> fixed_crit_pts =
        cp_fixed ? custom->distinct_critical_points(Cplx(1.0, 0.0)) : std::vector<Cplx>{};
    // The free/pre-fixed split is structural: once per render (Bug C).
    const FreeCriticalStructure free_s =
        custom ? custom->free_critical_structure() : FreeCriticalStructure{};
    const std::vector<Cplx> fixed_free =
        cp_fixed ? custom->free_critical_points(Cplx(1.0, 0.0), fixed_crit_pts, free_s)
                 : std::vector<Cplx>{};

    std::optional<RationalMap> synthesized;
    const RationalMap* discovery_map = custom;
    if (!custom) {
        switch (map_.family()) {
            case Family::McMullen2: synthesized = RationalMap::mcmullen(2); break;
            case Family::McMullen3: synthesized = RationalMap::mcmullen(3); break;
            case Family::Newton3:   synthesized = RationalMap::newton_cubic(); break;
            default: break;   // unreachable: those three are escape_certified
        }
        discovery_map = synthesized ? &*synthesized : nullptr;
    }
    if (!discovery_map) return img;   // unreachable in practice; honest empty fallback

    // Same "correctness knob, not a speed knob" reasoning as render_
    // parameter_basin's own identical choice -- see that method's comment.
    const FindAttractorsOptions opts;

    // PerCritical on a Custom map selects by the labelling convention
    // (CriticalLabelBase): critical_index means the same free critical point
    // here as in the polynomial path and in parameter_period.
    const bool labelled = custom && strategy == ParameterStrategy::PerCritical;
    const CriticalLabelBase label_base = labelled ? custom->critical_label_base()
                                                  : CriticalLabelBase{};

    // Stage 2 (spatial continuation): within one column, rows are already
    // processed strictly sequentially by a single thread (parallel_columns
    // parallelizes ACROSS columns, not within one -- see its own comment),
    // so the previous row's own critical/fixed points are an excellent
    // warm-start predictor for this row's. Reset to empty at the top of
    // EVERY column -- an empty predictor can never match a nonzero
    // expected root count, so row 0 of each column naturally cold-solves
    // with no separate flag needed (see RationalMap::distinct_critical_
    // points_continued/fixed_points_continued's own doc comments).
    parallel_columns([&](int col) {
        std::vector<Cplx> prev_ordinary;
        std::vector<Cplx> prev_fp_raw;
        for (int row = 0; row < res; ++row) {
            const Cplx p = view_.coord(col, row);      // the PIXEL is the parameter

            std::vector<Cplx> crit_pts;   // every distinct critical point: discovery seeds
            std::vector<Cplx> free_pts;   // the free ones: what the strategies classify
            if (custom && cp_fixed) {
                crit_pts = fixed_crit_pts;
                free_pts = fixed_free;
            } else if (custom) {
                const ContinuedCriticalPoints cc =
                    custom->distinct_critical_points_continued(p, prev_ordinary);
                crit_pts = cc.distinct;
                prev_ordinary = cc.ordinary_raw;
                free_pts = custom->free_critical_points(p, crit_pts, free_s);
            } else {
                crit_pts.push_back(map_.critical_point_at(p));
                free_pts = crit_pts;
            }
            // No free critical point: nothing here depends on a. Honest 0.
            if (free_pts.empty()) { img.at(col, row) = 0.0; continue; }

            std::vector<Cplx> fp_raw_next;
            const std::vector<Cycle> cycles = complete_attractors_from_seeds(
                crit_pts, *discovery_map, p, opts, nullptr, nullptr, &prev_fp_raw, &fp_raw_next);
            prev_fp_raw = std::move(fp_raw_next);

            std::vector<double> ar, ai;
            std::vector<int>    aid;
            for (const Cycle& cyc : cycles) {
                for (const Cplx& pt : cyc.points) {
                    ar.push_back(pt.real());
                    ai.push_back(pt.imag());
                    aid.push_back(cyc.id);
                }
            }

            const CompiledMap compiled = (custom && !recognized) ? custom->compile(p) : CompiledMap{};
            auto step = [&](double& zr, double& zi) {
                if (recognized) Map::step_with(*recognized, p.real(), p.imag(), zr, zi);
                else if (custom) compiled.step(zr, zi);
                else map_.step_with_param(p, zr, zi);
            };

            // PerCritical (Custom): classify only the selected LABELLED free
            // critical point. Discovery above still seeds from every one.
            std::vector<Cplx> tracked = free_pts;
            if (labelled) {
                const std::vector<Cplx> lab = custom->critical_point_labels(p, label_base);
                tracked.clear();
                if (!lab.empty()) {
                    const int idx = std::clamp(critical_index, 0, static_cast<int>(lab.size()) - 1);
                    tracked.push_back(lab[static_cast<std::size_t>(idx)]);
                }
            }

            std::vector<OrbitFate> fates;
            fates.reserve(tracked.size());
            for (const Cplx& c0 : tracked) {
                const Cplx seed = nudge_seed_off_pole(c0, *discovery_map, p);
                fates.push_back(classify_rational_orbit(seed.real(), seed.imag(), step, ar, ai, aid,
                                                         settings_.tol, settings_.max_iter));
            }

            double out = 0.0;
            bool px_resolved = false;
            switch (strategy) {
                case ParameterStrategy::Slowest: {
                    bool all_resolved = !fates.empty();
                    double worst = -std::numeric_limits<double>::infinity();
                    for (const OrbitFate& f : fates) {
                        if (!f.resolved) { all_resolved = false; break; }
                        worst = std::max(worst, f.nu);
                    }
                    px_resolved = all_resolved;
                    out = all_resolved ? worst : 0.0;
                    break;
                }
                case ParameterStrategy::Fastest: {
                    double best = std::numeric_limits<double>::infinity();
                    for (const OrbitFate& f : fates) {
                        if (f.resolved) { px_resolved = true; best = std::min(best, f.nu); }
                    }
                    out = px_resolved ? best : 0.0;
                    break;
                }
                case ParameterStrategy::PerCritical: {
                    // Custom: `fates` holds just the labelled selection.
                    // Built-in rational family: its single representative.
                    if (!fates.empty()) {
                        const int idx = labelled ? 0
                            : std::clamp(critical_index, 0, static_cast<int>(fates.size()) - 1);
                        px_resolved = fates[idx].resolved;
                        out = px_resolved ? fates[idx].nu : 0.0;
                    }
                    break;
                }
            }
            img.at(col, row) = out;
            escaped.at(col, row) = px_resolved ? 1.0 : 0.0;
        }
    }, cancel);
    return img;
}

// Public dispatcher -- same Map::escape_certified() split every other mode
// already uses; see render_parameter's own header doc comment for what each
// path means.
Image Renderer::render_parameter(const std::atomic<bool>* cancel, ParameterStrategy strategy,
                                 int critical_index, Image* escaped) const {
    Image local;
    Image& esc = escaped ? *escaped : local;
    // A composed map has no free parameter (see Map::composed): honest zeros.
    if (map_.family() == Family::Composed) {
        esc = Image(view_.resolution, view_.resolution);
        return Image(view_.resolution, view_.resolution);
    }
    if (map_.escape_certified())
        return render_parameter_polynomial(strategy, critical_index, esc, cancel);
    return render_parameter_rational(strategy, critical_index, esc, cancel);
}

// -----------------------------------------------------------------------------
// Parameter_basin -- see the header doc comment for the full method and the
// honestly-tracked residual (Siegel/Herman/parabolic land in `unresolved`,
// never in the attracting-cycle count). No native/compiled step dispatch
// here at all -- unlike every OTHER render_* method, this one's inner loop
// is complete_attractors_from_seeds' own map.eval()/map.deriv() calls (the
// general RationalMap evaluator), not a per-render StepPlan/CompiledMap;
// a recognized built-in shape gets no fast-path benefit here, since the
// discovery machinery being reused doesn't take a custom step function.
//
// complete_attractors_from_seeds, not find_attractors_from_seeds directly
// (see analysis.hpp's own doc comment): the count this method reports must
// agree with the fact sheet's attracting_cycles and with basin-mode's own
// classification for the SAME (map, a) -- using the plain critical-seeded
// count here would silently under-count at exactly the parameter pixels
// where those other two consumers' union recovers an extra, algebraically-
// attracting fixed point.
// -----------------------------------------------------------------------------
Image Renderer::render_parameter_basin(const std::atomic<bool>* cancel, Image* unresolved,
                                       Image* certain) const {
    if (!reconciled_parameter_path_) return render_parameter_basin_orbits(cancel, unresolved, certain);
    const int res = view_.resolution;
    Image img(res, res);
    if (unresolved) *unresolved = Image(res, res);
    if (certain) *certain = Image(res, res);

    const RationalMap* custom = map_.custom_map();
    if (!custom) return img;   // see header doc comment -- no RationalMap to discover cycles against

    // See render_parameter/render_parameter_greens for the SAME critical_
    // points_constant() optimization -- a Custom map whose critical points
    // don't depend on `a` at all gets them computed ONCE for the whole
    // render, not once per pixel (the dominant cost here otherwise).
    const bool cp_fixed = custom->critical_points_constant();
    const std::vector<Cplx> fixed_crit_pts =
        cp_fixed ? custom->distinct_critical_points(Cplx(1.0, 0.0)) : std::vector<Cplx>{};

    // Deliberately NOT settings_.tol: that governs a DIFFERENT notion --
    // "is a pixel's own orbit close enough to a KNOWN attractor" (basin
    // membership, where a coarser user-tunable tolerance is fine, since
    // the target is a single fixed point/cycle already in hand). Cycle-
    // CLOSURE detection (does THIS orbit return to itself) is a stricter
    // question: a looser tolerance there risks a FALSE POSITIVE -- a
    // merely slowly-converging (near-parabolic) orbit that never actually
    // closes can look like it "closed" under a loose enough tol, exactly
    // the false-attractor failure mode this mode's own `unresolved`
    // tracking exists to avoid. find_attractors' own established default
    // (1e-9) is what every other trusted caller already relies on; every
    // FindAttractorsOptions field stays at its default here for the same
    // reason burn_in/max_period do -- these govern CORRECTNESS of
    // discovery, not a rendering-speed knob to retune per mode.
    const FindAttractorsOptions opts;

    // Stage 2 (spatial continuation) -- see render_parameter_rational's own
    // identical comment for why the per-column reset is correct here.
    parallel_columns([&](int col) {
        std::vector<Cplx> prev_ordinary;
        std::vector<Cplx> prev_fp_raw;
        for (int row = 0; row < res; ++row) {
            const Cplx p = view_.coord(col, row);      // the PIXEL is the parameter

            std::vector<Cplx> crit_pts;
            if (cp_fixed) {
                crit_pts = fixed_crit_pts;
            } else {
                const ContinuedCriticalPoints cc =
                    custom->distinct_critical_points_continued(p, prev_ordinary);
                crit_pts = cc.distinct;
                prev_ordinary = cc.ordinary_raw;
            }

            int unresolved_n = 0;
            int certain_n = 0;
            std::vector<Cplx> fp_raw_next;
            const std::vector<Cycle> cycles = complete_attractors_from_seeds(
                crit_pts, *custom, p, opts, &unresolved_n, &certain_n, &prev_fp_raw, &fp_raw_next);
            prev_fp_raw = std::move(fp_raw_next);

            img.at(col, row) = static_cast<double>(cycles.size());
            if (unresolved) unresolved->at(col, row) = static_cast<double>(unresolved_n);
            if (certain) certain->at(col, row) = static_cast<double>(certain_n);
        }
    }, cancel);
    return img;
}

// -----------------------------------------------------------------------------
// Per-pixel tracked-seed generation for render_parameter_period, one case per
// CriticalPointFamily enumerator -- see that enum's own doc comment for why
// this is a small, explicit dispatch rather than a plugin mechanism. Returns
// an EMPTY vector at a degenerate parameter (e.g. RelaxedNewtonPower's own
// formula divides by (n-a), which vanishes at a=n exactly) rather than
// guessing -- render_parameter_period's own caller then correctly reports
// that single pixel as undetermined, the same honest treatment every other
// non-convergent case gets.
namespace {

std::vector<Cplx> tracked_seeds(CriticalPointFamily seed_family, int n, Cplx a) {
    switch (seed_family) {
        case CriticalPointFamily::RelaxedNewtonPower: {
            // z_c(a) = (a(n-1)/(n-a))^(1/n) * omega^j, j=0..n-1 -- see
            // CriticalPointFamily::RelaxedNewtonPower's own doc comment.
            const Cplx denom = Cplx(static_cast<double>(n), 0.0) - a;
            if (std::abs(denom) < 1e-12) return {};
            const Cplx ratio = a * static_cast<double>(n - 1) / denom;
            const double two_pi = 2.0 * std::acos(-1.0);
            const Cplx base = std::pow(ratio, 1.0 / static_cast<double>(n));
            const Cplx omega = std::polar(1.0, two_pi / static_cast<double>(n));
            std::vector<Cplx> seeds;
            seeds.reserve(static_cast<std::size_t>(n));
            Cplx w(1.0, 0.0);
            for (int j = 0; j < n; ++j) {
                seeds.push_back(base * w);
                w *= omega;
            }
            return seeds;
        }
        case CriticalPointFamily::FromMap:
            break;   // per-pixel continuation; handled in render_parameter_period itself
    }
    return {};   // unreachable for a valid enumerator; never guess a seed list
}

}  // namespace

Image Renderer::render_parameter_period(CriticalPointFamily seed_family, int n,
                                        const std::atomic<bool>* cancel, Image* undetermined,
                                        Image* is_infinity, int critical_index,
                                        Image* mixed) const {
    if (!reconciled_parameter_path_)
        return render_parameter_period_orbits(seed_family, n, cancel, undetermined, is_infinity,
                                              critical_index, mixed);
    const int res = view_.resolution;
    Image img(res, res);
    if (undetermined) *undetermined = Image(res, res);
    if (is_infinity) *is_infinity = Image(res, res);
    if (mixed) *mixed = Image(res, res);

    const RationalMap* custom = map_.custom_map();
    // An all-undetermined degenerate image (never guessed) matches
    // render_parameter_basin's own treatment of the same missing-
    // RationalMap case -- see its own doc comment.
    if (!custom) {
        if (undetermined) {
            for (double& v : undetermined->data) v = 1.0;
        }
        return img;
    }

    const FindAttractorsOptions opts;
    const bool from_map = seed_family == CriticalPointFamily::FromMap;

    // FromMap: the free/pre-fixed split is structural -- once per render.
    // A map whose critical points do not move gets them once, too.
    // Seeds come in LABEL order (CriticalLabelBase), so critical_index is
    // the same free critical point as in render_parameter's PerCritical.
    const CriticalLabelBase label_base =
        from_map ? custom->critical_label_base() : CriticalLabelBase{};

    parallel_columns([&](int col) {
        for (int row = 0; row < res; ++row) {
            const Cplx a = view_.coord(col, row);      // the PIXEL is the parameter

            int period = 0;
            bool inf_flag = false;
            bool resolved_any = false;
            bool mixed_flag = false;

            if (from_map) {
                const std::vector<Cplx> seeds = custom->critical_point_labels(a, label_base);
                if (!seeds.empty()) {
                    const std::vector<SeedOutcome> outs = per_seed_outcomes(seeds, *custom, a, opts);
                    const int idx = std::clamp(critical_index, 0, static_cast<int>(outs.size()) - 1);
                    const SeedOutcome& sel = outs[static_cast<std::size_t>(idx)];
                    if (sel.resolved) {
                        period = sel.period;
                        inf_flag = sel.is_infinity;
                        resolved_any = true;
                    }
                    const SeedOutcome* first = nullptr;
                    for (const SeedOutcome& o : outs) {
                        if (!o.resolved) continue;
                        if (!first) { first = &o; continue; }
                        if (!same_cycle(*first, o, opts.tol * 1e3)) { mixed_flag = true; break; }
                    }
                }
            } else {
                const std::vector<Cplx> seeds = tracked_seeds(seed_family, n, a);
                if (!seeds.empty()) {
                    // First tracked seed (in `seeds`' own generation order) that
                    // resolves wins -- see render_parameter_period's own doc
                    // comment for why this is a tie-break for RelaxedNewtonPower
                    // specifically (its n seeds are equivariant-guaranteed to
                    // agree), not a general disagreement policy.
                    for (const SeedOutcome& outcome : per_seed_outcomes(seeds, *custom, a, opts)) {
                        if (outcome.resolved) {
                            period = outcome.period;
                            inf_flag = outcome.is_infinity;
                            resolved_any = true;
                            break;
                        }
                    }
                }
            }

            img.at(col, row) = inf_flag ? 0.0 : static_cast<double>(period);
            if (undetermined) undetermined->at(col, row) = resolved_any ? 0.0 : 1.0;
            if (is_infinity) is_infinity->at(col, row) = inf_flag ? 1.0 : 0.0;
            if (mixed) mixed->at(col, row) = mixed_flag ? 1.0 : 0.0;
        }
    }, cancel);
    return img;
}

// -----------------------------------------------------------------------------
// Parameter planes from the FREE critical orbits alone (critical_orbits.hpp).
// The default for `parameter` on a rational map, `parameter_basin` and
// `parameter_period`; the reconciled per-pixel path above is kept behind
// set_reconciled_parameter_path as a test oracle and for A/B timing only.
// Full attractor reconciliation (complete_attractors) stays for single-
// parameter uses: Facts, dynamical basin, overlays.
// -----------------------------------------------------------------------------
namespace {

// Iterations a parameter-plane orbit gets in parameter_basin / parameter_
// period: the budget the reconciled path's discovery had per orbit (burn-in
// + a closure window + the weakly-attracting extension + its window), so a
// slowly-attracting cycle the old path resolved is not given up on sooner.
// `parameter` uses settings.max_iter instead, the budget its classification
// always had.
int discovery_budget(int max_iter) {
    const FindAttractorsOptions o;
    return std::max(max_iter, o.burn_in + o.max_period + o.extended_max_period + o.max_period);
}

bool same_point(Cplx a, Cplx b) { return a == b || (a != a && b != b); }

// The rational-map representation the orbit tracker needs, for a Map that
// may be a built-in family with no RationalMap behind it (never the app).
const RationalMap* orbit_map(const Map& m, std::optional<RationalMap>& synthesized) {
    if (m.custom_map()) return m.custom_map();
    switch (m.family()) {
        case Family::McMullen2: synthesized = RationalMap::mcmullen(2); break;
        case Family::McMullen3: synthesized = RationalMap::mcmullen(3); break;
        case Family::Newton3:   synthesized = RationalMap::newton_cubic(); break;
        case Family::Quadratic: synthesized = RationalMap::mandelbrot(); break;
        case Family::Cubic:     synthesized = RationalMap::multibrot(3); break;
        case Family::Quintic:   synthesized = RationalMap::multibrot(5); break;
        default: return nullptr;
    }
    return &*synthesized;
}

}  // namespace

Image Renderer::render_parameter_rational_orbits(ParameterStrategy strategy, int critical_index,
                                                 Image& escaped,
                                                 const std::atomic<bool>* cancel) const {
    const int res = view_.resolution;
    Image img(res, res);
    escaped = Image(res, res);

    const RationalMap* custom = map_.custom_map();
    std::optional<RationalMap> synthesized;
    const RationalMap* rmap = orbit_map(map_, synthesized);
    if (!rmap) return img;

    const bool cp_fixed = custom && custom->critical_points_constant();
    const FreeCriticalStructure free_s =
        custom ? custom->free_critical_structure() : FreeCriticalStructure{};
    const std::vector<Cplx> fixed_free =
        cp_fixed ? custom->free_critical_points(Cplx(1.0, 0.0),
                                                custom->distinct_critical_points(Cplx(1.0, 0.0)), free_s)
                 : std::vector<Cplx>{};
    const bool labelled = custom && strategy == ParameterStrategy::PerCritical;
    const CriticalLabelBase label_base = labelled ? custom->critical_label_base() : CriticalLabelBase{};

    CriticalOrbitOptions opts;
    opts.budget = settings_.max_iter;
    opts.tol = settings_.tol;

    parallel_columns([&](int col) {
        std::vector<Cplx> prev_ordinary;
        CompiledMap compiled;
        for (int row = 0; row < res; ++row) {
            const Cplx p = view_.coord(col, row);      // the PIXEL is the parameter

            std::vector<Cplx> tracked;
            if (labelled) {
                const std::vector<Cplx> lab = custom->critical_point_labels(p, label_base);
                if (!lab.empty()) {
                    const int idx = std::clamp(critical_index, 0, static_cast<int>(lab.size()) - 1);
                    tracked.push_back(lab[static_cast<std::size_t>(idx)]);
                }
            } else if (cp_fixed) {
                tracked = fixed_free;
            } else if (custom) {
                const ContinuedCriticalPoints cc =
                    custom->distinct_critical_points_continued(p, prev_ordinary);
                prev_ordinary = cc.ordinary_raw;
                tracked = custom->free_critical_points(p, cc.distinct, free_s);
            } else {
                tracked.push_back(map_.critical_point_at(p));
            }
            if (tracked.empty()) continue;   // no free critical point: honest 0, not escaped

            rmap->compile_into(p, compiled);
            const InfinityStatus inf = infinity_status(compiled);

            bool px_resolved = false;
            double out = 0.0;
            switch (strategy) {
                case ParameterStrategy::Slowest: {   // resolved iff EVERY free orbit is
                    double worst = -std::numeric_limits<double>::infinity();
                    px_resolved = true;
                    for (const Cplx& c0 : tracked) {
                        const CriticalOrbitOutcome o = track_critical_orbit(compiled, inf, c0, opts);
                        if (!o.resolved()) { px_resolved = false; break; }
                        worst = std::max(worst, o.nu);
                    }
                    out = px_resolved ? worst : 0.0;
                    break;
                }
                case ParameterStrategy::Fastest: {   // resolved iff ANY free orbit is
                    double best = std::numeric_limits<double>::infinity();
                    for (const Cplx& c0 : tracked) {
                        const CriticalOrbitOutcome o = track_critical_orbit(compiled, inf, c0, opts);
                        if (o.resolved()) { px_resolved = true; best = std::min(best, o.nu); }
                    }
                    out = px_resolved ? best : 0.0;
                    break;
                }
                case ParameterStrategy::PerCritical: {
                    const int idx = labelled ? 0
                        : std::clamp(critical_index, 0, static_cast<int>(tracked.size()) - 1);
                    const CriticalOrbitOutcome o =
                        track_critical_orbit(compiled, inf, tracked[static_cast<std::size_t>(idx)], opts);
                    px_resolved = o.resolved();
                    out = px_resolved ? o.nu : 0.0;
                    break;
                }
            }
            img.at(col, row) = out;
            escaped.at(col, row) = px_resolved ? 1.0 : 0.0;
        }
    }, cancel);
    return img;
}

// parameter_basin from the free critical orbits. The count is
//   (attractors of the STRUCTURALLY pre-fixed critical points, in closed
//    form: infinity when it attracts, each finite target w = f(c) with
//    |f'(w)| < 1)
// + (distinct attracting cycles the free orbits reach, deduplicated against
//    those and against each other by chordal distance between cycle point
//    sets).
// Every pre-fixed critical point's orbit is the same for every a, so its
// attractor (if any) is known without iterating; every OTHER attracting
// cycle attracts a free critical point (Fatou). `unresolved` = free orbits
// left undetermined (neutral / parabolic / Siegel / out of budget).
// `certain` keeps its meaning -- attractors in the count known ONLY
// algebraically, injected by the fixed-point union, never reached by a
// critical orbit -- and is therefore always 0 here: nothing is injected.
// A structural attractor is where a pre-fixed critical point's own orbit
// goes, which the reconciled path counted as "found by critical seeding",
// not certain.
Image Renderer::render_parameter_basin_orbits(const std::atomic<bool>* cancel, Image* unresolved,
                                              Image* certain) const {
    const int res = view_.resolution;
    Image img(res, res);
    if (unresolved) *unresolved = Image(res, res);
    if (certain) *certain = Image(res, res);

    const RationalMap* custom = map_.custom_map();
    if (!custom) return img;   // as the reconciled path: no RationalMap, honest zeros

    const bool poly = map_.escape_certified();
    const std::optional<Family> recognized = recognize_family(*custom);
    const PolyCoeffsInA esc_fit =
        (poly && !recognized) ? custom->compile_polynomial_coefficients_in_a() : PolyCoeffsInA{};
    const bool cp_fixed = custom->critical_points_constant();
    const std::vector<Cplx> fixed_crit_pts =
        cp_fixed ? custom->distinct_critical_points(Cplx(1.0, 0.0)) : std::vector<Cplx>{};
    const FreeCriticalStructure free_s = custom->free_critical_structure();

    CriticalOrbitOptions opts;
    opts.budget = discovery_budget(settings_.max_iter);
    opts.tol = settings_.tol;
    constexpr double kSame = 1e-6;   // chordal: the reconciled path's dedupe tolerance

    parallel_columns([&](int col) {
        std::vector<Cplx> prev_ordinary, scratch;
        CompiledMap compiled;
        for (int row = 0; row < res; ++row) {
            const Cplx p = view_.coord(col, row);      // the PIXEL is the parameter

            std::vector<Cplx> crit_pts;
            if (cp_fixed) {
                crit_pts = fixed_crit_pts;
            } else {
                const ContinuedCriticalPoints cc =
                    custom->distinct_critical_points_continued(p, prev_ordinary);
                crit_pts = cc.distinct;
                prev_ordinary = cc.ordinary_raw;
            }
            const std::vector<Cplx> free_pts = custom->free_critical_points(p, crit_pts, free_s);

            custom->compile_into(p, compiled);
            const InfinityStatus inf = infinity_status(compiled);
            CriticalOrbitOptions o = opts;
            if (poly) {
                const PolyEscape esc = poly_escape(map_, recognized, p, settings_.escape_radius,
                                                   &esc_fit, &scratch);
                o.poly_R2 = esc.R2;
            }

            // Structural attractors: where the pre-fixed critical points go.
            bool inf_attractor = false;
            std::vector<Cplx> finite_attractors;
            for (const Cplx& c : crit_pts) {
                bool is_free = false;
                for (const Cplx& f : free_pts) if (same_point(c, f)) { is_free = true; break; }
                if (is_free) continue;
                bool to_inf = true;   // infinity itself, or a pole (-> infinity)
                if (std::isfinite(c.real()) && std::isfinite(c.imag())) {
                    for (const Cplx& e : free_s.excluded_finite) {
                        if (std::abs(c - e) < 1e-4 * std::max(1.0, std::abs(e))) { to_inf = false; break; }
                    }
                }
                if (to_inf) { inf_attractor = poly || inf.attracting(); continue; }
                const Cplx w = compiled.eval_c(c);
                if (!(std::isfinite(w.real()) && std::isfinite(w.imag())) || std::norm(w) > 1e280) {
                    inf_attractor = poly || inf.attracting();
                    continue;
                }
                if (!(std::abs(compiled.deriv_c(w)) < 1.0)) continue;   // target not attracting
                bool dup = false;
                for (const Cplx& a : finite_attractors) if (chordal_distance(a.real(), a.imag(), w.real(), w.imag()) < kSame) dup = true;
                if (!dup) finite_attractors.push_back(w);
            }

            std::vector<CriticalOrbitOutcome> found;
            int unresolved_n = 0;
            for (const Cplx& c0 : free_pts) {
                CriticalOrbitOutcome out = track_critical_orbit(compiled, inf, c0, o);
                if (!out.resolved()) { ++unresolved_n; continue; }
                if (out.kind == CriticalOrbitOutcome::Kind::Infinity) { inf_attractor = true; continue; }
                bool dup = false;
                if (out.period == 1) {
                    for (const Cplx& a : finite_attractors) {
                        if (chordal_distance(a.real(), a.imag(), out.cycle[0].real(), out.cycle[0].imag()) < kSame)
                            dup = true;
                    }
                }
                for (const CriticalOrbitOutcome& f : found) if (!dup && same_attractor(f, out, kSame)) dup = true;
                if (!dup) found.push_back(std::move(out));
            }
            const int count = (inf_attractor ? 1 : 0) + static_cast<int>(finite_attractors.size()) +
                              static_cast<int>(found.size());
            img.at(col, row) = static_cast<double>(count);
            if (unresolved) unresolved->at(col, row) = static_cast<double>(unresolved_n);
            // certain: always 0 (see the header comment) -- the image is zeroed above.
        }
    }, cancel);
    return img;
}

// parameter_period from the free critical orbits: the period of the cycle
// the TRACKED critical orbit lands on -- seeds exactly as the reconciled
// path (FromMap: the labelled free critical points, critical_index
// selecting; RelaxedNewtonPower: the closed form, first resolved wins) --
// classified by track_critical_orbit instead of per_seed_outcomes.
Image Renderer::render_parameter_period_orbits(CriticalPointFamily seed_family, int n,
                                               const std::atomic<bool>* cancel, Image* undetermined,
                                               Image* is_infinity, int critical_index,
                                               Image* mixed) const {
    const int res = view_.resolution;
    Image img(res, res);
    if (undetermined) *undetermined = Image(res, res);
    if (is_infinity) *is_infinity = Image(res, res);
    if (mixed) *mixed = Image(res, res);

    const RationalMap* custom = map_.custom_map();
    if (!custom) {
        if (undetermined) for (double& v : undetermined->data) v = 1.0;
        return img;
    }

    const bool from_map = seed_family == CriticalPointFamily::FromMap;
    const CriticalLabelBase label_base =
        from_map ? custom->critical_label_base() : CriticalLabelBase{};
    const bool poly = map_.escape_certified();
    const std::optional<Family> recognized = recognize_family(*custom);
    const PolyCoeffsInA esc_fit =
        (poly && !recognized) ? custom->compile_polynomial_coefficients_in_a() : PolyCoeffsInA{};

    CriticalOrbitOptions opts;
    opts.budget = discovery_budget(settings_.max_iter);
    opts.tol = settings_.tol;
    constexpr double kSame = 1e-6;   // the reconciled path's same_cycle tolerance

    parallel_columns([&](int col) {
        std::vector<Cplx> scratch;
        CompiledMap compiled;
        for (int row = 0; row < res; ++row) {
            if (masked_out(col, row)) continue;   // a fix-up pass: see set_pixel_mask
            const Cplx a = view_.coord(col, row);      // the PIXEL is the parameter
            const std::vector<Cplx> seeds = from_map ? custom->critical_point_labels(a, label_base)
                                                     : tracked_seeds(seed_family, n, a);
            int period = 0;
            bool inf_flag = false, resolved_any = false, mixed_flag = false;
            if (!seeds.empty()) {
                custom->compile_into(a, compiled);
                const InfinityStatus inf = infinity_status(compiled);
                CriticalOrbitOptions o = opts;
                if (poly) {
                    o.poly_R2 = poly_escape(map_, recognized, a, settings_.escape_radius, &esc_fit,
                                            &scratch).R2;
                }
                if (from_map) {
                    const int idx = std::clamp(critical_index, 0, static_cast<int>(seeds.size()) - 1);
                    std::vector<CriticalOrbitOutcome> outs;
                    outs.reserve(seeds.size());
                    for (const Cplx& s0 : seeds) outs.push_back(track_critical_orbit(compiled, inf, s0, o));
                    const CriticalOrbitOutcome& sel = outs[static_cast<std::size_t>(idx)];
                    if (sel.resolved()) {
                        period = sel.period;
                        inf_flag = sel.kind == CriticalOrbitOutcome::Kind::Infinity;
                        resolved_any = true;
                    }
                    const CriticalOrbitOutcome* first = nullptr;
                    for (const CriticalOrbitOutcome& oc : outs) {
                        if (!oc.resolved()) continue;
                        if (!first) { first = &oc; continue; }
                        if (!same_attractor(*first, oc, kSame)) { mixed_flag = true; break; }
                    }
                } else {
                    // First resolved wins. The closed-form seeds are images of
                    // each other under z -> omega z, which conjugates N_a to
                    // itself (N_a(omega z) = omega N_a(z)), so their fates agree
                    // in exact arithmetic: seed 0 plus ONE tie-break seed for a
                    // numerical straggler, not all n -- an undetermined pixel
                    // (40% of the default relaxed-Newton view) otherwise ran the
                    // full budget n times over.
                    const std::size_t n_try = std::min<std::size_t>(seeds.size(), 2);
                    for (std::size_t k = 0; k < n_try; ++k) {
                        const Cplx& s0 = seeds[k];
                        const CriticalOrbitOutcome oc = track_critical_orbit(compiled, inf, s0, o);
                        if (oc.resolved()) {
                            period = oc.period;
                            inf_flag = oc.kind == CriticalOrbitOutcome::Kind::Infinity;
                            resolved_any = true;
                            break;
                        }
                    }
                }
            }
            img.at(col, row) = inf_flag ? 0.0 : static_cast<double>(period);
            if (undetermined) undetermined->at(col, row) = resolved_any ? 0.0 : 1.0;
            if (is_infinity) is_infinity->at(col, row) = inf_flag ? 1.0 : 0.0;
            if (mixed) mixed->at(col, row) = mixed_flag ? 1.0 : 0.0;
        }
    }, cancel);
    return img;
}

// -----------------------------------------------------------------------------
// Parameter-plane Green's function (family escape-rate function, G_M(c) for
// the quadratic family) -- see the header comment for why this is a
// DIFFERENT function on a DIFFERENT space from render_greens, not a
// reparameterization of it. Structurally: render_parameter's per-pixel
// critical-point/step dispatch, with render_greens' accumulate-and-
// normalize body substituted for render_parameter's escape-time test.
// -----------------------------------------------------------------------------
// The pre-Stage-3 escape-radius path, UNCHANGED, extracted the same way as
// render_greens_polynomial.
Image Renderer::render_parameter_greens_polynomial(const std::atomic<bool>* cancel) const {
    const int    res  = view_.resolution;
    Image img(res, res);

    // See render_parameter for the three-path critical-point/step
    // dispatch this mirrors exactly.
    const RationalMap* custom = map_.custom_map();
    const std::optional<Family> recognized = custom ? recognize_family(*custom) : std::nullopt;

    const bool cp_fixed = !recognized && custom && custom->critical_points_constant();
    const Cplx fixed_c0 = cp_fixed ? map_.critical_point_at(Cplx(1.0, 0.0)) : Cplx(0.0, 0.0);

    // Unlike the critical point above, degree is ALWAYS parameter-
    // independent (RationalMap::degree(Cplx a) is purely structural and
    // never reads `a` -- see its own implementation), so it is computed
    // ONCE for the whole render, the same as render_greens does for its
    // own fixed-`a` case, never per-pixel.
    int degree;
    if (recognized) degree = Map(*recognized, Cplx(0.0, 0.0)).degree();
    else if (custom) degree = custom->degree(Cplx(0.0, 0.0));
    else degree = map_.degree();
    const double ddeg = static_cast<double>(degree);
    const PolyCoeffsInA esc_fit =
        (custom && !recognized) ? custom->compile_polynomial_coefficients_in_a() : PolyCoeffsInA{};

    parallel_columns([&](int col) {
        std::vector<Cplx> scratch;
        CompiledMap compiled;   // refilled per pixel, buffers reused
        for (int row = 0; row < res; ++row) {
            if (masked_out(col, row)) continue;   // a fix-up pass: see set_pixel_mask
            const Cplx p = view_.coord(col, row);      // the PIXEL is the parameter
            Cplx c0;
            if (recognized) c0 = Map::critical_point(*recognized, p);
            else if (cp_fixed) c0 = fixed_c0;
            else c0 = map_.critical_point_at(p);
            double zr = c0.real(), zi = c0.imag();

            if (custom && !recognized) custom->compile_into(p, compiled);
            const PolyEscape esc = poly_escape(map_, recognized, p, settings_.escape_radius,
                                               &esc_fit, &scratch);
            const double escR = std::sqrt(esc.R2);

            // Escape-rate potential G(z) = lim d^-n log+|f^n(z)|: normalize
            // AT the pixel's own escape iteration, not against a single
            // global max_iter^degree (see render_greens' own comment for
            // why the old accumulate-then-divide-by-degree^max_iter form
            // was simply wrong, not just overflow-prone).
            // Escaped orbits always get G > 0 (escape_potential), and an
            // overflowing one is estimated, not dropped (escape_log_mod):
            // G == 0 is reserved for "never escaped" -- the filled set.
            double g = 0.0;
            double prev_r = zr, prev_i = zi;
            for (int n = 0; n < settings_.max_iter; ++n) {
                if (recognized) {
                    Map::step_with(*recognized, p.real(), p.imag(), zr, zi);
                } else if (custom) {
                    compiled.step(zr, zi);
                } else {
                    map_.step_with_param(p, zr, zi);
                }
                const double m2 = zr * zr + zi * zi;
                if (overflowed(m2)) {
                    g = escape_potential(n + 1, escape_log_mod(prev_r, prev_i, ddeg, esc), ddeg, esc);
                    break;
                }
                const double mag = std::sqrt(m2);
                if (mag > escR) {
                    g = escape_potential(n + 1, std::log(mag), ddeg, esc);
                    break;
                }
                prev_r = zr; prev_i = zi;
            }
            img.at(col, row) = g;
        }
    }, cancel);
    return img;
}

// Stage 3's sphere-aware rational path -- see render_parameter_greens' own
// header doc comment for why this tracks chordal distance to a FIXED,
// trivial one-point "infinity" attractor rather than a per-parameter-pixel
// find_attractors call. render_parameter_basin (Parameter_basin) solves
// the harder multi-critical version of this same "which critical point(s),
// and against what" question; this function's own question stays the
// narrower "does THE critical orbit escape to infinity," which never
// needed find_attractors either. Same classify_rational_orbit/
// conformal_potential pair render_greens_rational uses, just with a
// per-PIXEL step closure (the parameter varies per pixel here) instead of
// a per-render-fixed StepPlan.
Image Renderer::render_parameter_greens_rational(GreensPotential potential, Image* exact,
                                                  const std::atomic<bool>* cancel) const {
    const int res = view_.resolution;
    Image img(res, res);
    if (exact) *exact = Image(res, res);

    const std::vector<double> ar{kInf};
    const std::vector<double> ai{0.0};
    const std::vector<int>    aid{1};
    const double tol = settings_.tol;

    // See render_parameter for the three-path critical-point/step dispatch
    // this mirrors exactly.
    const RationalMap* custom = map_.custom_map();
    const std::optional<Family> recognized = custom ? recognize_family(*custom) : std::nullopt;

    const bool cp_fixed = !recognized && custom && custom->critical_points_constant();
    const Cplx fixed_c0 = cp_fixed ? map_.critical_point_at(Cplx(1.0, 0.0)) : Cplx(0.0, 0.0);
    const PolyCoeffsInA esc_fit =
        (custom && !recognized) ? custom->compile_polynomial_coefficients_in_a() : PolyCoeffsInA{};

    parallel_columns([&](int col) {
        std::vector<Cplx> scratch;
        for (int row = 0; row < res; ++row) {
            const Cplx p = view_.coord(col, row);      // the PIXEL is the parameter
            Cplx c0;
            if (recognized) c0 = Map::critical_point(*recognized, p);
            else if (cp_fixed) c0 = fixed_c0;
            else c0 = map_.critical_point_at(p);

            const CompiledMap compiled = (custom && !recognized) ? custom->compile(p) : CompiledMap{};
            auto step = [&](double& zr, double& zi) {
                if (recognized) Map::step_with(*recognized, p.real(), p.imag(), zr, zi);
                else if (custom) compiled.step(zr, zi);
                else map_.step_with_param(p, zr, zi);
            };

            const OrbitFate fate = classify_rational_orbit(c0.real(), c0.imag(), step, ar, ai, aid,
                                                            tol, settings_.max_iter);

            double g = 0.0;
            bool is_exact = false;
            if (fate.resolved) {
                if (potential == GreensPotential::Pragmatic) {
                    g = fate.nu;
                } else {
                    const ConformalPotential cp = conformal_potential(fate);
                    g = cp.exact ? cp.value : fate.nu;
                    is_exact = cp.exact;
                }
            }
            img.at(col, row) = g;
            if (exact) exact->at(col, row) = is_exact ? 1.0 : 0.0;
        }
    }, cancel);
    return img;
}

Image Renderer::render_parameter_greens(const std::atomic<bool>* cancel, GreensPotential potential,
                                        Image* exact) const {
    if (map_.family() == Family::Composed) {   // no free parameter: honest zeros
        if (exact) *exact = Image(view_.resolution, view_.resolution);
        return Image(view_.resolution, view_.resolution);
    }
    if (map_.escape_certified()) return render_parameter_greens_polynomial(cancel);
    return render_parameter_greens_rational(potential, exact, cancel);
}

// -----------------------------------------------------------------------------
// Basins
// -----------------------------------------------------------------------------
Image Renderer::render_basin(const std::vector<Cycle>& cycles, Image* iterations,
                             const std::atomic<bool>* cancel) const {
    const int res = view_.resolution;
    Image img(res, res);
    if (iterations) *iterations = Image(res, res);
    if (cycles.empty()) return img;

    // Flatten to parallel arrays: better locality in the innermost test.
    std::vector<double> ar, ai;
    std::vector<int>    aid;
    for (const auto& cyc : cycles) {
        for (const auto& pt : cyc.points) {
            ar.push_back(pt.real());
            ai.push_back(pt.imag());
            aid.push_back(cyc.id);
        }
    }
    const int nattr = static_cast<int>(ar.size());
    const double tol = settings_.tol;

    // See render_julia: `a` = map_.param() is fixed for the whole render.
    const StepPlan plan = make_step_plan(map_);

    parallel_columns([&](int col) {
        for (int row = 0; row < res; ++row) {
            if (masked_out(col, row)) continue;   // a fix-up pass: see set_pixel_mask
            const Cplx c = view_.coord(col, row);
            double zr = c.real(), zi = c.imag();
            double label = 0.0;
            int steps = 0;

            for (int n = 0; n < settings_.max_iter; ++n) {
                plan.step(zr, zi);
                steps = n + 1;

                for (int k = 0; k < nattr; ++k) {
                    if (chordal_distance(zr, zi, ar[k], ai[k]) < tol) {
                        label = static_cast<double>(aid[k]);
                        break;
                    }
                }
                if (label > 0.0) break;
                if (is_bad(zr) || is_bad(zi)) break;
            }
            img.at(col, row) = label;
            if (iterations) iterations->at(col, row) = static_cast<double>(steps);
        }
    }, cancel);
    return img;
}

// -----------------------------------------------------------------------------
// Green's function
// -----------------------------------------------------------------------------
// The pre-Stage-3 escape-radius path, UNCHANGED, extracted the same way
// render_julia_polynomial was in Stage 2 -- correct and fast for a
// CERTIFIED polynomial, where PRAGMATIC and CONFORMAL-Boettcher already
// coincide exactly (see GreensPotential's own doc comment), so there is
// nothing a `potential` selector would even distinguish here.
Image Renderer::render_greens_polynomial(const std::atomic<bool>* cancel) const {
    const int    res  = view_.resolution;
    const RationalMap* gcustom = map_.custom_map();
    const PolyEscape esc = poly_escape(
        map_, gcustom ? recognize_family(*gcustom) : std::nullopt, map_.param(),
        settings_.escape_radius);
    const double escR = std::sqrt(esc.R2);
    const double ddeg = static_cast<double>(map_.degree());
    Image img(res, res);

    // See render_julia: `a` = map_.param() is fixed for the whole render.
    const StepPlan plan = make_step_plan(map_);

    parallel_columns([&](int col) {
        for (int row = 0; row < res; ++row) {
            if (masked_out(col, row)) continue;   // a fix-up pass: see set_pixel_mask
            const Cplx c = view_.coord(col, row);
            double zr = c.real(), zi = c.imag();

            // Escape-rate potential: G(z) = lim_{n->inf} d^-n log+|f^n(z)|.
            // Normalize AT the pixel's own escape iteration n, not by
            // accumulating log(max(|z|,1)) over the WHOLE orbit and
            // dividing by one global degree^max_iter. That old form was
            // wrong, not just overflow-prone: measured on z^2+c, the
            // accumulated sum saturates near 58 while degree^max_iter
            // (2^200) is ~1.6e60, so G ~ 1e-59 everywhere -- a constant
            // field that renders flat gray at any color scaling, not a
            // dead pixel here and there. Per-pixel normalization at each
            // pixel's own (usually small) escape step keeps values
            // well-scaled: ~83% of pixels nonzero with genuine ~1e56
            // dynamic range on the same test case. Non-escaping pixels
            // get exactly 0, matching G's own definition on the filled
            // set. This also removes the overflow case this function
            // used to guard against (`normalized`/kHuge/is_bad on the
            // accumulator): std::pow(degree, n+1) is only ever evaluated
            // at ONE pixel's own escape step, essentially never near
            // max_iter; when it is (d^n overflows past max_iter ~1074 for
            // d = 2), escape_potential floors G at the smallest positive
            // double rather than letting it read as the filled set's 0.
            // See render_parameter_greens_polynomial: escaped => G > 0.
            double g = 0.0;
            double prev_r = zr, prev_i = zi;
            for (int n = 0; n < settings_.max_iter; ++n) {
                plan.step(zr, zi);
                const double m2 = zr * zr + zi * zi;
                if (overflowed(m2)) {
                    g = escape_potential(n + 1, escape_log_mod(prev_r, prev_i, ddeg, esc), ddeg, esc);
                    break;
                }
                const double mag = std::sqrt(m2);
                if (mag > escR) {
                    g = escape_potential(n + 1, std::log(mag), ddeg, esc);
                    break;
                }
                prev_r = zr; prev_i = zi;
            }
            img.at(col, row) = g;
        }
    }, cancel);
    return img;
}

// Stage 3's sphere-aware rational path -- same classify_rational_orbit
// (shared with render_julia_rational) supplying BOTH the resolved
// attractor's chordal approach data and the PRAGMATIC value directly;
// CONFORMAL is derived from that same data by conformal_potential (see its
// own doc comment for the Boettcher/Koenigs derivations). escape_radius
// plays no role, same reasoning as render_julia_rational's own.
Image Renderer::render_greens_rational(const std::vector<Cycle>& cycles, GreensPotential potential,
                                       Image* exact, const std::atomic<bool>* cancel) const {
    const int res = view_.resolution;
    Image img(res, res);
    if (exact) *exact = Image(res, res);
    if (cycles.empty()) return img;

    std::vector<double> ar, ai;
    std::vector<int>    aid;
    for (const auto& cyc : cycles) {
        for (const auto& pt : cyc.points) {
            ar.push_back(pt.real());
            ai.push_back(pt.imag());
            aid.push_back(cyc.id);
        }
    }
    const double tol = settings_.tol;
    const StepPlan plan = make_step_plan(map_);

    parallel_columns([&](int col) {
        for (int row = 0; row < res; ++row) {
            const Cplx c = view_.coord(col, row);
            const OrbitFate fate = classify_rational_orbit(
                c.real(), c.imag(), [&](double& zr, double& zi) { plan.step(zr, zi); },
                ar, ai, aid, tol, settings_.max_iter);

            double g = 0.0;
            bool is_exact = false;
            if (fate.resolved) {
                if (potential == GreensPotential::Pragmatic) {
                    g = fate.nu;
                } else {
                    const ConformalPotential cp = conformal_potential(fate);
                    g = cp.exact ? cp.value : fate.nu;
                    is_exact = cp.exact;
                }
            }
            img.at(col, row) = g;
            if (exact) exact->at(col, row) = is_exact ? 1.0 : 0.0;
        }
    }, cancel);
    return img;
}

Image Renderer::render_greens(const std::atomic<bool>* cancel, const std::vector<Cycle>& cycles,
                              GreensPotential potential, Image* exact) const {
    if (map_.escape_certified()) return render_greens_polynomial(cancel);
    return render_greens_rational(cycles, potential, exact, cancel);
}

// =============================================================================
// Target ("fate") colouring -- see TargetMatch / render_parameter_targets in
// renderer.hpp.
// =============================================================================
namespace {

const Cplx kInfPoint(std::numeric_limits<double>::infinity(), 0.0);

// One pixel's classification. `tv` holds every target's value at this pixel
// (NaN = could not be evaluated: that row never matches); `land_idx` the rows
// matched by landing, in order, with `land_pts` their values.
struct TargetPixel {
    int    label = kTargetUndecided;
    double smooth = 0.0;
    int    period = 0;
    bool   conflict = false;
};

struct TargetScratch {
    std::vector<Cplx> tv, land_pts;
    std::vector<int>  land_idx, first_hit;
};

bool cplx_nan(Cplx z) { return z.real() != z.real() || z.imag() != z.imag(); }

// Evaluates every target at parameter a into s.tv, and gathers the lands-on
// rows (skipping NaN values) into s.land_idx / s.land_pts.
void eval_targets(const std::vector<Target>& targets, Cplx a, std::vector<Cplx>& expr_stack,
                  TargetScratch& s) {
    s.tv.resize(targets.size());
    s.land_idx.clear();
    s.land_pts.clear();
    for (std::size_t j = 0; j < targets.size(); ++j) {
        const Target& t = targets[j];
        Cplx v = kInfPoint;
        if (!t.infinity) {
            if (!t.value.valid()) {
                v = Cplx(std::nan(""), 0.0);
            } else {
                if (expr_stack.size() < t.value.stack_depth()) expr_stack.resize(t.value.stack_depth());
                v = t.value.eval(Cplx(0.0, 0.0), a, expr_stack.data());
                if (std::isinf(v.real()) || std::isinf(v.imag())) v = kInfPoint;
            }
        }
        s.tv[j] = v;
        if (t.match == TargetMatch::LandsOn && !cplx_nan(v)) {
            s.land_idx.push_back(static_cast<int>(j));
            s.land_pts.push_back(v);
        }
    }
}

TargetPixel classify_targets(const CompiledMap& f, const InfinityStatus& inf, Cplx c0,
                             const std::vector<Target>& targets, double tol,
                             const CriticalOrbitOptions& opts, TargetScratch& s) {
    TargetPixel px;
    if (cplx_nan(c0)) return px;
    const CriticalOrbitOutcome o = track_critical_orbit(f, inf, c0, opts);
    if (!s.land_idx.empty())
        first_landings(f, inf, c0, s.land_pts, tol, opts.budget, opts.poly_R2, s.first_hit);

    int matches = 0;
    std::size_t li = 0;   // position in land_idx
    for (std::size_t j = 0; j < targets.size(); ++j) {
        bool hit = false;
        double sm = 0.0;
        if (targets[j].match == TargetMatch::LandsOn) {
            if (li < s.land_idx.size() && s.land_idx[li] == static_cast<int>(j)) {
                const int n = s.first_hit[li++];
                if (n > 0) { hit = true; sm = static_cast<double>(n); }
            }
        } else if (o.resolved() && !cplx_nan(s.tv[j])) {
            for (const Cplx& c : o.cycle) {
                if (sphere_chordal(c, s.tv[j]) < tol) { hit = true; break; }
            }
            sm = o.nu;
        }
        if (!hit) continue;
        if (matches++ == 0) { px.label = static_cast<int>(j); px.smooth = sm; }
    }
    px.conflict = matches >= 2;
    if (o.resolved()) px.period = o.period;
    if (matches == 0) {
        px.label = o.resolved() ? kTargetOther : kTargetUndecided;
        px.smooth = o.resolved() ? o.nu : 0.0;
    }
    return px;
}

// The orbit options a Targets render runs with at parameter p.
CriticalOrbitOptions target_orbit_options(const Map& map, const std::optional<Family>& recognized,
                                          const PolyCoeffsInA& fit, Cplx p, const RenderSettings& rs,
                                          int degree, std::vector<Cplx>& scratch) {
    CriticalOrbitOptions o;
    o.budget = rs.max_iter;
    o.tol = rs.tol;
    if (map.escape_certified()) {
        const PolyEscape esc = poly_escape(map, recognized, p, rs.escape_radius, &fit, &scratch);
        o.poly_R2 = esc.R2;
        o.poly_degree = degree;
        o.poly_offset = esc.offset;
    }
    return o;
}

TargetsResult empty_targets(int res) {
    TargetsResult out;
    out.labels = Image(res, res);
    out.smooth = Image(res, res);
    out.period = Image(res, res);
    std::fill(out.labels.data.begin(), out.labels.data.end(), static_cast<double>(kTargetUndecided));
    return out;
}

// The degree to use for the polynomial smooth escape fraction.
int targets_degree(const Map& map, const RationalMap* rmap, const std::optional<Family>& recognized) {
    if (recognized) return Map(*recognized, Cplx(0.0, 0.0)).degree();
    if (map.custom_map()) return map.custom_map()->degree(Cplx(0.618, 0.382));
    if (rmap) return rmap->degree(Cplx(0.618, 0.382));
    return map.degree();
}

}  // namespace

TargetsResult Renderer::render_parameter_targets(const TargetSeed& seed,
                                                 const std::vector<Target>& targets, double tol,
                                                 const std::atomic<bool>* cancel) const {
    const int res = view_.resolution;
    TargetsResult out = empty_targets(res);
    if (map_.family() == Family::Composed) return out;   // no free parameter

    std::optional<RationalMap> synthesized;
    const RationalMap* rmap = orbit_map(map_, synthesized);
    if (!rmap) return out;
    const RationalMap* custom = map_.custom_map();
    const std::optional<Family> recognized = custom ? recognize_family(*custom) : std::nullopt;
    const PolyCoeffsInA fit = (custom && !recognized && map_.escape_certified())
                                  ? custom->compile_polynomial_coefficients_in_a()
                                  : PolyCoeffsInA{};
    const int degree = targets_degree(map_, rmap, recognized);
    const bool by_label = seed.kind != TargetSeed::Kind::Expression;
    const CriticalLabelBase base = by_label ? rmap->critical_label_base() : CriticalLabelBase{};

    std::atomic<long long> conflicts{0};
    parallel_columns([&](int col) {
        CompiledMap compiled;
        TargetScratch s;
        std::vector<Cplx> expr_stack, scratch;
        long long local_conflicts = 0;
        for (int row = 0; row < res; ++row) {
            if (masked_out(col, row)) continue;   // a fix-up pass: see set_pixel_mask
            const Cplx p = view_.coord(col, row);   // the PIXEL is the parameter
            rmap->compile_into(p, compiled);
            const InfinityStatus inf = infinity_status(compiled);

            Cplx c0(std::nan(""), 0.0);
            if (!by_label) {
                if (seed.expr.valid()) {
                    if (expr_stack.size() < seed.expr.stack_depth()) expr_stack.resize(seed.expr.stack_depth());
                    c0 = seed.expr.eval(Cplx(0.0, 0.0), p, expr_stack.data());
                }
            } else {
                const std::vector<Cplx> lab = rmap->critical_point_labels(p, base);
                if (seed.index >= 0 && seed.index < static_cast<int>(lab.size())) {
                    c0 = lab[static_cast<std::size_t>(seed.index)];
                    if (seed.kind == TargetSeed::Kind::CriticalValue) {
                        if (!std::isfinite(c0.real()) || !std::isfinite(c0.imag()))
                            c0 = inf.fixed ? kInfPoint : inf.image;
                        else
                            c0 = compiled_eval(compiled, c0);
                    }
                }
            }
            eval_targets(targets, p, expr_stack, s);
            const CriticalOrbitOptions opts =
                target_orbit_options(map_, recognized, fit, p, settings_, degree, scratch);
            const TargetPixel px = classify_targets(compiled, inf, c0, targets, tol, opts, s);
            out.labels.at(col, row) = static_cast<double>(px.label);
            out.smooth.at(col, row) = px.smooth;
            out.period.at(col, row) = static_cast<double>(px.period);
            if (px.conflict) ++local_conflicts;
        }
        conflicts += local_conflicts;
    }, cancel);
    out.conflicts = conflicts.load();
    return out;
}

TargetsResult Renderer::render_julia_targets(const std::vector<Target>& targets, double tol,
                                             const std::atomic<bool>* cancel) const {
    const int res = view_.resolution;
    TargetsResult out = empty_targets(res);
    std::optional<RationalMap> synthesized;
    const RationalMap* rmap = orbit_map(map_, synthesized);
    if (!rmap || map_.family() == Family::Composed) return out;   // no compiled form

    const Cplx a = map_.param();
    const RationalMap* custom = map_.custom_map();
    const std::optional<Family> recognized = custom ? recognize_family(*custom) : std::nullopt;
    const int degree = targets_degree(map_, rmap, recognized);
    const CompiledMap compiled = rmap->compile(a);
    const InfinityStatus inf = infinity_status(compiled);
    std::vector<Cplx> scratch, expr_stack;
    const CriticalOrbitOptions opts =
        target_orbit_options(map_, recognized, PolyCoeffsInA{}, a, settings_, degree, scratch);
    TargetScratch frame;   // the targets, once per frame
    eval_targets(targets, a, expr_stack, frame);

    std::atomic<long long> conflicts{0};
    parallel_columns([&](int col) {
        TargetScratch s = frame;
        long long local_conflicts = 0;
        for (int row = 0; row < res; ++row) {
            if (masked_out(col, row)) continue;   // a fix-up pass: see set_pixel_mask
            const TargetPixel px =
                classify_targets(compiled, inf, view_.coord(col, row), targets, tol, opts, s);
            out.labels.at(col, row) = static_cast<double>(px.label);
            out.smooth.at(col, row) = px.smooth;
            out.period.at(col, row) = static_cast<double>(px.period);
            if (px.conflict) ++local_conflicts;
        }
        conflicts += local_conflicts;
    }, cancel);
    out.conflicts = conflicts.load();
    return out;
}

// =============================================================================
// Lyapunov exponents -- see render_julia_lyapunov in renderer.hpp.
// =============================================================================
namespace {

LyapunovImages empty_lyapunov(int res) {
    LyapunovImages out;
    out.chi = Image(res, res);
    out.kind = Image(res, res);
    out.period = Image(res, res);
    out.critical = Image(res, res);
    std::fill(out.chi.data.begin(), out.chi.data.end(), std::numeric_limits<double>::quiet_NaN());
    std::fill(out.kind.data.begin(), out.kind.data.end(), static_cast<double>(LyapunovKind::Undefined));
    std::fill(out.critical.data.begin(), out.critical.data.end(), -1.0);
    return out;
}

void put_lyapunov(LyapunovImages& out, int col, int row, const PixelLyapunov& px, int critical) {
    out.chi.at(col, row) = px.value;
    out.kind.at(col, row) = static_cast<double>(px.kind);
    out.period.at(col, row) = static_cast<double>(px.period);
    out.critical.at(col, row) = static_cast<double>(critical);
}

// Max/Min order: NaN below everything.
double lyap_key(double v) { return v != v ? -std::numeric_limits<double>::infinity() : v; }

}  // namespace

LyapunovImages Renderer::render_julia_lyapunov(const LyapunovOptions& opts,
                                               const std::atomic<bool>* cancel) const {
    const int res = view_.resolution;
    LyapunovImages out = empty_lyapunov(res);
    std::optional<RationalMap> synthesized;
    const RationalMap* rmap = orbit_map(map_, synthesized);
    if (!rmap || map_.family() == Family::Composed) return out;

    const Cplx a = map_.param();
    const RationalMap* custom = map_.custom_map();
    const std::optional<Family> recognized = custom ? recognize_family(*custom) : std::nullopt;
    const int degree = targets_degree(map_, rmap, recognized);
    const CompiledMap compiled = rmap->compile(a);
    const InfinityStatus inf = infinity_status(compiled);
    const SphereFraction f = SphereFraction::from_map(*rmap, a);
    std::vector<Cplx> scratch;
    const CriticalOrbitOptions orbit_opts =
        target_orbit_options(map_, recognized, PolyCoeffsInA{}, a, settings_, degree, scratch);

    parallel_columns([&](int col) {
        for (int row = 0; row < res; ++row) {
            if (masked_out(col, row)) continue;   // a fix-up pass: see set_pixel_mask
            put_lyapunov(out, col, row,
                         pixel_lyapunov(compiled, inf, f, view_.coord(col, row), orbit_opts, opts), -1);
        }
    }, cancel);
    return out;
}

LyapunovImages Renderer::render_parameter_lyapunov(const LyapunovOptions& opts, LyapunovCombine combine,
                                                   int critical_index,
                                                   const std::atomic<bool>* cancel) const {
    const int res = view_.resolution;
    LyapunovImages out = empty_lyapunov(res);
    if (map_.family() == Family::Composed) return out;   // no free parameter
    std::optional<RationalMap> synthesized;
    const RationalMap* rmap = orbit_map(map_, synthesized);
    if (!rmap) return out;
    const RationalMap* custom = map_.custom_map();
    const std::optional<Family> recognized = custom ? recognize_family(*custom) : std::nullopt;
    const PolyCoeffsInA fit = (custom && !recognized && map_.escape_certified())
                                  ? custom->compile_polynomial_coefficients_in_a()
                                  : PolyCoeffsInA{};
    const int degree = targets_degree(map_, rmap, recognized);
    const CriticalLabelBase base = rmap->critical_label_base();

    parallel_columns([&](int col) {
        CompiledMap compiled;
        SphereFraction f;
        std::vector<Cplx> N, D, scratch;
        for (int row = 0; row < res; ++row) {
            if (masked_out(col, row)) continue;   // a fix-up pass: see set_pixel_mask
            const Cplx p = view_.coord(col, row);   // the PIXEL is the parameter
            rmap->compile_into(p, compiled);
            const InfinityStatus inf = infinity_status(compiled);
            rmap->fraction(p, N, D);
            f.assign(N, D);
            const CriticalOrbitOptions orbit_opts =
                target_orbit_options(map_, recognized, fit, p, settings_, degree, scratch);
            const std::vector<Cplx> crit = rmap->critical_point_labels(p, base);
            if (crit.empty()) continue;   // no free critical point: undefined
            if (combine == LyapunovCombine::PerCritical) {
                const int k = std::clamp(critical_index, 0, static_cast<int>(crit.size()) - 1);
                put_lyapunov(out, col, row,
                             pixel_lyapunov(compiled, inf, f, crit[static_cast<std::size_t>(k)],
                                            orbit_opts, opts), k);
                continue;
            }
            PixelLyapunov best;
            int best_k = -1;
            for (std::size_t k = 0; k < crit.size(); ++k) {
                const PixelLyapunov px = pixel_lyapunov(compiled, inf, f, crit[k], orbit_opts, opts);
                const bool better = best_k < 0 ||
                    (combine == LyapunovCombine::Max ? lyap_key(px.value) > lyap_key(best.value)
                                                     : (best.value != best.value ||
                                                        (px.value == px.value && px.value < best.value)));
                if (better) { best = px; best_k = static_cast<int>(k); }
            }
            put_lyapunov(out, col, row, best, best_k);
        }
    }, cancel);
    return out;
}

Image Renderer::render_parameter_lyapunov_exponent(int samples, std::uint64_t seed, Image* std_error,
                                                   Image* exact, const std::atomic<bool>* cancel) const {
    const int res = view_.resolution;
    Image out(res, res), se(res, res), ex(res, res);
    std::fill(out.data.begin(), out.data.end(), std::numeric_limits<double>::quiet_NaN());
    std::optional<RationalMap> synthesized;
    const RationalMap* rmap = map_.family() == Family::Composed ? nullptr : orbit_map(map_, synthesized);
    if (rmap) {
        const bool poly = map_.escape_certified();
        const int max_iter = std::max(settings_.max_iter, 10000);
        parallel_columns([&](int col) {
            for (int row = 0; row < res; ++row) {
                if (masked_out(col, row)) continue;   // a fix-up pass: see set_pixel_mask
                const Cplx p = view_.coord(col, row);   // the PIXEL is the parameter
                // Exact at every pixel: the polynomial formula, else DeMarco's
                // (no randomness, so the Laplacian is clean for rational
                // families too). The estimator stays in the engine as the
                // independent check (test_demarco.py), not here.
                LyapunovExponent L = poly ? polynomial_lyapunov_exponent(*rmap, p, max_iter)
                                          : LyapunovExponent{};
                if (!L.ok) L = lyapunov_exact_rational(*rmap, p);
                if (!L.ok) continue;
                out.at(col, row) = L.value;
                se.at(col, row) = L.std_error;
                ex.at(col, row) = L.exact ? 1.0 : 0.0;
            }
        }, cancel);
    }
    if (std_error) *std_error = std::move(se);
    if (exact) *exact = std::move(ex);
    return out;
}

}  // namespace cdx
