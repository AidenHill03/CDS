// lyapunov.cpp -- see cdx/lyapunov.hpp for the formulas and the chart scheme.
#include "cdx/lyapunov.hpp"

#include "cdx/analysis.hpp"
#include "cdx/roots.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace cdx {

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

std::size_t trimmed_size(const std::vector<Cplx>& c) {
    std::size_t n = c.size();
    while (n > 0 && c[n - 1] == Cplx(0.0, 0.0)) --n;
    return n;
}

// Value and derivative of the degree-d polynomial c (ascending, d+1 entries)
// at x, by Horner. Hand-rolled real/imag (CLAUDE.md: no std::complex in hot loops).
inline void horner2(const double* cr, const double* ci, int d, double xr, double xi,
                    double& vr, double& vi, double& dvr, double& dvi) {
    vr = cr[d]; vi = ci[d];
    dvr = 0.0; dvi = 0.0;
    for (int k = d - 1; k >= 0; --k) {
        const double ndr = dvr * xr - dvi * xi + vr;
        const double ndi = dvr * xi + dvi * xr + vi;
        dvr = ndr; dvi = ndi;
        const double nvr = vr * xr - vi * xi + cr[k];
        const double nvi = vr * xi + vi * xr + ci[k];
        vr = nvr; vi = nvi;
    }
}

}  // namespace

void SphereFraction::assign(const std::vector<Cplx>& N, const std::vector<Cplx>& D) {
    const std::size_t nn = trimmed_size(N), nd = trimmed_size(D);
    const std::size_t len = std::max<std::size_t>(std::max(nn, nd), 1);
    d = static_cast<int>(len) - 1;
    nr.assign(len, 0.0); ni.assign(len, 0.0);
    dr.assign(len, 0.0); di.assign(len, 0.0);
    for (std::size_t k = 0; k < nn; ++k) { nr[k] = N[k].real(); ni[k] = N[k].imag(); }
    for (std::size_t k = 0; k < nd; ++k) { dr[k] = D[k].real(); di[k] = D[k].imag(); }
    rnr.assign(nr.rbegin(), nr.rend()); rni.assign(ni.rbegin(), ni.rend());
    rdr.assign(dr.rbegin(), dr.rend()); rdi.assign(di.rbegin(), di.rend());
}

SphereFraction SphereFraction::from_coefficients(const std::vector<Cplx>& N, const std::vector<Cplx>& D) {
    SphereFraction f;
    f.assign(N, D);
    return f;
}

SphereFraction SphereFraction::from_map(const RationalMap& map, Cplx a) {
    std::vector<Cplx> N, D;
    map.fraction(a, N, D);
    return from_coefficients(N, D);
}

ChartPoint chart_point(Cplx z) {
    ChartPoint p;
    const double zr = z.real(), zi = z.imag();
    if (zr != zr || zi != zi) { p.xr = p.xi = kNaN; return p; }
    if (std::isinf(zr) || std::isinf(zi)) { p.recip = true; return p; }   // infinity: w = 0
    const double r2 = zr * zr + zi * zi;
    if (r2 <= 1.0) { p.xr = zr; p.xi = zi; return p; }
    p.recip = true;
    p.xr = zr / r2; p.xi = -zi / r2;
    return p;
}

Cplx chart_to_plane(const ChartPoint& p) {
    if (!p.recip) return {p.xr, p.xi};
    const double r2 = p.xr * p.xr + p.xi * p.xi;
    if (r2 == 0.0) return {kInf, 0.0};
    return {p.xr / r2, -p.xi / r2};
}

bool sphere_step(const SphereFraction& f, ChartPoint& p, LyapunovMetric metric, double& log_term) {
    const double* cnr = p.recip ? f.rnr.data() : f.nr.data();
    const double* cni = p.recip ? f.rni.data() : f.ni.data();
    const double* cdr = p.recip ? f.rdr.data() : f.dr.data();
    const double* cdi = p.recip ? f.rdi.data() : f.di.data();
    double xr = p.xr, xi = p.xi;
    double Nr, Ni, Npr, Npi, Dr, Di, Dpr, Dpi;
    horner2(cnr, cni, f.d, xr, xi, Nr, Ni, Npr, Npi);
    horner2(cdr, cdi, f.d, xr, xi, Dr, Di, Dpr, Dpi);
    double n2 = Nr * Nr + Ni * Ni, d2 = Dr * Dr + Di * Di;
    if (n2 + d2 == 0.0) {
        // x is a root of both N and D: the fraction isn't reduced (a common
        // factor; RationalMap::fraction promises nothing more). f is still
        // defined there by continuity, so evaluate a hair away.
        xr += 1e-9; xi += 1e-9;
        horner2(cnr, cni, f.d, xr, xi, Nr, Ni, Npr, Npi);
        horner2(cdr, cdi, f.d, xr, xi, Dr, Di, Dpr, Dpi);
        n2 = Nr * Nr + Ni * Ni; d2 = Dr * Dr + Di * Di;
    }
    // W = N'D - ND' (the derivative's numerator, in this chart).
    const double Wr = (Npr * Dr - Npi * Di) - (Nr * Dpr - Ni * Dpi);
    const double Wi = (Npr * Di + Npi * Dr) - (Nr * Dpi + Ni * Dpr);
    const double w2 = Wr * Wr + Wi * Wi;
    const double x2 = xr * xr + xi * xi;

    bool ok = true;
    if (metric == LyapunovMetric::Spherical) {
        log_term = 0.5 * std::log(w2) + std::log1p(x2) - std::log(n2 + d2);
    } else if (d2 == 0.0 || (p.recip && x2 == 0.0)) {
        log_term = kInf;   // a pole, or infinity: |f'| is not a finite number there
        ok = false;
    } else {
        // plane chart: |W|/|D|^2; reciprocal chart: |f'(z)| = |w|^2 |h'(w)|.
        log_term = 0.5 * std::log(w2) - std::log(d2) + (p.recip ? std::log(x2) : 0.0);
    }

    // The image f(z) = N/D, stored in whichever chart keeps |x| <= 1.
    if (n2 <= d2) {
        const double inv = 1.0 / d2;
        p.xr = (Nr * Dr + Ni * Di) * inv;
        p.xi = (Ni * Dr - Nr * Di) * inv;
        p.recip = false;
    } else {
        const double inv = 1.0 / n2;
        p.xr = (Dr * Nr + Di * Ni) * inv;
        p.xi = (Di * Nr - Dr * Ni) * inv;
        p.recip = true;
    }
    return ok;
}

LyapunovOrbit lyapunov_orbit(const SphereFraction& f, ChartPoint p, int burn_in, int n,
                             LyapunovMetric metric) {
    LyapunovOrbit out;
    if (burn_in < 0) burn_in = 0;
    if (n <= burn_in) n = burn_in + 1;
    double sum = 0.0, pre_sum = 0.0;
    int terms = 0, pre_terms = 0;
    for (int k = 0; k < n; ++k) {
        if (!(std::isfinite(p.xr) && std::isfinite(p.xi))) { out.nan = true; break; }
        double t;
        if (!sphere_step(f, p, metric, t)) { out.escaped = true; break; }
        if (t != t) { out.nan = true; break; }
        const bool clamped = t < kLyapunovLogClamp;
        if (clamped) t = kLyapunovLogClamp;
        if (k >= burn_in) {
            if (clamped) out.superattracting = true;
            sum += t; ++terms;
        } else if (!clamped) {
            // Kept for an orbit that escapes during the burn-in (Euclidean),
            // without exact critical-point hits: on an escaping orbit that is
            // only ever the seed itself (a critical orbit's k = 0), and its
            // log 1e-300 would swamp a short average.
            pre_sum += t; ++pre_terms;
        }
    }
    out.last = p;
    if (out.nan) { out.value = kNaN; return out; }
    if (out.superattracting) { out.value = -kInf; out.terms = terms; return out; }
    if (terms == 0 && out.escaped) {   // Euclidean: escaped during the burn-in
        sum = pre_sum; terms = pre_terms;
    }
    out.terms = terms;
    out.value = terms > 0 ? sum / terms : kNaN;
    return out;
}

PixelLyapunov pixel_lyapunov(const CompiledMap& compiled, const InfinityStatus& inf,
                             const SphereFraction& f, Cplx z0, const CriticalOrbitOptions& orbit_opts,
                             const LyapunovOptions& opts) {
    PixelLyapunov px;
    if (z0.real() != z0.real() || z0.imag() != z0.imag()) {
        px.value = kNaN;
        return px;
    }
    if (opts.exact_cycles) {
        const CriticalOrbitOutcome o = track_critical_orbit(compiled, inf, z0, orbit_opts);
        const bool usable = o.resolved() && o.period > 0 &&
            !(o.kind == CriticalOrbitOutcome::Kind::Infinity && opts.metric == LyapunovMetric::Euclidean);
        if (usable) {
            const double lam = std::abs(o.multiplier);
            px.period = o.period;
            // A refined multiplier this small is rounding in the Newton-
            // refined cycle point (z^2's fixed point 0 comes back as ~1e-14,
            // lambda ~1e-28), not a measurement: superattracting.
            if (lam <= kSuperattractingMultiplier) {
                px.value = -kInf;
                px.kind = LyapunovKind::Superattracting;
            } else if (lam < 1.0) {
                px.value = std::log(lam) / o.period;
                px.kind = LyapunovKind::Exact;
            } else {
                px.period = 0;   // not attracting after all: fall through to the orbit
            }
            if (px.period > 0) return px;
        }
    }
    const LyapunovOrbit r = lyapunov_orbit(f, chart_point(z0), opts.burn_in, opts.n, opts.metric);
    if (r.nan || r.value != r.value) {
        px.value = kNaN;
        px.kind = LyapunovKind::Undefined;
    } else if (r.superattracting) {
        px.value = -kInf;
        px.kind = LyapunovKind::Superattracting;
    } else {
        px.value = r.value;
        px.kind = LyapunovKind::Finite;
        px.escaped = r.escaped;
    }
    return px;
}

// ---- L(f) -------------------------------------------------------------------
LyapunovExponent polynomial_lyapunov_exponent(const RationalMap& map, Cplx a, int max_iter) {
    LyapunovExponent out;
    std::vector<Cplx> coeffs;
    if (!map.polynomial_coefficients(a, coeffs)) {
        // A common factor that moves with a (PQReduction::Kind::Moving): the
        // map is a polynomial at this a once it cancels, e.g.
        // (z - a)(z^2 + a)/(z - a) = z^2 + a.
        if (map.pq_reduction().kind != PQReduction::Kind::Moving) return out;
        std::vector<Cplx> N, D;
        map.fraction(a, N, D);
        while (!D.empty() && D.back() == Cplx(0.0, 0.0)) D.pop_back();
        if (D.size() != 1) return out;
        coeffs = N;
        for (Cplx& c : coeffs) c /= D[0];
    }
    while (!coeffs.empty() && coeffs.back() == Cplx(0.0, 0.0)) coeffs.pop_back();
    const int d = static_cast<int>(coeffs.size()) - 1;
    if (d < 2) return out;
    const double offset = std::log(std::abs(coeffs.back())) / (d - 1);
    const double dd = static_cast<double>(d);
    const CompiledMap f = map.compile(a);
    constexpr double kFar2 = 1e40;   // |z| > 1e20
    // HOW FAR TO FOLLOW AN ORBIT. G(z_n) = d^n G(z), and G <= log+|z| + C on
    // the plane, C = log(max(1, R)) + |offset| with R the certified escape
    // radius. So an orbit still inside |z| < 1e20 after n steps has
    // G(z) <= (46.1 + C) / d^n: below 1e-17 once n exceeds n_needed (~64
    // for d = 2), and treating it as bounded (G = 0) changes nothing in
    // double precision. Following every bounded orbit for max_iter steps
    // (M's whole interior) cost 20x for nothing.
    std::vector<Cplx> mono(coeffs);
    const double R = polynomial_escape_radius(mono);
    const double C = std::log(std::max(1.0, R)) + std::abs(offset);
    const int n_needed = static_cast<int>(std::ceil(std::log((46.1 + C) / 1e-17) / std::log(dd))) + 1;
    const int steps = std::min(max_iter, n_needed);
    double sum = std::log(dd);
    for (const Cplx& c : map.critical_points(a)) {
        if (!std::isfinite(c.real()) || !std::isfinite(c.imag())) continue;   // infinity
        double zr = c.real(), zi = c.imag();
        for (int n = 1; n <= steps; ++n) {
            f.step(zr, zi);
            const double m2 = zr * zr + zi * zi;
            if (!(m2 == m2)) break;
            if (m2 > kFar2) {
                sum += (0.5 * std::log(m2) + offset) / std::pow(dd, n);
                break;
            }
        }
    }
    out.value = sum;
    out.exact = true;
    out.ok = true;
    return out;
}

namespace {

// splitmix64: a tiny, fully deterministic stream (identical on every
// platform and compiler, unlike std's distributions).
inline std::uint64_t splitmix64(std::uint64_t& x) {
    std::uint64_t z = (x += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

}  // namespace

LyapunovExponent estimate_lyapunov_exponent(const RationalMap& map, Cplx a, int samples, int burn_in,
                                            std::uint64_t seed, Cplx w0) {
    LyapunovExponent out;
    std::vector<Cplx> N, D;
    map.fraction(a, N, D);
    const SphereFraction f = SphereFraction::from_coefficients(N, D);
    const int d = f.d;
    if (d < 2 || samples < 1) return out;
    N.resize(static_cast<std::size_t>(d) + 1, Cplx(0.0, 0.0));
    D.resize(static_cast<std::size_t>(d) + 1, Cplx(0.0, 0.0));

    // A DEGENERATE PARAMETER: N and D share a root (Kim's (z^2+a)/(z^2-1) at
    // a = -1 is the constant 1). The degree drops there, the d pre-images
    // are no longer f's, and L is not the family's -- report undefined
    // rather than log 1e-300. Measure zero, but grids land on it (a = -1).
    {
        double scale = 0.0;
        for (const Cplx& c : N) scale = std::max(scale, std::abs(c));
        for (const Cplx& p : roots(Polynomial{D})) {
            Cplx v(0.0, 0.0);
            double mag = 0.0, pk = 1.0;
            for (std::size_t j = N.size(); j-- > 0;) v = v * p + N[j];
            for (std::size_t j = 0; j < N.size(); ++j) { mag += std::abs(N[j]) * pk; pk *= std::abs(p); }
            if (std::abs(v) <= 1e-10 * std::max(mag, scale)) return out;   // ok = false
        }
    }

    constexpr int kBatches = 20;
    std::vector<double> batch(kBatches, 0.0);
    std::vector<int> batch_n(kBatches, 0);
    Polynomial q;
    q.coeffs.resize(static_cast<std::size_t>(d) + 1);
    std::uint64_t state = seed;
    ChartPoint w = chart_point(w0);
    double sum = 0.0;
    const int total = burn_in + samples;
    for (int k = 0; k < total; ++k) {
        // Pre-images of w: N(z) - w D(z) = 0, or (|w| > 1, chart x = 1/w)
        // x N(z) - D(z) = 0 -- bounded coefficients either way; w = inf is
        // x = 0, the poles.
        const Cplx x(w.xr, w.xi);
        for (int j = 0; j <= d; ++j)
            q.coeffs[static_cast<std::size_t>(j)] = w.recip ? x * N[j] - D[j] : N[j] - x * D[j];
        std::vector<Cplx> rs = roots(q);
        std::sort(rs.begin(), rs.end(), [](const Cplx& u, const Cplx& v) {
            return u.real() != v.real() ? u.real() < v.real() : u.imag() < v.imag();
        });
        // The remaining d - deg pre-images are infinity.
        const int pick = static_cast<int>((splitmix64(state) >> 11) * (1.0 / 9007199254740992.0) * d);
        ChartPoint z = pick < static_cast<int>(rs.size()) ? chart_point(rs[static_cast<std::size_t>(pick)])
                                                          : chart_point(Cplx(std::numeric_limits<double>::infinity(), 0.0));
        if (!(std::isfinite(z.xr) && std::isfinite(z.xi))) return out;   // degenerate
        if (k >= burn_in) {
            ChartPoint probe = z;
            double t;
            sphere_step(f, probe, LyapunovMetric::Spherical, t);
            if (t < kLyapunovLogClamp) t = kLyapunovLogClamp;
            sum += t;
            const int b = static_cast<int>((static_cast<long long>(k - burn_in) * kBatches) / samples);
            batch[static_cast<std::size_t>(b)] += t;
            ++batch_n[static_cast<std::size_t>(b)];
        }
        w = z;
    }
    out.value = sum / samples;
    double mean = 0.0, var = 0.0;
    int used = 0;
    for (int b = 0; b < kBatches; ++b)
        if (batch_n[b] > 0) { batch[b] /= batch_n[b]; mean += batch[b]; ++used; }
    if (used > 1) {
        mean /= used;
        for (int b = 0; b < kBatches; ++b)
            if (batch_n[b] > 0) var += (batch[b] - mean) * (batch[b] - mean);
        out.std_error = std::sqrt(var / (used - 1) / used);
    }
    out.samples = samples;
    out.ok = true;
    return out;
}

}  // namespace cdx
