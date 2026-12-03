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

// ---- L(f) for any rational map: DeMarco's formula -----------------------------
namespace {

// log|det| of an n x n row-major complex matrix by LU with partial pivoting.
double log_abs_det(std::vector<Cplx> m, int n) {
    double acc = 0.0;
    for (int k = 0; k < n; ++k) {
        int piv = k;
        double best = std::abs(m[static_cast<std::size_t>(k * n + k)]);
        for (int i = k + 1; i < n; ++i) {
            const double v = std::abs(m[static_cast<std::size_t>(i * n + k)]);
            if (v > best) { best = v; piv = i; }
        }
        if (best != best) return std::numeric_limits<double>::quiet_NaN();
        if (!(best > 0.0)) return -std::numeric_limits<double>::infinity();
        if (piv != k)
            for (int j = 0; j < n; ++j)
                std::swap(m[static_cast<std::size_t>(k * n + j)], m[static_cast<std::size_t>(piv * n + j)]);
        acc += std::log(best);
        const Cplx p = m[static_cast<std::size_t>(k * n + k)];
        for (int i = k + 1; i < n; ++i) {
            const Cplx f = m[static_cast<std::size_t>(i * n + k)] / p;
            if (f == Cplx(0.0, 0.0)) continue;
            for (int j = k + 1; j < n; ++j)
                m[static_cast<std::size_t>(i * n + j)] -= f * m[static_cast<std::size_t>(k * n + j)];
        }
    }
    return acc;
}

double log_norm2(const std::vector<Cplx>& v) {
    double s = 0.0;
    for (const Cplx& c : v) s += std::norm(c);
    return 0.5 * std::log(s);
}

// F = (N^h, D^h) at (z, w), hand-rolled (hot loop: CLAUDE.md). The flat
// arrays are the ascending coefficients padded to d + 1; pw holds 4(d+1)
// doubles of scratch for the powers of z and w.
struct HomogeneousLift {
    int d = 0;
    std::vector<double> nr, ni, dr, di;
    mutable std::vector<double> pw;

    HomogeneousLift(const std::vector<Cplx>& N, const std::vector<Cplx>& D, int deg) : d(deg) {
        const std::size_t n = static_cast<std::size_t>(d) + 1;
        nr.assign(n, 0.0); ni.assign(n, 0.0); dr.assign(n, 0.0); di.assign(n, 0.0);
        for (std::size_t k = 0; k < n; ++k) {
            if (k < N.size()) { nr[k] = N[k].real(); ni[k] = N[k].imag(); }
            if (k < D.size()) { dr[k] = D[k].real(); di[k] = D[k].imag(); }
        }
        pw.assign(4 * n, 0.0);
    }

    void eval(double zr, double zi, double wr, double wi,
              double& ur, double& ui, double& vr, double& vi) const {
        const std::size_t n = static_cast<std::size_t>(d) + 1;
        double* zpr = pw.data(); double* zpi = zpr + n; double* wpr = zpi + n; double* wpi = wpr + n;
        zpr[0] = 1.0; zpi[0] = 0.0; wpr[0] = 1.0; wpi[0] = 0.0;
        for (std::size_t k = 1; k < n; ++k) {
            zpr[k] = zpr[k - 1] * zr - zpi[k - 1] * zi;
            zpi[k] = zpr[k - 1] * zi + zpi[k - 1] * zr;
            wpr[k] = wpr[k - 1] * wr - wpi[k - 1] * wi;
            wpi[k] = wpr[k - 1] * wi + wpi[k - 1] * wr;
        }
        ur = ui = vr = vi = 0.0;
        for (std::size_t k = 0; k < n; ++k) {
            const std::size_t j = n - 1 - k;   // w^(d-k)
            const double mr = zpr[k] * wpr[j] - zpi[k] * wpi[j];
            const double mi = zpr[k] * wpi[j] + zpi[k] * wpr[j];
            ur += nr[k] * mr - ni[k] * mi;  ui += nr[k] * mi + ni[k] * mr;
            vr += dr[k] * mr - di[k] * mi;  vi += dr[k] * mi + di[k] * mr;
        }
    }

    // G_F(z, w) by the renormalized sum, in the max norm. `bound` bounds
    // |log||F(p)||| over unit p (refined by what the orbit shows).
    double green(double zr, double zi, double wr, double wi, double bound) const {
        const double m0 = std::max(std::hypot(zr, zi), std::hypot(wr, wi));
        if (!(m0 > 0.0) || !std::isfinite(m0)) return std::numeric_limits<double>::quiet_NaN();
        double G = std::log(m0);
        zr /= m0; zi /= m0; wr /= m0; wi /= m0;
        const double dd = static_cast<double>(d);
        double scale = 1.0;
        for (int k = 0; k < 4000; ++k) {
            double ur, ui, vr, vi;
            eval(zr, zi, wr, wi, ur, ui, vr, vi);
            const double m = std::max(std::hypot(ur, ui), std::hypot(vr, vi));
            if (!(m > 0.0) || !std::isfinite(m)) return std::numeric_limits<double>::quiet_NaN();
            const double t = std::log(m);
            scale /= dd;
            G += scale * t;
            bound = std::max(bound, std::abs(t));
            // The rest is at most sum_{j>k} d^-(j+1) bound = scale * bound / (d - 1).
            if (scale * bound / (dd - 1.0) < 1e-17) break;
            zr = ur / m; zi = ui / m; wr = vr / m; wi = vi / m;
        }
        return G;
    }
};

// Two generic points for kappa: away from the axes, the unit circle and
// each other (not special for any family in the Library).
const Cplx kKappaQ[2] = {Cplx(0.4137, 0.6823), Cplx(-0.7219, 0.2641)};

}  // namespace

double log_abs_homogeneous_resultant(const std::vector<Cplx>& N, const std::vector<Cplx>& D, int d) {
    if (d < 1) return std::numeric_limits<double>::quiet_NaN();
    const int n = 2 * d;
    std::vector<Cplx> m(static_cast<std::size_t>(n * n), Cplx(0.0, 0.0));
    auto coef = [d](const std::vector<Cplx>& v, int k) {   // descending: the z^(d-k) coefficient
        const std::size_t i = static_cast<std::size_t>(d - k);
        return i < v.size() ? v[i] : Cplx(0.0, 0.0);
    };
    for (int i = 0; i < d; ++i)
        for (int k = 0; k <= d; ++k) {
            m[static_cast<std::size_t>(i * n + i + k)] = coef(N, k);
            m[static_cast<std::size_t>((d + i) * n + i + k)] = coef(D, k);
        }
    return log_abs_det(std::move(m), n);
}

DeMarcoParts demarco_parts(const RationalMap& map, Cplx a) {
    DeMarcoParts out;
    std::vector<Cplx> N, D;
    map.fraction(a, N, D);
    for (const Cplx& c : N) if (!std::isfinite(c.real()) || !std::isfinite(c.imag())) { out.failure = "non-finite coefficient"; return out; }
    for (const Cplx& c : D) if (!std::isfinite(c.real()) || !std::isfinite(c.imag())) { out.failure = "non-finite coefficient"; return out; }
    while (!N.empty() && N.back() == Cplx(0.0, 0.0)) N.pop_back();
    while (!D.empty() && D.back() == Cplx(0.0, 0.0)) D.pop_back();
    if (D.empty()) { out.failure = "the denominator is 0"; return out; }
    const int d = std::max(static_cast<int>(N.size()), static_cast<int>(D.size())) - 1;
    out.d = d;
    if (d < 2) { out.failure = "degree below 2"; return out; }
    N.resize(static_cast<std::size_t>(d) + 1, Cplx(0.0, 0.0));
    D.resize(static_cast<std::size_t>(d) + 1, Cplx(0.0, 0.0));

    // Res F, and how small it is against the Hadamard bound of its matrix
    // (the product of the 2d row norms): a shared root at this a.
    out.log_res = log_abs_homogeneous_resultant(N, D, d);
    out.log_res_relative = out.log_res - d * (log_norm2(N) + log_norm2(D));
    if (!(out.log_res_relative > std::log(1e-14))) {
        out.failure = "N and D share a root at this parameter (Res F = 0): degenerate";
        return out;
    }

    // Critical points with multiplicity: the finite ones as (c, 1), the rest
    // (2d - 2 of them in all) at infinity as (1, 0), where G_F = G_F(1, 0).
    // The finite ones are the roots of W = N'D - ND' (a pole of order k is a
    // root of order k - 1, as it should be). W's top coefficients cancel
    // exactly in theory when deg N = deg D; rounding can leave ~1e-16 of
    // them, which would put a spurious "critical point" near 1e16, so
    // coefficients below 1e-14 of the largest are taken as 0. (Whatever
    // this decides, kappa's check at two points catches a wrong count.)
    std::vector<Cplx> W(static_cast<std::size_t>(2 * d), Cplx(0.0, 0.0));
    for (int i = 0; i <= d; ++i)
        for (int j = 0; j <= d; ++j) {
            if (i >= 1) W[static_cast<std::size_t>(i - 1 + j)] += static_cast<double>(i) * N[i] * D[j];
            if (j >= 1) W[static_cast<std::size_t>(i + j - 1)] -= static_cast<double>(j) * N[i] * D[j];
        }
    double wmax = 0.0;
    for (const Cplx& c : W) wmax = std::max(wmax, std::abs(c));
    while (!W.empty() && std::abs(W.back()) <= 1e-14 * wmax) W.pop_back();
    std::vector<Cplx> finite = W.size() > 1 ? roots(Polynomial{W}) : std::vector<Cplx>{};
    out.finite_critical = static_cast<int>(finite.size());
    out.infinite_critical = 2 * d - 2 - out.finite_critical;
    if (out.infinite_critical < 0) { out.failure = "more than 2d - 2 critical points"; return out; }

    // kappa = det F'(q) / prod_j (c^0_j ^ q), q = (z, 1): det F'(z, 1) =
    // d (N'D - ND')(z), and (c, 1) ^ (z, 1) = c - z, (1, 0) ^ (z, 1) = 1.
    double log_kappa[2];
    for (int s = 0; s < 2; ++s) {
        const Cplx q = kKappaQ[s];
        Cplx n(0.0, 0.0), dn(0.0, 0.0), e(0.0, 0.0), de(0.0, 0.0);
        for (std::size_t j = N.size(); j-- > 0;) {
            dn = dn * q + n;  n = n * q + N[j];
            de = de * q + e;  e = e * q + D[j];
        }
        double lk = std::log(static_cast<double>(d) * std::abs(dn * e - n * de));
        for (const Cplx& c : finite) lk -= std::log(std::abs(c - q));
        log_kappa[s] = lk;
    }
    out.log_kappa = log_kappa[0];
    out.kappa_mismatch = std::abs(log_kappa[0] - log_kappa[1]);
    if (!(out.kappa_mismatch < 1e-6)) {
        out.failure = "the critical points do not account for det F' (one missing or doubled)";
        return out;
    }

    // G_F at each plain lift.
    const HomogeneousLift F(N, D, d);
    double cmax = 0.0;
    for (const Cplx& c : N) cmax = std::max(cmax, std::abs(c));
    for (const Cplx& c : D) cmax = std::max(cmax, std::abs(c));
    const double upper = std::log((d + 1) * cmax);
    const double bound = std::abs(upper) + std::abs(out.log_res_relative) + 1.0;
    double sum = 0.0;
    for (const Cplx& c : finite) sum += F.green(c.real(), c.imag(), 1.0, 0.0, bound);
    if (out.infinite_critical > 0) sum += out.infinite_critical * F.green(1.0, 0.0, 0.0, 0.0, bound);
    if (sum != sum) { out.failure = "a critical orbit reached a common zero of F"; return out; }
    out.sum_G = sum;
    out.ok = true;
    return out;
}

LyapunovExponent lyapunov_exact_rational(const RationalMap& map, Cplx a) {
    LyapunovExponent out;
    const DeMarcoParts p = demarco_parts(map, a);
    if (!p.ok) return out;
    out.value = p.sum_G + p.log_kappa - (2.0 / p.d) * p.log_res - std::log(static_cast<double>(p.d));
    out.exact = true;
    out.demarco = true;
    out.ok = std::isfinite(out.value);
    return out;
}

LyapunovExponent exact_lyapunov_exponent(const RationalMap& map, Cplx a, int max_iter) {
    if (polynomial_escape_certified(map)) {
        const LyapunovExponent L = polynomial_lyapunov_exponent(map, a, max_iter);
        if (L.ok) return L;
    }
    return lyapunov_exact_rational(map, a);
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
