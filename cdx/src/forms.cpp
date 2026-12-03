// cdx/src/forms.cpp -- see cdx/forms.hpp.
#include "cdx/forms.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

#include "cdx/rational.hpp"
#include "cdx/roots.hpp"

namespace cdx {
namespace {

std::vector<Cplx> trimmed(const std::vector<Cplx>& c) {
    const int d = effective_degree(Polynomial{c});
    if (d < 0) return {};
    return std::vector<Cplx>(c.begin(), c.begin() + d + 1);
}

std::vector<Cplx> mul(const std::vector<Cplx>& a, const std::vector<Cplx>& b) {
    if (a.empty() || b.empty()) return {};
    std::vector<Cplx> out(a.size() + b.size() - 1, Cplx(0.0, 0.0));
    for (std::size_t i = 0; i < a.size(); ++i)
        for (std::size_t j = 0; j < b.size(); ++j) out[i + j] += a[i] * b[j];
    return out;
}

// (z - p)^n, ascending.
std::vector<Cplx> linear_power(Cplx p, int n) {
    std::vector<Cplx> out{Cplx(1.0, 0.0)};
    const std::vector<Cplx> lin{-p, Cplx(1.0, 0.0)};
    for (int i = 0; i < n; ++i) out = mul(out, lin);
    return out;
}

void add_into(std::vector<Cplx>& acc, const std::vector<Cplx>& b) {
    if (acc.size() < b.size()) acc.resize(b.size(), Cplx(0.0, 0.0));
    for (std::size_t i = 0; i < b.size(); ++i) acc[i] += b[i];
}

Cplx horner(const std::vector<Cplx>& c, Cplx z) {
    Cplx v(0.0, 0.0);
    for (std::size_t i = c.size(); i-- > 0;) v = v * z + c[i];
    return v;
}

// The k-th derivative's coefficients.
std::vector<Cplx> derivative(const std::vector<Cplx>& c, int k = 1) {
    std::vector<Cplx> d = c;
    for (int t = 0; t < k; ++t) {
        if (d.size() <= 1) return {};
        std::vector<Cplx> nd(d.size() - 1);
        for (std::size_t i = 1; i < d.size(); ++i) nd[i - 1] = d[i] * static_cast<double>(i);
        d = std::move(nd);
    }
    return d;
}

double scale_of(Cplx z) { return std::max(1.0, std::abs(z)); }

int find(std::vector<int>& parent, int i) {
    while (parent[i] != i) i = parent[i] = parent[parent[i]];
    return i;
}

}  // namespace

// ---- roots with multiplicity ------------------------------------------------
namespace {

// The j-th Taylor coefficient of p at c, t_j = p^(j)(c)/j!, and a bound on
// the rounding noise of evaluating it (eps * sum binom(k,j)|c_k||c|^(k-j),
// weighted by the k+1 operations of a Horner pass).
void taylor_coeff(const std::vector<Cplx>& c, int j, Cplx z, Cplx& t, double& noise) {
    t = Cplx(0.0, 0.0);
    noise = 0.0;
    const double az = std::abs(z);
    for (int k = j; k < static_cast<int>(c.size()); ++k) {
        double binom = 1.0;
        for (int i = 0; i < j; ++i) binom = binom * (k - i) / (i + 1);
        const Cplx zp = std::pow(z, k - j);
        t += binom * c[k] * zp;
        noise += binom * std::abs(c[k]) * std::pow(az, k - j) * (k + 1);
    }
    noise *= 2.220446049250313e-16;
}

// Is z an m-fold root of p up to rounding: t_0 .. t_(m-1) all at noise level?
bool vanishes_to_order(const std::vector<Cplx>& c, Cplx z, int m) {
    for (int j = 0; j < m; ++j) {
        Cplx t;
        double noise;
        taylor_coeff(c, j, z, t, noise);
        if (std::abs(t) > 64.0 * m * noise) return false;
    }
    return true;
}

Cplx polish_multiple(const std::vector<Cplx>& c, Cplx centre, int m, double spread) {
    // An m-fold root of p is a simple root of p^(m-1).
    const std::vector<Cplx> q = derivative(c, m - 1);
    const std::vector<Cplx> dq = derivative(q);
    Cplx z = centre;
    for (int it = 0; it < 8; ++it) {
        const Cplx dv = horner(dq, z);
        if (std::abs(dv) == 0.0) break;
        const Cplx step = horner(q, z) / dv;
        if (!std::isfinite(step.real()) || !std::isfinite(step.imag())) return centre;
        z -= step;
        if (std::abs(step) <= 1e-16 * scale_of(z)) break;
    }
    // Keep the polish only when it stayed near the cluster. "Near" is the
    // scale an m-fold root is determined to, eps^(1/m) |z|, not just the
    // estimates' own spread: they converge linearly and can sit lopsided
    // around the root, so their centroid may be several spreads off (Kim's
    // double poles: centroid 2.5e-8 off, spread 6e-9). Rejecting a correct
    // polish there kept the centroid, cost ~1e-6 in the residues, and made
    // the step-2 merge test fail -- a double pole reported as two simple ones.
    const double det = m > 1 ? std::pow(2.220446049250313e-16, 1.0 / m) : 1e-12;
    if (std::abs(z - centre) <= 4.0 * std::max(spread, det * scale_of(centre))) return z;
    return centre;
}

}  // namespace

std::vector<RootCluster> root_clusters(const std::vector<Cplx>& coeffs_in, double rel_tol) {
    const std::vector<Cplx> c = trimmed(coeffs_in);
    if (c.size() <= 1) return {};
    const std::vector<Cplx> est = roots(Polynomial{c});
    const int n = static_cast<int>(est.size());

    // 1. Estimates within rel_tol (relative) of each other are one root.
    std::vector<int> parent(n);
    std::iota(parent.begin(), parent.end(), 0);
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j)
            if (std::abs(est[i] - est[j]) <= rel_tol * std::max(scale_of(est[i]), scale_of(est[j])))
                parent[find(parent, i)] = find(parent, j);
    std::vector<std::vector<int>> groups;
    {
        std::vector<int> slot(n, -1);
        for (int i = 0; i < n; ++i) {
            const int r = find(parent, i);
            if (slot[r] < 0) { slot[r] = static_cast<int>(groups.size()); groups.emplace_back(); }
            groups[slot[r]].push_back(i);
        }
    }
    auto centroid = [&](const std::vector<int>& members) {
        Cplx s(0.0, 0.0);
        for (int i : members) s += est[i];
        return s / static_cast<double>(members.size());
    };

    // 2. A k-fold root scatters its estimates by ~eps^(1/k) -- far more
    // than rel_tol for k >= 3. Merge the nearest groups while the merged
    // centroid is a root of the combined multiplicity (every Taylor
    // coefficient below it at rounding level). Two distinct roots fail
    // this unless they are numerically indistinguishable from one.
    const double link = 1e-2;   // relative: how far apart merge candidates may be
    for (bool merged = true; merged;) {
        merged = false;
        int bi = -1, bj = -1;
        double best = 0.0;
        for (int i = 0; i < static_cast<int>(groups.size()); ++i)
            for (int j = i + 1; j < static_cast<int>(groups.size()); ++j) {
                const Cplx ci = centroid(groups[i]), cj = centroid(groups[j]);
                const double d = std::abs(ci - cj);
                if (d > link * std::max(scale_of(ci), scale_of(cj))) continue;
                std::vector<int> u = groups[i];
                u.insert(u.end(), groups[j].begin(), groups[j].end());
                // The solver's estimates of a multiple root converge only
                // linearly and need not be symmetric, so their centroid can
                // be ~1e-9 off: test the POLISHED point (a simple root of
                // p^(m-1)), not the centroid.
                const Cplx cu = centroid(u);
                double su = 0.0;
                for (int k : u) su = std::max(su, std::abs(est[k] - cu));
                const int mu = static_cast<int>(u.size());
                if (!vanishes_to_order(c, polish_multiple(c, cu, mu, su), mu)) continue;
                if (bi < 0 || d < best) { bi = i; bj = j; best = d; }
            }
        if (bi >= 0) {
            groups[bi].insert(groups[bi].end(), groups[bj].begin(), groups[bj].end());
            groups.erase(groups.begin() + bj);
            merged = true;
        }
    }

    std::vector<RootCluster> out;
    for (const auto& g : groups) {
        const Cplx centre = centroid(g);
        double spread = 0.0;
        for (int i : g) spread = std::max(spread, std::abs(est[i] - centre));
        const int m = static_cast<int>(g.size());
        out.push_back({polish_multiple(c, centre, m, spread), m, spread});
    }
    std::sort(out.begin(), out.end(), [](const RootCluster& a, const RootCluster& b) {
        if (a.point.real() != b.point.real()) return a.point.real() < b.point.real();
        return a.point.imag() < b.point.imag();
    });
    return out;
}

// ---- factored form -----------------------------------------------------------
int FactoredForm::numerator_degree() const {
    int s = 0;
    for (const auto& z : zeros) s += z.multiplicity;
    return s;
}

int FactoredForm::denominator_degree() const {
    int s = 0;
    for (const auto& p : poles) s += p.multiplicity;
    return s;
}

int FactoredForm::degree() const {
    if (is_zero()) return 0;
    return std::max(numerator_degree(), denominator_degree());
}

Cplx FactoredForm::eval(Cplx z) const {
    Cplx num = k, den(1.0, 0.0);
    for (const auto& r : zeros) num *= std::pow(z - r.point, r.multiplicity);
    for (const auto& r : poles) den *= std::pow(z - r.point, r.multiplicity);
    return num / den;
}

void FactoredForm::expand(std::vector<Cplx>& N, std::vector<Cplx>& D) const {
    N = {k};
    for (const auto& r : zeros) N = mul(N, linear_power(r.point, r.multiplicity));
    D = {Cplx(1.0, 0.0)};
    for (const auto& r : poles) D = mul(D, linear_power(r.point, r.multiplicity));
}

FactoredForm factor_fraction(const std::vector<Cplx>& N_in, const std::vector<Cplx>& D_in,
                             double rel_tol) {
    FactoredForm f;
    f.rel_tol = rel_tol;
    const std::vector<Cplx> N = trimmed(N_in), D = trimmed(D_in);
    if (D.empty()) return f;          // not a map; leave k = 0
    if (N.empty()) return f;          // the zero map
    f.k = N.back() / D.back();
    std::vector<RootCluster> zs = root_clusters(N, rel_tol);
    std::vector<RootCluster> ps = root_clusters(D, rel_tol);

    // Common factors: matched greedily, closest pair first.
    for (;;) {
        int bi = -1, bj = -1;
        double best = 0.0;
        for (int i = 0; i < static_cast<int>(zs.size()); ++i) {
            if (zs[i].multiplicity == 0) continue;
            for (int j = 0; j < static_cast<int>(ps.size()); ++j) {
                if (ps[j].multiplicity == 0) continue;
                const double d = std::abs(zs[i].point - ps[j].point);
                const double tol = std::max(rel_tol * std::max(scale_of(zs[i].point), scale_of(ps[j].point)),
                                            zs[i].spread + ps[j].spread);
                if (d <= tol && (bi < 0 || d < best)) { bi = i; bj = j; best = d; }
            }
        }
        if (bi < 0) break;
        const int m = std::min(zs[bi].multiplicity, ps[bj].multiplicity);
        f.cancelled.push_back({(zs[bi].point + ps[bj].point) * 0.5, m, best});
        zs[bi].multiplicity -= m;
        ps[bj].multiplicity -= m;
    }
    for (const auto& z : zs) if (z.multiplicity > 0) f.zeros.push_back(z);
    for (const auto& p : ps) if (p.multiplicity > 0) f.poles.push_back(p);
    // The reduced coefficients: divide the common factors out of the input
    // (synthetic division; the remainder is rounding noise by construction).
    f.N = N;
    f.D = D;
    for (const auto& c : f.cancelled)
        for (int t = 0; t < c.multiplicity; ++t) {
            for (std::vector<Cplx>* v : {&f.N, &f.D}) {
                std::vector<Cplx>& p = *v;
                if (p.size() <= 1) continue;
                std::vector<Cplx> q(p.size() - 1);
                Cplx carry(0.0, 0.0);
                double big = 0.0;
                for (const Cplx& v : p) big = std::max(big, std::abs(v));
                for (std::size_t i = p.size(); i-- > 1;) {
                    carry = p[i] + carry * c.point;
                    q[i - 1] = carry;
                }
                const Cplx rem = p[0] + carry * c.point;
                if (big > 0.0) f.residual = std::max(f.residual, std::abs(rem) / big);
                p = std::move(q);
            }
        }
    return f;
}

// ---- partial fractions -------------------------------------------------------
Cplx PartialFractions::eval(Cplx z) const {
    Cplx v = horner(poly, z);
    for (const auto& part : parts) {
        const Cplx w = Cplx(1.0, 0.0) / (z - part.pole);
        Cplx wp = w;
        for (const Cplx& r : part.r) { v += r * wp; wp *= w; }
    }
    return v;
}

void PartialFractions::expand(std::vector<Cplx>& N, std::vector<Cplx>& D) const {
    D = {Cplx(1.0, 0.0)};
    for (const auto& part : parts) D = mul(D, linear_power(part.pole, part.order()));
    N = poly.empty() ? std::vector<Cplx>{} : mul(poly, D);
    for (std::size_t j = 0; j < parts.size(); ++j) {
        std::vector<Cplx> others{Cplx(1.0, 0.0)};
        for (std::size_t l = 0; l < parts.size(); ++l)
            if (l != j) others = mul(others, linear_power(parts[l].pole, parts[l].order()));
        const int n = parts[j].order();
        for (int s = 1; s <= n; ++s) {
            std::vector<Cplx> term = mul(linear_power(parts[j].pole, n - s), others);
            for (auto& c : term) c *= parts[j].r[s - 1];
            add_into(N, term);
        }
    }
    if (N.empty()) N = {Cplx(0.0, 0.0)};
}

PartialFractions partial_fractions(const FactoredForm& f) {
    PartialFractions out;
    if (f.is_zero()) return out;

    // Polynomial part: the quotient of N by D.
    std::vector<Cplx> N, D;
    if (!f.N.empty() && !f.D.empty()) {
        N = trimmed(f.N);
        D = trimmed(f.D);
    }
    if (N.empty() || D.empty()) f.expand(N, D);
    if (N.size() >= D.size()) {
        std::vector<Cplx> rem = N;
        const std::size_t dq = N.size() - D.size();
        const Cplx lead = D.back();
        out.poly.assign(dq + 1, Cplx(0.0, 0.0));
        for (std::size_t i = dq + 1; i-- > 0;) {
            const Cplx q = rem[i + D.size() - 1] / lead;
            out.poly[i] = q;
            for (std::size_t j = 0; j < D.size(); ++j) rem[i + j] -= q * D[j];
        }
    }

    for (std::size_t j = 0; j < f.poles.size(); ++j) {
        const Cplx pi = f.poles[j].point;
        const int n = f.poles[j].multiplicity;
        // g(pi) and the Taylor coefficients of g'/g at pi.
        Cplx g0 = f.k;
        for (const auto& z : f.zeros) g0 *= std::pow(pi - z.point, z.multiplicity);
        for (std::size_t l = 0; l < f.poles.size(); ++l)
            if (l != j) g0 /= std::pow(pi - f.poles[l].point, f.poles[l].multiplicity);
        std::vector<Cplx> L(n, Cplx(0.0, 0.0));
        for (int t = 0; t + 1 < n; ++t) {
            Cplx s(0.0, 0.0);
            for (const auto& z : f.zeros)
                s -= static_cast<double>(z.multiplicity) / std::pow(z.point - pi, t + 1);
            for (std::size_t l = 0; l < f.poles.size(); ++l)
                if (l != j)
                    s += static_cast<double>(f.poles[l].multiplicity) /
                         std::pow(f.poles[l].point - pi, t + 1);
            L[t] = s;
        }
        std::vector<Cplx> g(n, Cplx(0.0, 0.0));
        g[0] = g0;
        for (int s = 1; s < n; ++s) {
            Cplx acc(0.0, 0.0);
            for (int t = 0; t < s; ++t) acc += L[t] * g[s - 1 - t];
            g[s] = acc / static_cast<double>(s);
        }
        PrincipalPart part;
        part.pole = pi;
        part.r.assign(n, Cplx(0.0, 0.0));
        for (int s = 0; s < n; ++s) part.r[n - s - 1] = g[s];   // r_{n-s} = g_s
        out.parts.push_back(std::move(part));
    }
    return out;
}

FactoredForm factored_form(const RationalMap& map, Cplx a, double rel_tol) {
    std::vector<Cplx> N, D;
    map.fraction(a, N, D);
    return factor_fraction(N, D, rel_tol);
}

PartialFractions partial_fraction_form(const RationalMap& map, Cplx a, double rel_tol) {
    return partial_fractions(factored_form(map, a, rel_tol));
}

}  // namespace cdx
