// cdx/src/detection.cpp -- see cdx/detection.hpp.
#include "cdx/detection.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>

#include "cdx/critical_orbits.hpp"
#include "cdx/roots.hpp"

namespace cdx {

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kPi = 3.14159265358979323846;
constexpr double kHuge = 1e150;        // an orbit past this has left for infinity
constexpr double kSameChordal = 1e-7;  // "the same point" when checking types and periods

bool is_cancelled(const std::atomic<bool>* cancel) {
    return cancel != nullptr && cancel->load(std::memory_order_relaxed);
}

bool finite(Cplx z) { return std::isfinite(z.real()) && std::isfinite(z.imag()); }

// Chordal distance on the sphere (diameter 2); infinity is any non-finite value.
double chordal(Cplx z, Cplx w) {
    const bool zi = !finite(z), wi = !finite(w);
    if (zi && wi) return 0.0;
    if (zi) return 2.0 / std::sqrt(1.0 + std::norm(w));
    if (wi) return 2.0 / std::sqrt(1.0 + std::norm(z));
    return 2.0 * std::abs(z - w) / std::sqrt((1.0 + std::norm(z)) * (1.0 + std::norm(w)));
}

std::vector<int> proper_divisors(int n) {
    std::vector<int> out;
    for (int m = 1; m < n; ++m)
        if (n % m == 0) out.push_back(m);
    return out;
}

// ---- the critical point c(a) ----------------------------------------------------
struct Crit {
    bool ok = false;
    Cplx c{0.0, 0.0}, dc{0.0, 0.0};   // c(a), c'(a)
    std::string message;
};

// Newton on f_z(c, a) = 0 from `guess`, then c'(a) = -f_za / f_zz.
Crit refine_crit(const RationalMap& map, Cplx a, Cplx guess) {
    Crit r;
    Cplx c = guess;
    for (int it = 0; it < 40; ++it) {
        const MapJet j = map.jet(c, a);
        if (!j.ok) { r.message = "the critical point is at a pole (not supported)"; return r; }
        if (j.fzz == Cplx(0.0, 0.0)) break;
        const Cplx step = j.fz / j.fzz;
        c -= step;
        if (!finite(c)) { r.message = "lost the critical point"; return r; }
        if (std::abs(step) <= 1e-15 * (1.0 + std::abs(c))) break;
    }
    const MapJet j = map.jet(c, a);
    if (!j.ok) { r.message = "the critical point is at a pole (not supported)"; return r; }
    if (std::abs(j.fzz) < 1e-300) {
        r.message = "degenerate critical point (f'' = 0 there): not supported";
        return r;
    }
    r.ok = true;
    r.c = c;
    r.dc = -j.fza / j.fzz;
    return r;
}

Crit initial_crit(const RationalMap& map, Cplx a, int index) {
    Crit r;
    std::vector<Cplx> labels;
    try {
        labels = map.critical_point_labels(a);
    } catch (const std::exception& e) {
        r.message = std::string("no free critical points: ") + e.what();
        return r;
    }
    if (index < 0 || index >= static_cast<int>(labels.size())) {
        r.message = labels.empty() ? "the map has no free critical point"
                                   : "there is no free critical point #" + std::to_string(index);
        return r;
    }
    const Cplx c = labels[static_cast<std::size_t>(index)];
    if (!finite(c)) {
        r.message = "critical point #" + std::to_string(index) + " is at infinity (not supported)";
        return r;
    }
    return refine_crit(map, a, c);
}

// ---- orbits with their derivative in a ------------------------------------------
struct OrbitDA {
    bool ok = false;
    std::vector<Cplx> z, dz;   // z_0 .. z_n and d z_k / d a
    std::string message;
};

OrbitDA orbit_da(const RationalMap& map, Cplx a, Cplx z0, Cplx dz0, int n) {
    OrbitDA o;
    o.z.reserve(static_cast<std::size_t>(n) + 1);
    o.dz.reserve(static_cast<std::size_t>(n) + 1);
    Cplx z = z0, d = dz0;
    o.z.push_back(z);
    o.dz.push_back(d);
    for (int k = 0; k < n; ++k) {
        const MapJet j = map.jet(z, a);
        if (!j.ok) { o.message = "the critical orbit hits a pole"; return o; }
        d = j.fz * d + j.fa;
        z = j.f;
        if (!finite(z) || std::abs(z) > kHuge) {
            o.message = "the critical orbit escapes to infinity";
            return o;
        }
        o.z.push_back(z);
        o.dz.push_back(d);
    }
    o.ok = true;
    return o;
}

Cplx multiplier_along(const RationalMap& map, Cplx a, const std::vector<Cplx>& z, int from, int count) {
    Cplx m(1.0, 0.0);
    for (int k = from; k < from + count; ++k) m *= map.deriv(z[static_cast<std::size_t>(k)], a);
    return m;
}

// Clip a Newton step to at most `cap` in modulus (a far jump lands in a
// different component and is never what the user asked for).
Cplx clip(Cplx step, double cap) {
    const double s = std::abs(step);
    return s > cap ? step * (cap / s) : step;
}

// ---- Newton in a on a function of the critical orbit ----------------------------
// g(a) = z_{hi} - z_{lo} (centre: hi = n, lo = 0 with z_0 = c; Misiurewicz:
// hi = k + p, lo = k).
struct NewtonA {
    bool converged = false;
    Cplx a, c;
    int iterations = 0;
    double residual = 0.0;
    std::string message;
    bool cancelled = false;
};

NewtonA newton_in_a(const RationalMap& map, Cplx a0, int critical_index, int lo, int hi,
                    const std::atomic<bool>* cancel) {
    NewtonA r;
    Cplx a = a0;
    Crit ct = initial_crit(map, a, critical_index);
    if (!ct.ok) { r.message = ct.message; return r; }
    bool small_step = false;
    for (int it = 1; it <= 60; ++it) {
        if (is_cancelled(cancel)) { r.cancelled = true; r.message = "cancelled"; return r; }
        ct = refine_crit(map, a, ct.c);
        if (!ct.ok) { r.message = ct.message; return r; }
        const OrbitDA o = orbit_da(map, a, ct.c, ct.dc, hi);
        if (!o.ok) { r.message = o.message; return r; }
        const Cplx g = o.z[static_cast<std::size_t>(hi)] - o.z[static_cast<std::size_t>(lo)];
        const Cplx gp = o.dz[static_cast<std::size_t>(hi)] - o.dz[static_cast<std::size_t>(lo)];
        r.iterations = it;
        if (g == Cplx(0.0, 0.0)) { small_step = true; break; }
        if (gp == Cplx(0.0, 0.0)) { r.message = "Newton stalled (zero derivative in a)"; return r; }
        const Cplx step = clip(g / gp, 0.5 * std::max(1.0, std::abs(a)));
        a -= step;
        if (!finite(a)) { r.message = "Newton diverged"; return r; }
        if (std::abs(step) <= 4e-16 * std::max(1.0, std::abs(a))) { small_step = true; break; }
    }
    ct = refine_crit(map, a, ct.c);
    if (!ct.ok) { r.message = ct.message; return r; }
    const OrbitDA o = orbit_da(map, a, ct.c, ct.dc, hi);
    if (!o.ok) { r.message = o.message; return r; }
    r.a = a;
    r.c = ct.c;
    const Cplx zh = o.z[static_cast<std::size_t>(hi)], zl = o.z[static_cast<std::size_t>(lo)];
    r.residual = std::abs(zh - zl);
    const double scale = std::max(1.0, std::abs(zl));
    // A step that stopped shrinking but left a small residual is also a
    // converged root (rounding limits the last digits, not the method).
    r.converged = r.residual <= 1e-10 * scale && (small_step || r.residual <= 1e-13 * scale);
    if (!r.converged) r.message = "Newton did not converge (residual " + std::to_string(r.residual) + ")";
    return r;
}

// ---- the bond-point system in (z, a) ---------------------------------------------
struct CycleJet {
    bool ok = false;
    Cplx w, D, A, DD, DA;   // f^n(z,a), d/dz, d/da, d2/dz2, d2/dz da of f^n
};

CycleJet cycle_jet(const RationalMap& map, Cplx z, Cplx a, int n) {
    CycleJet c;
    Cplx w = z, D(1.0, 0.0), A(0.0, 0.0), DD(0.0, 0.0), DA(0.0, 0.0);
    for (int k = 0; k < n; ++k) {
        const MapJet j = map.jet(w, a);
        if (!j.ok) return c;
        const Cplx nDD = j.fzz * D * D + j.fz * DD;
        const Cplx nDA = (j.fzz * A + j.fza) * D + j.fz * DA;
        const Cplx nA = j.fz * A + j.fa;
        D = j.fz * D;
        DD = nDD;
        DA = nDA;
        A = nA;
        w = j.f;
        if (!finite(w) || std::abs(w) > kHuge) return c;
    }
    c = {true, w, D, A, DD, DA};
    return c;
}

double bond_residual(const RationalMap& map, Cplx z, Cplx a, int n, Cplx lambda) {
    const CycleJet c = cycle_jet(map, z, a, n);
    if (!c.ok) return kInf;
    return std::max(std::abs(c.w - z), std::abs(c.D - lambda));
}

// Newton on F(z, a) = (f^n(z,a) - z, (f^n)'(z,a) - lambda).
bool newton_bond(const RationalMap& map, Cplx& z, Cplx& a, int n, Cplx lambda, int& iterations,
                 double accept) {
    Cplx zz = z, aa = a;
    for (int it = 0; it < 40; ++it) {
        const CycleJet c = cycle_jet(map, zz, aa, n);
        if (!c.ok) return false;
        const Cplx F1 = c.w - zz, F2 = c.D - lambda;
        const Cplx J11 = c.D - 1.0, J12 = c.A, J21 = c.DD, J22 = c.DA;
        const Cplx det = J11 * J22 - J12 * J21;
        if (det == Cplx(0.0, 0.0)) break;
        const Cplx dz = (F1 * J22 - J12 * F2) / det;
        const Cplx da = (J11 * F2 - J21 * F1) / det;
        zz -= dz;
        aa -= da;
        ++iterations;
        if (!finite(zz) || !finite(aa)) return false;
        if (std::abs(dz) + std::abs(da) <= 1e-15 * (1.0 + std::abs(zz) + std::abs(aa))) break;
    }
    if (bond_residual(map, zz, aa, n, lambda) > accept) return false;
    z = zz;
    a = aa;
    return true;
}

// Continuation from (z0, a0) at lambda = 0 to lambda = dir (|dir| = 1).
// `parabolic`: shrink the last steps (the Jacobian is singular at lambda = 1).
struct Continued {
    bool ok = false, cancelled = false;
    Cplx z, a;
    int iterations = 0;
    double residual = kInf;
    std::string message;
};

Continued continue_bond(const RationalMap& map, Cplx z0, Cplx a0, int n, Cplx dir, bool parabolic,
                        const std::atomic<bool>* cancel) {
    Continued r;
    Cplx z = z0, a = a0, zp = z0, ap = a0;
    double t = 0.0, tp = 0.0, h = 1.0 / 32.0;
    const double tail = 1.0 - 2.0 / 32.0;   // the parabolic case shrinks its steps past here
    while (t < 1.0) {
        if (is_cancelled(cancel)) { r.cancelled = true; r.message = "cancelled"; return r; }
        double hs = std::min(h, 1.0 - t);
        bool last_parabolic = false;
        if (parabolic && t >= tail - 1e-12) {
            hs = std::max((1.0 - t) / 2.0, 1e-4);
            if (1.0 - t <= 1e-4 + 1e-15) { hs = 1.0 - t; last_parabolic = true; }
        }
        const double tn = t + hs;
        // Secant predictor from the last two accepted points.
        Cplx zg = z, ag = a;
        if (t > tp) {
            const double s = hs / (t - tp);
            zg = z + (z - zp) * s;
            ag = a + (a - ap) * s;
        }
        Cplx zt = zg, at = ag;
        const double accept = last_parabolic ? 1e-6 : 1e-9;
        if (newton_bond(map, zt, at, n, dir * tn, r.iterations, accept)) {
            zp = z; ap = a; tp = t;
            z = zt; a = at; t = tn;
            if (!parabolic && h < 1.0 / 32.0) h = std::min(1.0 / 32.0, h * 2.0);
            continue;
        }
        if (last_parabolic) {
            // The final step onto lambda = 1 itself: keep the best Newton gets
            // and report its residual honestly.
            Cplx zf = z, af = a;
            int its = 0;
            newton_bond(map, zf, af, n, dir, its, kInf);
            r.iterations += its;
            const double res = bond_residual(map, zf, af, n, dir);
            if (std::isfinite(res) && res < 1e-4) { z = zf; a = af; }
            t = 1.0;
            break;
        }
        h = hs / 2.0;
        if (h < 1e-7) {
            r.message = "continuation stalled at |lambda| = " + std::to_string(t);
            r.z = z; r.a = a;
            return r;
        }
        if (parabolic && t >= tail - 1e-12) {
            // already in the shrinking tail: accept what we have
            break;
        }
    }
    r.z = z;
    r.a = a;
    r.residual = bond_residual(map, z, a, n, dir);
    r.ok = std::isfinite(r.residual);
    return r;
}

std::string format_residual(double r) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.0e", r);
    return buf;
}

}  // namespace

std::string FinderResult::certainty() const {
    return method + ", residual " + format_residual(residual) + ", " + std::to_string(iterations) +
           (iterations == 1 ? " it" : " its");
}

// ---- pre-images -----------------------------------------------------------------
PreimageResult preimages(const RationalMap& map, Cplx a, Cplx w, int depth, int max_points,
                         const std::atomic<bool>* cancel) {
    PreimageResult out;
    std::vector<Cplx> N, D;
    map.fraction(a, N, D);
    const int degN = effective_degree(Polynomial{N});
    const int degD = effective_degree(Polynomial{D});
    const int d = std::max(degN, degD);
    if (d < 1 || depth < 1) return out;
    bool infinity_reported = false;

    auto one_level = [&](Cplx target, std::vector<Cplx>& into) {
        std::vector<Cplx> poly;
        bool inf_pre = false;
        if (!finite(target)) {
            poly = D;
            inf_pre = degN > degD;
        } else {
            poly.assign(std::max(N.size(), D.size()), Cplx(0.0, 0.0));
            for (std::size_t k = 0; k < N.size(); ++k) poly[k] += N[k];
            for (std::size_t k = 0; k < D.size(); ++k) poly[k] -= target * D[k];
            inf_pre = effective_degree(Polynomial{poly}) < d;
        }
        for (Cplx z : roots(Polynomial{poly})) {
            if (!finite(z)) continue;
            if (finite(target)) {
                for (int s = 0; s < 2; ++s) {   // polish: two Newton steps on f(z) - w
                    const Cplx fp = map.deriv(z, a);
                    if (!finite(fp) || std::abs(fp) < 1e-300) break;
                    const Cplx zn = z - (map.eval(z, a) - target) / fp;
                    if (!finite(zn)) break;
                    z = zn;
                }
            }
            const Cplx fz = map.eval(z, a);
            const double res = finite(target) ? chordal(fz, target)
                                              : (std::abs(fz) > 1e300 ? 0.0 : chordal(fz, target));
            // A root of an unreduced common factor of N and D maps nowhere
            // near the target: not a pre-image.
            if (finite(target) && res > 1e-6) continue;
            out.max_residual = std::max(out.max_residual, finite(target) ? res : 0.0);
            bool dup = false;
            for (Cplx y : into)
                if (chordal(y, z) < 1e-9) { dup = true; break; }
            if (!dup) into.push_back(z);
        }
        if (inf_pre && !infinity_reported) {
            infinity_reported = true;
            into.push_back(Cplx(kInf, 0.0));
        }
    };

    std::vector<Cplx> sources = {w};
    for (int level = 0; level < depth; ++level) {
        std::vector<Cplx> next;
        for (Cplx s : sources) {
            if (is_cancelled(cancel)) { out.cancelled = true; return out; }
            if (level > 0 && !finite(s)) continue;   // never iterate from infinity
            if (out.total + static_cast<int>(next.size()) + d > max_points) {
                out.capped = true;
                break;
            }
            one_level(s, next);
        }
        if (next.empty()) break;
        out.total += static_cast<int>(next.size());
        out.levels.push_back(next);
        if (out.capped) break;
        sources = std::move(next);
    }
    return out;
}

// ---- choosing the critical point and the period --------------------------------------
namespace {
CriticalOrbitOutcome track(const RationalMap& map, Cplx a, Cplx c, int budget) {
    const CompiledMap f = map.compile(a);
    const InfinityStatus inf = infinity_status(f);
    CriticalOrbitOptions opts;
    opts.budget = budget;
    return track_critical_orbit(f, inf, c, opts);
}
}  // namespace

int choose_critical_index(const RationalMap& map, Cplx a, int budget) {
    std::vector<Cplx> labels;
    try { labels = map.critical_point_labels(a); } catch (...) { return 0; }
    // Rank: an escaping orbit by how long it takes (slower is better); every
    // non-escaping orbit beats every escaping one. Non-escaping orbits all
    // tie on "slowest to escape", so among them: still undetermined first
    // (slowest to settle at all), then the one CLOSEST (chordally) to its own
    // attracting cycle -- near a centre, the critical point on the cycle.
    // (Without this tie-break, McMullen z^2 + a/z^2 near a period-2 centre
    // picked a critical point whose own centre is the conjugate one, and
    // Newton left the component the user was in.)
    int best = 0;
    std::pair<int, double> best_rank{-1, 0.0};
    for (std::size_t i = 0; i < labels.size(); ++i) {
        if (!finite(labels[i])) continue;
        const CriticalOrbitOutcome o = track(map, a, labels[i], budget);
        std::pair<int, double> rank;
        if (o.kind == CriticalOrbitOutcome::Kind::Infinity) {
            rank = {0, static_cast<double>(o.steps)};
        } else if (o.kind == CriticalOrbitOutcome::Kind::Cycle) {
            double d = kInf;
            for (Cplx z : o.cycle) d = std::min(d, chordal(labels[i], z));
            rank = {1, -d};
        } else {
            rank = {2, 0.0};
        }
        if (rank > best_rank) { best_rank = rank; best = static_cast<int>(i); }
    }
    return best;
}

int detected_period(const RationalMap& map, Cplx a, int critical_index, int budget) {
    std::vector<Cplx> labels;
    try { labels = map.critical_point_labels(a); } catch (...) { return 0; }
    if (critical_index < 0 || critical_index >= static_cast<int>(labels.size())) return 0;
    const Cplx c = labels[static_cast<std::size_t>(critical_index)];
    if (!finite(c)) return 0;
    const CriticalOrbitOutcome o = track(map, a, c, budget);
    return o.kind == CriticalOrbitOutcome::Kind::Cycle ? o.period : 0;
}

// ---- centres --------------------------------------------------------------------------
FinderResult find_centre(const RationalMap& map, Cplx a0, int period, int critical_index,
                         const std::atomic<bool>* cancel) {
    FinderResult r;
    r.kind = "centre";
    r.period = period;
    r.critical_index = critical_index;
    r.method = "Newton";
    r.a = a0;
    if (period < 1) { r.message = "the period must be at least 1"; return r; }
    if (!map.has_parameter()) { r.message = "the map does not depend on a"; return r; }
    const NewtonA nw = newton_in_a(map, a0, critical_index, 0, period, cancel);
    r.cancelled = nw.cancelled;
    r.iterations = nw.iterations;
    r.residual = nw.residual;
    r.message = nw.message;
    if (!nw.converged) return r;
    r.a = nw.a;
    r.z = nw.c;
    const Crit ct = refine_crit(map, r.a, r.z);
    const OrbitDA o = orbit_da(map, r.a, ct.c, ct.dc, period);
    for (int m : proper_divisors(period)) {
        if (chordal(o.z[static_cast<std::size_t>(m)], o.z[0]) < kSameChordal) {
            r.message = "this is a centre of period " + std::to_string(m) + ", not " +
                        std::to_string(period);
            return r;
        }
    }
    r.multiplier = multiplier_along(map, r.a, o.z, 0, period);
    r.converged = true;
    return r;
}

// ---- bifurcation points ------------------------------------------------------------------
FinderResult find_bifurcation(const RationalMap& map, Cplx centre, int period, int p, int q,
                              int critical_index, const std::atomic<bool>* cancel) {
    FinderResult r;
    const bool root = (p == 0);
    r.kind = root ? "root" : "bifurcation";
    r.period = period;
    r.p = root ? 0 : p;
    r.q = root ? 1 : q;
    r.critical_index = critical_index;
    r.method = "Newton continuation";
    r.a = centre;
    if (period < 1 || q < 1 || (!root && (p < 1 || p >= q))) {
        r.message = "the angle must be p/q with 0 < p < q (or the root, lambda = 1)";
        return r;
    }
    // Refine the centre first: the continuation starts from lambda = 0 exactly.
    const FinderResult c = find_centre(map, centre, period, critical_index, cancel);
    if (!c.converged) {
        r.cancelled = c.cancelled;
        r.message = "no centre of period " + std::to_string(period) + " here: " + c.message;
        return r;
    }
    const double theta = root ? 0.0 : 2.0 * kPi * static_cast<double>(p) / static_cast<double>(q);
    const Cplx dir = std::polar(1.0, theta);
    const Continued k = continue_bond(map, c.z, c.a, period, dir, root, cancel);
    r.cancelled = k.cancelled;
    r.iterations = c.iterations + k.iterations;
    r.a = k.a;
    r.z = k.z;
    r.residual = k.residual;
    r.message = k.message;
    if (!k.ok) return r;
    const CycleJet j = cycle_jet(map, k.z, k.a, period);
    r.multiplier = j.ok ? j.D : Cplx(kInf, 0.0);
    // The parabolic root is ill-conditioned (two cycles merge there): its
    // residual is honest but larger; anything below 1e-6 is a converged root.
    r.converged = r.residual <= (root ? 1e-6 : 1e-9);
    if (!r.converged && r.message.empty())
        r.message = "continuation ended with residual " + format_residual(r.residual);
    if (root && r.converged && r.residual > 1e-9)
        r.message = "parabolic: the root is ill-conditioned (two cycles merge here)";
    return r;
}

// ---- Misiurewicz points ------------------------------------------------------------------
FinderResult find_misiurewicz(const RationalMap& map, Cplx a0, int preperiod, int period,
                              int critical_index, const std::atomic<bool>* cancel) {
    FinderResult r;
    r.kind = "misiurewicz";
    r.preperiod = preperiod;
    r.period = period;
    r.critical_index = critical_index;
    r.method = "Newton";
    r.a = a0;
    if (preperiod < 1 || period < 1) {
        r.message = "a Misiurewicz point needs pre-period k >= 1 and period p >= 1";
        return r;
    }
    if (!map.has_parameter()) { r.message = "the map does not depend on a"; return r; }
    const int k = preperiod, p = period;
    std::string last_reason = "Newton did not converge";
    int total_its = 0;
    for (int attempt = 0; attempt < 8; ++attempt) {
        const Cplx start = attempt == 0 ? a0
            : a0 + std::polar(0.02 * attempt * std::max(1.0, std::abs(a0)), 2.399963 * attempt);
        const NewtonA nw = newton_in_a(map, start, critical_index, k, k + p, cancel);
        total_its += nw.iterations;
        if (nw.cancelled) { r.cancelled = true; r.message = "cancelled"; return r; }
        if (!nw.converged) { last_reason = nw.message; continue; }
        const Crit ct = refine_crit(map, nw.a, nw.c);
        if (!ct.ok) { last_reason = ct.message; continue; }
        const OrbitDA o = orbit_da(map, nw.a, ct.c, ct.dc, k + p);
        if (!o.ok) { last_reason = o.message; continue; }
        const auto Z = [&](int i) { return o.z[static_cast<std::size_t>(i)]; };
        // exact period p
        int exact = p;
        for (int m : proper_divisors(p))
            if (chordal(Z(k + m), Z(k)) < kSameChordal) { exact = m; break; }
        if (exact != p) {
            last_reason = "found a point of smaller period " + std::to_string(exact);
            continue;
        }
        // exact pre-period k (also rejects centres, pre-period 0)
        bool smaller = false;
        for (int kk = 0; kk < k; ++kk) {
            for (int m = 1; m <= p; ++m) {
                if (p % m != 0) continue;
                if (kk + m <= k + p && chordal(Z(kk + m), Z(kk)) < kSameChordal) { smaller = true; break; }
            }
            if (smaller) break;
        }
        if (smaller) {
            last_reason = "found a point with smaller pre-period";
            continue;
        }
        const Cplx lambda = multiplier_along(map, nw.a, o.z, k, p);
        if (!(std::abs(lambda) > 1.0 + 1e-9)) {
            last_reason = "the cycle it lands on is not repelling";
            continue;
        }
        r.converged = true;
        r.a = nw.a;
        r.z = nw.c;
        r.multiplier = lambda;
        r.residual = nw.residual;
        r.iterations = total_its;
        if (attempt > 0) r.message = "restarted " + std::to_string(attempt) + "x from a perturbed start";
        return r;
    }
    r.iterations = total_its;
    r.message = "no Misiurewicz point of type (" + std::to_string(k) + ", " + std::to_string(p) +
                ") found from here in 8 tries (" + last_reason + ")";
    return r;
}

// ---- the component boundary |lambda| = 1 ---------------------------------------------------
std::vector<Cplx> component_boundary(const RationalMap& map, Cplx centre, int period,
                                     int critical_index, int samples, const std::atomic<bool>* cancel) {
    std::vector<Cplx> out;
    const FinderResult c = find_centre(map, centre, period, critical_index, cancel);
    if (!c.converged || samples < 1) return out;
    for (int s = 0; s < samples; ++s) {
        if (is_cancelled(cancel)) break;
        const double theta = 2.0 * kPi * static_cast<double>(s) / static_cast<double>(samples);
        const Continued k = continue_bond(map, c.z, c.a, period, std::polar(1.0, theta),
                                          s == 0, cancel);
        if (k.ok && k.residual <= (s == 0 ? 1e-6 : 1e-8)) out.push_back(k.a);
    }
    return out;
}

}  // namespace cdx
