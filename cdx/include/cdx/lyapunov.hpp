// lyapunov.hpp -- orbit Lyapunov exponents on the Riemann sphere.
//
//   chi_N(z0) = 1/(N-B) * sum_{k=B}^{N-1} log f#(z_k),
//   f#(z)     = |f'(z)| (1+|z|^2) / (1+|f(z)|^2)     (spherical derivative)
//
// SPHERE-FIRST, with no pole or infinity special cases. With f = N/D (the
// map's own fraction at a, not reduced) the spherical derivative is
//
//   f#(z) = |N'D - ND'| (1+|z|^2) / (|N|^2 + |D|^2),
//
// finite at a pole (D = 0) as well as anywhere else. It is invariant under
// the isometry z -> 1/z, so for |z| > 1 the same formula is evaluated in the
// chart w = 1/z on h(w) = f(1/w) = N~(w)/D~(w), N~(w) = w^d N(1/w) (the
// coefficients reversed, d = max(deg N, deg D)). Every evaluation is then at
// a point with |x| <= 1: nothing overflows, and z = infinity is just w = 0.
// The orbit point is carried the same way, as x plus a flag saying which
// chart x is in, and f(z) = N/D is stored as N/D or, when |N| > |D|, as its
// reciprocal D/N -- so a pole lands exactly on infinity (w = 0), not on a
// 1e300 sentinel.
//
// EUCLIDEAN metric (log|f'|, the classic pictures): f'(z) = (N'D-ND')/D^2 in
// the plane chart and, for z = 1/w, f'(z) = -w^2 h'(w). It is undefined at
// infinity and infinite at a pole, so an orbit reaching either stops
// contributing: the average is over the finite terms (from k = 0 if the
// orbit got there before the burn-in ended, then leaving out exact
// critical-point hits -- the seed of a critical orbit). See
// LyapunovOrbit::escaped.
//
// CRITICAL POINTS have f# = 0. A term is clamped at log(1e-300); an orbit
// with any clamped term after the burn-in is on (or has numerically landed
// on) a superattracting cycle, and chi is reported as -infinity, flagged.
//
// GPU PORT (prompt C): lyapunov_orbit() and sphere_step() are plain loops
// over flat double arrays -- no allocation, no virtual calls, no
// std::complex -- so they translate to a shader directly.
#pragma once

#include "cdx/critical_orbits.hpp"
#include "cdx/rational.hpp"

#include <vector>

namespace cdx {

enum class LyapunovMetric { Spherical, Euclidean };

// f = N/D at one parameter, padded to a common degree d, as flat real/imag
// arrays for both charts. Built once per (map, a); read-only afterwards.
struct SphereFraction {
    int d = 0;                       // max(deg N, deg D); 0 = constant map
    // Plane chart, ascending: index k multiplies z^k. Length d+1.
    std::vector<double> nr, ni, dr, di;
    // Reciprocal chart (w = 1/z), ascending in w: the plane arrays reversed.
    std::vector<double> rnr, rni, rdr, rdi;

    static SphereFraction from_map(const RationalMap& map, Cplx a);
    static SphereFraction from_coefficients(const std::vector<Cplx>& N, const std::vector<Cplx>& D);
    // Refills this one in place (no reallocation once the capacity is there):
    // what a parameter-plane render does per pixel.
    void assign(const std::vector<Cplx>& N, const std::vector<Cplx>& D);
};

// A point on the sphere in chart form: z = x when !recip, z = 1/x when recip
// (|x| <= 1 is maintained by sphere_step; x = 0 with recip is infinity).
struct ChartPoint {
    double xr = 0.0, xi = 0.0;
    bool recip = false;
};

ChartPoint chart_point(Cplx z);           // infinity / non-finite components -> recip, x = 0
Cplx       chart_to_plane(const ChartPoint& p);   // infinity -> (inf, 0)

struct LyapunovOrbit {
    double value = 0.0;          // the finite-time chi; -inf when superattracting
    int    terms = 0;            // how many log terms were averaged
    bool   superattracting = false;   // a clamped term (f# < 1e-300) after the burn-in
    bool   escaped = false;      // Euclidean only: the orbit reached infinity or a pole
    bool   nan = false;          // a non-finite coefficient or input
    ChartPoint last;             // z_N
};

// One step: x -> f(x), plus log f#(x) (or log|f'(x)|) at the starting point.
// Returns false when the Euclidean term is undefined (x at infinity or a
// pole); log_term is then +inf. log_term is unclamped.
bool sphere_step(const SphereFraction& f, ChartPoint& p, LyapunovMetric metric, double& log_term);

// chi over k = burn_in .. n-1 (n > burn_in >= 0), starting at p0.
LyapunovOrbit lyapunov_orbit(const SphereFraction& f, ChartPoint p0, int burn_in, int n,
                             LyapunovMetric metric);

constexpr double kLyapunovLogClamp = -690.7755278982137;   // log(1e-300)
// |lambda| at or below this counts as 0 (superattracting): see pixel_lyapunov.
constexpr double kSuperattractingMultiplier = 1e-12;

// --- one pixel: exact on a resolved attracting cycle, else finite-time ------
//
// The pixel's value as every Lyapunov surface reports it (the render modes
// and the app's readouts, which render a one-pixel viewport -- so a hover
// readout always matches the image):
//   1. With exact_cycles, the orbit tracker (critical_orbits.hpp: Brent
//      detection, Newton refinement, multiplier test) runs first. If it
//      resolves an attracting cycle of period p with multiplier lambda,
//      chi = (1/p) log|lambda| exactly -- -inf (superattracting) when
//      |lambda| <= kSuperattractingMultiplier (1e-12: below that the refined
//      multiplier is rounding noise around 0). The multiplier is a conjugacy invariant, so this holds
//      in both metrics, except for the cycle at infinity under the
//      Euclidean metric (log|f'| is chart-dependent there): step 2 instead.
//   2. Otherwise lyapunov_orbit's finite-time value.
// Resolving first is also the cheap order: the tracker stops as soon as the
// cycle is found, and a resolved pixel never runs the N-step chi orbit.
enum class LyapunovKind { Finite = 0, Exact = 1, Superattracting = 2, Undefined = 3 };

struct PixelLyapunov {
    double       value = 0.0;   // -inf for Superattracting, NaN for Undefined
    LyapunovKind kind = LyapunovKind::Undefined;
    int          period = 0;    // the cycle's period when Exact (or a superattracting cycle's)
    bool         escaped = false;   // Finite, Euclidean: the orbit reached infinity or a pole
};

struct LyapunovOptions {
    int            burn_in = 100;
    int            n = 1000;
    LyapunovMetric metric = LyapunovMetric::Spherical;
    bool           exact_cycles = true;
};

PixelLyapunov pixel_lyapunov(const CompiledMap& compiled, const InfinityStatus& inf,
                             const SphereFraction& f, Cplx z0, const CriticalOrbitOptions& orbit_opts,
                             const LyapunovOptions& opts);

}  // namespace cdx
