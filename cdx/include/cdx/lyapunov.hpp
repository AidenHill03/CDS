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

#include <cstdint>
#include <limits>
#include <string>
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

// --- L(f): the Lyapunov exponent of the measure of maximal entropy ---------
//
// L(f) = integral of log f# d(mu_f). Continuous and plurisubharmonic in the
// parameters; its Laplacian in one complex parameter is the bifurcation
// measure, mu_bif = (1/2pi) Delta L (DeMarco).
//
// POLYNOMIALS, exactly (Przytycki; Manning): L(f) = log d + sum_j G_f(c_j)
// over the finite critical points with multiplicity, G_f(z) = lim d^-n
// log|f^n(z)|. G is the engine's escape-rate potential, (log|z_n| +
// log|a_d|/(d-1)) / d^n at the first n with |z_n| > 1e20 -- the parameter
// Green's mode's formula, carried out far enough that the truncation error
// (O(1/|z_n|) / d^n) is below double precision. The log|a_d|/(d-1) term is
// what makes the same formula hold for a non-monic map: conjugating by
// z = lambda w with lambda^(d-1) = 1/a_d makes it monic, leaves L and the
// critical values' potentials unchanged, and that is exactly the offset
// G_f picks up. An orbit still inside |z| < 1e20 after enough steps that
// its potential is provably below 1e-17 (~64 for d = 2; see the .cpp)
// counts as bounded and contributes 0.
struct LyapunovExponent {
    double value = std::numeric_limits<double>::quiet_NaN();
    double std_error = 0.0;     // 0 for the exact formula
    int    samples = 0;         // the estimator's M; 0 for exact
    bool   exact = false;
    bool   demarco = false;     // exact by DeMarco's formula (a rational map), not the polynomial one
    bool   ok = false;          // false: not a polynomial (exact), or a degenerate map
};

LyapunovExponent polynomial_lyapunov_exponent(const RationalMap& map, Cplx a, int max_iter = 10000);

// ANY RATIONAL MAP, exactly (DeMarco, Math. Ann. 2003; Berteloot's survey,
// arXiv 1207.0789, Thm 3.2.12). With F = (N^h, D^h) the homogeneous lift of
// f = N/D of degree d (both homogenized to d = max(deg N, deg D)):
//
//   L(f) + log d = sum_{j=1}^{2d-2} G_F(c^_j) - (2/d) log|Res F|
//
// G_F(p) = lim d^-n log||F^n(p)|| (any norm) is computed renormalized:
// log||p0|| + sum_k d^-(k+1) log||F(p_k)||, p_{k+1} = F(p_k)/||F(p_k)||,
// stopped once d^-(k+1) bounds the remaining terms below 1e-17. The c^_j lift
// the critical points WITH multiplicity, infinity included (2d-2 minus the
// finite ones), scaled so det F'(z,w) = prod_j (c^_j ^ (z,w)); with the plain
// lifts (c,1) and (1,0) that scaling is the constant kappa = det F'(q) /
// prod_j (c^0_j ^ q), and G_F(t p) = G_F(p) + log|t| gives sum G_F(c^_j) =
// sum G_F(c^0_j) + log|kappa|. det F'(z,1) = d (N'D - ND')(z) (Euler's
// relation), exact from the coefficients. kappa is computed at two generic q;
// a missing or doubled critical point makes them disagree. Res F is the
// Sylvester determinant (|Res(z^d, w^d)| = 1, Res(tF) = t^(2d) Res F), its
// log|.| from a pivoted LU. No randomness: a Laplacian of it is as clean as
// the polynomial one.
//
// Uses the map's fraction at a, so a common factor of P and Q has already
// cancelled (pq_reduction). Where Res F = 0 relative to the coefficients'
// size (N and D share a root at this a only: Kim's (z^2+a)/(z^2-1) at
// a = -1), ok = false: undefined. Composed maps never come here (CLAUDE.md).
struct DeMarcoParts {
    int    d = 0;
    double sum_G = 0.0;          // sum_j G_F(c^0_j), the plain lifts
    double log_kappa = 0.0;      // log|kappa| at the first generic point
    double kappa_mismatch = 0.0; // |log|kappa(q1)| - log|kappa(q2)||: 0 up to rounding
    double log_res = 0.0;        // log|Res F|
    double log_res_relative = 0.0;   // log|Res F| minus log of its Hadamard bound (<= 0)
    int    finite_critical = 0;  // critical points with multiplicity, finite ...
    int    infinite_critical = 0;   // ... and at infinity: they sum to 2d - 2
    bool   ok = false;
    std::string failure;         // why not ok
};

DeMarcoParts demarco_parts(const RationalMap& map, Cplx a);
LyapunovExponent lyapunov_exact_rational(const RationalMap& map, Cplx a);
// log|Res(F0, F1)| of two binary forms of degree d given by their
// dehomogenized coefficients (ascending in z, padded to d+1): the Sylvester
// determinant, normalized so that |Res(z^d, w^d)| = 1. -inf when it is 0.
double log_abs_homogeneous_resultant(const std::vector<Cplx>& N, const std::vector<Cplx>& D, int d);

// L(f_a) exactly for any non-composed map: the polynomial formula when the
// map is structurally a polynomial (cheaper), else DeMarco's.
LyapunovExponent exact_lyapunov_exponent(const RationalMap& map, Cplx a, int max_iter = 10000);

// ANY RATIONAL MAP, estimated: random backward orbits equidistribute to mu_f
// (Lyubich; Freire-Lopes-Mane), so L is the mean of log f#(z_k) along one:
// start at w0, and at each step pick one of the d pre-images (roots of
// N(z) - w D(z), in the chart that keeps the coefficients bounded;
// infinity when the degree drops) uniformly at random. The pre-images are
// sorted by (Re, Im) before the pick and the random stream is the same for
// every call with the same seed -- so neighbouring parameters take the
// "same" branch choices and their noise is correlated, which is what lets a
// Laplacian of L(a) be more than noise. Mean over `samples` steps after
// `burn_in`; std_error by batch means (20 batches). A parameter where N and
// D share a root (the degree drops: Kim's (z^2+a)/(z^2-1) at a = -1 is
// constant) is not ok -- undefined, not log 0.
LyapunovExponent estimate_lyapunov_exponent(const RationalMap& map, Cplx a, int samples = 2000,
                                            int burn_in = 50, std::uint64_t seed = 0x5eed1a9u,
                                            Cplx w0 = Cplx(0.3141592653589793, 0.2718281828459045));

}  // namespace cdx
