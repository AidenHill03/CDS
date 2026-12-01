"""GLSL source generation for the GPU engine (OpenGL 3.3 core).

Every shader is generated from a STRUCTURE -- which plane, which precision,
and the shapes of the coefficient arrays -- never from coefficient values:
the parameter, the coefficients, the view and the iteration budget all go in
as uniforms, so editing a or a coefficient never recompiles. The engine caches
compiled programs by their source text (see engine.GpuEngine).

PRECISION. The same source serves float32 and float64: `R` and `C` are
macros for the real and complex types (float/vec2 or double/dvec2). GLSL has
no double transcendental functions, so logarithms always go through `flog`
(float precision is plenty for the smooth count's log-log). Double uniforms
are passed as a three-float split (hi + mid + lo, each a float32): it is
exact for any double in float range, and it works on every driver --
macOS's OpenGL 4.1 has doubles but no unpackDouble2x32, and a 3.3 context
with GL_ARB_gpu_shader_fp64 has no glUniform*d entry point in PySide6.

KERNELS are plain loops over small arrays, mirroring cdx's escape-time code
line for line (renderer.cpp: smooth_escape_log, smooth_escape_far,
escape_log_mod, polynomial_escape_radius_abs) so parity is by construction,
not by tuning.
"""
from __future__ import annotations

import numpy as np

MAX_SEEDS = 16
# Coefficient-array budget (complex entries): a GL 3.3 implementation
# guarantees 1024 fragment uniform components; three vec2 splits of 128
# entries use 768 of them.
MAX_COEFFS = 128

# Smooth-count continuation, as cdx: escape is decided at the certified
# radius, nu is evaluated past |z| = 1e8 (at most 16 more steps).
SMOOTH_FAR2 = 1e16
SMOOTH_EXTRA = 16
# Auto keeps an escaped float32 pixel only up to this dwell (routing.py);
# the error bound is not computed past it.
FIXUP_DWELL = 50
# step 4a (see _moving_core)
MOVING_NONE, MOVING_LINEAR, MOVING_QUADRATIC = 0, 1, 2
MAX_COLLISIONS = 16
# float32: a seed known only to worse than this (relative) is recomputed. f'
# vanishes at a critical point, so a seed error delta moves f(c) by about
# |f''| delta^2 / 2: below sqrt(u) ~ 2.4e-4 that is rounding-sized, and the
# value's bound carries it anyway (orbit_log_error starts from gSeedRel).
# What the cut guards is the bounded certificate and the tracker's labels.
SEED_SURE = 2e-4


def split3(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """float64 -> (hi, mid, lo) float32 with hi + mid + lo == x exactly for
    any x in float32 range (24 + 24 + 24 bits >= 53)."""
    x = np.asarray(x, dtype=np.float64)
    hi = x.astype(np.float32)
    r = x - hi.astype(np.float64)
    mid = r.astype(np.float32)
    lo = (r - mid.astype(np.float64)).astype(np.float32)
    return hi, mid, lo


def _header(fp64: bool) -> str:
    if fp64:
        return """#version 330 core
#extension GL_ARB_gpu_shader_fp64 : enable
#define R double
#define C dvec2
#define HUGE 1e300lf
#define LN2 0.6931471805599453lf
#define RMAX 1.7976931348623157e308lf
#define CERT_TOL 1e-9lf
#define CERT_TIGHT 1e-13lf
#define UROUND 1.1102230246251565e-16lf
#define FP64 1
"""
    return """#version 330 core
#define R float
#define C vec2
#define HUGE 3.0e38
#define LN2 0.6931471805599453
#define RMAX 3.4028234e38
#define CERT_TOL 1e-4
#define CERT_TIGHT 1e-6
#define UROUND 5.960464477539063e-08
"""


# Complex arithmetic and the precision-independent helpers. `cdiv` and
# `cabs_log` scale by the larger component so neither overflows for |z| up
# to the type's range (what the rational modes need); the escape test itself
# uses the plain |z|^2 with an explicit overflow check, exactly as cdx does.
_COMPLEX_LIB = """
C cmul(C a, C b) { return C(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
R norm2(C a) { return a.x * a.x + a.y * a.y; }
C cdiv(C a, C b) {
    R s = max(abs(b.x), abs(b.y));
    if (!(s > R(0))) return C(R(HUGE), R(0));
    C bs = b / s;
    R d = norm2(bs);
    return C(a.x * bs.x + a.y * bs.y, a.y * bs.x - a.x * bs.y) / (d * s);
}
// natural log of a positive R, in float precision, for any R in range
// EVERY LOOP HERE IS BOUNDED, and +inf is answered before any loop: a
// range reduction "while (x > big) x *= small" never ends at x = +inf, and a
// fragment that never ends is a GPU hang (macOS reported them while this
// was unbounded; on Windows it would be a driver reset).
float flog(R x) {
    if (!(x > R(0))) return -1e30;
    if (!(x <= RMAX)) return 1e30;
    float k = 0.0;
    for (int i = 0; i < 12 && x > R(1e30); ++i) { x *= R(1e-30); k += 1.0; }
    for (int i = 0; i < 12 && x < R(1e-30); ++i) { x *= R(1e30); k -= 1.0; }
    return log(float(x)) + k * 69.07755278982137;
}
// log|z| without overflowing |z|^2
float cabs_log(C z) {
    R m = max(abs(z.x), abs(z.y));
    if (!(m > R(0))) return -1e30;
    R t = min(abs(z.x), abs(z.y)) / m;
    return flog(m) + 0.5 * log(1.0 + float(t * t));
}
bool finite_f(float v) { return abs(v) < 1e37; }
bool finite_r(R v) { return abs(v) < R(1e37); }
#ifdef FP64
// Natural log in DOUBLE precision (GLSL has no double transcendentals):
// exact power-of-two range reduction to [1/sqrt2, sqrt2], then
// 2 atanh(s), s = (x-1)/(x+1), |s| <= 0.172, by its series to 1e-17.
// The smooth count's last digits come from here, so it must be double.
double rlog(double x) {
    if (!(x > 0.0lf)) return -1e300lf;
    if (!(x <= RMAX)) return 1e300lf;
    double k = 0.0lf;
    for (int i = 0; i < 20 && x > 1.8446744073709552e19lf; ++i) { x *= 5.421010862427522e-20lf; k += 64.0lf; }
    for (int i = 0; i < 20 && x < 5.421010862427522e-20lf; ++i) { x *= 1.8446744073709552e19lf; k -= 64.0lf; }
    for (int i = 0; i < 70 && x > 1.4142135623730951lf; ++i) { x *= 0.5lf; k += 1.0lf; }
    for (int i = 0; i < 70 && x < 0.7071067811865476lf; ++i) { x *= 2.0lf; k -= 1.0lf; }
    double s = (x - 1.0lf) / (x + 1.0lf);
    double s2 = s * s, t = s, sum = s;
    for (int i = 3; i <= 31; i += 2) { t *= s2; sum += t / double(i); }
    return 2.0lf * sum + k * LN2;
}
#else
float rlog(float x) { return flog(x); }
#endif
// principal square root (branch cut on the negative real axis), in R
C csqrt(C z) {
    R m = max(abs(z.x), abs(z.y));
    if (!(m > R(0))) return C(R(0), R(0));
    R t0 = min(abs(z.x), abs(z.y)) / m;
    R r = m * sqrt(R(1) + t0 * t0);          // |z| without overflow
    if (z.x >= R(0)) {
        R t = sqrt(R(0.5) * (r + z.x));
        return C(t, z.y / (R(2) * t));
    }
    R t = sqrt(R(0.5) * (r - z.x));
    return C(abs(z.y) / (R(2) * t), z.y < R(0) ? -t : t);
}
// log|z| without overflowing |z|^2, in R
R cabs_rlog(C z) {
    R m = max(abs(z.x), abs(z.y));
    if (!(m > R(0))) return R(-1e30);
    R t = min(abs(z.x), abs(z.y)) / m;
    return rlog(m) + R(0.5) * rlog(R(1) + t * t);
}
// The output: (value, flag, B, 1). float64: B is the value's low part (a
// double split hi + lo across two float32 channels, so nothing is lost in
// the read-back). float32: B is gErr, the pass's own bound on the value's
// absolute error (see orbit_log_error), which Auto's fix-up reads.
R gErr = R(0);
vec4 pack_out(R v, float flag) {
    float hi = float(v);
#ifdef FP64
    return vec4(hi, flag, float(v - R(hi)), 1.0);
#else
    return vec4(hi, flag, float(gErr), 1.0);
#endif
}
"""


def _uniform_real(name: str, fp64: bool) -> tuple[str, str]:
    """(declaration, expression) for a double-capable scalar uniform."""
    if fp64:
        return f"uniform vec3 {name};", f"(R({name}.x) + R({name}.y) + R({name}.z))"
    return f"uniform float {name};", name


def _uniform_complex_array(name: str, n: int, fp64: bool) -> tuple[str, str]:
    """(declarations, accessor function) for a complex uniform array."""
    if fp64:
        decl = f"uniform vec2 {name}H[{n}];\nuniform vec2 {name}M[{n}];\nuniform vec2 {name}L[{n}];"
        fn = (f"C {name}At(int i) {{ return C({name}H[i]) + C({name}M[i]) + C({name}L[i]); }}")
    else:
        decl = f"uniform vec2 {name}H[{n}];"
        fn = f"C {name}At(int i) {{ return {name}H[i]; }}"
    return decl, fn


def _view_block(fp64: bool) -> str:
    dl, el = _uniform_real("uLeft", fp64)
    db, eb = _uniform_real("uBottom", fp64)
    dp, ep = _uniform_real("uPix", fp64)
    return f"""
uniform ivec2 uTileOrigin;   // this tile's (col, row) offset in the full image
{dl}
{db}
{dp}
// A job's optional pixel mask (Auto's float64 fix-up, app/gpu/routing.py).
// A pixel outside the mask (gSkip) runs the SAME code, cheaply: its
// coordinate is a far point, its iteration budget (gIterCap) is ONE step,
// and the escape radius, smooth count and logs answer at once; its output
// is never read. Every pixel must still ENTER the orbit loop and leave it by
// escaping: on Apple's float64 driver, an early return, an if/else around
// the kernel (even one decided per 2x2 quad), or a budget of 0 made the
// computing pixels nearby come out wrong (n = 1 for n = 2, measured on
// Green's; test_gpu pins this with a random mask in every mode).
uniform sampler2D uMask;
uniform int uUseMask;
bool gSkip = false;        // this pixel is outside the job's mask
bool masked_out() {{
    if (uUseMask == 0) return false;
    ivec2 p = uTileOrigin + ivec2(gl_FragCoord.xy);
    return texelFetch(uMask, p, 0).r < 0.5;
}}
// Data coordinate of this fragment's pixel, as cdx::Viewport::coord:
// (center - scale) + pixel_size * index, row 0 at the bottom.
C pixel_coord() {{
    if (gSkip) return C(R(1e3), R(0));   // outside the mask: one cheap step (gIterCap)
    int col = uTileOrigin.x + int(gl_FragCoord.x);
    int row = uTileOrigin.y + int(gl_FragCoord.y);
    return C({el} + {ep} * R(col), {eb} + {ep} * R(row));
}}
R PIXSIZE() {{ return {ep}; }}
"""


def _escape_core(nz: int, fp64: bool, na: int = 1) -> str:
    """f's coefficients (scalar globals gc0..), the PolyEscape state, f, and
    the one-orbit escape value -- shared by both planes.

    FULLY UNROLLED, NO ARRAYS. The coefficient count is part of the
    structure, so Horner, the escape-radius polynomial and the seed loop are
    emitted as straight-line code over scalar variables. Besides being
    faster on drivers that spill dynamically indexed local arrays, this is
    REQUIRED for float64 on macOS: Apple's OpenGL 4.1 driver silently reads
    back zeros from double arrays (local or global) written and indexed in a
    loop, while scalar doubles are exact. GpuEngine also self-tests every
    precision against cdx before offering it."""
    tol = "1e-13" if fp64 else "1e-6"
    D = nz - 1
    scaled = [f"    fs = gc{D};", f"    dfs = R({D}) * gc{D};", f"    ts = sqrt(norm2(gc{D}));"]
    for k in range(D - 1, -1, -1):
        scaled.append("    p *= inv;")
        scaled.append(f"    fs = cmul(fs, w) + gc{k} * p;")
        if k >= 1:
            scaled.append(f"    dfs = cmul(dfs, w) + R({k}) * gc{k} * p;")
        scaled.append(f"    ts = ts * aw + sqrt(norm2(gc{k})) * p;")
    pad = "4e-16" if fp64 else "2.4e-7"
    dr, er = _uniform_real("uRUser", fp64)
    dinv, einv = _uniform_real("uInvLogD", fp64)
    err_k = 2 * (nz + na) + 4
    fixup_dwell = FIXUP_DWELL
    gdecl = "C " + ", ".join(f"gc{k}" for k in range(nz)) + ";"
    horner = [f"    C acc = gc{nz - 1};"] + [f"    acc = cmul(acc, z) + gc{k};" for k in range(nz - 2, -1, -1)]
    # trimmed degree: highest k with gc_k != 0
    trim = ["    d = -1;"] + [f"    if (d < 0 && gc{k} != C(R(0), R(0))) d = {k};" for k in range(nz - 1, -1, -1)]
    mags = [f"    R m{k} = sqrt(norm2(gc{k}));" for k in range(nz)]
    lead = "    lead = " + "".join(f"d == {k} ? m{k} : " for k in range(nz - 1)) + f"m{nz - 1};"
    sum_ = ["    R sum = R(1);"] + [f"    if ({k} < d) sum += m{k};" for k in range(nz - 1)]

    def horner_g(var: str) -> str:
        lines = ["        R v = lead, dv = R(0);"]
        for k in range(nz - 2, -1, -1):
            lines.append(f"        if ({k} < d) {{ dv = dv * {var} + v; v = v * {var} - m{k}; }}")
        return "\n".join(lines)

    return f"""
uniform int   uMaxIter;
int gIterCap;              // this pixel's iteration budget: uMaxIter, or 0 outside a job's mask
uniform float uDeg;        // d, as cdx: inv_log_d and escape_log_mod
{dinv}
R INVLOGD() {{ return {einv}; }}
{dr}
R RUSER() {{ return {er}; }}

{gdecl}                  // f's coefficients at this pixel's parameter, ascending
C gLast;                   // an orbit's last iterate (the bounded certificate starts there)
R gR2;                     // max(rho, r_user)^2
R gOffset;                 // log|a_d| / (d - 1)
R gLogLead;                // log|a_d|

C fz(C z) {{
{chr(10).join(horner)}
    return acc;
}}

// |z| without overflowing |z|^2
R cabs(C z) {{
    R m = max(abs(z.x), abs(z.y));
    if (!(m > R(0))) return R(0);
    R t = min(abs(z.x), abs(z.y)) / m;
    return m * sqrt(R(1) + t * t);
}}

// f, f' and the size of f's terms at z, all SCALED by s = max(|z|, 1):
// fs = f(z) / s^D, dfs = f'(z) / s^(D-1), ts = sum_k |a_k| |z|^k / s^D
// (D = {nz - 1}, the structural degree). Overflow-free for any finite z,
// so the error bound below works up to the far radius in float32.
void f_scaled(C z, out C fs, out C dfs, out R ts, out R sc) {{
    sc = max(cabs(z), R(1));
    C w = z / sc;
    R aw = cabs(w);
    R inv = R(1) / sc, p = R(1);
{chr(10).join(scaled)}
}}

// FLOAT32 ERROR BOUND (Auto's fix-up, app/gpu/routing.py). A first-order
// forward bound on the error of log|z_N| after N steps from z0, in this
// precision, kept in RELATIVE form (rho = |dz| / |z|) so it never
// overflows: the start's own rounding, then each step multiplies rho by
// |f'(z)| |z| / |f(z)| and adds the rounding of its Horner (ERR_K units of
// roundoff times the size of its terms over |f(z)|; coefficients that are
// polynomials in a pixel's parameter included). Near a repelling cycle (a
// Misiurewicz parameter) the |f'| chain is what makes even a 30-step
// float32 orbit leave the float64 one. logN: log|z_N|, overflow-free.
// Every loop is bounded.
#define ERR_K {err_k}.0
R gSeedRel = R(0);         // a critical seed's own relative error (moving_critical), else 0
R orbit_log_error(C z, int N, out R logN) {{
    R u = R(UROUND);
    R rho = u + gSeedRel;
    logN = cabs_rlog(z);
    for (int k = 0; k < N && k < 4096; ++k) {{
        C fs, dfs; R ts, sc;
        f_scaled(z, fs, dfs, ts, sc);
        R fa = cabs(fs);
        if (!(fa > R(0)) || !(fa <= HUGE)) return R(1e30);
        rho = cabs(dfs) * (cabs(z) / sc) / fa * rho + R(ERR_K) * u * (ts / fa + R(1));
        if (!(rho < R(1e30))) return R(1e30);
        logN = R({nz - 1}) * rlog(sc) + cabs_rlog(fs);
        if (k + 1 < N) {{
            z = fz(z);
            if (!(norm2(z) <= HUGE)) return R(1e30);
        }}
    }}
    return rho + R(8) * u * abs(logN);
}}
int gSteps;                // the step a smooth value was taken at (smooth_far)

// cdx polynomial_escape_radius_abs on the coefficients (trailing zeros
// trimmed): the positive root of |a_d| r^d - sum_(k<d) |a_k| r^k - r, never
// below floor_r. Also returns the trimmed degree and |a_d|; d < 2 or a zero
// lead returns floor_r.
R escape_radius(R floor_r, out int d, out R lead) {{
    if (gSkip) {{ d = 2; lead = R(1); return max(floor_r, R(2)); }}
{chr(10).join(trim)}
    lead = R(0);
    if (d < 2) return floor_r;
{chr(10).join(mags)}
{lead}
    if (!(lead > R(0))) return floor_r;
    if (floor_r > R(0)) {{
{horner_g("floor_r")}
        if (v - floor_r >= R(0)) return floor_r;          // rho <= floor
    }}
{chr(10).join(sum_)}
    R hi = max(R(1), sum / lead);
    R lo = R(0);
    R r = hi;
    for (int it = 0; it < 100; ++it) {{
{horner_g("r")}
        R g = v - r, dg = dv - R(1);
        if (g >= R(0)) hi = r; else lo = r;
        if (hi - lo <= R({tol}) * hi) break;
        R nxt = (dg > R(0)) ? r - g / dg : R(0.5) * (lo + hi);
        if (!(nxt > lo && nxt < hi)) nxt = R(0.5) * (lo + hi);
        r = nxt;
    }}
    return max(floor_r, hi * (R(1) + R({pad})));
}}

// cdx poly_escape: gR2 = max(rho, r_user)^2 and the leading-coefficient offsets.
void set_escape_from_coeffs() {{
    R ru = RUSER();
    int d; R lead;
    R rr = escape_radius(ru, d, lead);
    gR2 = rr * rr; gOffset = R(0); gLogLead = R(0);
    if (d < 2 || !(lead > R(0))) return;
    if (lead != R(1)) {{
        gLogLead = rlog(lead);
        gOffset = gLogLead / R(d - 1);
    }}
}}

// cdx smooth_escape_log
R smooth_log(int n, R log_mod) {{
    if (gSkip) return R(0);
    R logR = R(0.5) * rlog(gR2);
    if (!(logR > R(0))) logR = LN2;
    R nu = R(n) + R(1) - rlog((log_mod + gOffset) / logR) * INVLOGD();
    return finite_r(nu) ? nu : R(n);
}}

// cdx smooth_escape_far: evaluate nu past |z| = 1e8
R smooth_far(int n, C z, R m2) {{
    if (gSkip) {{ gSteps = n; return R(0); }}
    for (int k = 0; k < {SMOOTH_EXTRA} && m2 <= R({SMOOTH_FAR2:.0e}); ++k) {{
        C nz = fz(z);
        R nm2 = norm2(nz);
        if (!(nm2 <= HUGE)) break;
        z = nz; m2 = nm2; ++n;
    }}
    gSteps = n;
    return smooth_log(n, R(0.5) * rlog(m2));
}}

// gErr for a smooth value just taken by smooth_far from z0: the bound on
// log|z_N| through d(nu) = d(log|z_N|) / ((log|z_N| + offset) log d), plus
// the rounding of nu itself. Past FIXUP_DWELL the pixel is recomputed
// anyway (routing.py), so the bound is not computed: 1.
R nu_error(C z0, R nu) {{
#ifdef FP64
    return R(0);
#else
    if (gSteps > {fixup_dwell} + {SMOOTH_EXTRA}) return R(1);
    R logN;
    R el = orbit_log_error(z0, gSteps, logN);
    R denom = (logN + gOffset) / INVLOGD();
    if (!(denom > R(0))) return R(1);
    return el / denom + R(8) * R(UROUND) * max(abs(nu), R(1));
#endif
}}

// THE BOUNDED CERTIFICATE (Auto's fix-up, app/gpu/routing.py). A pixel the
// float32 pass found bounded keeps its float32 answer only if its orbit is
// seen ON an attracting cycle: Brent's saved point (renewed at powers of
// two) returns within CERT_TOL at some lag p, and the return is CONFIRMED a
// period later, closer than before (the guard Basin Lab added because one
// unguarded float32 near-return draws false period rings). "Bounded for N
// steps" alone is not a proof: a float32 orbit near the boundary can stay
// bounded where cdx's escapes at step 34 (measured, L(a)).
#define CERT_STEPS 256
R chordal(C a, C b) {{
    C d = a - b;
    return sqrt(norm2(d) / ((R(1) + norm2(a)) * (R(1) + norm2(b))));
}}
bool converged_cycle(C z) {{
#ifdef FP64
    return false;          // only Auto's float32 pass reads the certificate
#endif
    C saved = z;
    int power = 1, since = 0;
    for (int i = 1; i <= CERT_STEPS; ++i) {{
        z = fz(z);
        ++since;
        R d1 = chordal(z, saved);
        if (!(norm2(z) <= HUGE)) return false;
        if (d1 < R(CERT_TOL)) {{
            C w = z;
            for (int k = 0; k < since; ++k) w = fz(w);   // one more period
            R d2 = chordal(w, z);
            return d2 < R(CERT_TOL) && (d2 <= R(0.9) * d1 || d2 < R(CERT_TIGHT));
        }}
        if (since == power) {{ saved = z; power *= 2; since = 0; }}
    }}
    return false;
}}

// cdx Green's (render_greens_polynomial): at the first n with |z_n| > R,
// G = (log|z_n| + offset) / d^n. Returns the numerator and n; the division
// happens in double on the host (d^n leaves float range long before G
// stops mattering). false: bounded for max_iter steps (G = 0).
bool greens_orbit(C z, out R num, out int nOut) {{
    C prev = z;
    C z0 = z;
    gLast = z;
    R escR = sqrt(gR2);
    num = R(0); nOut = 0;
    gErr = R(0);
    for (int n = 0; n < gIterCap; ++n) {{
        z = fz(z);
        R m2 = norm2(z);
        if (!(m2 <= HUGE)) {{          // overflowed: cdx escape_log_mod
            num = R(uDeg) * cabs_rlog(prev) + gLogLead + gOffset; nOut = n + 1;
#ifndef FP64
            R lgo;
            gErr = n + 1 <= {fixup_dwell} ? orbit_log_error(z0, n + 1, lgo) + R(8) * R(UROUND) * abs(num)
                                          : R(1e30);
#endif
            return true;
        }}
        R mag = sqrt(m2);
        if (mag > escR) {{
            num = rlog(mag) + gOffset; nOut = n + 1;
#ifndef FP64
            R lg;
            gErr = n + 1 <= {fixup_dwell} ? orbit_log_error(z0, n + 1, lg) + R(8) * R(UROUND) * abs(num)
                                          : R(1e30);
#endif
            return true;
        }}
        prev = z;
    }}
    gLast = z;
    return false;
}}

// One orbit from z: its smooth escape value, `esc` the escape flag (the
// mask, never inferred from the value -- see cdx render_julia).
R escape_orbit(C z, out bool esc, out C last) {{
    esc = false;
    last = z;
    C z0 = z;
    C prev = z;
    gErr = R(0);
    for (int n = 0; n < gIterCap; ++n) {{
        z = fz(z);
        R m2 = norm2(z);
        if (!(m2 <= HUGE)) {{          // overflowed: cdx escape_log_mod
            esc = true;
            R nu = smooth_log(n + 1, R(uDeg) * cabs_rlog(prev) + gLogLead);
            gSteps = n + 1;
            gErr = nu_error(z0, nu);
            return nu;
        }}
        if (m2 > gR2) {{
            esc = true;
            R nu = smooth_far(n + 1, z, m2);
            gErr = nu_error(z0, nu);
            return nu;
        }}
        prev = z;
    }}
    last = z;
    return R(0);
}}
"""


def escape_julia_source(fp64: bool, nz: int) -> str:
    """Dynamical plane, certified polynomial: render_julia_polynomial.
    Output (value, escaped, 0, 1)."""
    decl, acc = _uniform_complex_array("uCoef", nz, fp64)
    dr2, er2 = _uniform_real("uR2", fp64)
    doff, eoff = _uniform_real("uOffsetU", fp64)
    dll, ell = _uniform_real("uLogLeadU", fp64)
    load = "\n".join(f"    gc{k} = uCoefAt({k});" for k in range(nz))
    return (_header(fp64) + _COMPLEX_LIB + _view_block(fp64) + f"""
{decl}
{acc}
""" + _escape_core(nz, fp64) + f"""
{dr2}
{doff}
{dll}
out vec4 o;
void main() {{
    gSkip = masked_out();
    gIterCap = gSkip ? 1 : uMaxIter;
{load}
    gR2 = {er2}; gOffset = {eoff}; gLogLead = {ell};   // the CPU's own PolyEscape
    bool esc;
    C z0 = pixel_coord();
    R v = escape_orbit(z0, esc, gLast);
    vec4 p = pack_out(v, esc ? 1.0 : 0.0);
    o = vec4(p.xyz, !esc && converged_cycle(gLast) ? 1.0 : 0.0);   // A: certified bounded
}}
""")


STRATEGY_CODES = {"slowest": 0, "fastest": 1, "per_critical": 2}


def escape_parameter_source(fp64: bool, nz: int, na: int, ns: int, moving: int = MOVING_NONE,
                            ncoll: int = 0) -> str:
    """Parameter plane, certified polynomial: render_parameter_polynomial's
    unicritical and multicritical paths over `ns` critical seeds -- constant
    (uniforms) or, `moving`, solved per pixel (_moving_core; the symmetric
    strategies merge two within 1e-4, as distinct_critical_points).
    Output (value, escaped, 0, 1)."""
    ns = max(1, ns)
    decl_a, acc_a = _uniform_complex_array("uInA", nz * na, fp64)
    decl_s, acc_s = _uniform_complex_array("uSeed", ns, fp64) if not moving else ("", "")
    coeffs = []
    for k in range(nz):   # PolyCoeffsInA::eval: Horner in a
        coeffs.append(f"    gc{k} = C(R(0), R(0));")
        for j in range(na - 1, -1, -1):
            coeffs.append(f"    gc{k} = cmul(gc{k}, a) + uInAAt({k * na + j});")
    slowest = "\n".join(
        f"        if (pxEsc) {{ v = escape_orbit(uSeedAt({i}), e, gLast); if (!e) {{ pxEsc = false; cert = converged_cycle(gLast); }} else {{ worst = max(worst, v); errAcc = max(errAcc, gErr); }} }}"
        for i in range(ns))
    fastest = "\n".join(
        f"        v = escape_orbit(uSeedAt({i}), e, gLast); if (e) {{ pxEsc = true; best = min(best, v); errAcc = max(errAcc, gErr); }} else cert = cert && converged_cycle(gLast);"
        for i in range(ns))
    pick = "        C s = " + "".join(f"uIndex == {i} ? uSeedAt({i}) : " for i in range(ns - 1)) + f"uSeedAt({ns - 1});"
    return (_header(fp64) + _COMPLEX_LIB + _view_block(fp64) + f"""
{decl_a}
{acc_a}
{decl_s}
{acc_s}
""" + _escape_core(nz, fp64, na) + _moving_core(nz, na, fp64, moving, ncoll, ("uSeed",)) + f"""
uniform int uStrategy;      // 0 slowest, 1 fastest, 2 per-critical (ignored when unicritical)
uniform int uUnicritical;
uniform int uIndex;
out vec4 o;
void main() {{
    gSkip = masked_out();
    gIterCap = gSkip ? 1 : uMaxIter;
    C a = pixel_coord();     // the PIXEL is the parameter
{chr(10).join(coeffs)}
{_moving_call(moving)}
{"    if (uStrategy != 2 && gMovNear) gMov1 = gMov0;" if moving else ""}
    set_escape_from_coeffs();
    R outv = R(0), v;
    R errAcc = R(0);           // the bound over the orbits the value came from
    bool pxEsc = false, e, cert = true;
    if (uUnicritical != 0) {{
        outv = escape_orbit(uSeedAt(0), e, gLast);
        errAcc = gErr;
        pxEsc = e;
        cert = !e && converged_cycle(gLast);
    }} else if (uStrategy == 0) {{             // Slowest: escaped iff EVERY orbit escaped
        R worst = R(-3.0e38);
        pxEsc = true;
{slowest}
        outv = pxEsc ? worst : R(0);
    }} else if (uStrategy == 1) {{             // Fastest: escaped iff ANY orbit escaped
        R best = R(3.0e38);
{fastest}
        outv = pxEsc ? best : R(0);
    }} else {{                                 // PerCritical
{pick}
        outv = escape_orbit(s, e, gLast);
        errAcc = gErr;
        pxEsc = e;
        cert = !e && converged_cycle(gLast);
    }}
    if (!gSeedSure) {{ errAcc = R(1e30); cert = false; }}
    gErr = errAcc;
    vec4 p = pack_out(outv, pxEsc ? 1.0 : 0.0);
    o = vec4(p.xyz, !pxEsc && cert ? 1.0 : 0.0);   // A: certified bounded
}}
""")


# ---- step 4a: critical points that move with a, in closed form ---------------------
# A certified polynomial of degree 2 (f' linear in z) or 3 (f' quadratic)
# whose critical points depend on the pixel's a: solved per pixel instead
# of passed as uniforms. MOVING_LINEAR: the one root of f'. MOVING_QUADRATIC:
# the two roots of f' = al z^2 + be z + ga (stable quadratic formula), in
# cdx's LABEL order (RationalMap::critical_point_labels): label 0 is the
# root (-be + w) / (2 al) with w the square root of the discriminant
# D(a) = be^2 - 4 al ga CONTINUED along the segment a* -> a. D is a
# polynomial in a with roots c_j (the collisions, uniforms, with
# multiplicity), so its argument changes along that segment by exactly
# sum_j arg((a - c_j) / (a* - c_j)), each term in (-pi, pi] -- the jump is
# on the ray from c_j pointing away from a*, the cut app/label_cuts.py
# draws. That sum need only be good to a fraction of pi/2: it picks which of
# +-sqrt(D) (computed in R) is the continued one. The branch side itself
# comes from the sign of Im((a - c_j) conj(a* - c_j)), computed in R.


def _moving_core(nz: int, na: int, fp64: bool, moving: int, ncoll: int,
                 names: tuple = ()) -> str:
    """moving_critical(a) -- sets gMov0, gMov1 (label order), gMovNear (the
    two within distinct_critical_points' 1e-4), gSeedRel (their float32
    error bound, relative, which orbit_log_error starts from) and gSeedSure
    (float32: both seeds known to SEED_SURE, and the pixel more than 3 px
    from every label cut) -- and, for each of `names`, the accessor
    `<name>At(i)` the kernel reads its critical points through
    ("pick:uSeed", Targets: uSeedAt reads label uSeedIdx)."""
    if moving == MOVING_NONE:
        return "bool gSeedSure = true;\n"
    decl_s, acc_s = _uniform_complex_array("uAStar", 1, fp64)
    decl_c, acc_c = _uniform_complex_array("uColl", ncoll, fp64) if ncoll else ("", "")
    # |coefficient| majorants at |a|: sum_j |c_kj| |a|^j, for the rounding of gc_k
    maj = []
    for k in (1, 2, 3)[: nz - 1]:
        maj.append(f"    R gm{k} = R(0);")
        for j in range(na - 1, -1, -1):
            maj.append(f"    gm{k} = gm{k} * aa + cabs(uInAAt({k * na + j}));")
    seed_k = 2 * na + 10
    if moving == MOVING_LINEAR:
        solve = f"""    C be = R(2) * gc2, ga = gc1;
    gMov0 = cdiv(-ga, be);
    gMov1 = gMov0;
    gMovNear = true;
    R ar = cabs(gMov0);
    C q = cmul(be, gMov0) + ga;
    R size = (R(2) * gm2 * ar + gm1) * R({seed_k}) * R(UROUND);
    R dq = cabs(be);
    gSeedRel = dq > R(0) ? (cabs(q) + size) / dq / max(ar, R(1)) : R(1e30);"""
    else:
        angle = "\n".join(f"""    {{
        C c = uCollAt({j});
        C dd = uAStarAt(0) - c;
        C w = cmul(a - c, C(dd.x, -dd.y));        // (a - c) conj(a* - c)
        th += atan(float(w.y), float(w.x));
#ifndef FP64
        R dl = cabs(dd);
        if (dl > R(0)) {{                       // distance to the cut ray c - s (a* - c), s >= 0
            C v = -w / dl;                        // along the ray: v.x >= 0
            R dist = v.x >= R(0) ? abs(v.y) : cabs(a - c);
            if (dist < R(3) * PIXSIZE()) gSeedSure = false;
        }}
#endif
    }}""" for j in range(ncoll))
        solve = f"""    C al = R(3) * gc3, be = R(2) * gc2, ga = gc1;
    C D = cmul(be, be) - R(4) * cmul(al, ga);
    C sq = csqrt(D);
    float th = uArgStar;
{angle}
    R sm = max(abs(sq.x), abs(sq.y));
    vec2 sn = sm > R(0) ? vec2(sq / sm) : vec2(1.0, 0.0);
    float dotv = sn.x * cos(0.5 * th) + sn.y * sin(0.5 * th);
    C w = (dotv >= 0.0 ? R(uMovSign) : -R(uMovSign)) * sq;
    if (be.x * w.x + be.y * w.y <= R(0)) {{   // -be + w without cancellation
        C s = w - be;
        gMov0 = cdiv(s, R(2) * al);
        gMov1 = cdiv(R(2) * ga, s);
    }} else {{
        C s = -be - w;
        gMov1 = cdiv(s, R(2) * al);
        gMov0 = cdiv(R(2) * ga, s);
    }}
    R m0 = cabs(gMov0), m1 = cabs(gMov1);
    gMovNear = cabs(gMov0 - gMov1) < R(1e-4) * max(R(1), max(m0, m1));
    // Newton inclusion: a root of the quadratic lies within 2 |q(r)| / |q'(r)|
    // of r; q(r) also carries its own and the coefficients' rounding
    gSeedRel = max(seed_rel(gMov0, al, be, ga, gm3, gm2, gm1),
                   seed_rel(gMov1, al, be, ga, gm3, gm2, gm1));"""
    acc = []
    for name in names:
        if name == "pick:uSeed":
            acc.append("uniform int uSeedIdx;\nC uSeedAt(int i) { return uSeedIdx == 0 ? gMov0 : gMov1; }")
        else:
            acc.append(f"C {name}At(int i) {{ return i == 0 ? gMov0 : gMov1; }}")
    return f"""
// ---- critical points that move with a (step 4a, see glsl._moving_core) ----
{decl_s}
{acc_s}
{decl_c}
{acc_c}
uniform float uArgStar;    // arg D(a*)
uniform float uMovSign;    // +-1: which sign of the continued sqrt(D) is label 0 at a*
C gMov0, gMov1;            // the critical points at this pixel, label order
bool gMovNear = false;
bool gSeedSure = true;
R seed_rel(C r, C al, C be, C ga, R m3, R m2, R m1) {{
    R ar = cabs(r);
    if (!(ar <= HUGE)) return R(1e30);
    C q = cmul(cmul(al, r) + be, r) + ga;
    C dq = R(2) * cmul(al, r) + be;
    R size = (R(3) * m3 * ar * ar + R(2) * m2 * ar + m1) * R({seed_k}) * R(UROUND);
    R dqa = cabs(dq);
    if (!(dqa > R(0))) return R(1e30);
    return R(2) * (cabs(q) + size) / dqa / max(ar, R(1));
}}
void moving_critical(C a) {{
    R aa = cabs(a);
{chr(10).join(maj)}
{solve}
#ifdef FP64
    gSeedRel = R(0);
    gSeedSure = true;
#else
    if (!(gSeedRel <= R({SEED_SURE}))) gSeedSure = false;
#endif
}}
{chr(10).join(acc)}
"""


def _moving_call(moving: int) -> str:
    return "    moving_critical(a);" if moving else ""


def _coeffs_in_a(nz: int, na: int) -> str:
    """gc_k = PolyCoeffsInA::eval at the pixel's a (Horner in a)."""
    out = []
    for k in range(nz):
        out.append(f"    gc{k} = C(R(0), R(0));")
        for j in range(na - 1, -1, -1):
            out.append(f"    gc{k} = cmul(gc{k}, a) + uInAAt({k * na + j});")
    return "\n".join(out)


def greens_julia_source(fp64: bool, nz: int) -> str:
    """Dynamical-plane Green's, certified polynomial (render_greens_polynomial).
    Output (numerator hi, escaped, numerator lo, n): G = num / d^n on the host."""
    decl, acc = _uniform_complex_array("uCoef", nz, fp64)
    dr2, er2 = _uniform_real("uR2", fp64)
    doff, eoff = _uniform_real("uOffsetU", fp64)
    dll, ell = _uniform_real("uLogLeadU", fp64)
    load = "\n".join(f"    gc{k} = uCoefAt({k});" for k in range(nz))
    return (_header(fp64) + _COMPLEX_LIB + _view_block(fp64) + f"""
{decl}
{acc}
""" + _escape_core(nz, fp64) + f"""
{dr2}
{doff}
{dll}
out vec4 o;
void main() {{
    gSkip = masked_out();
    gIterCap = gSkip ? 1 : uMaxIter;
{load}
    gR2 = {er2}; gOffset = {eoff}; gLogLead = {ell};
    R num; int n;
    bool esc = greens_orbit(pixel_coord(), num, n);
    vec4 p = pack_out(num, esc ? 1.0 : 0.0);
    o = vec4(p.x, p.y, p.z, esc ? float(n) : (converged_cycle(gLast) ? -1.0 : 0.0));
}}
""")


def greens_parameter_source(fp64: bool, nz: int, na: int, moving: int = MOVING_NONE) -> str:
    """Parameter-plane Green's, certified polynomial (render_parameter_greens_
    polynomial): one critical orbit, uSeed[0] (or the one moving critical
    point of a quadratic). Output as greens_julia_source."""
    decl_a, acc_a = _uniform_complex_array("uInA", nz * na, fp64)
    decl_s, acc_s = _uniform_complex_array("uSeed", 1, fp64) if not moving else ("", "")
    return (_header(fp64) + _COMPLEX_LIB + _view_block(fp64) + f"""
{decl_a}
{acc_a}
{decl_s}
{acc_s}
""" + _escape_core(nz, fp64, na) + _moving_core(nz, na, fp64, moving, 0, ("uSeed",)) + f"""
out vec4 o;
void main() {{
    gSkip = masked_out();
    gIterCap = gSkip ? 1 : uMaxIter;
    C a = pixel_coord();
{_coeffs_in_a(nz, na)}
{_moving_call(moving)}
    set_escape_from_coeffs();
    R num; int n;
    bool esc = greens_orbit(uSeedAt(0), num, n);
    if (!gSeedSure) gErr = R(1e30);
    vec4 p = pack_out(num, esc ? 1.0 : 0.0);
    o = vec4(p.x, p.y, p.z, esc ? float(n) : (gSeedSure && converged_cycle(gLast) ? -1.0 : 0.0));
}}
""")


def lyapunov_exponent_source(fp64: bool, nz: int, na: int, ncrit: int, moving: int = MOVING_NONE,
                             ncoll: int = 0) -> str:
    """L(a) for a polynomial, exactly (cdx polynomial_lyapunov_exponent):
    log d + sum over the finite critical points (with multiplicity, constant
    in a: uniforms) of G(c_j), each orbit followed until |z| > 1e20 or for
    n_needed steps. Output (L hi, 1, L lo, dwell): dwell -1 when every
    orbit is certified bounded (L is then exactly log d, passed in as
    uLogD), else the latest step an orbit left at, or 1e9 when one stayed
    bounded without a certificate."""
    ncrit = max(1, ncrit)
    decl_a, acc_a = _uniform_complex_array("uInA", nz * na, fp64)
    decl_c, acc_c = _uniform_complex_array("uCrit", ncrit, fp64) if not moving else ("", "")
    dlogd, elogd = _uniform_real("uLogD", fp64)
    far2 = "1e40lf" if fp64 else "1e30"
    crit = "\n".join(f"""    {{
        C z = uCritAt({j});
        C prev = z;
        bool left = false;
        for (int n = 1; n <= steps; ++n) {{
            z = fz(z);
            R m2 = norm2(z);
            if (!(m2 <= HUGE)) {{
                // overflowed (float32: |z|^2 past 3e38 before it passed the far
                // radius): log|z_n| from the previous iterate, as cdx
                // escape_log_mod
                R lz = R(d) * cabs_rlog(prev) + rlog(lead);
                sum += (lz + off) / dpow(dd, n);
#ifndef FP64
                R lgo;
                err += n <= {FIXUP_DWELL} ? orbit_log_error(uCritAt({j}), n, lgo) / dpow(dd, n) : R(1e30);
#endif
                left = true;
                dwell = max(dwell, float(n));
                break;
            }}
            if (m2 > R({far2})) {{
                R gj = (R(0.5) * rlog(m2) + off) / dpow(dd, n);
                sum += gj;
#ifndef FP64
                R lgo;
                err += n <= {FIXUP_DWELL} ? orbit_log_error(uCritAt({j}), n, lgo) / dpow(dd, n) : R(1e30);
#endif
                left = true;
                dwell = max(dwell, float(n));
                break;
            }}
            prev = z;
        }}
        if (left) certified = false;
        else if (!converged_cycle(z)) {{ certified = false; dwell = 1e9; }}
    }}""" for j in range(ncrit))
    return (_header(fp64) + _COMPLEX_LIB + _view_block(fp64) + f"""
{decl_a}
{acc_a}
{decl_c}
{acc_c}
{dlogd}
""" + _escape_core(nz, fp64, na) + _moving_core(nz, na, fp64, moving, ncoll, ("uCrit",)) + f"""
uniform int uNCrit;
uniform int uDegPlan;      // the plan's degree: L = log d exactly needs uLogD
R dpow(R x, int n) {{ R r = R(1); for (int i = 0; i < n; ++i) r *= x; return r; }}
out vec4 o;
void main() {{
    gSkip = masked_out();
    gIterCap = gSkip ? 1 : uMaxIter;
    C a = pixel_coord();
{_coeffs_in_a(nz, na)}
{_moving_call(moving)}
    // polynomial_lyapunov_exponent: trimmed degree, offset, certified rho
    // (polynomial_escape_radius: no user floor)
    int d; R lead;
    R rho = escape_radius(R(0), d, lead);
    if (d < 2) {{ o = vec4(0.0, 0.0, 0.0, 0.0); return; }}
    R off = rlog(lead) / R(d - 1);
    R dd = R(d);
    R logd = d == uDegPlan ? {elogd} : rlog(dd);
    R Cc = rlog(max(R(1), rho)) + abs(off);
    int nNeeded = int(ceil(float(rlog((R(46.1) + Cc) / R(1e-17)) / rlog(dd)))) + 1;
    int steps = min(gIterCap, nNeeded);
    R sum = R(0);
    bool certified = true;     // every critical orbit bounded AND on an attracting cycle
    float dwell = 0.0;         // the latest step a critical orbit left; 1e9: one stayed, uncertified
    R err = R(0);              // float32: the bound on L's error (orbit_log_error)
{crit}
    R L = logd + sum;
    if (!gSeedSure) {{ certified = false; dwell = 1e9; err = R(1e30); }}
    gErr = err + R(8) * R(UROUND) * abs(L);
    vec4 p = pack_out(L, 1.0);
    o = vec4(p.x, p.y, p.z, certified ? -1.0 : dwell);
}}
""")


# ---- the orbit tracker (prompt C, step 2: Lyapunov chi and Targets) -------------------
LYAP_COMBINE = {"max": 0, "min": 1, "per_critical": 2}
LYAP_METRIC = {"spherical": 0, "euclidean": 1}

def _tracker_core(nz: int, fp64: bool) -> str:
    """cdx critical_orbits.cpp's track_critical_orbit for a certified
    polynomial (infinity is |z|^2 > gR2), and lyapunov.cpp's finite-time
    lyapunov_orbit on both sphere charts -- scalar code only (no arrays: see
    _escape_core). Needs _escape_core first (fz, gR2, gIterCap, cabs).

    PRECISION. float64 uses cdx's own thresholds, so a float64 pass gives
    cdx's labels (Auto's GPU float64 fix-up). float32 cannot reach them
    (Newton to 1e-14, a landed cycle to 1e-8), so its thresholds are looser
    and it also says how SURE it is (tSure, tErr): a pixel Auto keeps from
    the float32 pass must be robustly inside every decision -- clearly
    attracting, clearly near its cycle, its minimal period clearly
    separated, its multiplier's error bound small -- else the float64 fix-up
    recomputes it (app/gpu/routing.py)."""
    D = nz - 1
    d1 = ([f"    C acc = R({D}) * gc{D};"] if D >= 1 else ["    C acc = C(R(0), R(0));"])
    d1 += [f"    acc = cmul(acc, z) + R({k}) * gc{k};" for k in range(D - 1, 0, -1)]
    d2 = ([f"    C acc = R({D * (D - 1)}) * gc{D};"] if D >= 2 else ["    C acc = C(R(0), R(0));"])
    d2 += [f"    acc = cmul(acc, z) + R({k * (k - 1)}) * gc{k};" for k in range(D - 1, 1, -1)]
    # Reciprocal chart: rN(x) = sum_k gc_(d-k) x^k for the TRIMMED degree d
    # (lyapunov.cpp SphereFraction::assign), by Horner from gc0 upward.
    rn = [f"    C v = gc0, dv = C(R(0), R(0));"]
    for k in range(1, nz):
        rn.append(f"    if ({k} <= d) {{ dv = cmul(dv, x) + v; v = cmul(v, x) + gc{k}; }}")
    pn = [f"    C v = gc{D}, dv = C(R(0), R(0));"]
    for k in range(D - 1, -1, -1):
        pn.append(f"    if ({k} < d) {{ dv = cmul(dv, x) + v; v = cmul(v, x) + gc{k}; }}")
    trim = ["    int d = -1;"] + [f"    if (d < 0 && gc{k} != C(R(0), R(0))) d = {k};" for k in range(nz - 1, -1, -1)]
    if fp64:
        consts = """#define T_NEWTON_TOL 1e-14lf
#define T_LANDED 1e-8lf
#define T_MINPER 1e-7lf
#define T_PARABOLIC 1e-12lf"""
    else:
        consts = """#define T_NEWTON_TOL 2e-7
#define T_LANDED 1e-4
#define T_MINPER 1e-4
#define T_PARABOLIC 1e-6"""
    return f"""
{consts}
#define T_CLOSURE 1e-4             // CriticalOrbitOptions::closure_eps
#define T_MARGIN 1e-6              // attracting_margin
#define T_NEAR_CYCLE 1e-2          // kNearCycle
#define T_MAX_REF_AGE 128          // kMaxRefAge
#define T_SUPER 1e-12              // kSuperattractingMultiplier
#define LOG_CLAMP -690.7755278982137   // kLyapunovLogClamp

C fdz(C z) {{
{chr(10).join(d1)}
    return acc;
}}
C fd2z(C z) {{
{chr(10).join(d2)}
    return acc;
}}
bool finite_c(C z) {{ return abs(z.x) <= HUGE && abs(z.y) <= HUGE; }}
// cdx chordal (critical_orbits.cpp): 2|z - w| / sqrt((1+|z|^2)(1+|w|^2))
R tchordal(C a, C b) {{
    return R(2) * cabs(a - b) / sqrt((R(1) + norm2(a)) * (R(1) + norm2(b)));
}}

// The tracker's answer (track): tKind 0 undetermined, 1 infinity, 2 a cycle;
// its period, multiplier, one refined cycle point, and the step it was
// decided at. float32 only: tSure and tErr (the bound on log|lambda| / period).
int tKind, tPeriod, tSteps;
C tLam, tX, tZn;
R tM2e;
bool tSure;
R tErr;
R tSep;      // float32: the closest a REJECTED divisor of the period came (minimal period)

// cdx try_cycle: Newton on f^q(x) - x from the candidate z_ref, minimal
// period, multiplier, attracting, near the orbit. true: tKind = 2.
bool try_cycle(C ref, int p, C zn) {{
    // 1. minimal divisor q of p with f^q(ref) within the closure distance
    int q = p;
    C w = ref;
    for (int j = 1; j < p && j < 4096; ++j) {{
        w = fz(w);
        if (!finite_c(w)) return false;
        if (p % j == 0 && tchordal(w, ref) < R(T_CLOSURE)) {{ q = j; break; }}
    }}
    // 2. Newton on g(x) = f^q(x) - x
    C x = ref;
    bool converged = false;
    for (int k = 0; k < 30; ++k) {{
        C y = x, Dq = C(R(1), R(0));
        for (int i = 0; i < q && i < 4096; ++i) {{ Dq = cmul(Dq, fdz(y)); y = fz(y); }}
        if (!finite_c(y) || !finite_c(Dq)) return false;
        C gp = Dq - C(R(1), R(0));
        if (cabs(gp) < R(T_PARABOLIC)) return false;   // parabolic
        C dx = cdiv(y - x, gp);
        x -= dx;
        if (!finite_c(x)) return false;
        if (cabs(dx) <= R(T_NEWTON_TOL) * max(R(1), cabs(x))) {{ converged = true; break; }}
    }}
    // 3. landed on a periodic point; its minimal period
    C y = x;
    for (int i = 0; i < q && i < 4096; ++i) {{ y = fz(y); if (!finite_c(y)) return false; }}
    R landed = tchordal(y, x);
    if (landed > R(T_LANDED)) return false;
    int qm = q;
    tSep = R(1e30);
    for (int dd = 1; dd < q && dd < 4096; ++dd) {{
        if (q % dd != 0) continue;
        bool repeats = true;
        R worst = R(0);
        C a = x, b = x;
        for (int i = 1; i < q && i < 4096; ++i) {{
            a = fz(a);
            b = (i % dd == 0) ? x : fz(b);
            if (i >= dd) {{
                R c = tchordal(a, b);
                worst = max(worst, c);
                if (c >= R(T_MINPER)) {{ repeats = false; break; }}
            }}
        }}
        if (repeats) {{ qm = dd; break; }}
        tSep = min(tSep, worst);
    }}
    // 4. attracting?
    C lam = C(R(1), R(0));
    C c = x;
    R dmin = R(1e30);
    for (int i = 0; i < qm && i < 4096; ++i) {{
        lam = cmul(lam, fdz(c));
        dmin = min(dmin, tchordal(zn, c));
        c = fz(c);
    }}
    R al = cabs(lam);
    if (!finite_c(lam) || !(al < R(1) - R(T_MARGIN))) return false;
    // 5. the orbit is near the cycle it found
    if (!(dmin < R(T_NEAR_CYCLE))) return false;
    tKind = 2; tPeriod = qm; tLam = lam; tX = x;
#ifndef FP64
    // The float32 bound on log|lambda| / qm, first order. P_i = |(f^i)'(x)|
    // along the cycle. Evaluating f^qm(x) in float32 errs by
    // E = K u sum_i max(|c_(i+1)|, 1) |lambda| / P_(i+1) (each step's
    // rounding carried by the rest of the cycle's derivative); Newton's
    // fixed point then errs by dx = E / |1 - lambda|, each cycle point by
    // P_i dx plus its own rounding, and lambda by sum_i |f''/f'|(c_i) dc_i
    // relative. (An earlier bound without E underestimated a period-17
    // cycle of z^3 + a tenfold: measured.)
    R u = R(UROUND), K = R(4 * {nz} + 8);
    R P = R(1), E = R(0);
    c = x;
    for (int i = 0; i < qm && i < 4096; ++i) {{
        P *= cabs(fdz(c));
        c = fz(c);
        E += max(cabs(c), R(1)) * al / max(P, R(1e-30));
    }}
    E *= K * u;
    R dx = E / max(cabs(C(R(1), R(0)) - lam), R(1e-30));
    R rel = K * u * R(qm);
    P = R(1);
    c = x;
    for (int i = 0; i < qm && i < 4096; ++i) {{
        C dz = fdz(c);
        rel += cabs(fd2z(c)) / max(cabs(dz), R(1e-30)) * (P * dx + K * u * max(cabs(c), R(1)));
        P *= cabs(dz);
        c = fz(c);
    }}
    tErr = rel / R(qm);
    tSure = converged && al < R(0.999) && dmin < R(2e-3) && landed < R(1e-5)
            && (tSep > R(1e-2));
#endif
    return true;
}}

// cdx track_critical_orbit (polynomial): budget gIterCap, smooth value not needed here.
void track(C z) {{
    tKind = 0; tPeriod = 0; tSteps = 0; tLam = C(R(1), R(0)); tX = z;
    tSure = false; tErr = R(1e30); tSep = R(1e30);
    R eps2 = R(T_CLOSURE) * R(T_CLOSURE);
    R nearInf = R(4) / (R(1e-3) * R(1e-3));
    C ref = z;
    int nref = 0, nextReset = 1;
    bool tried = false;
    for (int n = 1; n <= gIterCap; ++n) {{
        z = fz(z);
        R m2 = norm2(z);
        if (!(m2 == m2) || !(m2 <= HUGE)) {{
            if (m2 > HUGE) {{       // past range: at the fixed infinity
                tKind = 1; tPeriod = 1; tLam = C(R(0), R(0)); tSteps = n; tM2e = m2;
                tSure = n <= {FIXUP_DWELL}; tErr = R(0);
                return;
            }}
            tSteps = n; return;     // NaN: undetermined
        }}
        if (m2 > gR2) {{            // a certified polynomial: escaped
            tKind = 1; tPeriod = 1; tLam = C(R(0), R(0)); tSteps = n; tM2e = m2;
            tSure = n <= {FIXUP_DWELL}; tErr = R(0);
            return;
        }}
        if (!tried && m2 < nearInf && norm2(ref) < nearInf) {{
            R dc = tchordal(z, ref);
            if (dc * dc < eps2) {{
                if (try_cycle(ref, n - nref, z)) {{ tSteps = n; tZn = z; return; }}
                tKind = 0;
                tried = true;
            }}
        }}
        if (n == nextReset) {{
            ref = z; nref = n;
            nextReset = n < T_MAX_REF_AGE ? 2 * n : n + T_MAX_REF_AGE;
            tried = false;
        }}
    }}
    tSteps = gIterCap;
}}

// ---- lyapunov.cpp: sphere_step / lyapunov_orbit for f = N / 1 ----------------------
#ifdef FP64
R rlog1p(R x) {{
    if (abs(x) < R(1e-4)) return x - x * x / R(2) + x * x * x / R(3) - x * x * x * x / R(4);
    return rlog(R(1) + x);
}}
#else
R rlog1p(R x) {{ return abs(x) < R(1e-4) ? x - x * x / R(2) : log(R(1) + x); }}
#endif
int trimmed_degree() {{
{chr(10).join(trim)}
    return d;
}}
// One step from the chart point (x, recip); returns false at a pole /
// infinity under the Euclidean metric (escaped). t: the log term.
bool sphere_step(inout C x, inout bool recip, int d, int metric, out R t) {{
    C Nv, Np, Dv, Dp;
    if (!recip) {{
{chr(10).join("        " + l.strip() for l in pn)}
        Nv = v; Np = dv;
        Dv = C(R(1), R(0)); Dp = C(R(0), R(0));
    }} else {{
{chr(10).join("        " + l.strip() for l in rn)}
        Nv = v; Np = dv;
        // rD(x) = x^d
        C p = C(R(1), R(0)), pd = C(R(0), R(0));
        for (int k = 0; k < d && k < 4096; ++k) {{ pd = cmul(pd, x) + p; p = cmul(p, x); }}
        Dv = p; Dp = pd;
    }}
    R n2 = norm2(Nv), d2 = norm2(Dv);
    C W = cmul(Np, Dv) - cmul(Nv, Dp);
    R w2 = norm2(W);
    R x2 = norm2(x);
    bool ok = true;
    if (metric == 0) {{
        t = R(0.5) * rlog(w2) + rlog1p(x2) - rlog(n2 + d2);
    }} else if (d2 == R(0) || (recip && x2 == R(0))) {{
        t = R(HUGE);
        ok = false;
    }} else {{
        t = R(0.5) * rlog(w2) - rlog(d2) + (recip ? rlog(x2) : R(0));
    }}
    if (n2 <= d2) {{
        x = C(Nv.x * Dv.x + Nv.y * Dv.y, Nv.y * Dv.x - Nv.x * Dv.y) / d2;
        recip = false;
    }} else {{
        x = C(Dv.x * Nv.x + Dv.y * Nv.y, Dv.y * Nv.x - Dv.x * Nv.y) / n2;
        recip = true;
    }}
    return ok;
}}
// lyapunov_orbit: chi over n steps after burn_in. kind: 0 finite, 2
// superattracting, 3 undefined (NaN).
R lyapunov_orbit(C z0, int burn, int n, int metric, out int kind) {{
    kind = 0;
    int d = trimmed_degree();
    if (d < 1) {{ kind = 3; return R(0); }}
    if (burn < 0) burn = 0;
    if (n <= burn) n = burn + 1;
    C x; bool recip;
    R r2 = norm2(z0);
    if (r2 <= R(1)) {{ x = z0; recip = false; }}
    else {{ x = C(z0.x, -z0.y) / r2; recip = true; }}
    R sum = R(0), pre = R(0);
    int terms = 0, preTerms = 0;
    bool escaped = false, superA = false;
    for (int k = 0; k < n && k < 1000000; ++k) {{
        if (!finite_c(x)) {{ kind = 3; return R(0); }}
        R t;
        if (!sphere_step(x, recip, d, metric, t)) {{ escaped = true; break; }}
        if (!(t == t)) {{ kind = 3; return R(0); }}
        bool clamped = t < R(LOG_CLAMP);
        if (clamped) t = R(LOG_CLAMP);
        if (k >= burn) {{
            if (clamped) superA = true;
            sum += t; ++terms;
        }} else if (!clamped) {{
            pre += t; ++preTerms;
        }}
    }}
    if (superA) {{ kind = 2; return R(0); }}
    if (terms == 0 && escaped) {{ sum = pre; terms = preTerms; }}
    if (terms == 0) {{ kind = 3; return R(0); }}
    return sum / R(terms);
}}

// cdx pixel_lyapunov. kind 0 finite-time, 1 exact (cycle), 2 superattracting,
// 3 undefined; gErr (float32) the bound on chi, gSure whether float32 may keep it.
uniform int uBurn;
uniform int uN;
uniform int uMetric;      // 0 spherical, 1 euclidean
uniform int uExact;
bool gSure;
R pixel_lyapunov(C z0, out int kind, out int period) {{
    period = 0;
    gSure = false;
    gErr = R(1e30);
    if (uExact != 0) {{
        track(z0);
        bool usable = tKind != 0 && tPeriod > 0 && !(tKind == 1 && uMetric == 1);
        if (usable) {{
            R lam = cabs(tLam);
            period = tPeriod;
            if (lam <= R(T_SUPER)) {{
                kind = 2;
#ifndef FP64
                // float32 cannot resolve |lambda| near 1e-12: only infinity's
                // exact 0 is sure
                gSure = tSure && tKind == 1;
                gErr = R(0);
#endif
                return R(0);
            }}
            if (lam < R(1)) {{
                kind = 1;
#ifndef FP64
                gSure = tSure && lam > R(1e-6);
                gErr = tErr;
#endif
                return rlog(lam) / R(tPeriod);
            }}
            period = 0;
        }}
    }}
    R v = lyapunov_orbit(z0, uBurn, uN, uMetric, kind);   // finite time: never sure in float32
    return v;
}}
"""


def lyapunov_julia_source(fp64: bool, nz: int) -> str:
    """Dynamical-plane Lyapunov chi (cdx render_julia_lyapunov, polynomial).
    Output (chi hi, kind + 8 period, B, +-(critical + 2)): A's sign is
    float32's "sure"."""
    decl, acc = _uniform_complex_array("uCoef", nz, fp64)
    dr2, er2 = _uniform_real("uR2", fp64)
    load = "\n".join(f"    gc{k} = uCoefAt({k});" for k in range(nz))
    return (_header(fp64) + _COMPLEX_LIB + _view_block(fp64) + f"""
{decl}
{acc}
""" + _escape_core(nz, fp64) + _tracker_core(nz, fp64) + f"""
{dr2}
out vec4 o;
void main() {{
    gSkip = masked_out();
    gIterCap = gSkip ? 1 : uMaxIter;
{load}
    gR2 = {er2};
    int kind, period;
    R chi = pixel_lyapunov(pixel_coord(), kind, period);
    vec4 p = pack_out(chi, float(kind + 8 * period));
    o = vec4(p.xyz, gSure ? 1.0 : -1.0);
}}
""")


def lyapunov_parameter_source(fp64: bool, nz: int, na: int, nlab: int, moving: int = MOVING_NONE,
                              ncoll: int = 0) -> str:
    """Parameter-plane Lyapunov chi (render_parameter_lyapunov) over `nlab`
    constant critical labels (uniforms, cdx's critical_point_labels order):
    max / min / per-critical, chosen exactly as cdx does (Max: NaN and -inf
    lowest; Min: NaN never wins, -inf below everything; the first wins a
    tie). Output as lyapunov_julia_source, A = +-(k + 2). float32 is sure
    only if every orbit's decision was, and no other label came within the
    error bounds of the winner (a near tie could pick another critical
    point)."""
    nlab = max(1, nlab)
    decl_a, acc_a = _uniform_complex_array("uInA", nz * na, fp64)
    decl_l, acc_l = _uniform_complex_array("uLab", nlab, fp64) if not moving else ("", "")
    evals = []
    for k in range(nlab):
        evals.append(f"""    R v{k} = R(0); int kd{k} = 3, pe{k} = 0; bool su{k} = true; R er{k} = R(0);
    if (uCombine != 2 || uIndex == {k}) {{
        v{k} = pixel_lyapunov(uLabAt({k}), kd{k}, pe{k}); su{k} = gSure; er{k} = gErr;
    }}""")
    pick = []
    for k in range(nlab):
        pick.append(f"""    if (uCombine == 2 ? uIndex == {k} : true) {{
        R kmax = kd{k} >= 2 ? -HUGE : v{k};
        R kmin = kd{k} == 2 ? -HUGE : v{k};
        bool better = bestK < 0 || (uCombine == 0 ? kmax > bMax
                                   : (bKind == 3 || (kd{k} != 3 && kmin < bMin)));
        if (uCombine == 2) better = true;
        if (better) {{ bestK = {k}; best = v{k}; bKind = kd{k}; bPer = pe{k}; bMax = kmax; bMin = kmin;
                      bErr = er{k}; }}
        allSure = allSure && su{k};
    }}""")
    gaps = []
    for k in range(nlab):
        gaps.append(f"""    if (uCombine != 2 && bestK != {k}) {{
        R other = uCombine == 0 ? (kd{k} >= 2 ? -HUGE : v{k}) : (kd{k} == 2 ? -HUGE : v{k});
        R mine = uCombine == 0 ? bMax : bMin;
        // a near tie could flip in float32; an exact tie at -inf (two sure
        // escapes) cannot: the first wins in both precisions
        bool exactTie = kd{k} == 2 && bKind == 2;
        if (kd{k} != 3 && !exactTie && abs(other - mine) <= R(2) * (er{k} + bErr) + R(1e-6))
            allSure = false;
    }}""")
    return (_header(fp64) + _COMPLEX_LIB + _view_block(fp64) + f"""
{decl_a}
{acc_a}
{decl_l}
{acc_l}
""" + _escape_core(nz, fp64, na) + _moving_core(nz, na, fp64, moving, ncoll, ("uLab",))
            + _tracker_core(nz, fp64) + f"""
uniform int uCombine;     // 0 max, 1 min, 2 per-critical
uniform int uIndex;
out vec4 o;
void main() {{
    gSkip = masked_out();
    gIterCap = gSkip ? 1 : uMaxIter;
    C a = pixel_coord();
{_coeffs_in_a(nz, na)}
{_moving_call(moving)}
    set_escape_from_coeffs();
{chr(10).join(evals)}
    int bestK = -1, bKind = 3, bPer = 0;
    R best = R(0), bMax = -HUGE, bMin = HUGE, bErr = R(0);
    bool allSure = true;
{chr(10).join(pick)}
{chr(10).join(gaps)}
    allSure = allSure && gSeedSure;
    gErr = bErr;
    vec4 p = pack_out(best, float(bKind + 8 * bPer));
    o = vec4(p.xyz, (allSure ? 1.0 : -1.0) * float(bestK + 2));
}}
""")


# ---- Targets (cdx render_julia_targets / render_parameter_targets, polynomials) -------
# A target's structure: (match, kind) with match "converges" | "lands" and
# kind "finite" | "inf" | "nan" (an expression that did not evaluate: never
# matches). Values are uniforms; the structure is part of the source.
TARGET_SEEDS = {"expression": 0, "critical_point": 1, "critical_value": 2}


def _targets_core(nz: int, fp64: bool, rows: tuple) -> str:
    """cdx classify_targets: the tracker's smooth value (try_cycle step 6 /
    to_infinity), first_landings, and the label rule. Needs _tracker_core."""
    nt = max(1, len(rows))
    tdecl = "\n".join(f"uniform vec2 uTgt{j}H;" + ("\nuniform vec2 uTgt{j}M;\nuniform vec2 uTgt{j}L;".format(j=j) if fp64 else "")
                      for j in range(nt))
    tacc = "\n".join((f"C tgt{j}() {{ return C(uTgt{j}H) + C(uTgt{j}M) + C(uTgt{j}L); }}" if fp64
                      else f"C tgt{j}() {{ return uTgt{j}H; }}") for j in range(nt))
    lands = [j for j, (m, k) in enumerate(rows) if m == "lands" and k != "nan"]
    fin_lands = [j for j in lands if rows[j][1] == "finite"]
    inf_lands = [j for j in lands if rows[j][1] == "inf"]
    hit_decl = "\n".join(f"    hit{j} = 0;" for j in lands)
    glob = "int " + ", ".join(f"hit{j}" for j in lands) + ";" if lands else ""
    near_decl = "\n".join(f"    near{j} = R(1e30);" for j in fin_lands)
    nglob = "R " + ", ".join(f"near{j}" for j in fin_lands) + ";" if fin_lands else ""
    tests = "\n".join(f"""        if (hit{j} == 0) {{
            R c{j} = tchordal(z, tgt{j}());
            if (c{j} < uTolT()) {{ hit{j} = n; --remaining; }} else near{j} = min(near{j}, c{j});
        }}""" for j in fin_lands)
    inf_hit = "\n".join(f"        if (hit{j} == 0) {{ hit{j} = n; --remaining; }}" for j in inf_lands)
    # infinity is tested like any point (cdx first_landings: chordal(z, inf)
    # = 2 / sqrt(1 + |z|^2) < tol), the 1e290 overflow only a fallback
    inf_test = "\n".join(f"""        if (hit{j} == 0 && R(2) / sqrt(R(1) + m2) < uTolT()) {{
            hit{j} = n; --remaining;
#ifndef FP64
            if (abs(R(0.5) * log(m2) - R(0.5) * gLogInfT) < R(0.5)) landSure = false;
#endif
        }}""" for j in inf_lands)
    pdone = " && ".join([f"(hit{j} != 0 || (R(4) * norm2(tgt{j}()) < m2 && R(2) * (R(1) + norm2(tgt{j}())) * uTolT() * uTolT() < R(1)))"
                         for j in fin_lands] + [f"hit{j} != 0" for j in inf_lands]) or "true"
    rows_code = []
    for j, (m, k) in enumerate(rows):
        if k == "nan":
            continue
        if m == "lands":
            rows_code.append(f"""    if (hit{j} > 0) {{ hit = true; sm = R(hit{j}); matchOne({j}, sm); }}""")
        else:
            if k == "inf":
                cond = "tKind == 1"
            else:
                cond = f"tKind == 2 && cycle_near(tgt{j}())"
                # infinity is one point: chordal(inf, t) = 2 / sqrt(1 + |t|^2)
                cond = (f"(tKind == 2 && cycle_near(tgt{j}())) || "
                        f"(tKind == 1 && R(2) / sqrt(R(1) + norm2(tgt{j}())) < uTolT())")
            rows_code.append(f"""    if (tKind != 0 && ({cond})) matchOne({j}, tNu);""")
    return f"""
{tdecl}
{tacc}
{glob}
{nglob}
uniform int uDegP;        // the degree of the smooth escape fraction (cdx targets_degree)
R tNu;                    // the tracker's smooth value

// one cycle point within the Targets tolerance of t
bool cycle_near(C t) {{
    C c = tX;
    for (int i = 0; i < tPeriod && i < 4096; ++i) {{
        if (tchordal(c, t) < uTolT()) return true;
        c = fz(c);
    }}
    return false;
}}
R cycle_dist(C z) {{
    R d = R(1e30);
    C c = tX;
    for (int i = 0; i < tPeriod && i < 4096; ++i) {{ d = min(d, tchordal(z, c)); c = fz(c); }}
    return d;
}}
R gLogTolO;   // log(orbit tolerance), computed once in main() (uniform control flow)
R nu_correction(R dm) {{
    if (!(dm > R(0))) return R(-1);
    R tol = uTolO(), c = R(0);
    R al = cabs(tLam);
    R ldm = rlog(dm);
    if (al >= R(T_SUPER)) c = R(tPeriod) * (gLogTolO - ldm) / rlog(al);
    else if (dm < R(1) && tol < R(1)) c = R(tPeriod) * rlog(gLogTolO / ldm) / LN2;
    return (abs(c) < R(1e30)) ? c : R(0);
}}
// try_cycle step 6: the smooth value of a cycle found at step n (z_n = zn),
// at the first retained step m (of the last 129) within the orbit tolerance
R cycle_nu(C c0, int n, C zn) {{
    R d = cycle_dist(zn);
    R nu;
    if (d >= uTolO()) {{
        nu = R(n - 1) + max(R(0), nu_correction(d));
    }} else {{
        int oldest = max(1, n - T_MAX_REF_AGE);
        int m = n;
        C z = c0;
        R dm = d;
        for (int k = 1; k <= n && k < 1000000; ++k) {{
            z = fz(z);
            if (k >= oldest) {{
                R dk = cycle_dist(z);
                if (dk < uTolO()) {{ m = k; dm = dk; break; }}
            }}
        }}
        R c = nu_correction(dm);
        nu = R(m - 1) + (m > oldest ? clamp(c, R(-1), R(0)) : max(c, -R(m)));
    }}
    return abs(nu) < R(1e30) ? nu : R(n - 1);
}}
// to_infinity's smooth value (a certified polynomial)
R infinity_nu(int n, R m2) {{
    R base = R(n - 1);
    if (!(m2 <= HUGE) || uDegP < 2) return base;
    R num = R(0.5) * rlog(m2) + gOffset;
    R den = R(0.5) * rlog(gR2) + gOffset;
    R c = R(0);
    if (num > R(0) && den > R(0)) c = -rlog(num / den) / rlog(R(uDegP));
    return abs(c) < R(1e30) ? base + clamp(c, R(-1), R(0)) : base;
}}

// cdx first_landings (polynomial): hit_j = the first step z_n lands within
// the tolerance of target j -- for infinity, chordal(z_n, inf) =
// 2 / sqrt(1 + |z_n|^2) < tol (|z|^2 > 4e16 at the default 1e-8), or the
// orbit reaching the fixed infinity (|z|^2 >= 1e290), whichever is first.
// float32 overflows before either: past |z| = 1e8 it follows log|z|
// (|z_(n+1)| = |a_d| |z_n|^d to far below rounding), and is sure of the
// step only away from the threshold.
bool landSure;
R gLogInfT;    // log|z|^2 at which an orbit lands on infinity: min(1e290, 4 / tol^2 - 1)
void first_landings(C z) {{
    gLogInfT = min(R(667.7642), rlog(R(4) / (uTolT() * uTolT()) - R(1)));
{hit_decl}
{near_decl}
    landSure = true;
    int remaining = {len(lands)};
    if (remaining == 0) return;
    for (int n = 1; n <= gIterCap; ++n) {{
#ifndef FP64
        // float32: past |z_(n-1)| = 1e8 the next step may overflow, so the
        // steps to |z|^2 >= 1e290 are counted in log space from z_(n-1)
        R pm2 = norm2(z);
        if (pm2 > R(1e16)) {{
            if ({len(inf_lands)} == 0) return;
            R lz = R(0.5) * log(pm2);
            int k = n - 1;
            R prevLz = lz;
            for (int s = 0; s < 64 && R(2) * lz < gLogInfT; ++s) {{ prevLz = lz; lz = R(uDegP) * lz + gLogLead; ++k; }}
            if (R(2) * lz - gLogInfT < R(1) || gLogInfT - R(2) * prevLz < R(1)) landSure = false;
            n = k;
{inf_hit}
            return;
        }}
#endif
        z = fz(z);
        R m2 = norm2(z);
        if (!(m2 == m2)) return;     // NaN: no further landing can be claimed
        if (!(m2 < R(1e290))) {{     // at the fixed infinity
{inf_hit}
            return;
        }}
{tests}
{inf_test}
        if (remaining == 0) return;
        if (m2 > gR2 && m2 >= R(1) && {pdone}) return;
    }}
}}

// cdx classify_targets. Outputs gLabel (-2 undecided, -1 other, else the
// row), gSmooth, gPeriod, gConflict; float32: gSure.
int gLabel, gPeriod2, gMatches;
R gSmooth;
void matchOne(int j, R sm) {{
    if (gMatches++ == 0) {{ gLabel = j; gSmooth = sm; }}
}}
bool gConflict;
void classify(C c0) {{
    gLabel = -2; gSmooth = R(0); gPeriod2 = 0; gMatches = 0;
    track(c0);
    tNu = R(0);
    if (tKind == 1) tNu = infinity_nu(tSteps, tM2e);
    else if (tKind == 2) tNu = cycle_nu(c0, tSteps, tZn);
    first_landings(c0);
    bool hit; R sm;
{chr(10).join(rows_code)}
    gConflict = gMatches >= 2;
    if (tKind != 0) gPeriod2 = tPeriod;
    if (gMatches == 0) {{
        gLabel = tKind != 0 ? -1 : -2;
        gSmooth = tKind != 0 ? tNu : R(0);
    }}
#ifndef FP64
    // float32 keeps only an ESCAPE (no cycle: its smooth value needs
    // distances near the orbit tolerance, past float32) decided at dwell
    // <= {FIXUP_DWELL}, no finite landing within reach of the tolerance, and
    // a sure landing step at infinity; the smooth value's bound as escape time.
    bool farFromFinite = true;
{chr(10).join(f"    if (hit{j} != 0 || near{j} < R(1e-4)) farFromFinite = false;" for j in fin_lands)}
    gSure = tKind == 1 && tSteps <= {FIXUP_DWELL} && farFromFinite && landSure;
    if (gSure && gMatches > 0 && gSmooth != tNu) gErr = R(0);   // an integer landing step
    else if (gSure) {{
        R lg;
        R el = orbit_log_error(c0, tSteps, lg);
        R num = lg + gOffset;
        gErr = num > R(0) ? el / (num * rlog(R(max(uDegP, 2)))) + R(8) * R(UROUND) * max(abs(tNu), R(1))
                          : R(1e30);
    }}
#endif
}}
"""


def _targets_source(fp64: bool, nz: int, na: int, rows: tuple, plane: str, seed_kind: int,
                    moving: int = MOVING_NONE, ncoll: int = 0) -> str:
    dtol, etol = _uniform_real("uTolTU", fp64)
    dto, eto = _uniform_real("uTolOU", fp64)
    common = f"""
{dtol}
R uTolT() {{ return {etol}; }}
{dto}
R uTolO() {{ return {eto}; }}
"""
    if plane == "julia":
        decl, acc = _uniform_complex_array("uCoef", nz, fp64)
        dr2, er2 = _uniform_real("uR2", fp64)
        doff, eoff = _uniform_real("uOffsetU", fp64)
        dll, ell = _uniform_real("uLogLeadU", fp64)
        load = "\n".join(f"    gc{k} = uCoefAt({k});" for k in range(nz))
        head = f"{decl}\n{acc}\n"
        setup = f"""{load}
    gR2 = {er2}; gOffset = {eoff}; gLogLead = {ell};
    C c0 = pixel_coord();"""
        tail_decl = f"{dr2}\n{doff}\n{dll}\n"
        core = _escape_core(nz, fp64) + _moving_core(nz, 1, fp64, MOVING_NONE, 0)
    else:
        decl_a, acc_a = _uniform_complex_array("uInA", nz * na, fp64)
        mv = moving if seed_kind != 0 else MOVING_NONE   # an expression seed needs no critical point
        decl_s, acc_s = _uniform_complex_array("uSeed", 1, fp64) if not mv else ("", "")
        head = f"{decl_a}\n{acc_a}\n{decl_s}\n{acc_s}\n"
        seed = "uSeedAt(0)" if seed_kind != 2 else "fz(uSeedAt(0))"
        setup = f"""    C a = pixel_coord();
{_coeffs_in_a(nz, na)}
{_moving_call(mv)}
    set_escape_from_coeffs();
    C c0 = {seed};"""
        tail_decl = ""
        core = _escape_core(nz, fp64, na) + _moving_core(nz, na, fp64, mv, ncoll, ("pick:uSeed",))
    return (_header(fp64) + _COMPLEX_LIB + _view_block(fp64) + head + core + common
            + _tracker_core(nz, fp64) + _targets_core(nz, fp64, rows) + f"""
{tail_decl}
out vec4 o;
void main() {{
    gSkip = masked_out();
    gIterCap = gSkip ? 1 : uMaxIter;
{setup}
    gSure = false; gErr = R(1e30);
    gLogTolO = rlog(uTolO());
    classify(c0);
    gSure = gSure && gSeedSure;
    vec4 p = pack_out(gSmooth, float(gLabel + 2) + 32.0 * (gConflict ? 1.0 : 0.0) + 64.0 * float(gPeriod2));
    o = vec4(p.xyz, gSure ? 1.0 : -1.0);
}}
""")


def targets_julia_source(fp64: bool, nz: int, rows: tuple) -> str:
    return _targets_source(fp64, nz, 1, rows, "julia", 0)


def targets_parameter_source(fp64: bool, nz: int, na: int, rows: tuple, seed_kind: int,
                             moving: int = MOVING_NONE, ncoll: int = 0) -> str:
    return _targets_source(fp64, nz, na, rows, "parameter", seed_kind, moving, ncoll)


# ---- step 3: Basins (dynamical plane) and Period (parameter plane) --------------------
def basin_source(fp64: bool, nz: int, points: tuple) -> str:
    """cdx render_basin for a certified polynomial: iterate, and stop at the
    first step within the orbit tolerance (chordally) of an attractor point
    -- `points` is the structure, one (is_infinity) per point; their values
    and cycle ids are uniforms. Output (label, steps, B, +-1 sure).
    float32 carries a running forward error bound on the orbit and is sure
    only when the arrival step is clear of the tolerance by more than it,
    on both sides."""
    decl, acc = _uniform_complex_array("uCoef", nz, fp64)
    load = "\n".join(f"    gc{k} = uCoefAt({k});" for k in range(nz))
    npt = max(1, len(points))
    pdecl = "\n".join(f"uniform vec2 uAtt{k}H;" + (f"\nuniform vec2 uAtt{k}M;\nuniform vec2 uAtt{k}L;" if fp64 else "")
                      + f"\nuniform float uAttId{k};" for k in range(npt))
    pacc = "\n".join((f"C att{k}() {{ return C(uAtt{k}H) + C(uAtt{k}M) + C(uAtt{k}L); }}" if fp64
                      else f"C att{k}() {{ return uAtt{k}H; }}") for k in range(npt))
    dtol, etol = _uniform_real("uTolOU", fp64)
    tests, dists = [], []
    for k, is_inf in enumerate(points):
        d = f"R(2) / sqrt(R(1) + norm2(z))" if is_inf else f"tchordal(z, att{k}())"
        # cdx chordal_distance: a NaN / overflowed z is infinity
        if is_inf:
            d = f"(zbad ? R(0) : {d})"
        else:
            d = f"(zbad ? R(2) / sqrt(R(1) + norm2(att{k}())) : {d})"
        tests.append(f"""        R d{k} = {d};
        dmin = min(dmin, d{k});
        if (label == 0.0 && d{k} < tol) label = uAttId{k};""")
    return (_header(fp64) + _COMPLEX_LIB + _view_block(fp64) + f"""
{decl}
{acc}
{pdecl}
{pacc}
""" + _escape_core(nz, fp64) + _tracker_core(nz, fp64) + f"""
{dtol}
out vec4 o;
void main() {{
    gSkip = masked_out();
    gIterCap = gSkip ? 1 : uMaxIter;
{load}
    R tol = {etol};
    C z = pixel_coord();
    float label = 0.0;
    int steps = 0;
    bool sure = true;
#ifndef FP64
    R u = R(UROUND), e = u, dprev = R(1e30);
#endif
    for (int n = 0; n < gIterCap; ++n) {{
#ifndef FP64
        // the error in units of s = max(|z|, 1), overflow-free (f_scaled):
        // eps' = s^D / s' (|f'/s^(D-1)| eps + K u (terms + |f|) / s^D)
        C fs, dfs; R ts, sc;
        f_scaled(z, fs, dfs, ts, sc);
        R fa = cabs(fs);
        R lgs = R({nz - 1}) * log(sc);
        R ratio = (fa > R(0) && log(fa) + lgs >= R(0)) ? R(1) / fa : exp(lgs);
        e = ratio * (cabs(dfs) * e + R(4 * {nz} + 8) * u * (ts + fa));
#endif
        z = fz(z);
        steps = n + 1;
        bool zbad = !(z.x == z.x) || !(z.y == z.y) || !(norm2(z) <= R(1e300));
        R dmin = R(1e30);
{chr(10).join(tests)}
#ifndef FP64
        // chordal error of z_n: |dz| 2 / (1 + |z|^2) = e s 2 / (1 + |z|^2)
        R az = cabs(z), s2 = max(az, R(1));
        R ec = R(2) * e / (az <= R(1) ? R(1) + az * az : az + R(1) / az);
        if (label != 0.0) {{
            sure = !zbad && dmin + ec < tol * R(0.999) && dprev - ec > tol * R(1.001);
            break;
        }}
        if (!(ec < tol)) sure = false;    // past here the float32 orbit is not the float64 one
        dprev = dmin;
#endif
        if (label != 0.0) break;
        if (zbad) break;
    }}
#ifndef FP64
    if (label == 0.0) sure = false;
#endif
    o = vec4(label, float(steps), 0.0, sure ? 1.0 : -1.0);
}}
""")


def period_source(fp64: bool, nz: int, na: int, nlab: int, moving: int = MOVING_NONE,
                  ncoll: int = 0) -> str:
    """cdx render_parameter_period_orbits (FromMap) for a certified
    polynomial over `nlab` constant critical labels: track every label's
    orbit; the selected one's period (0 at infinity), undetermined,
    infinity, and `mixed` (resolved orbits on different attractors, cdx
    same_attractor at 1e-6). Output (period, flags, 0, +-1 sure)."""
    nlab = max(1, nlab)
    decl_a, acc_a = _uniform_complex_array("uInA", nz * na, fp64)
    decl_l, acc_l = _uniform_complex_array("uLab", nlab, fp64) if not moving else ("", "")
    tracks = "\n".join(f"""    track(uLabAt({k}));
    int kd{k} = tKind, pe{k} = tPeriod; C xx{k} = tX; bool su{k} = tSure;""" for k in range(nlab))
    sel = "\n".join(f"    if (uIndex == {k}) {{ sKind = kd{k}; sPer = pe{k}; }}" for k in range(nlab))
    allsure = " && ".join(f"su{k}" for k in range(nlab))
    # mixed: the first resolved orbit against every later resolved one
    mix = []
    for k in range(nlab):
        mix.append(f"""    if (kd{k} != 0) {{
        if (first < 0) {{ first = {k}; fKind = kd{k}; fPer = pe{k}; fX = xx{k}; }}
        else if (!mixed) {{
            bool same = kd{k} == fKind && pe{k} == fPer;
            if (same && kd{k} == 2) {{
                // cdx same_attractor: some point of the FIRST cycle within 1e-6 of this one's
                R dm = R(1e30);
                C c = fX;
                for (int i = 0; i < fPer && i < 4096; ++i) {{ dm = min(dm, tchordal(c, xx{k})); c = fz(c); }}
                same = dm < R(1e-6);
#ifndef FP64
                if (dm > R(1e-9) && dm < R(1e-3)) mixSure = false;
#endif
            }}
            if (!same) mixed = true;
        }}
    }}""")
    return (_header(fp64) + _COMPLEX_LIB + _view_block(fp64) + f"""
{decl_a}
{acc_a}
{decl_l}
{acc_l}
""" + _escape_core(nz, fp64, na) + _moving_core(nz, na, fp64, moving, ncoll, ("uLab",))
            + _tracker_core(nz, fp64) + f"""
uniform int uIndex;
out vec4 o;
void main() {{
    gSkip = masked_out();
    gIterCap = gSkip ? 1 : uMaxIter;
    C a = pixel_coord();
{_coeffs_in_a(nz, na)}
{_moving_call(moving)}
    set_escape_from_coeffs();
{tracks}
    int sKind = 0, sPer = 0;
{sel}
    int first = -1, fKind = 0, fPer = 0;
    C fX = C(R(0), R(0));
    bool mixed = false, mixSure = true;
{chr(10).join(mix)}
    bool inf = sKind == 1;
    bool undetermined = sKind == 0;
    float period = inf ? 0.0 : float(sPer);
    float flags = (undetermined ? 1.0 : 0.0) + (inf ? 2.0 : 0.0) + (mixed ? 4.0 : 0.0);
    bool sure = ({allsure}) && mixSure && gSeedSure;
    o = vec4(period, flags, 0.0, sure ? 1.0 : -1.0);
}}
""")


VERTEX_SOURCE = """#version 330 core
// One full-screen triangle from gl_VertexID: no vertex buffers at all.
void main() {
    vec2 v = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    gl_Position = vec4(v * 2.0 - 1.0, 0.0, 1.0);
}
"""
