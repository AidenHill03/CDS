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
#define FP64 1
"""
    return """#version 330 core
#define R float
#define C vec2
#define HUGE 3.0e38
#define LN2 0.6931471805599453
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
float flog(R x) {
    if (!(x > R(0))) return -1e30;
    float k = 0.0;
    while (x > R(1e30)) { x *= R(1e-30); k += 1.0; }
    while (x < R(1e-30)) { x *= R(1e30); k -= 1.0; }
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
    double k = 0.0lf;
    while (x > 1.8446744073709552e19lf) { x *= 5.421010862427522e-20lf; k += 64.0lf; }
    while (x < 5.421010862427522e-20lf) { x *= 1.8446744073709552e19lf; k -= 64.0lf; }
    while (x > 1.4142135623730951lf) { x *= 0.5lf; k += 1.0lf; }
    while (x < 0.7071067811865476lf) { x *= 2.0lf; k -= 1.0lf; }
    double s = (x - 1.0lf) / (x + 1.0lf);
    double s2 = s * s, t = s, sum = s;
    for (int i = 3; i <= 31; i += 2) { t *= s2; sum += t / double(i); }
    return 2.0lf * sum + k * LN2;
}
#else
float rlog(float x) { return flog(x); }
#endif
// log|z| without overflowing |z|^2, in R
R cabs_rlog(C z) {
    R m = max(abs(z.x), abs(z.y));
    if (!(m > R(0))) return R(-1e30);
    R t = min(abs(z.x), abs(z.y)) / m;
    return rlog(m) + R(0.5) * rlog(R(1) + t * t);
}
// The output: (value, flag, value's low part, 1). A float64 value is split
// hi + lo across two float32 channels so nothing is lost in the read-back.
vec4 pack_out(R v, float flag) {
    float hi = float(v);
    return vec4(hi, flag, float(v - R(hi)), 1.0);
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
// Data coordinate of this fragment's pixel, as cdx::Viewport::coord:
// (center - scale) + pixel_size * index, row 0 at the bottom.
C pixel_coord() {{
    int col = uTileOrigin.x + int(gl_FragCoord.x);
    int row = uTileOrigin.y + int(gl_FragCoord.y);
    return C({el} + {ep} * R(col), {eb} + {ep} * R(row));
}}
"""


def _escape_core(nz: int, fp64: bool) -> str:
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
    pad = "4e-16" if fp64 else "2.4e-7"
    dr, er = _uniform_real("uRUser", fp64)
    dinv, einv = _uniform_real("uInvLogD", fp64)
    gdecl = "C " + ", ".join(f"gc{k}" for k in range(nz)) + ";"
    horner = [f"    C acc = gc{nz - 1};"] + [f"    acc = cmul(acc, z) + gc{k};" for k in range(nz - 2, -1, -1)]
    # trimmed degree: highest k with gc_k != 0
    trim = ["    int d = -1;"] + [f"    if (d < 0 && gc{k} != C(R(0), R(0))) d = {k};" for k in range(nz - 1, -1, -1)]
    mags = [f"    R m{k} = sqrt(norm2(gc{k}));" for k in range(nz)]
    lead = "    R lead = " + "".join(f"d == {k} ? m{k} : " for k in range(nz - 1)) + f"m{nz - 1};"
    sum_ = ["    R sum = R(1);"] + [f"    if ({k} < d) sum += m{k};" for k in range(nz - 1)]

    def horner_g(var: str) -> str:
        lines = ["        R v = lead, dv = R(0);"]
        for k in range(nz - 2, -1, -1):
            lines.append(f"        if ({k} < d) {{ dv = dv * {var} + v; v = v * {var} - m{k}; }}")
        return "\n".join(lines)

    return f"""
uniform int   uMaxIter;
uniform float uDeg;        // d, as cdx: inv_log_d and escape_log_mod
{dinv}
R INVLOGD() {{ return {einv}; }}
{dr}
R RUSER() {{ return {er}; }}

{gdecl}                  // f's coefficients at this pixel's parameter, ascending
R gR2;                     // max(rho, r_user)^2
R gOffset;                 // log|a_d| / (d - 1)
R gLogLead;                // log|a_d|

C fz(C z) {{
{chr(10).join(horner)}
    return acc;
}}

// cdx poly_escape on the coefficients (trailing zeros trimmed), including
// polynomial_escape_radius_abs: the positive root of
// |a_d| r^d - sum_(k<d) |a_k| r^k - r, never below r_user.
void set_escape_from_coeffs() {{
    R ru = RUSER();
    gR2 = ru * ru; gOffset = R(0); gLogLead = R(0);
{chr(10).join(trim)}
    if (d < 2) return;
{chr(10).join(mags)}
{lead}
    if (!(lead > R(0))) return;
    R rr = ru;
    bool done = false;
    if (ru > R(0)) {{
{horner_g("ru")}
        if (v - ru >= R(0)) done = true;          // rho <= r_user
    }}
    if (!done) {{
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
        rr = max(ru, hi * (R(1) + R({pad})));
    }}
    gR2 = rr * rr;
    if (lead != R(1)) {{
        gLogLead = rlog(lead);
        gOffset = gLogLead / R(d - 1);
    }}
}}

// cdx smooth_escape_log
R smooth_log(int n, R log_mod) {{
    R logR = R(0.5) * rlog(gR2);
    if (!(logR > R(0))) logR = LN2;
    R nu = R(n) + R(1) - rlog((log_mod + gOffset) / logR) * INVLOGD();
    return finite_r(nu) ? nu : R(n);
}}

// cdx smooth_escape_far: evaluate nu past |z| = 1e8
R smooth_far(int n, C z, R m2) {{
    for (int k = 0; k < {SMOOTH_EXTRA} && m2 <= R({SMOOTH_FAR2:.0e}); ++k) {{
        C nz = fz(z);
        R nm2 = norm2(nz);
        if (!(nm2 <= HUGE)) break;
        z = nz; m2 = nm2; ++n;
    }}
    return smooth_log(n, R(0.5) * rlog(m2));
}}

// One orbit from z: its smooth escape value, `esc` the escape flag (the
// mask, never inferred from the value -- see cdx render_julia).
R escape_orbit(C z, out bool esc) {{
    esc = false;
    C prev = z;
    for (int n = 0; n < uMaxIter; ++n) {{
        z = fz(z);
        R m2 = norm2(z);
        if (!(m2 <= HUGE)) {{          // overflowed: cdx escape_log_mod
            esc = true;
            return smooth_log(n + 1, R(uDeg) * cabs_rlog(prev) + gLogLead);
        }}
        if (m2 > gR2) {{
            esc = true;
            return smooth_far(n + 1, z, m2);
        }}
        prev = z;
    }}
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
{load}
    gR2 = {er2}; gOffset = {eoff}; gLogLead = {ell};   // the CPU's own PolyEscape
    bool esc;
    R v = escape_orbit(pixel_coord(), esc);
    o = pack_out(v, esc ? 1.0 : 0.0);
}}
""")


STRATEGY_CODES = {"slowest": 0, "fastest": 1, "per_critical": 2}


def escape_parameter_source(fp64: bool, nz: int, na: int, ns: int) -> str:
    """Parameter plane, certified polynomial: render_parameter_polynomial's
    unicritical and multicritical paths over `ns` constant critical seeds.
    Output (value, escaped, 0, 1)."""
    ns = max(1, ns)
    decl_a, acc_a = _uniform_complex_array("uInA", nz * na, fp64)
    decl_s, acc_s = _uniform_complex_array("uSeed", ns, fp64)
    coeffs = []
    for k in range(nz):   # PolyCoeffsInA::eval: Horner in a
        coeffs.append(f"    gc{k} = C(R(0), R(0));")
        for j in range(na - 1, -1, -1):
            coeffs.append(f"    gc{k} = cmul(gc{k}, a) + uInAAt({k * na + j});")
    slowest = "\n".join(
        f"        if (pxEsc) {{ v = escape_orbit(uSeedAt({i}), e); if (!e) pxEsc = false; else worst = max(worst, v); }}"
        for i in range(ns))
    fastest = "\n".join(
        f"        v = escape_orbit(uSeedAt({i}), e); if (e) {{ pxEsc = true; best = min(best, v); }}"
        for i in range(ns))
    pick = "        C s = " + "".join(f"uIndex == {i} ? uSeedAt({i}) : " for i in range(ns - 1)) + f"uSeedAt({ns - 1});"
    return (_header(fp64) + _COMPLEX_LIB + _view_block(fp64) + f"""
{decl_a}
{acc_a}
{decl_s}
{acc_s}
""" + _escape_core(nz, fp64) + f"""
uniform int uStrategy;      // 0 slowest, 1 fastest, 2 per-critical (ignored when unicritical)
uniform int uUnicritical;
uniform int uIndex;
out vec4 o;
void main() {{
    C a = pixel_coord();     // the PIXEL is the parameter
{chr(10).join(coeffs)}
    set_escape_from_coeffs();
    R outv = R(0), v;
    bool pxEsc = false, e;
    if (uUnicritical != 0) {{
        outv = escape_orbit(uSeedAt(0), e);
        pxEsc = e;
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
        outv = escape_orbit(s, e);
        pxEsc = e;
    }}
    o = pack_out(outv, pxEsc ? 1.0 : 0.0);
}}
""")


VERTEX_SOURCE = """#version 330 core
// One full-screen triangle from gl_VertexID: no vertex buffers at all.
void main() {
    vec2 v = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    gl_Position = vec4(v * 2.0 - 1.0, 0.0, 1.0);
}
"""
