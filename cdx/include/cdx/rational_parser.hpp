// =============================================================================
// cdx/rational_parser.hpp -- general rational expression -> canonical P(z)/Q(z).
//
// WHY THIS EXISTS. cdx::Expr (expr.hpp) parses and EVALUATES an arbitrary
// formula in z and one hard-coded parameter `a` via a stack machine -- it has
// no notion of polynomial coefficient structure, works with exactly one
// parameter, and accepts transcendental functions (sin, exp, ...). None of
// that is a defect there (it exists to evaluate user formulas fast, not to
// analyze them), but it means Expr cannot answer "what are this map's poles"
// or "what is its degree" -- those need P(z) and Q(z) as actual polynomials,
// not an opaque bytecode program.
//
// This module parses the RATIONAL sublanguage only (+ - * / integer-^ parens
// unary-minus z i numbers and ARBITRARY named parameters -- no transcendental
// functions) directly into that structure: P and Q as vectors of
// per-degree-in-z coefficients, each coefficient itself an expression in the
// parameters (not a single number, since a coefficient like `a+b` or `2*a`
// is common and must stay symbolic until a caller supplies parameter
// values). Every subexpression is carried as a Fraction of two such
// polynomials-in-z as parsing proceeds -- + - * / and integer ^ are all
// FRACTION operations (see rational_parser.cpp), so the result is always a
// single P/Q, however deeply the input nests divisions.
//
// GRAMMAR (mirrors Expr's own precedence exactly, including its own
// unary-binds-tighter-than-power quirk -- see rational_parser.cpp for why
// that is deliberately preserved rather than "fixed"):
//     expr     := term (('+' | '-') term)*
//     term     := factor (('*' | '/' | <juxtaposition>) factor)*
//     factor   := unary ('^' int_exponent)?          -- ^ is NOT right-
//                                                        associative here
//                                                        (the exponent is a
//                                                        bare integer
//                                                        literal, never a
//                                                        sub-expression --
//                                                        see int_exponent)
//     unary    := ('-' | '+')? atom
//     atom     := number | 'i' | 'j' | 'z' | identifier | '(' expr ')'
//               | 'd' '(' expr ')'                       -- derivative in z
//               | special '(' digit+ (',' expr)+ ')'      -- see below
//     int_exponent := '('? ('-'|'+')? digit+ ')'?      -- a LITERAL signed
//                                                          integer, optionally
//                                                          parenthesized;
//                                                          never a parameter
//                                                          or general
//                                                          expression, since
//                                                          a polynomial's
//                                                          degree must be
//                                                          known at parse
//                                                          time
//
// Numbers accept the same decimal/scientific forms as strtod (matching
// Expr), and "<number>i"/"<number>j" is shorthand for <number>*i.
//
// IMPLICIT MULTIPLICATION (ParseOptions::implicit_multiplication, on by
// default). A factor followed by a letter or '(' multiplies it, with
// exactly the precedence of '*' -- so powers bind tighter: "2z^3" is
// 2*z^3 (not (2z)^3), "cz^2" is c*z^2, "1/2z" is (1/2)*z. Accepted:
// cz, 2z^3, 4a, 2(z+1), (z+1)(z-1), a(z+1), 3a z^2. A following digit is
// NOT a juxtaposition ("z 2" is an error, as before).
// A run of letters ("cz", "lambda", "abz") is split into names, longest
// match first, left to right:
//   1. a known function name (d, the special polynomials, the rejected
//      transcendental names) -- only as the run's LAST name and only when
//      '(' follows it: "zsin(z)" is z*sin(z), which is then rejected;
//   2. a multi-letter WORD: the Greek letter names (implicit_word_names())
//      and the caller's ParseOptions::declared parameter names;
//   3. otherwise one letter.
// An identifier followed by '(' is a call if it is a known function and
// otherwise a product: "a(z+1)" is a*(z+1). A run containing a digit or
// '_' is never split ("a1" and "hermite_e" are single names, as before).
// AMBIGUITY: a multi-letter word whose letters are ALL also in use as
// single-letter names -- z, i, j, a declared single letter, or a letter
// standing alone elsewhere in the source -- can be read two ways ("abz"
// with parameters ab, a and b: ab*z or a*b*z). That is refused, with an
// error naming both readings, never guessed.
// With implicit_multiplication off the parser is exactly the pre-1.0 one
// (every identifier a single name, juxtaposition an error): used for the
// old "pq" save-file line, which predates implicit multiplication.
//
// PARAMETERS. Any name (see IMPLICIT MULTIPLICATION for how a run of
// letters splits into names) that is not exactly "z", "i", or "j" is a
// parameter reference (this INCLUDES "a", "pi", "e" -- unlike Expr, which
// treats "a"/"c"/"lambda" as its one hard-coded parameter and "pi"/"e" as
// built-in constants; this parser has no built-in parameter or constant
// identifiers at all, since it supports arbitrarily many named parameters
// and there is no longer one privileged slot for Expr's "a" to occupy).
// parse_rational() collects every distinct one into CanonicalRational::
// parameters, sorted for a stable, deterministic order.
//
// BUILT-IN FUNCTIONS. Two kinds, each expanding symbolically into the same
// Fraction<PolyZ> algebra, so the rest of the engine sees an ordinary P/Q:
//   d(expr)        derivative in z (quotient rule; d(d(p)) works)
//   special polynomials, first argument the degree n -- a bare integer
//   literal, 0 <= n <= 40 (a parse WARNING, CanonicalRational::warnings,
//   above 25: monomial coefficients get large) -- last argument x, any
//   expression:
//     hermite(n,x)  H(n,x)        physicists' H_n
//     hermite_e(n,x) He(n,x)      probabilists' He_n
//     legendre(n,x) P(n,x)        P_n
//     laguerre(n,x) L(n,x)        L_n
//     laguerre(n,alpha,x) L(n,alpha,x)   generalized L_n^(alpha)
//     chebyshev_t(n,x) T(n,x), chebyshev_u(n,x) U(n,x)
//     gegenbauer(n,lam,x)         C_n^(lam)
//     jacobi(n,alpha,beta,x) P(n,alpha,beta,x)   P_n^(alpha,beta)
//     bessel_poly(n,x)            y_n
//     bernoulli(n,x), euler_poly(n,x)            B_n(x), E_n(x)
//     cyclotomic(n,x)             Phi_n(x), n >= 1
//   alpha/beta/lam may be numbers or polynomial expressions in the map's
//   parameters (never z, never a division BY a parameter). The short
//   aliases do not reserve their letters: a parameter named P, L, T, ...
//   still works when it is not followed by '(' (P(z+1) is a call).
//   Identifiers may contain '_' only as part of one of these names.
//
// A TRANSCENDENTAL CALL IS REJECTED, always, with a message saying it is
// not a rational map (rational_parser.cpp's is_known_transcendental set).
// Any other name followed by '(' is a product (implicit multiplication),
// or, with implicit_multiplication off, rejected as an unknown function.
//
// NOT DONE HERE, ON PURPOSE: symbolic GCD cancellation of common P/Q
// factors. A redundant common factor (e.g. from `(z-1)/(z-1) * f(z)`)
// cancels safely out of degree DIFFERENCES the same way
// RationalMap::own_fraction's own uncancelled common denominator already
// does (see rational.cpp's clear_denominators, whose "not necessarily
// reduced, still correct" reasoning applies unchanged here) -- reducing it
// properly needs polynomial GCD over a ring whose elements are themselves
// unevaluated parameter expressions, a substantially harder problem left
// for whoever actually needs it.
// =============================================================================
#pragma once

#include <complex>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace cdx {

using Cplx = std::complex<double>;

// -----------------------------------------------------------------------------
// A small expression tree over NAMED PARAMETERS ONLY (no z). Built purely
// from Const/Param/Add/Sub/Mul/Neg -- no Div, no Pow node -- because every
// division and every power in the source grammar is resolved at the
// Fraction<PolyZ> level (see rational_parser.cpp): by the time a single
// coefficient is isolated (one entry of P or Q), it is always a sum of
// products of parameters and constants, never itself a fraction or a power
// of something other than a repeated product.
// -----------------------------------------------------------------------------
struct ParamExpr {
    enum class Kind { Const, Param, Add, Sub, Mul, Neg };

    Kind kind = Kind::Const;
    Cplx value{0.0, 0.0};                 // Kind::Const
    std::string name;                     // Kind::Param
    std::shared_ptr<ParamExpr> lhs, rhs;  // Add/Sub/Mul: both; Neg: lhs only

    Cplx eval(const std::map<std::string, Cplx>& params) const;

    // TRUE iff this node is structurally the literal constant 0 -- i.e. it
    // was built (directly, or by constant-folding two literal operands
    // during parsing) as Const(0), NOT merely a subexpression that happens
    // to evaluate to 0 for some particular parameter binding (e.g. "a - a"
    // is never folded this way; see the file header's own no-GCD-
    // cancellation note for why that distinction is deliberate).
    bool is_zero_literal() const { return kind == Kind::Const && value == Cplx(0.0, 0.0); }
};
using ParamExprPtr = std::shared_ptr<ParamExpr>;

ParamExprPtr param_const(Cplx v);
ParamExprPtr param_named(std::string name);

// Returns a NEW tree with every Param node named `name` replaced by
// Const(value) -- everything else rebuilt through the SAME constant-
// folding constructors parsing itself uses (param_add/sub/mul/neg), so a
// substitution that leaves no remaining reference to any OTHER parameter
// folds down exactly as far as parsing an already-substituted source
// would have. Used by a later stage (RationalMap::from_expression,
// rational.hpp) to fix every non-active parameter's value before reducing
// a multi-parameter CanonicalRational to the engine's own single-active-
// parameter P/Q form.
ParamExprPtr substitute_param(const ParamExprPtr& e, const std::string& name, Cplx value);

// -----------------------------------------------------------------------------
// A polynomial in z whose coefficients live in the ring of parameter
// expressions above. Ascending order, matching cdx::Polynomial's own
// convention (roots.hpp): coeffs[k] is the coefficient of z^k. Trailing
// entries that are STRUCTURALLY (see is_zero_literal above) the constant 0
// are trimmed as the polynomial is built; anything not resolvable to a
// literal at parse time is left exactly as authored -- evaluating it for a
// specific parameter binding, and trimming THAT numeric result, is a job
// for whoever consumes CanonicalRational (see RationalMap's own
// effective_degree-style handling for the analogous already-evaluated
// case).
// -----------------------------------------------------------------------------
struct PolyZ {
    std::vector<ParamExprPtr> coeffs;

    Cplx eval(Cplx z, const std::map<std::string, Cplx>& params) const;
};

// PolyZ arithmetic, exposed (not just used internally by the parser) so a
// consumer working directly with canonical P/Q -- e.g. the P/Q-backed
// RationalMap representation (rational.hpp) computing (P'Q - PQ')/Q^2 in
// closed form -- can build derived polynomials without duplicating this
// algebra. All four trim trailing structurally-zero coefficients (see
// ParamExpr::is_zero_literal); poly_mul of an empty PolyZ (the literal
// constant 0) with anything is the empty PolyZ.
PolyZ poly_add(const PolyZ& a, const PolyZ& b);
PolyZ poly_sub(const PolyZ& a, const PolyZ& b);
PolyZ poly_mul(const PolyZ& a, const PolyZ& b);
PolyZ poly_neg(const PolyZ& a);

// p(z) / (z - r) by synthetic division, coefficient by coefficient (each
// one stays an expression in the parameters): the quotient, and in
// *remainder (if given) p(r) -- zero exactly when (z - r) divides p for
// every parameter value. Used to cancel a common factor of P and Q whose
// root does not move with the parameters (RationalMap::pq_reduction).
PolyZ poly_div_linear(const PolyZ& p, Cplx r, ParamExprPtr* remainder = nullptr);

// d/dz of a PolyZ: coefficient k becomes (k+1)*coeffs[k+1]. The empty PolyZ
// (degree -infinity, i.e. identically 0) for a degree-<=0 input.
PolyZ poly_deriv(const PolyZ& a);

// A degree-0 PolyZ holding exactly `c` (empty if c is the literal 0).
PolyZ poly_const(ParamExprPtr c);

// TRUE iff the parameter named `name` appears anywhere in this expression
// tree -- a purely structural (not numeric) check, used by callers that
// need to know whether a coefficient can vary with one specific parameter
// (e.g. RationalMap::critical_points_constant's P/Q-backed implementation).
bool references_param(const ParamExprPtr& e, const std::string& name);

// substitute_param, applied to every coefficient of a whole PolyZ, with
// trailing entries re-trimmed afterward -- substituting a parameter's
// value can turn a previously-nonzero leading coefficient into a literal
// zero (e.g. "b*z^2 + a" with b fixed to 0), which must lower the
// polynomial's own STRUCTURAL degree, not leave a phantom zero leading
// term.
PolyZ substitute_param(const PolyZ& p, const std::string& name, Cplx value);

// -----------------------------------------------------------------------------
// The canonical form every authored rational expression collapses to:
// R(z) = P(z) / Q(z), plus every distinct parameter name referenced
// anywhere in the source (sorted, deduplicated; never includes z/i/j).
// -----------------------------------------------------------------------------
struct CanonicalRational {
    PolyZ P, Q;
    std::vector<std::string> parameters;
    std::string source;   // the original authored text, preserved verbatim
    // Non-fatal notes from parsing (e.g. a special polynomial of degree
    // above 25). Empty for almost every expression.
    std::vector<std::string> warnings;

    // R(z) = P(z)/Q(z) at the given z, with every name in `parameters`
    // bound via `params`. A name present in `parameters` but missing from
    // `params` evaluates as if bound to 0 (ParamExpr::eval's own
    // convention) -- callers that need to detect a genuinely missing
    // binding should check against `parameters` themselves before calling.
    Cplx eval(Cplx z, const std::map<std::string, Cplx>& params) const;
};

// Parses `source` -- a rational expression in z with arbitrary named
// parameters -- into canonical P(z)/Q(z) form. Returns false and fills
// `error` (with a 1-based character position where feasible, matching
// Expr's own convention) on any invalid input: an unknown symbol, a
// transcendental function call, malformed syntax, or a non-integer /
// non-literal exponent. `out` is left in an unspecified state on failure.
struct ParseOptions {
    // Parameter names the caller already knows (e.g. the map's parameter
    // table): a multi-letter one is kept whole when a run of letters is
    // split, and a single-letter one counts as "in use" for the ambiguity
    // check. RationalMap::from_expression declares its active and fixed
    // parameters.
    std::vector<std::string> declared;
    // false: the pre-1.0 grammar (no juxtaposition, no splitting).
    bool implicit_multiplication = true;
};

bool parse_rational(const std::string& source, CanonicalRational& out, std::string& error,
                    const ParseOptions& options = {});

// The multi-letter words a run of letters keeps whole without being
// declared: the Greek letter names (app/mathdisplay.py's GREEK table, which
// app/test_mathdisplay.py checks against this list).
const std::vector<std::string>& implicit_word_names();

}  // namespace cdx
