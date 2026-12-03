// =============================================================================
// bindings.cpp -- pybind11 bindings for the cdx rendering core.
//
// Exposes Map, Viewport, RenderSettings, Cycle and Renderer to Python, with
// render methods returning NumPy arrays. The array shares the Image's buffer
// through a capsule that owns the moved-from Image, so there is no copy of
// the pixel data on the way out -- important because at 2000x2000 an image is
// 32 MB and copying it would dominate the render time we worked to reduce.
//
// Also exposes the sandbox pieces -- RationalMap (with its PolyTerm/PoleTerm
// term lists live-mutable from Python, not just readable), FamilyLibrary and
// Expr -- so a custom map can be built, edited, saved and rendered without
// leaving Python. Map::custom() wraps a RationalMap as a renderable Map,
// same as the six built-in families.
//
// Build:  pip install pybind11 && cmake --build build
// Use:    import cdx
// =============================================================================
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl_bind.h>
#include <pybind11/complex.h>
#include <pybind11/numpy.h>

#include "cdx/renderer.hpp"
#include "cdx/expr.hpp"
#include "cdx/analysis.hpp"
#include "cdx/detection.hpp"
#include "cdx/forms.hpp"
#include "cdx/lyapunov.hpp"
#include "cdx/text.hpp"

#include <atomic>
#include <cctype>
#include <memory>
#include <stdexcept>

// Opaque containers: without this, pybind11/stl.h would convert
// poly_terms()/pole_terms() into a fresh Python list of COPIES on every
// access, silently breaking in-place edits like
// `rmap.poly_terms()[0].enabled = False`. Must come before PYBIND11_MODULE
// and before any implicit std::vector<PolyTerm>/<PoleTerm> conversion.
PYBIND11_MAKE_OPAQUE(std::vector<cdx::PolyTerm>);
PYBIND11_MAKE_OPAQUE(std::vector<cdx::PoleTerm>);

namespace py = pybind11;
using namespace cdx;

namespace {

// Wrap an Image as a NumPy array WITHOUT copying: the array's base is a
// capsule owning a heap-allocated Image, so the buffer stays alive exactly as
// long as Python references it.
py::array_t<double> image_to_numpy(Image&& img) {
    auto held = std::make_unique<Image>(std::move(img));
    const int h = held->height, w = held->width;
    double* ptr = held->data.data();

    py::capsule owner(held.release(), [](void* p) {
        delete reinterpret_cast<Image*>(p);
    });

    // shape (rows, cols); row 0 is the BOTTOM of the view, matching
    // Viewport::coord, so plot with origin='lower'.
    return py::array_t<double>(
        {static_cast<py::ssize_t>(h), static_cast<py::ssize_t>(w)},
        {static_cast<py::ssize_t>(sizeof(double) * w),
         static_cast<py::ssize_t>(sizeof(double))},
        ptr, owner);
}

// Python-side handle for a render's cancellation flag. Renderer's render_*
// methods take a raw const std::atomic<bool>*, which Python cannot hold
// directly; this wraps one so a Python caller can create it, hand it to a
// render call, and set it from anywhere (another thread, typically) while
// that call is running. shared_ptr-held (see the py::class_ registration
// below) rather than the pybind11 default unique_ptr: a token is meant to
// be passed around and outlive the exact scope that created it -- held by
// the render call via a raw pointer into this object for the call's
// duration, and potentially also still referenced from Python (e.g. to
// call .cancel() from the GUI thread while a worker thread's render call is
// using it) -- so its lifetime needs real reference counting, not a single
// owner.
class CancelToken {
public:
    void cancel() { flag_.store(true, std::memory_order_relaxed); }
    void reset()  { flag_.store(false, std::memory_order_relaxed); }
    bool is_cancelled() const { return flag_.load(std::memory_order_relaxed); }
    const std::atomic<bool>* ptr() const { return &flag_; }

private:
    std::atomic<bool> flag_{false};
};

ParseOptions parse_options(const std::vector<std::string>& declared, bool implicit) {
    ParseOptions o;
    o.declared = declared;
    o.implicit_multiplication = implicit;
    return o;
}

// Targets mode: a list of (value, match) pairs from Python. value is an
// expression in a, or "inf" / "∞" (also "infinity"); match is "converges"
// (default, also "converges to") or "lands" ("lands on").
Expr compile_or_throw(const std::string& src, const std::string& what) {
    Expr e;
    std::string err;
    if (!e.compile(src, err)) throw py::value_error(what + ": " + err);
    return e;
}

std::string trim_lower(std::string s) {
    while (!s.empty() && ascii_space(s.back())) s.pop_back();
    std::size_t i = 0;
    while (i < s.size() && ascii_space(s[i])) ++i;
    s.erase(0, i);
    for (char& c : s) c = ascii_lower(c);   // ASCII only: s is UTF-8 (cdx/text.hpp)
    return s;
}

std::vector<Target> parse_targets(const std::vector<std::pair<std::string, std::string>>& rows) {
    std::vector<Target> out;
    out.reserve(rows.size());
    for (std::size_t j = 0; j < rows.size(); ++j) {
        Target t;
        const std::string v = trim_lower(rows[j].first);
        if (v == "inf" || v == "infinity" || v == "\u221e" || v == "+inf") {
            t.infinity = true;
        } else {
            t.value = compile_or_throw(rows[j].first, "target " + std::to_string(j + 1));
        }
        const std::string m = trim_lower(rows[j].second);
        if (m.empty() || m == "converges" || m == "converges to" || m == "converges_to")
            t.match = TargetMatch::ConvergesTo;
        else if (m == "lands" || m == "lands on" || m == "lands_on")
            t.match = TargetMatch::LandsOn;
        else
            throw py::value_error("target " + std::to_string(j + 1) + ": unknown match '" +
                                  rows[j].second + "' (converges / lands)");
        out.push_back(std::move(t));
    }
    return out;
}

py::tuple targets_to_python(TargetsResult&& r) {
    py::array_t<double> l = image_to_numpy(std::move(r.labels));
    py::array_t<double> s = image_to_numpy(std::move(r.smooth));
    py::array_t<double> p = image_to_numpy(std::move(r.period));
    return py::make_tuple(l, s, p, r.conflicts);
}

// The reverse of image_to_numpy, for analysis functions (wada_diagnostic,
// extract_boundary_points) that take an Image: every render_* method hands
// Python a NumPy array, never an Image object (Image itself is not bound),
// so this is how a basin array a user rendered gets back into C++. Copies
// (unlike the zero-copy render path) since there is no way to alias a
// NumPy-owned buffer as an Image's std::vector<double> storage.
Image numpy_to_image(py::array_t<double, py::array::c_style | py::array::forcecast> arr) {
    if (arr.ndim() != 2) throw std::invalid_argument("expected a 2D array (rows, cols)");
    auto buf = arr.unchecked<2>();
    const int h = static_cast<int>(buf.shape(0));
    const int w = static_cast<int>(buf.shape(1));
    Image img(w, h);
    for (int row = 0; row < h; ++row)
        for (int col = 0; col < w; ++col)
            img.at(col, row) = buf(row, col);
    return img;
}

Family family_from_py(const std::string& s) {
    Family f;
    if (!family_from_string(s, f)) {
        throw std::invalid_argument(
            "unknown family '" + s +
            "'. Known: quadratic/mandelbrot, cubic/multibrot3, "
            "quintic/multibrot5, mcmullen2, mcmullen3, newton3");
    }
    return f;
}

LyapunovMetric parse_lyapunov_metric(const std::string& s) {
    const std::string k = trim_lower(s);
    if (k == "spherical") return LyapunovMetric::Spherical;
    if (k == "euclidean") return LyapunovMetric::Euclidean;
    throw py::value_error("metric must be 'spherical' or 'euclidean', not '" + s + "'");
}

}  // namespace

PYBIND11_MODULE(cdx, m) {
    m.doc() = "Complex dynamics rendering core (C++ backend).";

    // ---- Family ------------------------------------------------------------
    py::enum_<Family>(m, "Family")
        .value("Quadratic", Family::Quadratic)
        .value("Cubic",     Family::Cubic)
        .value("Quintic",   Family::Quintic)
        .value("McMullen2", Family::McMullen2)
        .value("McMullen3", Family::McMullen3)
        .value("Newton3",   Family::Newton3)
        .value("Custom",    Family::Custom)
        .value("Composed",  Family::Composed);

    m.def("family_from_name", &family_from_py, py::arg("name"),
          "Resolve a family name ('mandelbrot', 'mcmullen3', ...) to a Family. "
          "Custom maps are constructed via Map.custom(), not by name.");

    // ---- GreensPotential -----------------------------------------------------
    py::enum_<GreensPotential>(m, "GreensPotential")
        .value("Pragmatic", GreensPotential::Pragmatic)
        .value("Conformal", GreensPotential::Conformal);

    // ---- CriticalPointFamily (Renderer.render_parameter_period) --------------
    py::enum_<CriticalPointFamily>(m, "CriticalPointFamily")
        .value("RelaxedNewtonPower", CriticalPointFamily::RelaxedNewtonPower,
              "Relaxed Newton of z^n-1 -- see the C++ enum's own doc comment for "
              "the closed-form critical points this generates per pixel. Valid ONLY "
              "for a map that cdx.relaxed_newton_power_n recognises.")
        .value("FromMap", CriticalPointFamily::FromMap,
              "The map's own FREE critical points, per pixel (structurally "
              "pre-fixed ones, e.g. infinity for a polynomial, dropped). The "
              "default for every map that is not relaxed Newton.");

    m.def("relaxed_newton_power_n", &relaxed_newton_power_n, py::arg("map"),
          "n if `map` is structurally relaxed Newton of z^n - 1 "
          "(((n-a)z^n + a)/(n z^(n-1)) as a function of z and a), else None.");

    // ---- ParameterStrategy (Renderer.render_parameter's rational path) -------
    py::enum_<ParameterStrategy>(m, "ParameterStrategy")
        .value("Slowest", ParameterStrategy::Slowest,
              "0 if any free critical orbit never settles, else the SLOWEST-to-"
              "settle orbit's own smooth value -- the multi-critical 'Mandelbrot "
              "glow' analog. Default; a tuning knob, not a settled design choice.")
        .value("Fastest", ParameterStrategy::Fastest,
              "0 only if none of the free critical orbits settle, else the "
              "FASTEST-to-settle orbit's own smooth value.")
        .value("PerCritical", ParameterStrategy::PerCritical,
              "Tracks exactly one free critical point's own orbit: the one "
              "critical_index selects in RationalMap.critical_point_labels(a) "
              "order (clamped into range per pixel), ignoring the rest.");

    // ---- Map ---------------------------------------------------------------
    py::class_<Map>(m, "Map")
        .def(py::init<>())
        .def(py::init<Family, Cplx>(), py::arg("family"), py::arg("param"))
        .def(py::init([](const std::string& name, Cplx param) {
                 return Map(family_from_py(name), param);
             }),
             py::arg("family"), py::arg("param"),
             "Construct from a family name and parameter.")
        .def_static("custom", &Map::custom,
                    py::arg("rational_map"), py::arg("param") = Cplx{0.0, 0.0},
                    "Wrap a RationalMap as a renderable Map (Family.Custom).")
        .def_static("composed", &Map::composed, py::arg("composed_map"),
                    "Wrap a ComposedMap as a renderable Map (Family.Composed). "
                    "Dynamical-plane modes (julia, basin, greens) take its attractors "
                    "as Cycles; parameter-plane modes return all-zero images.")
        .def_property_readonly("composed_map",
            [](const Map& mp) -> py::object {
                const ComposedMap* p = mp.composed_map();
                return p ? py::cast(*p) : py::none();
            },
            "A COPY of the wrapped ComposedMap, or None.")
        .def_property_readonly("family", &Map::family)
        .def_property("param", &Map::param, &Map::set_param)
        .def_property_readonly("degree", &Map::degree)
        .def_property_readonly("custom_map",
            [](const Map& mp) -> py::object {
                const RationalMap* p = mp.custom_map();
                return p ? py::cast(*p) : py::none();
            },
            "A COPY of the wrapped RationalMap, or None for a built-in family. "
            "Edit the RationalMap before wrapping it, not after.")
        .def_static("critical_point", &Map::critical_point,
                    py::arg("family"), py::arg("param"),
                    "Critical point governing parameter-plane membership. "
                    "Built-in families only; a Custom map's critical points "
                    "come from its wrapped RationalMap.critical_points(a).")
        .def("__repr__", [](const Map& mp) {
            if (mp.family() == Family::Composed) {
                return "<cdx.Map composed " + mp.composed_map()->describe() + ">";
            }
            if (mp.family() == Family::Custom) {
                return "<cdx.Map custom '" + mp.custom_map()->name() + "' param=(" +
                       std::to_string(mp.param().real()) + "," +
                       std::to_string(mp.param().imag()) + ")>";
            }
            return "<cdx.Map " + to_string(mp.family()) + " param=(" +
                   std::to_string(mp.param().real()) + "," +
                   std::to_string(mp.param().imag()) + ")>";
        });

    // ---- RationalMap sandbox ------------------------------------------------
    py::bind_vector<std::vector<PolyTerm>>(m, "PolyTermList");
    py::bind_vector<std::vector<PoleTerm>>(m, "PoleTermList");

    py::class_<PolyTerm>(m, "PolyTerm")
        .def(py::init<>())
        .def_readwrite("coeff",       &PolyTerm::coeff)
        .def_readwrite("exponent",    &PolyTerm::exponent)
        .def_readwrite("param_power", &PolyTerm::param_power)
        .def_readwrite("enabled",     &PolyTerm::enabled)
        .def_readwrite("label",       &PolyTerm::label)
        .def("effective_coeff", &PolyTerm::effective_coeff, py::arg("a"))
        .def("__repr__", [](const PolyTerm& t) {
            return "<cdx.PolyTerm exponent=" + std::to_string(t.exponent) +
                   (t.enabled ? "" : " (disabled)") + ">";
        });

    py::class_<PoleTerm>(m, "PoleTerm")
        .def(py::init<>())
        .def_readwrite("location",           &PoleTerm::location)
        .def_readwrite("strength",           &PoleTerm::strength)
        .def_readwrite("order",              &PoleTerm::order)
        .def_readwrite("param_power",        &PoleTerm::param_power)
        .def_readwrite("enabled",            &PoleTerm::enabled)
        .def_readwrite("location_is_param",  &PoleTerm::location_is_param)
        .def_readwrite("label",              &PoleTerm::label)
        .def("effective_strength", &PoleTerm::effective_strength, py::arg("a"))
        .def("effective_location", &PoleTerm::effective_location, py::arg("a"))
        .def("__repr__", [](const PoleTerm& t) {
            return "<cdx.PoleTerm order=" + std::to_string(t.order) +
                   (t.enabled ? "" : " (disabled)") + ">";
        });

    py::class_<FixedPoint>(m, "FixedPoint")
        .def(py::init<>())
        .def_readwrite("point",      &FixedPoint::point)
        .def_readwrite("multiplier", &FixedPoint::multiplier)
        .def_readwrite("multiplicity", &FixedPoint::multiplicity,
                       "> 1: a multiple (parabolic) fixed point, reported once with multiplier 1.")
        .def("__repr__", [](const FixedPoint& fp) {
            return "<cdx.FixedPoint point=(" + std::to_string(fp.point.real()) + "," +
                   std::to_string(fp.point.imag()) + ") multiplier=(" +
                   std::to_string(fp.multiplier.real()) + "," +
                   std::to_string(fp.multiplier.imag()) + ")>";
        });

    py::class_<RationalMap>(m, "RationalMap")
        .def(py::init<>())
        .def(py::init<std::string>(), py::arg("name"))
        .def_property("name",  &RationalMap::name,  &RationalMap::set_name)
        .def_property("notes", &RationalMap::notes, &RationalMap::set_notes)
        .def_property("authored_form", &RationalMap::authored_form, &RationalMap::set_authored_form,
                      "The app's one-line spec of the form this map was built in ('' if typed).")
        .def("add_poly", &RationalMap::add_poly,
             py::arg("coeff"), py::arg("exponent"), py::arg("param_power") = 0,
             py::arg("label") = std::string())
        .def("add_pole", &RationalMap::add_pole,
             py::arg("location"), py::arg("strength"), py::arg("order") = 1,
             py::arg("param_power") = 0, py::arg("label") = std::string())
        .def("remove_poly", &RationalMap::remove_poly, py::arg("i"))
        .def("remove_pole", &RationalMap::remove_pole, py::arg("i"))
        .def("clear", &RationalMap::clear)
        // reference_internal: keeps the RationalMap alive as long as Python
        // holds the returned term list, and (via the opaque bindings above)
        // aliases the actual storage rather than a snapshot copy.
        .def("poly_terms",
             static_cast<std::vector<PolyTerm>& (RationalMap::*)()>(&RationalMap::poly_terms),
             py::return_value_policy::reference_internal)
        .def("pole_terms",
             static_cast<std::vector<PoleTerm>& (RationalMap::*)()>(&RationalMap::pole_terms),
             py::return_value_policy::reference_internal)
        .def("eval",  &RationalMap::eval,  py::arg("z"), py::arg("a"))
        .def("deriv", &RationalMap::deriv, py::arg("z"), py::arg("a"))
        .def("degree", &RationalMap::degree, py::arg("a"))
        .def("pole_locations", &RationalMap::pole_locations, py::arg("a"))
        .def("pole_orders", &RationalMap::pole_orders, py::arg("a"),
             "TRUE local order at each of pole_locations(a)'s entries, same "
             "index for index.")
        .def("critical_points", &RationalMap::critical_points, py::arg("a"),
             "All critical points on the Riemann sphere, WITH multiplicity: "
             "ordinary derivative zeros, each pole (multiplicity order-1), "
             "and infinity (multiplicity |p-q|-1 when |p-q| >= 2). Total "
             "count is 2*degree(a)-2 (Riemann-Hurwitz). Infinity is "
             "complex(float('inf'), 0).")
        .def("jet",
             [](const RationalMap& m, Cplx z, Cplx a) {
                 const MapJet j = m.jet(z, a);
                 if (!j.ok) throw std::domain_error("jet: (z, a) is at a pole");
                 py::dict d;
                 d["f"] = j.f; d["fz"] = j.fz; d["fzz"] = j.fzz; d["fa"] = j.fa; d["fza"] = j.fza;
                 return d;
             },
             py::arg("z"), py::arg("a"),
             "dict f, fz, fzz, fa, fza: the exact local 2-jet in (z, a). Raises at a pole.")
        .def("param_deriv", &RationalMap::param_deriv, py::arg("z"), py::arg("a"),
             "df/da at (z, a), exact (param_power / parameter-tracking poles / P/Q "
             "coefficients differentiated forward-mode).")
        .def("has_parameter", &RationalMap::has_parameter)
        .def("fraction",
             [](const RationalMap& m, Cplx a) {
                 std::vector<Cplx> N, D;
                 m.fraction(a, N, D);
                 return py::make_tuple(N, D);
             },
             py::arg("a"),
             "(N, D): the map as N(z)/D(z) at a, coefficients ascending (not reduced).")
        .def("free_critical_points",
             [](const RationalMap& m, Cplx a) {
                 return m.free_critical_points(a, m.distinct_critical_points(a),
                                               m.free_critical_structure());
             },
             py::arg("a"),
             "distinct_critical_points(a) minus the structurally pre-fixed ones "
             "(infinity for a polynomial, a pole mapping to a fixed infinity, a "
             "parameter-independent fixed critical point) -- see the C++ "
             "FreeCriticalStructure comment for the rule.")
        .def("critical_point_labels",
             [](const RationalMap& m, Cplx a) { return m.critical_point_labels(a); },
             py::arg("a"),
             "The free critical points at `a` IN LABEL ORDER -- index k is what "
             "critical_index = k selects in render_parameter (PerCritical) and "
             "render_parameter_period. Labels are fixed at a base parameter "
             "a* = 0.618+0.382i by (Re, Im) order and continued along the straight "
             "segment a* -> a, so the only discontinuities are rays from collision "
             "points pointing directly away from a*, independent of any viewport. "
             "See the C++ CriticalLabelBase comment.")
        .def("critical_label_base",
             [](const RationalMap& m) {
                 const CriticalLabelBase b = m.critical_label_base();
                 py::dict d;
                 d["a_star"] = b.a_star;
                 d["points"] = b.points;
                 d["constant"] = b.constant;
                 d["expected_degree"] = b.expected_degree;
                 d["closed_form_free"] = b.closed_form_free;
                 return d;
             },
             "The labelling convention's base (see the C++ CriticalLabelBase "
             "comment): a dict with a_star (the base parameter, after any "
             "nudge), points (the free tracked critical points there, in label "
             "order), constant (critical points do not move with a), "
             "expected_degree (effective degree of the derivative numerator at "
             "a_star) and closed_form_free.")
        .def("deriv_numerator_coefficients", &RationalMap::deriv_numerator_poly, py::arg("a"),
             "Ascending coefficients of the derivative numerator at `a` "
             "(P'Q - PQ'): its roots are the finite critical points.")
        .def("polynomial_coefficients",
             [](const RationalMap& m, Cplx a) -> py::object {
                 std::vector<Cplx> c;
                 if (!m.polynomial_coefficients(a, c)) return py::none();
                 return py::cast(c);
             },
             py::arg("a"),
             "Ascending coefficients of f at `a` if the map is structurally a "
             "polynomial, else None.")
        .def("distinct_critical_points", &RationalMap::distinct_critical_points,
             py::arg("a"), py::arg("rel_tol") = 1e-4,
             "critical_points(a), deduplicated to one representative per "
             "critical point -- what you want when seeding one orbit per "
             "critical point rather than iterating multiplicity times.")
        .def("fixed_points", &RationalMap::fixed_points, py::arg("a"),
             "ALL fixed points R(z)==z (not just attracting ones -- see "
             "cdx.complete_attractors for that), each with its multiplier. "
             "Includes infinity when R(infinity)==infinity.")
        .def("to_formula", &RationalMap::to_formula)
        .def("serialize", &RationalMap::serialize)
        .def_static("deserialize", [](const std::string& text) {
                 RationalMap out;
                 std::string err;
                 if (!RationalMap::deserialize(text, out, err))
                     throw std::invalid_argument(err);
                 return out;
             }, py::arg("text"))
        .def_static("from_partial_fractions",
             [](Cplx constant, py::array_t<Cplx, py::array::c_style | py::array::forcecast> poles,
                py::array_t<Cplx, py::array::c_style | py::array::forcecast> residues) {
                 if (poles.size() != residues.size())
                     throw py::value_error("poles and residues must have the same length");
                 RationalMap m;
                 m.add_poly(constant, 0);
                 const Cplx* p = poles.data();
                 const Cplx* r = residues.data();
                 m.pole_terms().reserve(static_cast<std::size_t>(poles.size()));
                 for (py::ssize_t k = 0; k < poles.size(); ++k) {
                     // Pushed directly: add_pole's per-pole collision scan is O(m),
                     // O(m^2) for the whole list. Distinct locations are the
                     // caller's contract here.
                     PoleTerm t; t.location = p[k]; t.strength = r[k];
                     m.pole_terms().push_back(t);
                 }
                 m.set_name("partial fractions");
                 return m;
             },
             py::arg("constant"), py::arg("poles"), py::arg("residues"),
             "constant + sum_k residues[k]/(z - poles[k]) as a term-backed RationalMap. "
             "Poles must be distinct (not checked: the per-pole check of add_pole is "
             "quadratic in the number of poles). Suited to ComposedMap stages; the "
             "root-finding methods (critical_points, fixed_points) are not meant for "
             "thousands of poles.")
        .def_static("mandelbrot",   &RationalMap::mandelbrot)
        .def_static("multibrot",    &RationalMap::multibrot, py::arg("n"))
        .def_static("mcmullen",     &RationalMap::mcmullen, py::arg("n"))
        .def_static("newton_cubic", &RationalMap::newton_cubic)
        // ---- P/Q-backed (the equation-authoring path, Stages 2-4) ----------
        .def_static("from_expression", &RationalMap::from_expression,
             py::arg("source"), py::arg("active_param"), py::arg("fixed_values"),
             py::arg("name") = std::string("untitled"),
             "Parses `source` (a rational expression in z with arbitrary named "
             "parameters) and reduces it to this engine's single-active-"
             "parameter P/Q form. `active_param` may be '' iff `source` has at "
             "most one parameter (exactly one -> auto-active); with two or "
             "more, it must name which one is active. Every OTHER parameter "
             "needs a value in `fixed_values` (a dict[str, complex]), "
             "substituted as a constant. Raises ValueError for a parse "
             "failure, an unresolvable/ambiguous active parameter, or a "
             "missing fixed value.")
        .def("pq_common_factor", &RationalMap::pq_common_factor, py::arg("a"),
             "The common factor of P and Q (as typed) that cancels at a: RootClusters.")
        .def("pq_reduction", &RationalMap::pq_reduction, py::return_value_policy::copy,
             "How a common factor of P and Q was handled (cdx.PQReduction): kind 'none', "
             "'constant' (reduced once, for every a) or 'moving' (reduced per a by analysis).")
        .def("is_pq_backed", &RationalMap::is_pq_backed,
             "TRUE if this map was built via from_expression (or the lower-"
             "level from_canonical), not add_poly/add_pole -- poly_terms()/"
             "pole_terms() are both empty for a map built this way.")
        .def_property_readonly("pq_source", &RationalMap::pq_source,
             "The literal authored source text (e.g. 'a*z^3 - b*z + c'), if "
             "is_pq_backed() -- '' otherwise. Prefer this over to_formula() "
             "when non-empty: it's the user's own text, not a "
             "reconstruction, and (unlike the reduced P/Q actually used for "
             "computation) still shows every parameter the user originally "
             "typed.")
        .def_property_readonly("pq_active_param", &RationalMap::pq_active_param,
             "Which parsed parameter is bound to eval/deriv/etc's own `a`, "
             "if is_pq_backed() -- '' otherwise (including the genuine "
             "zero-parameter case).")
        .def_property_readonly("pq_fixed_params", &RationalMap::pq_fixed_params,
             "dict[str, complex] of every OTHER parameter from_expression "
             "substituted as a constant.")
        .def("add_pole_at", &RationalMap::add_pole_at, py::arg("location"),
             "P/Q-backed analogue of add_pole: multiplies the denominator by "
             "(z-location) -- forward root->factor, not a search for a "
             "location with some PRESCRIBED dynamical property (that's an "
             "inverse problem, out of scope here). Raises RuntimeError if "
             "not is_pq_backed().")
        .def("add_zero_at", &RationalMap::add_zero_at, py::arg("location"),
             "P/Q-backed analogue of add_poly's own zero-placing role: "
             "multiplies the numerator by (z-location). Raises RuntimeError "
             "if not is_pq_backed().")
        .def("is_polynomial_structurally", &RationalMap::is_polynomial_structurally,
             "TRUE iff this map is STRUCTURALLY a polynomial of degree >= 2 "
             "(no pole for ANY parameter value) -- representation-agnostic, "
             "works identically for a term-based or P/Q-backed map.")
        .def("__repr__", [](const RationalMap& r) {
            return "<cdx.RationalMap '" + r.name() + "': " + r.to_formula() + ">";
        });

    py::class_<FamilyLibrary>(m, "FamilyLibrary")
        .def(py::init<>())
        .def("add", &FamilyLibrary::add, py::arg("map"))
        .def("remove", &FamilyLibrary::remove, py::arg("name"))
        .def("find", [](const FamilyLibrary& lib, const std::string& name) -> py::object {
                 const RationalMap* p = lib.find(name);
                 return p ? py::cast(*p) : py::none();
             }, py::arg("name"))
        .def("names", &FamilyLibrary::names)
        .def("__len__", &FamilyLibrary::size)
        .def("serialize", &FamilyLibrary::serialize)
        .def_static("deserialize", [](const std::string& text) {
                 FamilyLibrary out;
                 std::string err;
                 if (!FamilyLibrary::deserialize(text, out, err))
                     throw std::invalid_argument(err);
                 return out;
             }, py::arg("text"))
        .def_static("with_defaults", &FamilyLibrary::with_defaults);

    // ---- Expr ----------------------------------------------------------------
    py::class_<Expr>(m, "Expr")
        .def(py::init<>())
        .def("compile", [](Expr& e, const std::string& src) {
                 std::string err;
                 if (!e.compile(src, err)) throw std::invalid_argument(err);
             }, py::arg("source"),
             "Compiles a formula in z and a (e.g. 'z^5 + a/z^2 - 0.3'). "
             "Raises ValueError with the parser's message on failure.")
        .def_property_readonly("valid", &Expr::valid)
        .def_property_readonly("source", &Expr::source)
        .def_property_readonly("stack_depth", &Expr::stack_depth)
        .def("__call__", [](const Expr& e, Cplx z, Cplx a) { return e(z, a); },
             py::arg("z"), py::arg("a"))
        .def("__repr__", [](const Expr& e) {
            return "<cdx.Expr '" + e.source() + "'>";
        });

    // ---- rational-expression parser (Stage 1 of the P/Q milestone) -----------
    m.def("parse_rational_parameters", [](const std::string& source,
                                          const std::vector<std::string>& declared,
                                          bool implicit) {
              CanonicalRational cr;
              std::string error;
              if (!parse_rational(source, cr, error, parse_options(declared, implicit)))
                  throw std::invalid_argument(error);
              return cr.parameters;
          }, py::arg("source"), py::arg("declared") = std::vector<std::string>{},
          py::arg("implicit_multiplication") = true,
          "Validates `source` as a RATIONAL expression (+ - * / integer-^ "
          "parens unary-minus z i numbers and named parameters -- no "
          "transcendental functions) and returns its parameter names, "
          "sorted and deduplicated (never including z/i). Raises ValueError "
          "with a specific message (unknown symbol, transcendental function "
          "-- distinguished from an unrecognized one, malformed syntax, a "
          "non-integer/non-literal exponent, ...) if `source` is not valid "
          "-- the SAME validation RationalMap.from_expression itself uses "
          "when actually building a map, exposed standalone for live-typing "
          "feedback before committing to that. `declared`: parameter names "
          "already known (kept whole by implicit multiplication, see "
          "rational_parser.hpp); implicit_multiplication=False is the "
          "pre-1.0 grammar.");

    m.def("parse_rational_info", [](const std::string& source,
                                    const std::vector<std::string>& declared) {
              CanonicalRational cr;
              std::string error;
              if (!parse_rational(source, cr, error, parse_options(declared, true)))
                  throw std::invalid_argument(error);
              py::dict d;
              d["parameters"] = cr.parameters;
              d["warnings"] = cr.warnings;
              d["degree_p"] = static_cast<int>(cr.P.coeffs.size()) - 1;
              d["degree_q"] = static_cast<int>(cr.Q.coeffs.size()) - 1;
              return d;
          }, py::arg("source"), py::arg("declared") = std::vector<std::string>{},
          "Like parse_rational_parameters, but returns a dict: 'parameters', "
          "'warnings' (non-fatal parse notes, e.g. a special polynomial of "
          "degree above 25), and the STRUCTURAL degrees 'degree_p'/'degree_q' "
          "of the canonical numerator/denominator (-1 for the zero "
          "polynomial; no common-factor cancellation).");

    m.def("parse_rational_coefficients",
          [](const std::string& source, const std::map<std::string, Cplx>& params,
             const std::vector<std::string>& declared, bool implicit) {
              CanonicalRational cr;
              std::string error;
              if (!parse_rational(source, cr, error, parse_options(declared, implicit)))
                  throw std::invalid_argument(error);
              std::vector<Cplx> P, Q;
              for (const auto& c : cr.P.coeffs) P.push_back(c->eval(params));
              for (const auto& c : cr.Q.coeffs) Q.push_back(c->eval(params));
              return py::make_tuple(P, Q);
          }, py::arg("source"), py::arg("params") = std::map<std::string, Cplx>{},
          py::arg("declared") = std::vector<std::string>{}, py::arg("implicit_multiplication") = true,
          "(P, Q): the canonical numerator and denominator coefficients "
          "(ascending powers of z), each evaluated with `params` bound "
          "(unbound parameters evaluate as 0). For tests and diagnostics.");

    m.def("implicit_word_names", []() { return implicit_word_names(); },
          "The multi-letter names implicit multiplication keeps whole without "
          "being declared (the Greek letter names).");

    // ---- ComposedMap (cdx/composed.hpp) ----------------------------------------
    py::class_<ComposedStage>(m, "ComposedStage")
        .def(py::init([](const RationalMap& map, Cplx param, int repeat) {
                 ComposedStage st; st.map = map; st.param = param; st.repeat = repeat; return st;
             }),
             py::arg("map"), py::arg("param") = Cplx{0.0, 0.0}, py::arg("repeat") = 1,
             "One stage of a ComposedMap: `map` at `param`, applied `repeat` times.")
        .def_readwrite("map",    &ComposedStage::map)
        .def_readwrite("param",  &ComposedStage::param)
        .def_readwrite("repeat", &ComposedStage::repeat);

    py::class_<ComposedMap>(m, "ComposedMap")
        .def(py::init([](py::sequence stages) {
                 std::vector<ComposedStage> out;
                 for (py::handle h : stages) {
                     if (py::isinstance<ComposedStage>(h)) { out.push_back(h.cast<ComposedStage>()); continue; }
                     // (map, param[, repeat]) tuples, for convenience
                     py::tuple t = h.cast<py::tuple>();
                     ComposedStage st;
                     st.map = t[0].cast<RationalMap>();
                     st.param = t.size() > 1 ? t[1].cast<Cplx>() : Cplx{0.0, 0.0};
                     st.repeat = t.size() > 2 ? t[2].cast<int>() : 1;
                     out.push_back(std::move(st));
                 }
                 try { return ComposedMap(std::move(out)); }
                 catch (const std::invalid_argument& e) { throw py::value_error(e.what()); }
             }),
             py::arg("stages"),
             "f = stages[-1]^(n) o ... o stages[0]^(n), kept unexpanded. Each stage is a "
             "ComposedStage or a (RationalMap, param, repeat) tuple, in APPLICATION order.")
        .def_property_readonly("stages", &ComposedMap::stages)
        .def_property_readonly("applications", &ComposedMap::applications)
        .def_property_readonly("degree", &ComposedMap::degree,
                               "prod deg^repeat as a float (exact below 2^53).")
        .def_property_readonly("log10_degree", &ComposedMap::log10_degree)
        .def("eval", &ComposedMap::eval, py::arg("z"),
             "f(z) on the sphere; infinity is complex(inf, 0).")
        .def("deriv", &ComposedMap::deriv, py::arg("z"),
             "f'(z) by the chain rule (plane chart; NaN at or through infinity).")
        .def("eval_array",
             [](const ComposedMap& f, py::array_t<Cplx, py::array::c_style | py::array::forcecast> z) {
                 py::array_t<Cplx> out(std::vector<py::ssize_t>(z.shape(), z.shape() + z.ndim()));
                 const Cplx* in = z.data();
                 Cplx* o = out.mutable_data();
                 const py::ssize_t n = z.size();
                 {
                     py::gil_scoped_release release;
                     for (py::ssize_t k = 0; k < n; ++k) o[k] = f.eval(in[k]);
                 }
                 return out;
             },
             py::arg("z"), "Elementwise eval over a complex NumPy array (any shape).")
        .def("describe", &ComposedMap::describe)
        .def("__repr__", [](const ComposedMap& f) { return "<cdx.ComposedMap " + f.describe() + ">"; });

    // ---- Viewport ----------------------------------------------------------
    py::class_<Viewport>(m, "Viewport")
        .def(py::init<>())
        .def(py::init([](Cplx center, double scale, int resolution) {
                 Viewport v; v.center = center; v.scale = scale;
                 v.resolution = resolution; return v;
             }),
             py::arg("center") = Cplx{0.0, 0.0},
             py::arg("scale") = 1.5,
             py::arg("resolution") = 800)
        .def_readwrite("center",     &Viewport::center)
        .def_readwrite("scale",      &Viewport::scale)
        .def_readwrite("resolution", &Viewport::resolution)
        .def_property_readonly("pixel_size", &Viewport::pixel_size)
        .def("extent", [](const Viewport& v) {
                 // (left, right, bottom, top) -- ready for matplotlib imshow
                 return py::make_tuple(v.center.real() - v.scale,
                                       v.center.real() + v.scale,
                                       v.center.imag() - v.scale,
                                       v.center.imag() + v.scale);
             },
             "Extent tuple for matplotlib imshow(..., origin='lower').")
        .def("__repr__", [](const Viewport& v) {
            return "<cdx.Viewport center=(" + std::to_string(v.center.real()) +
                   "," + std::to_string(v.center.imag()) + ") scale=" +
                   std::to_string(v.scale) + " res=" +
                   std::to_string(v.resolution) + ">";
        });

    // ---- RenderSettings ----------------------------------------------------
    py::class_<RenderSettings>(m, "RenderSettings")
        .def(py::init<>())
        .def(py::init([](int max_iter, double escape_radius, double tol, int threads) {
                 RenderSettings s; s.max_iter = max_iter;
                 s.escape_radius = escape_radius; s.tol = tol;
                 s.threads = threads; return s;
             }),
             py::arg("max_iter") = 200,
             py::arg("escape_radius") = 2.0,
             py::arg("tol") = 1e-6,
             py::arg("threads") = 0)
        .def_readwrite("max_iter",      &RenderSettings::max_iter)
        .def_readwrite("escape_radius", &RenderSettings::escape_radius)
        .def_readwrite("tol",           &RenderSettings::tol)
        .def_readwrite("threads",       &RenderSettings::threads);

    // ---- Cycle -------------------------------------------------------------
    py::class_<Cycle>(m, "Cycle")
        .def(py::init<>())
        .def(py::init([](std::vector<Cplx> pts, int id) {
                 Cycle c; c.points = std::move(pts); c.id = id; return c;
             }),
             py::arg("points"), py::arg("id") = 1,
             "An attracting cycle; a fixed point is a cycle of length 1. "
             "Use complex(float('inf'), 0) for the point at infinity.")
        .def_readwrite("points", &Cycle::points)
        .def_readwrite("id",     &Cycle::id);

    // ---- chordal metric ----------------------------------------------------
    m.def("chordal_distance",
          [](Cplx z, Cplx w) {
              return chordal_distance(z.real(), z.imag(), w.real(), w.imag());
          },
          py::arg("z"), py::arg("w"),
          "Chordal (spherical) distance; infinity is an ordinary point.");

    // ---- CancelToken ---------------------------------------------------------
    py::class_<CancelToken, std::shared_ptr<CancelToken>>(m, "CancelToken")
        .def(py::init<>())
        .def("cancel", &CancelToken::cancel,
             "Requests that any render currently using this token stop at "
             "its next per-column check. Safe to call from any thread.")
        .def("reset", &CancelToken::reset,
             "Clears a previous cancel() so the token can be reused.")
        .def_property_readonly("is_cancelled", &CancelToken::is_cancelled)
        .def("__repr__", [](const CancelToken& t) {
            return std::string("<cdx.CancelToken cancelled=") +
                   (t.is_cancelled() ? "True>" : "False>");
        });

    // ---- detection (cdx/detection.hpp) -------------------------------------------
    py::class_<PreimageResult>(m, "PreimageResult")
        .def_readonly("levels", &PreimageResult::levels)
        .def_readonly("total", &PreimageResult::total)
        .def_readonly("capped", &PreimageResult::capped)
        .def_readonly("cancelled", &PreimageResult::cancelled)
        .def_readonly("max_residual", &PreimageResult::max_residual);
    py::class_<FinderResult>(m, "FinderResult")
        .def_readonly("converged", &FinderResult::converged)
        .def_readonly("cancelled", &FinderResult::cancelled)
        .def_readonly("kind", &FinderResult::kind)
        .def_readonly("a", &FinderResult::a)
        .def_readonly("z", &FinderResult::z)
        .def_readonly("critical_index", &FinderResult::critical_index)
        .def_readonly("period", &FinderResult::period)
        .def_readonly("preperiod", &FinderResult::preperiod)
        .def_readonly("p", &FinderResult::p)
        .def_readonly("q", &FinderResult::q)
        .def_readonly("multiplier", &FinderResult::multiplier)
        .def_readonly("iterations", &FinderResult::iterations)
        .def_readonly("residual", &FinderResult::residual)
        .def_readonly("method", &FinderResult::method)
        .def_readonly("message", &FinderResult::message)
        .def_property_readonly("certainty", &FinderResult::certainty)
        .def("__repr__", [](const FinderResult& r) {
            return "<cdx.FinderResult " + r.kind + (r.converged ? " a=(" + std::to_string(r.a.real()) +
                   "," + std::to_string(r.a.imag()) + ") " + r.certainty() : " failed: " + r.message) + ">";
        });
    auto cancel_ptr = [](std::shared_ptr<CancelToken> c) -> const std::atomic<bool>* {
        return c ? c->ptr() : nullptr;
    };
    m.def("preimages",
          [cancel_ptr](const RationalMap& map, Cplx a, Cplx w, int depth, int max_points,
                       std::shared_ptr<CancelToken> cancel) {
              py::gil_scoped_release release;
              return preimages(map, a, w, depth, max_points, cancel_ptr(cancel));
          },
          py::arg("map"), py::arg("a"), py::arg("w"), py::arg("depth"), py::arg("max_points") = 4096,
          py::arg("cancel") = nullptr,
          "Level-1..depth pre-images of w (complex('inf') for infinity); see cdx/detection.hpp.");
    m.def("choose_critical_index", &choose_critical_index, py::arg("map"), py::arg("a"),
          py::arg("budget") = 500);
    m.def("detected_period", &detected_period, py::arg("map"), py::arg("a"),
          py::arg("critical_index"), py::arg("budget") = 2000);
    m.def("find_centre",
          [cancel_ptr](const RationalMap& map, Cplx a0, int period, int critical_index,
                       std::shared_ptr<CancelToken> cancel) {
              py::gil_scoped_release release;
              return find_centre(map, a0, period, critical_index, cancel_ptr(cancel));
          },
          py::arg("map"), py::arg("a0"), py::arg("period"), py::arg("critical_index") = 0,
          py::arg("cancel") = nullptr);
    m.def("find_bifurcation",
          [cancel_ptr](const RationalMap& map, Cplx centre, int period, int p, int q,
                       int critical_index, std::shared_ptr<CancelToken> cancel) {
              py::gil_scoped_release release;
              return find_bifurcation(map, centre, period, p, q, critical_index, cancel_ptr(cancel));
          },
          py::arg("map"), py::arg("centre"), py::arg("period"), py::arg("p"), py::arg("q"),
          py::arg("critical_index") = 0, py::arg("cancel") = nullptr,
          "p = 0, q = 1: the component's root (lambda = 1).");
    m.def("find_misiurewicz",
          [cancel_ptr](const RationalMap& map, Cplx a0, int k, int p, int critical_index,
                       std::shared_ptr<CancelToken> cancel) {
              py::gil_scoped_release release;
              return find_misiurewicz(map, a0, k, p, critical_index, cancel_ptr(cancel));
          },
          py::arg("map"), py::arg("a0"), py::arg("preperiod"), py::arg("period"),
          py::arg("critical_index") = 0, py::arg("cancel") = nullptr);
    m.def("component_boundary",
          [cancel_ptr](const RationalMap& map, Cplx centre, int period, int critical_index,
                       int samples, std::shared_ptr<CancelToken> cancel) {
              py::gil_scoped_release release;
              return component_boundary(map, centre, period, critical_index, samples, cancel_ptr(cancel));
          },
          py::arg("map"), py::arg("centre"), py::arg("period"), py::arg("critical_index") = 0,
          py::arg("samples") = 128, py::arg("cancel") = nullptr);

    // ---- rational forms (cdx/forms.hpp) ----------------------------------------
    py::class_<RootCluster>(m, "RootCluster")
        .def(py::init([](Cplx point, int multiplicity) {
                 RootCluster r; r.point = point; r.multiplicity = multiplicity; return r;
             }), py::arg("point"), py::arg("multiplicity") = 1)
        .def_readwrite("point", &RootCluster::point)
        .def_readwrite("multiplicity", &RootCluster::multiplicity)
        .def_readwrite("spread", &RootCluster::spread)
        .def("__repr__", [](const RootCluster& r) {
            return "<cdx.RootCluster (" + std::to_string(r.point.real()) + "," +
                   std::to_string(r.point.imag()) + ") x" + std::to_string(r.multiplicity) + ">";
        });
    py::class_<PQReduction>(m, "PQReduction")
        .def_property_readonly("kind", [](const PQReduction& r) {
            switch (r.kind) {
                case PQReduction::Kind::Constant: return std::string("constant");
                case PQReduction::Kind::Moving: return std::string("moving");
                default: return std::string("none");
            }
        })
        .def_readonly("roots", &PQReduction::roots)
        .def_readonly("multiplicities", &PQReduction::multiplicities)
        .def_readonly("original_degree", &PQReduction::original_degree)
        .def_readonly("reduced_polynomial", &PQReduction::reduced_polynomial)
        .def_readonly("failure", &PQReduction::failure);

    py::class_<FactoredForm>(m, "FactoredForm")
        .def(py::init<>())
        .def_readwrite("k", &FactoredForm::k)
        .def_readwrite("zeros", &FactoredForm::zeros)
        .def_readwrite("poles", &FactoredForm::poles)
        .def_readwrite("cancelled", &FactoredForm::cancelled)
        .def_readonly("rel_tol", &FactoredForm::rel_tol)
        .def_readwrite("N", &FactoredForm::N)
        .def_readwrite("D", &FactoredForm::D)
        .def_readonly("residual", &FactoredForm::residual)
        .def("is_zero", &FactoredForm::is_zero)
        .def("numerator_degree", &FactoredForm::numerator_degree)
        .def("denominator_degree", &FactoredForm::denominator_degree)
        .def("degree", &FactoredForm::degree)
        .def("eval", &FactoredForm::eval, py::arg("z"))
        .def("expand", [](const FactoredForm& f) {
            std::vector<Cplx> N, D; f.expand(N, D); return py::make_tuple(N, D);
        }, "(N, D), ascending coefficients, multiplied out exactly.");
    py::class_<PrincipalPart>(m, "PrincipalPart")
        .def(py::init([](Cplx pole, std::vector<Cplx> r) {
                 PrincipalPart p; p.pole = pole; p.r = std::move(r); return p;
             }), py::arg("pole"), py::arg("r"))
        .def_readwrite("pole", &PrincipalPart::pole)
        .def_readwrite("r", &PrincipalPart::r, "r[s-1] multiplies 1/(z - pole)^s")
        .def_property_readonly("order", &PrincipalPart::order);
    py::class_<PartialFractions>(m, "PartialFractions")
        .def(py::init<>())
        .def_readwrite("poly", &PartialFractions::poly)
        .def_readwrite("parts", &PartialFractions::parts)
        .def("eval", &PartialFractions::eval, py::arg("z"))
        .def("expand", [](const PartialFractions& f) {
            std::vector<Cplx> N, D; f.expand(N, D); return py::make_tuple(N, D);
        }, "(N, D), ascending coefficients, over the common denominator.");
    m.def("root_clusters", &root_clusters, py::arg("coeffs"), py::arg("rel_tol") = 1e-8,
          "Distinct roots of a polynomial (ascending coefficients) with multiplicity.");
    m.def("factor_fraction", &factor_fraction, py::arg("N"), py::arg("D"), py::arg("rel_tol") = 1e-8);
    m.def("partial_fractions", &partial_fractions, py::arg("factored"));
    m.def("factored_form", &factored_form, py::arg("map"), py::arg("a"), py::arg("rel_tol") = 1e-8);
    m.def("partial_fraction_form", &partial_fraction_form, py::arg("map"), py::arg("a"),
          py::arg("rel_tol") = 1e-8);

    // ---- Renderer ----------------------------------------------------------
    py::class_<Renderer>(m, "Renderer")
        .def(py::init<>())
        .def(py::init<Map, Viewport, RenderSettings>(),
             py::arg("map"), py::arg("viewport"), py::arg("settings"))
        .def(py::init([](const std::string& family, Cplx param,
                         Cplx center, double scale, int resolution,
                         int max_iter, double escape_radius, int threads) {
                 Viewport v; v.center = center; v.scale = scale;
                 v.resolution = resolution;
                 RenderSettings s; s.max_iter = max_iter;
                 s.escape_radius = escape_radius; s.threads = threads;
                 return Renderer(Map(family_from_py(family), param), v, s);
             }),
             py::arg("family"), py::arg("param") = Cplx{0.0, 0.0},
             py::arg("center") = Cplx{0.0, 0.0},
             py::arg("scale") = 1.5,
             py::arg("resolution") = 800,
             py::arg("max_iter") = 200,
             py::arg("escape_radius") = 2.0,
             py::arg("threads") = 0,
             "Convenience constructor taking a family name and flat settings.")

        .def_property("map",      &Renderer::map,      &Renderer::set_map)
        .def_property("viewport", &Renderer::viewport, &Renderer::set_viewport)
        .def_property("settings", &Renderer::settings, &Renderer::set_settings)

        .def("zoom", &Renderer::zoom, py::arg("target"), py::arg("factor"),
             "Recentre on target and divide the half-width by factor.")
        .def_property_readonly("precision_floor", &Renderer::precision_floor,
             "Smallest half-width the double grid still resolves.")
        .def_property("_reconciled_parameter_path", &Renderer::reconciled_parameter_path,
             &Renderer::set_reconciled_parameter_path,
             "INTERNAL, not a user setting: True switches parameter / parameter_basin / "
             "parameter_period back to the old per-pixel attractor-reconciliation path, "
             "kept only as a test oracle and for A/B timing (see Renderer::"
             "set_reconciled_parameter_path).")

        .def("render_julia",
             [](const Renderer& r, std::shared_ptr<CancelToken> cancel,
                const std::vector<Cycle>& cycles) {
                 const std::atomic<bool>* cp = cancel ? cancel->ptr() : nullptr;
                 Image labels, escaped;
                 py::array_t<double> values_arr, labels_arr, escaped_arr;
                 {
                     py::gil_scoped_release release;   // let other threads run
                     Image img = r.render_julia(cp, cycles, &labels, &escaped);
                     py::gil_scoped_acquire acquire;
                     values_arr = image_to_numpy(std::move(img));
                     labels_arr = image_to_numpy(std::move(labels));
                     escaped_arr = image_to_numpy(std::move(escaped));
                 }
                 return py::make_tuple(values_arr, labels_arr, escaped_arr);
             },
             py::arg("cancel") = nullptr, py::arg("cycles") = std::vector<Cycle>{},
             "Julia set of the bound map -- TWO PATHS (see Renderer::render_julia's "
             "own doc comment): a CERTIFIED polynomial (Renderer.polynomial_"
             "escape_certified... see the module-level cdx.polynomial_escape_"
             "certified) ignores `cycles` entirely and returns today's smooth "
             "escape-time values (0 = never escaped) with an all-zero labels "
             "array (no basin concept there); a RATIONAL map (has poles) needs "
             "`cycles` (cdx.find_attractors' own output, including infinity when "
             "it's attracting) and returns (smooth chordal approach-rate values, "
             "0 = unresolved; labels = which attractor's Cycle.id each pixel "
             "reached, 0 = unresolved) -- the SAME (primary, shading-channel) "
             "split render_basin already returns, for the SAME reason (per-basin "
             "hue + rate-based shading). Returns (values, labels, escaped): `escaped` "
             "is 1.0 where the pixel escaped/resolved -- THE escape status; the "
             "smooth value is a shade only and may be <= 0 for fast escapes. "
             "Pass a CancelToken to make this "
             "interruptible from another thread; on cancellation the (partial) "
             "result should be discarded, not displayed.")

        .def("set_pixel_mask",
             [](Renderer& r, py::object mask) {
                 if (mask.is_none()) { r.set_pixel_mask(nullptr); return; }
                 auto arr = mask.cast<py::array_t<std::uint8_t, py::array::c_style>>();
                 const int res = r.viewport().resolution;
                 if (arr.ndim() != 2 || arr.shape(0) != res || arr.shape(1) != res)
                     throw std::invalid_argument("mask must be a C-contiguous (resolution, resolution) uint8 array");
                 r.set_pixel_mask(arr.data());
             },
             py::arg("mask"), py::keep_alive<1, 2>(),
             "Fix-up passes (app/gpu): compute only pixels where mask != 0 "
             "(row 0 at the bottom); the rest stay at each mode's empty value. "
             "Each computed pixel equals a full render's. None clears it. The "
             "renderer keeps the array alive.")
        .def("escape_time_plan",
             [](const Renderer& r, bool parameter_plane, ParameterStrategy strategy,
                int critical_index) {
                 const EscapeTimePlan p = r.escape_time_plan(parameter_plane, strategy, critical_index);
                 py::dict d;
                 d["ok"] = p.ok;
                 d["reason"] = p.reason;
                 d["degree"] = p.degree;
                 d["r_user"] = p.r_user;
                 d["coeffs"] = p.coeffs;
                 d["R2"] = p.R2;
                 d["offset"] = p.offset;
                 d["log_lead"] = p.log_lead;
                 d["z_terms"] = p.z_terms;
                 d["a_terms"] = p.a_terms;
                 d["coef_in_a"] = p.coef_in_a;
                 d["seeds"] = p.seeds;
                 d["unicritical"] = p.unicritical;
                 d["critical_index"] = p.critical_index;
                 d["greens_ok"] = p.greens_ok;
                 d["greens_seed"] = p.greens_seed;
                 d["crit_ok"] = p.crit_ok;
                 d["all_critical"] = p.all_critical;
                 return d;
             },
             py::arg("parameter_plane"), py::arg("strategy") = ParameterStrategy::Slowest,
             py::arg("critical_index") = 0,
             "What the GPU port needs to reproduce the certified-polynomial escape-time "
             "paths of render_julia / render_parameter: a dict (see the C++ "
             "EscapeTimePlan). ok=False with a reason when a shader cannot reproduce it.")
        .def("render_parameter",
             [](const Renderer& r, std::shared_ptr<CancelToken> cancel,
                ParameterStrategy strategy, int critical_index) {
                 const std::atomic<bool>* cp = cancel ? cancel->ptr() : nullptr;
                 Image escaped;
                 py::array_t<double> arr, escaped_arr;
                 {
                     py::gil_scoped_release release;
                     Image img = r.render_parameter(cp, strategy, critical_index, &escaped);
                     py::gil_scoped_acquire acquire;
                     arr = image_to_numpy(std::move(img));
                     escaped_arr = image_to_numpy(std::move(escaped));
                 }
                 return py::make_tuple(arr, escaped_arr);
             },
             py::arg("cancel") = nullptr, py::arg("strategy") = ParameterStrategy::Slowest,
             py::arg("critical_index") = 0,
             "Parameter plane (Mandelbrot / multibrot / McMullenbrot / a Custom "
             "rational family). TWO PATHS (see Renderer::render_parameter's own "
             "doc comment): a CERTIFIED polynomial is escape-time of its FREE "
             "critical orbits -- one orbit for z^d + a (strategy ignored), every "
             "free orbit combined by `strategy` when there are several (Slowest: "
             "0 iff some orbit is bounded; Fastest: 0 iff none escapes, the "
             "connectedness locus; PerCritical: the critical_index orbit). A "
             "RATIONAL map (has poles) is sphere-aware and multi-critical: EVERY "
             "free critical point is classified against the complete attractor "
             "set (fixed point, cycle, or infinity), and `strategy` (a "
             "ParameterStrategy) combines their smooth chordal rates into the "
             "one value each pixel gets; escape_radius plays no role there at "
             "all. `critical_index` only matters for ParameterStrategy.PerCritical. "
             "Returns (values, escaped): `escaped` is 1.0 where the pixel escaped/"
             "resolved under `strategy` (Slowest: every free orbit; Fastest: any; "
             "PerCritical: the selected one) -- THE escape status; values may be "
             "any real number (0 where not escaped).")

        .def("render_parameter_basin",
             [](const Renderer& r, std::shared_ptr<CancelToken> cancel) {
                 const std::atomic<bool>* cp = cancel ? cancel->ptr() : nullptr;
                 Image unresolved, certain;
                 py::array_t<double> counts_arr, unresolved_arr, certain_arr;
                 {
                     py::gil_scoped_release release;
                     Image img = r.render_parameter_basin(cp, &unresolved, &certain);
                     py::gil_scoped_acquire acquire;
                     counts_arr = image_to_numpy(std::move(img));
                     unresolved_arr = image_to_numpy(std::move(unresolved));
                     certain_arr = image_to_numpy(std::move(certain));
                 }
                 return py::make_tuple(counts_arr, unresolved_arr, certain_arr);
             },
             py::arg("cancel") = nullptr,
             "Parameter_basin: each pixel is a parameter value; returns (counts, "
             "unresolved, certain). counts is the NUMBER OF DISTINCT ATTRACTING "
             "CYCLES the map has at that parameter (infinity counts as one when "
             "it's the limit of a critical orbit, or an algebraically-injected "
             "fixed point -- see cdx.complete_attractors); unresolved is how many "
             "of that pixel's critical orbits are explained by NO attractor in "
             "the complete set (Siegel/Herman/parabolic land here, tracked "
             "separately -- never silently folded into counts, and already "
             "reconciled against injected fixed points: an orbit that failed to "
             "close numerically but actually landed on one is not counted here); "
             "certain is how many of that pixel's counted cycles are CERTAIN -- "
             "algebraically injected fixed points, not numerically-discovered "
             "closures still subject to a finite search budget/tolerance (see "
             "app.color.color_parameter_basin's own use of this for its display "
             "policy: a certain attractor is shown as confirmed even when "
             "unresolved > count overall). Escape-radius-free. Requires a "
             "Custom-wrapped map (see Renderer::render_parameter_basin's own doc "
             "comment) -- degrades to an honest all-zero (counts, unresolved, "
             "certain) triple otherwise, rather than guessing.")

        .def("render_parameter_period",
             [](const Renderer& r, CriticalPointFamily seed_family, int n,
                std::shared_ptr<CancelToken> cancel, int critical_index) {
                 const std::atomic<bool>* cp = cancel ? cancel->ptr() : nullptr;
                 Image undetermined, is_infinity, mixed;
                 py::array_t<double> periods_arr, undetermined_arr, is_infinity_arr, mixed_arr;
                 {
                     py::gil_scoped_release release;
                     Image img = r.render_parameter_period(seed_family, n, cp, &undetermined,
                                                           &is_infinity, critical_index, &mixed);
                     py::gil_scoped_acquire acquire;
                     periods_arr = image_to_numpy(std::move(img));
                     undetermined_arr = image_to_numpy(std::move(undetermined));
                     is_infinity_arr = image_to_numpy(std::move(is_infinity));
                     mixed_arr = image_to_numpy(std::move(mixed));
                 }
                 return py::make_tuple(periods_arr, undetermined_arr, is_infinity_arr, mixed_arr);
             },
             py::arg("seed_family"), py::arg("n"), py::arg("cancel") = nullptr,
             py::arg("critical_index") = 0,
             "Parameter_period: each pixel is a parameter value; returns (periods, "
             "undetermined, is_infinity, mixed). periods is the PERIOD (measured "
             "in the raw z-plane -- see per_seed_outcomes, never a symmetry "
             "quotient) of the attracting cycle a TRACKED critical orbit converges "
             "to. `seed_family` picks the seeds: FromMap (the map's own free "
             "critical points; the period of the one selected by critical_index) "
             "for any map, or RelaxedNewtonPower (closed form, `n` = the power) "
             "ONLY for a map cdx.relaxed_newton_power_n recognises. undetermined "
             "is 1.0 where the tracked orbit did not resolve within budget (a "
             "genuine residual -- Siegel/Herman/parabolic -- never a fabricated "
             "period); is_infinity is 1.0 where the resolved cycle is the point at "
             "infinity, kept OUT of `periods`' own value. At most one of the two "
             "is ever 1.0 for the same pixel. mixed (FromMap only) is 1.0 where "
             "the resolved free critical orbits reached different cycles. "
             "Escape-radius-free. Requires a Custom-wrapped map -- degrades to an "
             "honest all-undetermined image otherwise.")

        .def("render_parameter_targets",
             [](const Renderer& r, const std::string& seed,
                const std::vector<std::pair<std::string, std::string>>& targets, double tol,
                std::shared_ptr<CancelToken> cancel, const std::string& seed_kind, int seed_index) {
                 TargetSeed sd;
                 const std::string k = trim_lower(seed_kind);
                 if (k == "expression" || k.empty()) {
                     sd.kind = TargetSeed::Kind::Expression;
                     sd.expr = compile_or_throw(seed, "seed");
                 } else if (k == "critical_point") {
                     sd.kind = TargetSeed::Kind::FreeCriticalPoint;
                 } else if (k == "critical_value") {
                     sd.kind = TargetSeed::Kind::CriticalValue;
                 } else {
                     throw py::value_error("seed_kind must be expression, critical_point or critical_value");
                 }
                 sd.index = seed_index;
                 const std::vector<Target> ts = parse_targets(targets);
                 const std::atomic<bool>* cp = cancel ? cancel->ptr() : nullptr;
                 TargetsResult res;
                 {
                     py::gil_scoped_release release;
                     res = r.render_parameter_targets(sd, ts, tol, cp);
                 }
                 return targets_to_python(std::move(res));
             },
             py::arg("seed") = "0", py::arg("targets"), py::arg("tol") = 1e-8,
             py::arg("cancel") = nullptr, py::arg("seed_kind") = "expression",
             py::arg("seed_index") = 0,
             "Targets (fate) colouring, parameter plane. Each pixel is a parameter a; "
             "the seed (an expression in a, or with seed_kind critical_point / "
             "critical_value the free critical point / its image with critical_index "
             "seed_index) is iterated max_iter steps and classified against `targets`, "
             "a list of (value, match): value an expression in a or 'inf'/'\u221e', "
             "match 'converges' (onto an attracting cycle with a point chordally "
             "within tol of the value) or 'lands' (some iterate z_n, n >= 1, within "
             "tol). Returns (labels, smooth, period, conflicts): labels the first "
             "matching row's index, -1 = another attracting cycle, -2 = undecided; "
             "smooth the smooth iteration count; period the settled cycle's period "
             "(0 if none); conflicts the number of pixels where two or more rows "
             "matched.")

        .def("render_julia_targets",
             [](const Renderer& r, const std::vector<std::pair<std::string, std::string>>& targets,
                double tol, std::shared_ptr<CancelToken> cancel) {
                 const std::vector<Target> ts = parse_targets(targets);
                 const std::atomic<bool>* cp = cancel ? cancel->ptr() : nullptr;
                 TargetsResult res;
                 {
                     py::gil_scoped_release release;
                     res = r.render_julia_targets(ts, tol, cp);
                 }
                 return targets_to_python(std::move(res));
             },
             py::arg("targets"), py::arg("tol") = 1e-8, py::arg("cancel") = nullptr,
             "Targets (fate) colouring, dynamical plane: the seed is the pixel z, the "
             "targets are evaluated once at the bound parameter. Same targets format "
             "and return value as render_parameter_targets. A composed map has no "
             "compiled form: every pixel is undecided (-2).")

        .def("render_julia_lyapunov",
             [](const Renderer& r, int burn_in, int n, const std::string& metric, bool exact,
                std::shared_ptr<CancelToken> cancel) {
                 LyapunovOptions o{burn_in, n, parse_lyapunov_metric(metric), exact};
                 const std::atomic<bool>* cp = cancel ? cancel->ptr() : nullptr;
                 LyapunovImages res;
                 {
                     py::gil_scoped_release release;
                     res = r.render_julia_lyapunov(o, cp);
                 }
                 return py::make_tuple(image_to_numpy(std::move(res.chi)),
                                       image_to_numpy(std::move(res.kind)),
                                       image_to_numpy(std::move(res.period)));
             },
             py::arg("burn_in") = 100, py::arg("n") = 1000, py::arg("metric") = "spherical",
             py::arg("exact") = true, py::arg("cancel") = nullptr,
             "Lyapunov exponent per pixel, dynamical plane: (chi, kind, period). chi is "
             "exact (1/p) log|lambda| where an attracting cycle resolves (kind 1), else "
             "the finite-time mean of log f# (kind 0); -inf superattracting (kind 2), "
             "NaN undefined (kind 3). Row 0 at the bottom.")
        .def("render_parameter_lyapunov",
             [](const Renderer& r, int burn_in, int n, const std::string& metric,
                const std::string& strategy, int critical_index, bool exact,
                std::shared_ptr<CancelToken> cancel) {
                 LyapunovOptions o{burn_in, n, parse_lyapunov_metric(metric), exact};
                 const std::string k = trim_lower(strategy);
                 LyapunovCombine c;
                 if (k == "max") c = LyapunovCombine::Max;
                 else if (k == "min") c = LyapunovCombine::Min;
                 else if (k == "per_critical" || k == "percritical") c = LyapunovCombine::PerCritical;
                 else throw py::value_error("strategy must be 'max', 'min' or 'per_critical', not '" +
                                            strategy + "'");
                 const std::atomic<bool>* cp = cancel ? cancel->ptr() : nullptr;
                 LyapunovImages res;
                 {
                     py::gil_scoped_release release;
                     res = r.render_parameter_lyapunov(o, c, critical_index, cp);
                 }
                 return py::make_tuple(image_to_numpy(std::move(res.chi)),
                                       image_to_numpy(std::move(res.kind)),
                                       image_to_numpy(std::move(res.period)),
                                       image_to_numpy(std::move(res.critical)));
             },
             py::arg("burn_in") = 100, py::arg("n") = 1000, py::arg("metric") = "spherical",
             py::arg("strategy") = "max", py::arg("critical_index") = 0, py::arg("exact") = true,
             py::arg("cancel") = nullptr,
             "Lyapunov exponent per pixel, parameter plane, over the free critical "
             "orbits: (chi, kind, period, critical). strategy 'max' (default), 'min' or "
             "'per_critical' (critical_index, clamped). critical: the label the value "
             "came from, -1 where there is none.")

        .def("render_parameter_lyapunov_exponent",
             [](const Renderer& r, int samples, std::uint64_t seed, std::shared_ptr<CancelToken> cancel) {
                 const std::atomic<bool>* cp = cancel ? cancel->ptr() : nullptr;
                 Image se, ex, L;
                 {
                     py::gil_scoped_release release;
                     L = r.render_parameter_lyapunov_exponent(samples, seed, &se, &ex, cp);
                 }
                 return py::make_tuple(image_to_numpy(std::move(L)), image_to_numpy(std::move(se)),
                                       image_to_numpy(std::move(ex)));
             },
             py::arg("samples") = 2000, py::arg("seed") = 0x5eed1a9u, py::arg("cancel") = nullptr,
             "L(a) per parameter pixel: (L, std_error, exact). Exact for a certified "
             "polynomial, else the backward-orbit estimate with the same seed at every pixel.")

        .def("render_basin",
             [](const Renderer& r, const std::vector<Cycle>& cycles,
                std::shared_ptr<CancelToken> cancel) {
                 const std::atomic<bool>* cp = cancel ? cancel->ptr() : nullptr;
                 Image iterations;
                 py::array_t<double> labels_arr, iterations_arr;
                 {
                     py::gil_scoped_release release;
                     Image img = r.render_basin(cycles, &iterations, cp);
                     py::gil_scoped_acquire acquire;
                     labels_arr = image_to_numpy(std::move(img));
                     iterations_arr = image_to_numpy(std::move(iterations));
                 }
                 return py::make_tuple(labels_arr, iterations_arr);
             },
             py::arg("cycles"), py::arg("cancel") = nullptr,
             "Basin classification (chordal metric). Returns (labels, "
             "iterations): labels is 0 for unresolved pixels, else the "
             "cycle id; iterations is the per-pixel iteration count it "
             "took to resolve (not a meaningful 'convergence speed' where "
             "labels==0 -- see Renderer::render_basin's own doc comment). "
             "For basin SHADING: hue from labels, brightness from "
             "iterations (see app/color.py's color_basin).")

        .def("render_greens",
             [](const Renderer& r, std::shared_ptr<CancelToken> cancel,
                const std::vector<Cycle>& cycles, GreensPotential potential) {
                 const std::atomic<bool>* cp = cancel ? cancel->ptr() : nullptr;
                 Image exact;
                 py::array_t<double> values_arr, exact_arr;
                 {
                     py::gil_scoped_release release;
                     Image img = r.render_greens(cp, cycles, potential, &exact);
                     py::gil_scoped_acquire acquire;
                     values_arr = image_to_numpy(std::move(img));
                     exact_arr = image_to_numpy(std::move(exact));
                 }
                 return py::make_tuple(values_arr, exact_arr);
             },
             py::arg("cancel") = nullptr, py::arg("cycles") = std::vector<Cycle>{},
             py::arg("potential") = GreensPotential::Pragmatic,
             "Green's function (dynamical potential) -- TWO PATHS (see Renderer::"
             "render_greens' own doc comment): a CERTIFIED polynomial ignores "
             "`cycles`/`potential` entirely and returns today's G_f(z) = lim "
             "d^-n log+|f^n(z)|, normalized at each pixel's own escape "
             "iteration (0 = never escaped), with an all-zero exact array; a "
             "RATIONAL map needs `cycles` (cdx.find_attractors' own output) "
             "and returns (potential values, exact) where `potential` selects "
             "GreensPotential.Pragmatic (smooth chordal approach-rate, the "
             "SAME quantity render_julia's own rational path computes) or "
             "GreensPotential.Conformal (log|phi(z)| for the Boettcher/"
             "Koenigs coordinate, estimated numerically; falls back to "
             "Pragmatic -- flagged via exact==0 -- when the orbit's own local "
             "behaviour is too close to parabolic to classify). exact is 1 "
             "where Conformal was genuinely computed, 0 where it fell back "
             "(meaningless for Pragmatic, which has no such fallback).")

        .def("render_parameter_greens",
             [](const Renderer& r, std::shared_ptr<CancelToken> cancel,
                GreensPotential potential) {
                 const std::atomic<bool>* cp = cancel ? cancel->ptr() : nullptr;
                 Image exact;
                 py::array_t<double> values_arr, exact_arr;
                 {
                     py::gil_scoped_release release;
                     Image img = r.render_parameter_greens(cp, potential, &exact);
                     py::gil_scoped_acquire acquire;
                     values_arr = image_to_numpy(std::move(img));
                     exact_arr = image_to_numpy(std::move(exact));
                 }
                 return py::make_tuple(values_arr, exact_arr);
             },
             py::arg("cancel") = nullptr, py::arg("potential") = GreensPotential::Pragmatic,
             "The family escape-rate function on the PARAMETER plane (G_M(c) "
             "for the quadratic family) -- a DIFFERENT function on a "
             "DIFFERENT space from render_greens: the pixel is a parameter, "
             "the orbit starts at THAT parameter's critical point (like "
             "render_parameter), and the accumulated quantity is that "
             "critical orbit's escape rate.");

    // ---- analysis layer ------------------------------------------------------
    py::class_<FindAttractorsOptions>(m, "FindAttractorsOptions")
        .def(py::init<>())
        .def_readwrite("burn_in",           &FindAttractorsOptions::burn_in)
        .def_readwrite("max_period",        &FindAttractorsOptions::max_period)
        .def_readwrite("tol",               &FindAttractorsOptions::tol)
        .def_readwrite("inf_cutoff",        &FindAttractorsOptions::inf_cutoff)
        .def_readwrite("verify_multiplier", &FindAttractorsOptions::verify_multiplier)
        .def_readwrite("confirm_weakly_attracting", &FindAttractorsOptions::confirm_weakly_attracting)
        .def_readwrite("loose_tol",              &FindAttractorsOptions::loose_tol)
        .def_readwrite("extended_max_period",    &FindAttractorsOptions::extended_max_period)
        .def_readwrite("newton_iterations",      &FindAttractorsOptions::newton_iterations)
        .def_readwrite("attracting_margin",      &FindAttractorsOptions::attracting_margin);

    m.def("find_attractors", &find_attractors, py::arg("map"), py::arg("a"),
          py::arg("opts") = FindAttractorsOptions{},
          "Discovers attracting cycles via critical orbits (Fatou's theorem). "
          "Returns a list of Cycle, ready to pass to Renderer.render_basin. "
          "PURELY critical-seeded -- a finite-budget numerical search, not a "
          "completeness guarantee; prefer complete_attractors for any real "
          "consumer that wants the full attractor set (see its own doc "
          "comment). This is kept as its own, unreconciled function because "
          "some callers -- and this project's own tests -- specifically want "
          "the plain critical-seeded algorithm's own behavior.");

    m.def("complete_attractors", &complete_attractors, py::arg("map"), py::arg("a"),
          py::arg("opts") = FindAttractorsOptions{},
          "find_attractors' own critical-seeded cycles, UNIONED with every "
          "algebraically-attracting fixed point map.fixed_points(a) reports "
          "(|multiplier| < 1, including infinity) that no critical-seeded "
          "cycle already represents -- see the C++ analysis.hpp doc comment "
          "for why find_attractors alone is not a completeness guarantee. "
          "This is what the fact sheet, basin classification, and "
          "Parameter_basin all actually use for 'the attractor set'.");

    py::class_<SeedOutcome>(m, "SeedOutcome")
        .def_readonly("period",      &SeedOutcome::period)
        .def_readonly("is_infinity", &SeedOutcome::is_infinity)
        .def_readonly("resolved",    &SeedOutcome::resolved)
        .def_readonly("cycle",       &SeedOutcome::cycle);

    m.def("per_seed_outcomes", &per_seed_outcomes, py::arg("seeds"), py::arg("map"), py::arg("a"),
          py::arg("opts") = FindAttractorsOptions{},
          "What did EACH seed's own orbit converge to, one SeedOutcome per "
          "seed, in order -- NOT the deduplicated attractor SET find_"
          "attractors/complete_attractors return (see the C++ doc comment "
          "for a measured example of why those are the wrong tool for this "
          "question: the algebraic union can attribute a fixed point to a "
          "seed that never actually reaches it, and a map can have several "
          "SIMULTANEOUSLY attracting cycles from different critical points). "
          "resolved=False means a genuine residual (Siegel/Herman/parabolic) "
          "-- period/is_infinity are meaningless (left at 0/False) in that "
          "case, never a fabricated period. period is measured in the raw "
          "z-plane, never a symmetry quotient. This is what Renderer."
          "render_parameter_period uses per pixel.");

    m.def("polynomial_escape_radius", &polynomial_escape_radius, py::arg("coeffs"),
          "Certified escape radius rho of the polynomial with these ASCENDING "
          "coefficients: the positive root of |a_d| r^d - sum_{k<d} |a_k| r^k - r. "
          "Any orbit with |z| > rho escapes to infinity. Every polynomial "
          "escape-time path escapes at max(rho, settings.escape_radius).");

    m.def("polynomial_escape_certified", &polynomial_escape_certified, py::arg("map"),
          "True iff `map` has no poles anywhere (structurally -- independent of the "
          "parameter) and degree >= 2, in which case infinity is ALWAYS "
          "superattracting and a fixed |z|>R escape radius is a provably "
          "forward-invariant trap -- the condition that makes the classical "
          "polynomial escape-time fast path valid, not just fast. False for any "
          "map with a pole (even one whose infinity happens to be attracting too, "
          "e.g. mcmullen -- see this function's own C++ doc comment for why).");

    py::class_<WadaStats>(m, "WadaStats")
        .def(py::init<>())
        .def_readwrite("n_basins",            &WadaStats::n_basins)
        .def_readwrite("unresolved_fraction", &WadaStats::unresolved_fraction)
        .def_readwrite("boundary_fraction",   &WadaStats::boundary_fraction)
        .def_readwrite("wada_fraction",       &WadaStats::wada_fraction)
        .def_readwrite("radius_px",           &WadaStats::radius_px);

    m.def("wada_diagnostic",
          [](py::array_t<double, py::array::c_style | py::array::forcecast> labels,
             double radius_fraction) {
              return wada_diagnostic(numpy_to_image(labels), radius_fraction);
          },
          py::arg("labels"), py::arg("radius_fraction") = 0.004,
          "Wada-boundary signatures on a basin label image (the array "
          "Renderer.render_basin returns). radius_fraction scales with "
          "resolution deliberately -- see WadaStats.wada_fraction's doc "
          "comment for why the trend across resolutions is the signal, "
          "not the absolute value at one setting.");

    py::class_<HausdorffResult>(m, "HausdorffResult")
        .def(py::init<>())
        .def_readwrite("chordal",                   &HausdorffResult::chordal)
        .def_readwrite("euclidean",                 &HausdorffResult::euclidean)
        .def_readwrite("chordal_julia_to_target",    &HausdorffResult::chordal_julia_to_target)
        .def_readwrite("chordal_target_to_julia",    &HausdorffResult::chordal_target_to_julia)
        .def_readwrite("euclidean_julia_to_target",  &HausdorffResult::euclidean_julia_to_target)
        .def_readwrite("euclidean_target_to_julia",  &HausdorffResult::euclidean_target_to_julia);

    m.def("hausdorff_distance", &hausdorff_distance,
          py::arg("julia_points"), py::arg("target_points"), py::arg("max_points") = 4000,
          "Symmetric Hausdorff distance (chordal and Euclidean) between two "
          "point sets, with all four directed distances also on the result -- "
          "large julia_to_target means spurious structure, large "
          "target_to_julia means missed boundary.");

    m.def("extract_boundary_points",
          [](py::array_t<double, py::array::c_style | py::array::forcecast> labels,
             const Viewport& view) {
              return extract_boundary_points(numpy_to_image(labels), view);
          },
          py::arg("labels"), py::arg("view"),
          "Basin-label image (the array Renderer.render_basin returns) "
          "boundary pixels as complex points -- how julia_points is "
          "obtained in practice for hausdorff_distance.");

    py::class_<DynamicalFacts::AttractingCycle>(m, "AttractingCycle")
        .def(py::init<>())
        .def_readwrite("points",     &DynamicalFacts::AttractingCycle::points)
        .def_readwrite("period",     &DynamicalFacts::AttractingCycle::period)
        .def_readwrite("multiplier", &DynamicalFacts::AttractingCycle::multiplier);

    py::class_<DynamicalFacts>(m, "DynamicalFacts")
        .def(py::init<>())
        .def_readwrite("degree",            &DynamicalFacts::degree)
        .def_readwrite("critical_points",   &DynamicalFacts::critical_points)
        .def_readwrite("attracting_cycles", &DynamicalFacts::attracting_cycles)
        .def_readwrite("pole_locations",    &DynamicalFacts::pole_locations)
        .def_readwrite("pole_orders",       &DynamicalFacts::pole_orders)
        .def_readwrite("fixed_points",      &DynamicalFacts::fixed_points);

    m.def("dynamical_facts", &dynamical_facts, py::arg("map"), py::arg("a"),
          py::arg("opts") = FindAttractorsOptions{},
          "Bundles degree, critical_points, pole locations/orders, "
          "fixed_points and find_attractors' attracting cycles (each with "
          "period and multiplier) into one report -- the data-extraction "
          "call app.session wraps for the sandbox UI.");

    // ---- Lyapunov exponents (cdx/lyapunov.hpp) -------------------------------
    py::class_<LyapunovOrbit>(m, "LyapunovOrbit")
        .def_readonly("value", &LyapunovOrbit::value,
                      "Finite-time chi; -inf when superattracting, NaN on bad input.")
        .def_readonly("terms", &LyapunovOrbit::terms)
        .def_readonly("superattracting", &LyapunovOrbit::superattracting)
        .def_readonly("escaped", &LyapunovOrbit::escaped)
        .def_readonly("nan", &LyapunovOrbit::nan)
        .def_property_readonly("last", [](const LyapunovOrbit& r) { return chart_to_plane(r.last); },
                               "z_N (complex(inf, 0) for infinity).");

    m.def("lyapunov_orbit",
          [](const RationalMap& map, Cplx a, Cplx z0, int burn_in, int n,
             const std::string& metric) {
              const LyapunovMetric mt = parse_lyapunov_metric(metric);
              const SphereFraction f = SphereFraction::from_map(map, a);
              py::gil_scoped_release release;
              return lyapunov_orbit(f, chart_point(z0), burn_in, n, mt);
          },
          py::arg("map"), py::arg("a"), py::arg("z0"), py::arg("burn_in") = 100,
          py::arg("n") = 1000, py::arg("metric") = "spherical",
          "Finite-time Lyapunov exponent of z0's orbit: the mean of log f#(z_k) "
          "(spherical) or log|f'(z_k)| (euclidean) over k = burn_in .. n-1.");
    py::class_<LyapunovExponent>(m, "LyapunovExponent")
        .def_readonly("value", &LyapunovExponent::value)
        .def_readonly("std_error", &LyapunovExponent::std_error)
        .def_readonly("samples", &LyapunovExponent::samples)
        .def_readonly("exact", &LyapunovExponent::exact)
        .def_readonly("demarco", &LyapunovExponent::demarco)
        .def_readonly("ok", &LyapunovExponent::ok);
    py::class_<DeMarcoParts>(m, "DeMarcoParts")
        .def_readonly("d", &DeMarcoParts::d)
        .def_readonly("sum_G", &DeMarcoParts::sum_G)
        .def_readonly("log_kappa", &DeMarcoParts::log_kappa)
        .def_readonly("kappa_mismatch", &DeMarcoParts::kappa_mismatch)
        .def_readonly("log_res", &DeMarcoParts::log_res)
        .def_readonly("log_res_relative", &DeMarcoParts::log_res_relative)
        .def_readonly("finite_critical", &DeMarcoParts::finite_critical)
        .def_readonly("infinite_critical", &DeMarcoParts::infinite_critical)
        .def_readonly("ok", &DeMarcoParts::ok)
        .def_readonly("failure", &DeMarcoParts::failure);
    m.def("demarco_parts",
          [](const RationalMap& map, Cplx a) {
              py::gil_scoped_release release;
              return demarco_parts(map, a);
          },
          py::arg("map"), py::arg("a"),
          "The pieces of DeMarco's formula at a: sum of G_F over the plain critical lifts, "
          "log|kappa| (and its mismatch between two generic points), log|Res F|.");
    m.def("lyapunov_exact_rational",
          [](const RationalMap& map, Cplx a) {
              py::gil_scoped_release release;
              return lyapunov_exact_rational(map, a);
          },
          py::arg("map"), py::arg("a"),
          "L(f) exactly for any rational map by DeMarco's formula; .ok is False at a "
          "degenerate parameter (Res F = 0).");
    m.def("exact_lyapunov_exponent",
          [](const RationalMap& map, Cplx a, int max_iter) {
              py::gil_scoped_release release;
              return exact_lyapunov_exponent(map, a, max_iter);
          },
          py::arg("map"), py::arg("a"), py::arg("max_iter") = 10000,
          "L(f) exactly: the polynomial formula for a polynomial, else DeMarco's.");
    m.def("log_abs_homogeneous_resultant", &log_abs_homogeneous_resultant,
          py::arg("N"), py::arg("D"), py::arg("d"),
          "log|Res(N^h, D^h)| (Sylvester; |Res(z^d, w^d)| = 1).");
    m.def("polynomial_lyapunov_exponent",
          [](const RationalMap& map, Cplx a, int max_iter) {
              py::gil_scoped_release release;
              return polynomial_lyapunov_exponent(map, a, max_iter);
          },
          py::arg("map"), py::arg("a"), py::arg("max_iter") = 10000,
          "L(f) = log d + sum over finite critical points (with multiplicity) of "
          "G_f(c), exactly; .ok is False when f is not a polynomial at a.");
    m.def("estimate_lyapunov_exponent",
          [](const RationalMap& map, Cplx a, int samples, int burn_in, std::uint64_t seed, Cplx w0) {
              py::gil_scoped_release release;
              return estimate_lyapunov_exponent(map, a, samples, burn_in, seed, w0);
          },
          py::arg("map"), py::arg("a"), py::arg("samples") = 2000, py::arg("burn_in") = 50,
          py::arg("seed") = 0x5eed1a9u,
          py::arg("w0") = Cplx(0.3141592653589793, 0.2718281828459045),
          "L(f) estimated as the mean of log f# along a random backward orbit "
          "(the same random stream for the same seed); .std_error by batch means.");
    m.def("spherical_derivative",
          [](const RationalMap& map, Cplx a, Cplx z) {
              const SphereFraction f = SphereFraction::from_map(map, a);
              ChartPoint p = chart_point(z);
              double t;
              sphere_step(f, p, LyapunovMetric::Spherical, t);
              return std::exp(t);
          },
          py::arg("map"), py::arg("a"), py::arg("z"),
          "f#(z) = |f'(z)|(1+|z|^2)/(1+|f(z)|^2), finite at poles and at infinity.");
}
