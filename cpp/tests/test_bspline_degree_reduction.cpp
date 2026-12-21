// Degree reduction of a B-spline.
//
// Oracles. Reduction is exact on a spline that is truly of the lower degree, so reducing an
// elevated spline must give the original mapping and knot vector back; on a spline that is not,
// the properties the construction guarantees are checked (the end values, the multiplicities, the
// interpolation of the breakpoints in the Bezier form), not a value. The mappings are compared by
// their exact-rational evaluation (bspline_exact_eval.hpp).
//
// Tolerances. Reduction has no derived accuracy bound, so it keeps the conservative tier of
// `pantr::tolerance` times the control-point scale (a long accumulation, or a condition number up
// to about 1e3).
#include <doctest/doctest.h>

#include "bspline_degree_test_support.hpp"
#include "bspline_test_support.hpp"

#include <pantr/bspline/bspline.hpp>
#include <pantr/bspline/degree.hpp>
#include <pantr/core/binomial.hpp>
#include <pantr/core/errors.hpp>
#include <pantr/tolerance.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace bs = pantr::bspline;
namespace oracle = bspline_oracle;
using bspline_degree_test::Case1D;
using bspline_degree_test::elevate;
using bspline_degree_test::kCases;
using bspline_degree_test::multiplicities;
using bspline_degree_test::reduce;
using bspline_test::clamped;
using bspline_test::Dir;
using bspline_test::exact_difference;
using bspline_test::knots_of;
using bspline_test::make_spline;
using bspline_test::message_of;
using bspline_test::periodic_knots;
using bspline_test::same_space;
using bspline_test::sp;
using bspline_test::tier_tolerance;
using bspline_test::values;

TEST_CASE_TEMPLATE("degree reduction: an elevated spline reduces back to the original", T, double,
                   float) {
  for (const bool rational : {false, true}) {
    for (const Case1D& c : kCases) {
      if (c.dir.degree == 0) {
        continue;
      }
      CAPTURE(c.dir.degree);
      CAPTURE(c.increment);
      CAPTURE(rational);
      const bs::Bspline<T> b =
          make_spline<T>({c.dir}, 2, rational, 7U + static_cast<unsigned>(c.dir.knots.size()));
      const bs::Bspline<T> back = reduce<T>(elevate<T>(b, {c.increment}), {c.increment});
      CHECK(knots_of<T>(back, 0) == knots_of<T>(b, 0));
      CHECK(back.degrees()[0] == b.degrees()[0]);
      REQUIRE(back.control_points().size() == b.control_points().size());
      CHECK(exact_difference<T>(back, b) <= tier_tolerance(b));
    }
  }
}

TEST_CASE_TEMPLATE("degree reduction: periodic and multi-dimensional round trips", T, double,
                   float) {
  for (const int degree : {2, 3}) {
    CAPTURE(degree);
    const std::vector<Dir> dirs = {{periodic_knots(4, degree), degree, true}};
    const bs::Bspline<T> b = make_spline<T>(dirs, 1, false, 29U + static_cast<unsigned>(degree));
    const bs::Bspline<T> back = reduce<T>(elevate<T>(b, {1}), {1});
    CHECK(back.space().spaces()[0].periodic());
    CHECK(back.degrees()[0] == b.degrees()[0]);
    CHECK(exact_difference<T>(back, b) <= tier_tolerance(b));
  }
  const std::vector<Dir> surf = {{clamped(3, {0.25, 0.75}), 3}, {clamped(2, {0.5}), 2}};
  const bs::Bspline<T> s = make_spline<T>(surf, 2, true, 13U);
  const bs::Bspline<T> back = reduce<T>(elevate<T>(s, {1, 1}), {1, 1});
  CHECK(knots_of<T>(back, 0) == knots_of<T>(s, 0));
  CHECK(knots_of<T>(back, 1) == knots_of<T>(s, 1));
  CHECK(exact_difference<T>(back, s) <= tier_tolerance(s));
  // One direction only; the other keeps its space.
  const bs::Bspline<T> one = reduce<T>(s, {0, 1});
  CHECK(one.degrees()[0] == 3);
  CHECK(one.degrees()[1] == 1);
  CHECK(same_space(one.space().spaces()[0], s.space().spaces()[0]));
}

TEST_CASE("degree reduction: a periodic direction too small for the reduced degree is refused") {
  // The reduced periodic space of degree `p - dec` has `max(1, m_bdy - dec)` copies of the seam
  // plus `max(1, m_i - dec)` of each interior breakpoint as basis functions, and a space needs at
  // least its degree plus one. The minimal periodic cubic (its seam and its one interior
  // breakpoint twice, four basis functions) reduces to a quadratic of 1 + 1 = 2 functions, short
  // of 3: `reduce_degree` refuses it by name, with the count, before the space is built. The
  // vectors lay the periodic domain from the first copy of the seam, as the issue's reproduction
  // does.
  const std::vector<Dir> minimal = {{{-1, -0.5, -0.5, 0, 0, 0.5, 0.5, 1, 1, 1.5, 1.5}, 3, true}};
  const bs::Bspline<double> b = make_spline<double>(minimal, 1, false, 41U);
  REQUIRE(b.space().spaces()[0].num_basis() == 4);
  CHECK_THROWS_WITH_AS(
      static_cast<void>(reduce<double>(b, {1})),
      "Cannot reduce the degree of a periodic B-spline in direction 0 by 1: the reduced space, of "
      "degree 2, would have 2 basis functions, fewer than the 3 (degree + 1) a periodic space "
      "needs. Reduce the open form instead: to_open_bspline, then reduce_degree.",
      pantr::value_error);
  // The direction reduced is the one that is named, in a surface.
  const std::vector<Dir> surf = {{clamped(2, {0.5}), 2}, minimal[0]};
  const bs::Bspline<double> s = make_spline<double>(surf, 1, false, 42U);
  CHECK_NOTHROW(static_cast<void>(reduce<double>(s, {1, 0})));
  CHECK_THROWS_WITH_AS(static_cast<void>(reduce<double>(s, {0, 1})),
                       doctest::Contains("Cannot reduce the degree of a periodic B-spline in "
                                         "direction 1 by 1: the reduced space, of degree 2,"),
                       pantr::value_error);

  // Controls: each reduces and stays periodic. The last reduces to exactly 3 functions, the least
  // a quadratic holds.
  struct Control {
    std::vector<double> knots;
    long long functions;
  };
  for (const Control& c :
       {Control{periodic_knots(5, 3), 5},
        Control{{-0.75, -0.5, -0.25, 0, 0, 0.25, 0.5, 0.75, 1, 1, 1.25, 1.5}, 5},
        Control{{-0.75, -0.5, -0.5, 0, 0, 0.25, 0.25, 0.5, 0.5, 1, 1, 1.25, 1.25}, 6}}) {
    CAPTURE(c.knots.size());
    const std::vector<Dir> dirs = {{c.knots, 3, true}};
    const bs::Bspline<double> f = make_spline<double>(dirs, 1, false, 43U);
    REQUIRE(f.space().spaces()[0].num_basis() == c.functions);
    const bs::Bspline<double> r = reduce<double>(f, {1});
    CHECK(r.space().spaces()[0].periodic());
    CHECK(r.degrees()[0] == 2);
  }
  // The open form of the minimal cubic reduces, to a quadratic of its own: the remedy the message
  // names.
  const bs::Bspline<double> open = bs::to_open_bspline<double>(b);
  CHECK(reduce<double>(open, {1}).degrees()[0] == 2);
}

TEST_CASE_TEMPLATE("degree reduction: what the construction guarantees of an inexact reduction", T,
                   double, float) {
  // A cubic that is not a quadratic, with a smooth, a C^1 and a C^-1 breakpoint (multiplicities 1,
  // 2 and 4). The reduced spline is an approximation, so no value is asserted beyond what the
  // construction fixes: the degree, the multiplicities (every breakpoint keeps its continuity,
  // `max(1, m - t)`), and the end values, which the operator's unit rows reproduce.
  const std::vector<double> knots = clamped(3, {0.25, 0.5, 0.5, 0.75, 0.75, 0.75, 0.75});
  const bs::Bspline<T> b = make_spline<T>({{knots, 3}}, 2, false, 99U);
  const bs::Bspline<T> r = reduce<T>(b, {1});
  CHECK(r.degrees()[0] == 2);

  const auto before = multiplicities<T>(knots_of<T>(b, 0));
  const auto after = multiplicities<T>(knots_of<T>(r, 0));
  REQUIRE(after.size() == before.size());
  for (const auto& [value, mult] : before) {
    // The ends keep degree + 1; an interior knot of multiplicity m keeps `max(1, m - 1)`, and a
    // jump (m = degree + 1 = 4) keeps `new_degree + 1 = 3`: the same continuity `C^{p - m}`.
    const long long expected = (value == 0.0 || value == 1.0) ? 3 : (std::max)(1LL, mult - 1);
    CHECK(after.at(value) == expected);
  }

  // The end values of the mapping are unchanged: the first and last control points are.
  const std::size_t cols = b.cp_size();
  const auto cb = b.control_points();
  const auto cr = r.control_points();
  for (std::size_t c = 0; c < cols; ++c) {
    CHECK(cr[c] == cb[c]);
    CHECK(cr[cr.size() - cols + c] == cb[cb.size() - cols + c]);
  }
  // The result has as many control points as its space has functions.
  CHECK(r.control_points().size() ==
        static_cast<std::size_t>(r.space().spaces()[0].num_basis()) * cols);
}

TEST_CASE_TEMPLATE("degree reduction: the Bezier form meets the original at every breakpoint", T,
                   double, float) {
  // Before the knot coarsening, the reduced spline interpolates the original at each breakpoint:
  // the operator's unit rows reproduce the end values of every Bezier segment, so the junction
  // is written once and the stitch is exactly C0. The oracle is the exact evaluation of both.
  for (const int degree : {3, 4, 5}) {
    CAPTURE(degree);
    const std::vector<double> knots = clamped(degree, {0.25, 0.5, 0.75});
    const bs::Bspline<T> b =
        make_spline<T>({{knots, degree}}, 2, false, 61U + static_cast<unsigned>(degree));
    const std::size_t rows = b.shape()[0];
    const pantr::mdview<const T, 2> ctrl(b.control_points().data(), rows, b.cp_size());
    const bs::KnotsAndCtrl<T> red =
        bs::reduce_degree_1d<T>(degree, ctrl, b.space().spaces()[0].knots(), 1);

    // Seen as a spline of the lower degree, over the knots it came with.
    const std::vector<Dir> lower = {{[&] {
                                       std::vector<double> k(red.knots.begin(), red.knots.end());
                                       return k;
                                     }(),
                                     degree - 1}};
    const bs::BsplineSpace<T> space = bspline_test::space_of<T>(lower);
    const bs::Bspline<T> bezier_form(space, std::span<const T>(red.ctrl.data(), red.ctrl.size()),
                                     false);
    for (const double x : {0.25, 0.5, 0.75}) {
      const std::vector<oracle::Rational> pt = {oracle::exact(x)};
      const auto va = oracle::exact_value<T>(b, pt);
      const auto vb = oracle::exact_value<T>(bezier_form, pt);
      for (std::size_t c = 0; c < va.size(); ++c) {
        oracle::Rational d = va[c] - vb[c];
        if (d < 0) {
          d = -d;
        }
        CHECK(static_cast<double>(d) <= tier_tolerance(b));
      }
    }
  }
}

TEST_CASE("degree reduction: a forced removal restores the continuity whatever the error") {
  // The coarsening has no deviation criterion: the continuity of the original is structural. A
  // cubic whose single interior knot the reduction cannot honour is coarsened all the same.
  const std::vector<double> knots = {0, 0, 0, 0, 0.5, 1, 1, 1, 1};
  const std::vector<double> cp = {0, 1, -1, 1, 0};
  const std::vector<double> flat = cp;
  const bs::Bspline<double> b(bspline_test::space_of<double>({{knots, 3}}), sp(flat), false);
  const bs::Bspline<double> r = reduce<double>(b, {1});
  CHECK(r.degrees()[0] == 2);
  CHECK(multiplicities<double>(knots_of<double>(r, 0)).at(0.5) == 1);
}

TEST_CASE("degree reduction: a reduction to degree 0, and the weight of a rational result") {
  const std::vector<Dir> dirs = {{clamped(1, {0.5}), 1}};
  const bs::Bspline<double> b = make_spline<double>(dirs, 1, false, 4U);
  const bs::Bspline<double> r = reduce<double>(b, {1});
  CHECK(r.degrees()[0] == 0);
  CHECK(r.control_points().size() ==
        static_cast<std::size_t>(r.space().spaces()[0].num_basis()) * b.cp_size());

  // The cubic net whose reduction inverts a weight: the operator's most negative entry (-0.25)
  // sits in the column of the first control point, so a large weight there drives the reduced
  // weight negative (to -1.75).
  const std::vector<double> w = {12.0, 1.0, 1.0, 1.0};
  const std::vector<double> pts = {0.0, 0.0, 1.0, 2.0, 2.0, -1.0, 3.0, 0.0};
  std::vector<double> homogeneous;
  for (std::size_t i = 0; i < 4; ++i) {
    homogeneous.push_back(pts[2 * i] * w[i]);
    homogeneous.push_back(pts[2 * i + 1] * w[i]);
    homogeneous.push_back(w[i]);
  }
  const bs::Bspline<double> inverted(bspline_test::space_of<double>({{clamped(3, {}), 3}}),
                                     sp(homogeneous), true);
  const std::string msg = message_of([&] { static_cast<void>(reduce<double>(inverted, {1})); });
  CHECK(msg.find("Degree reduction drove a control weight to -1.750e+00, which is not strictly "
                 "positive, so the reduced rational spline is not a valid NURBS") == 0);
  CHECK(msg.find("Bspline has no minimize_degree; convert to Bezier form with to_bezier or "
                 "to_beziers") != std::string::npos);
}

TEST_CASE("degree reduction: refusals and their messages") {
  const std::vector<Dir> dirs = {{clamped(2, {0.5}), 2}, {clamped(3, {0.5}), 3}};
  const bs::Bspline<double> b = make_spline<double>(dirs, 1, false, 1U);
  const auto msg = [&](const std::vector<long long>& dec) {
    return message_of([&] { static_cast<void>(reduce<double>(b, dec)); });
  };
  CHECK(msg({1}) == "Number of degree decrements (1) must match dimension (2).");
  CHECK(msg({1, -1}) == "Degree decrements must be non-negative.");
  CHECK(msg({0, 0}) == "At least one degree decrement must be positive.");
  CHECK(msg({0, 4}) == "Degree decrement (4) in direction 1 exceeds current degree (3).");

  // An unclamped direction is refused before the kernel walks it.
  const std::vector<Dir> open = {{{0, 1, 2, 3, 4, 5, 6, 7}, 2}};
  const bs::Bspline<double> unclamped = make_spline<double>(open, 1, false, 1U);
  const std::string got = message_of([&] { static_cast<void>(reduce<double>(unclamped, {1})); });
  CHECK(got.find("Degree reduction in direction 0 needs a clamped knot vector: the decomposition "
                 "into Bézier segments takes the first 3 coefficients") == 0);
  CHECK(got.find("Reducing an unclamped direction is not supported;") != std::string::npos);

  // The raw 1D entry point checks the same preconditions as the one above it: it used to walk an
  // unclamped vector, and read past its arrays, on nine knots at degree 2 with six control points.
  const std::vector<double> ramp = {0, 1, 2, 3, 4, 5, 6, 7, 8};
  const std::vector<double> cp6 = values(6, 3U);
  const std::string raw = message_of([&] {
    static_cast<void>(bs::reduce_degree_1d<double>(
        2, pantr::mdview<const double, 2>(cp6.data(), 6, 1), sp(ramp), 1));
  });
  CHECK(raw.find("Degree reduction needs a clamped knot vector: the decomposition into Bézier "
                 "segments takes the first 3 coefficients") == 0);
  CHECK(raw.find("this vector does not open or close with one.") != std::string::npos);
  // And a clamped vector that repeats a knot more than degree + 1 times.
  const std::vector<double> over = {0, 0, 0, 0.5, 0.5, 0.5, 0.5, 1, 1, 1};
  const std::vector<double> cp7 = values(7, 3U);
  CHECK(message_of([&] {
          static_cast<void>(bs::reduce_degree_1d<double>(
              2, pantr::mdview<const double, 2>(cp7.data(), 7, 1), sp(over), 1));
        }) ==
        "Degree reduction cannot walk a knot vector that repeats the knot 0.5 4 times at "
        "degree 2: a knot may repeat at most degree + 1 = 3 times.");
}
