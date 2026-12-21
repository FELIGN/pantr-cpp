// Degree elevation and reduction of a B-spline.
//
// Oracles. Elevation is exact: the elevated spline is the same mapping, so its exact-rational
// Cox-de Boor evaluation (bspline_exact_eval.hpp, the recursive definition of the basis and no
// formula of the library) must agree with the original's at points that are not knots, and the
// knot vector must be the original's with every multiplicity grown by the increment. Reduction is
// exact on a spline that is truly of the lower degree, so reducing an elevated spline must give
// the original mapping and knot vector back; on a spline that is not, the properties the
// construction guarantees are checked (the end values, the multiplicities, the interpolation of
// the breakpoints in the Bezier form), not a value.
//
// Tolerances. Elevation of an open direction is held to the bound derived for its kernel
// (`bspline_test::elevation_error_bound`, `detail::degree_elevate_kernel`): each new control point
// within `gamma_K M` of the exact elevation, `K = 6 p t + 3 t^2 - t` for degree `p` and increment
// `t`, which by the partition of unity of the elevated basis bounds the exact difference of the
// two curves; a `float` result is rounded once more. The nets of `values()` are multiples of 1/64,
// which dyadic knots keep exact through an insertion, so the cases meant to exercise round-off
// scale the net by 1/3 or put the knots on thirds and tenths.
//
// Everything else keeps the conservative tier of `pantr::tolerance` times the control-point scale
// (a long accumulation, or a condition number up to about 1e3): reduction, whose accuracy has no
// derived bound; and a periodic direction, elevated through its open form, whose conversions are
// not in `K`.
#include <doctest/doctest.h>

#include "bspline_test_support.hpp"

#include <pantr/bspline/bspline.hpp>
#include <pantr/bspline/degree.hpp>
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
using bspline_test::cast_all;
using bspline_test::clamped;
using bspline_test::clamped_runs;
using bspline_test::Dir;
using bspline_test::elevation_error_bound;
using bspline_test::exact_difference;
using bspline_test::knots_of;
using bspline_test::make_spline;
using bspline_test::max_difference;
using bspline_test::message_of;
using bspline_test::near_one;
using bspline_test::periodic_knots;
using bspline_test::same_space;
using bspline_test::scaled;
using bspline_test::sp;
using bspline_test::tier_tolerance;
using bspline_test::values;

namespace {

/// The multiplicity of each distinct knot value (the knots of a space are snapped, so equal
/// within the tolerance means equal).
template <class T>
std::map<double, long long> multiplicities(const std::vector<T>& knots) {
  std::map<double, long long> m;
  for (const T k : knots) {
    ++m[static_cast<double>(k)];
  }
  return m;
}

template <class T>
bs::Bspline<T> elevate(const bs::Bspline<T>& b, const std::vector<long long>& inc) {
  return bs::elevate_degree<T>(b, std::span<const long long>(inc));
}

template <class T>
bs::Bspline<T> reduce(const bs::Bspline<T>& b, const std::vector<long long>& dec) {
  return bs::reduce_degree<T>(b, std::span<const long long>(dec));
}

struct Case1D {
  Dir dir;
  long long increment;
};

// Clamped vectors of several degrees; interior knots of every multiplicity from 1 to the degree
// + 1 (a C^-1 jump); a degree-0 step function; and a single Bezier piece.
const std::vector<Case1D> kCases = {
    {{clamped(2, {0.25, 0.75}), 2}, 1},
    {{clamped(3, {0.25, 0.5, 0.75}), 3}, 2},
    {{clamped(1, {0.5}), 1}, 3},
    {{clamped(4, {0.5, 0.5}), 4}, 1},
    {{clamped(3, {0.25, 0.25, 0.25, 0.75}), 3}, 1},
    {{clamped(2, {0.5, 0.5, 0.5}), 2}, 2},
    {{clamped(0, {0.5}), 0}, 1},
    {{clamped(3, {0.125, 0.5, 0.5625}), 3}, 1},
    {{clamped(3, {}), 3}, 2},
};

// The cases of elevation alone: degrees 7 to 20, a breakpoint of multiplicity 1, floor(p / 2), p or
// p + 1 (a C^-1 jump), beside a simple knot, increments 1 and 3, and the knots on thirds and
// tenths, so that no insertion is exact (the knots, ends included, are at least 0.1 apart: none
// merges, in `float` neither). Reduction keeps `kCases`: its round trip is held to the tier.
const std::vector<Case1D> kHighDegreeCases = {
    {{clamped_runs(7, {{0.1, 1}, {0.4, 1}, {0.9, 1}}), 7}, 1},
    {{clamped_runs(12, {{1.0 / 3.0, 6}}), 12}, 1},
    {{clamped_runs(15, {{0.2, 15}}), 15}, 1},
    {{clamped_runs(15, {{0.2, 16}}), 15}, 1},
    {{clamped_runs(20, {{0.1, 1}, {0.5, 10}, {0.7, 1}}), 20}, 1},
    {{clamped_runs(20, {{1.0 / 3.0, 1}, {2.0 / 3.0, 20}}), 20}, 1},
    {{clamped_runs(20, {{0.3, 1}, {0.6, 21}}), 20}, 1},
    {{clamped_runs(12, {{0.3, 1}, {0.6, 6}}), 12}, 3},
};

/// Hold the elevation of one direction to the derived bound on the exact curve difference, and
/// check its degree, its knots and its rationality, on two nets of the case: the one of
/// `make_spline` times 1/3, of mixed signs, off the dyadic grid so that the weights of an
/// insertion round; and `near_one`, where the bound is at its tightest for a `float` result.
template <class T>
void check_same_mapping(const Case1D& c, bool rational) {
  for (const bool bottom_of_binade : {false, true}) {
    CAPTURE(c.dir.degree);
    CAPTURE(c.increment);
    CAPTURE(rational);
    CAPTURE(bottom_of_binade);
    const bs::Bspline<T> raw =
        make_spline<T>({c.dir}, 2, rational, 3U + static_cast<unsigned>(c.dir.knots.size()));
    const bs::Bspline<T> b = bottom_of_binade ? near_one<T>(raw) : scaled<T>(raw, 1.0 / 3.0);
    const std::vector<long long> inc = {c.increment};
    const bs::Bspline<T> e = elevate<T>(b, inc);

    REQUIRE(e.degrees()[0] == static_cast<std::size_t>(c.dir.degree + c.increment));
    CHECK(e.rational() == rational);
    CHECK(e.cp_size() == b.cp_size());

    // Every multiplicity grows by the increment, and nothing else changes.
    const auto before = multiplicities<T>(knots_of<T>(b, 0));
    const auto after = multiplicities<T>(knots_of<T>(e, 0));
    REQUIRE(after.size() == before.size());
    for (const auto& [value, mult] : before) {
      CHECK(after.at(value) == mult + c.increment);
    }

    const double bound = elevation_error_bound<T>(b, std::span<const long long>(inc));
    const double error = exact_difference<T>(b, e);
    CHECK(error <= bound);
  }
}

}  // namespace

TEST_CASE_TEMPLATE("degree elevation: the elevated spline is the same mapping", T, double, float) {
  for (const bool rational : {false, true}) {
    for (const Case1D& c : kCases) {
      check_same_mapping<T>(c, rational);
    }
  }
}

TEST_CASE_TEMPLATE("degree elevation: the same mapping at high degree with round-off exercised", T,
                   double, float) {
  for (const bool rational : {false, true}) {
    for (const Case1D& c : kHighDegreeCases) {
      check_same_mapping<T>(c, rational);
    }
  }
}

TEST_CASE("degree elevation: the same mapping on knots far from the origin") {
  // The bug it catches: a weight formed from absolute knot values, `x / den - lo / den`, where it
  // is the knot differences that carry the information. A scale of the knots cannot show it (the
  // ratio of the two terms stays the same); a shift can: the bound holds at every shift, since a
  // weight is a ratio of differences of stored knots. A shift by a power of two moves the knots
  // exactly; 1e6 + 0.1 does not, and the stored sums are the knots. Only `double`: a `float` knot
  // at that distance is coarser than the merging tolerance of its space.
  for (const double shift : {0x1p20, 1e6 + 0.1}) {
    for (const bool rational : {false, true}) {
      for (const Case1D& c : kHighDegreeCases) {
        CAPTURE(shift);
        CAPTURE(rational);
        CAPTURE(c.dir.degree);
        Dir shifted = c.dir;
        for (double& knot : shifted.knots) {
          knot += shift;
        }
        const bs::Bspline<double> b =
            scaled<double>(make_spline<double>({shifted}, 2, rational,
                                               3U + static_cast<unsigned>(shifted.knots.size())),
                           1.0 / 3.0);
        const std::vector<long long> inc = {c.increment};
        const bs::Bspline<double> e = elevate<double>(b, inc);
        const double bound = elevation_error_bound<double>(b, std::span<const long long>(inc));
        const double error = exact_difference<double>(b, e);
        CHECK(error <= bound);
      }
    }
  }
}

TEST_CASE_TEMPLATE(
    "degree elevation: a simple knot before a heavy one at high degree is the same mapping", T,
    double, float) {
  // The elevated spline is the same mapping on a clamped vector where an interior knot is followed
  // by one of at least two more copies, from degree 10 (issue #163). The oracle is the definition
  // of elevation, not another elevator: the two curves are the same mapping, so their exact
  // difference is at most the coefficient error, the derived bound. The cases run from degree 10
  // with multiplicity 3 to degree 20 with a heavy knot of multiplicity 10, and (14, 2, 5) puts a
  // double knot before the heavy one.
  struct Region {
    int degree;
    int simple;
    int heavy;
  };
  for (const bool rational : {false, true}) {
    for (const Region& r : {Region{10, 1, 3}, Region{11, 1, 4}, Region{12, 1, 5}, Region{14, 1, 7},
                            Region{14, 2, 5}, Region{20, 1, 10}}) {
      CAPTURE(r.degree);
      CAPTURE(r.simple);
      CAPTURE(r.heavy);
      CAPTURE(rational);
      const std::vector<Dir> dirs = {
          {clamped_runs(r.degree, {{0.25, r.simple}, {0.5, r.heavy}}), r.degree}};
      const bs::Bspline<T> b = scaled<T>(
          make_spline<T>(dirs, 2, rational, 5U + static_cast<unsigned>(r.degree)), 1.0 / 3.0);
      const std::vector<long long> inc = {1};
      const bs::Bspline<T> e = elevate<T>(b, inc);
      const double bound = elevation_error_bound<T>(b, std::span<const long long>(inc));
      const double error = exact_difference<T>(b, e);
      CHECK(error <= bound);
    }
  }
}

TEST_CASE("degree elevation: a float net elevates to the double result within both bounds") {
  // The kernel works in `double` for both storage types and rounds a `float` result once, so each
  // result is within its own derived bound of the same exact elevation, that of the stored
  // control points (which a double net holds exactly): the two differ by at most the sum of the
  // bounds, coefficient by coefficient. Two instances of one kernel is the weakest oracle class,
  // but the bound is derived, and the check reads the coefficients where the curve difference
  // averages their errors away. The bug it catches is a blend rounded to the storage type (the
  // window of a piece held in `float`), whose error stays under the curve bound of a net of mixed
  // signs, and over the coefficient bound of `near_one`.
  for (const bool rational : {false, true}) {
    for (const Case1D& c : kHighDegreeCases) {
      for (const bool bottom_of_binade : {false, true}) {
        CAPTURE(c.dir.degree);
        CAPTURE(c.increment);
        CAPTURE(rational);
        CAPTURE(bottom_of_binade);
        const bs::Bspline<float> raw = make_spline<float>(
            {c.dir}, 2, rational, 3U + static_cast<unsigned>(c.dir.knots.size()));
        const bs::Bspline<float> float_net =
            bottom_of_binade ? near_one<float>(raw) : scaled<float>(raw, 1.0 / 3.0);
        // The same knots and the same stored values, as doubles: exact.
        const std::vector<float> float_knots = knots_of<float>(float_net, 0);
        const std::vector<Dir> double_dirs = {
            {std::vector<double>(float_knots.begin(), float_knots.end()), c.dir.degree}};
        const std::vector<double> double_values(float_net.control_points().begin(),
                                                float_net.control_points().end());
        const bs::Bspline<double> double_net(bspline_test::space_of<double>(double_dirs),
                                             sp(double_values), rational);

        const std::vector<long long> inc = {c.increment};
        const bs::Bspline<float> e_float = elevate<float>(float_net, inc);
        const bs::Bspline<double> e_double = elevate<double>(double_net, inc);
        const double bound =
            elevation_error_bound<float>(float_net, std::span<const long long>(inc)) +
            elevation_error_bound<double>(double_net, std::span<const long long>(inc));
        REQUIRE(e_float.control_points().size() == e_double.control_points().size());
        const std::span<const float> got = e_float.control_points();
        const std::span<const double> want = e_double.control_points();
        double worst = 0.0;
        for (std::size_t i = 0; i < got.size(); ++i) {
          worst = (std::max)(worst, std::abs(static_cast<double>(got[i]) - want[i]));
        }
        CHECK(worst <= bound);
      }
    }
  }
}

TEST_CASE_TEMPLATE("degree elevation: surfaces and volumes, one direction at a time", T, double,
                   float) {
  const std::vector<Dir> dirs = {{clamped(2, {0.5}), 2}, {clamped(3, {0.25, 0.75}), 3}};
  for (const bool rational : {false, true}) {
    const bs::Bspline<T> b = scaled<T>(make_spline<T>(dirs, 2, rational, 41U), 1.0 / 3.0);
    for (const std::vector<long long>& inc :
         {std::vector<long long>{1, 0}, std::vector<long long>{0, 2},
          std::vector<long long>{1, 1}}) {
      CAPTURE(inc[0]);
      CAPTURE(inc[1]);
      const bs::Bspline<T> e = elevate<T>(b, inc);
      CHECK(e.degrees()[0] == static_cast<std::size_t>(2 + inc[0]));
      CHECK(e.degrees()[1] == static_cast<std::size_t>(3 + inc[1]));
      // A direction left alone keeps its space, sharing the representation.
      for (std::size_t d = 0; d < 2; ++d) {
        if (inc[d] == 0) {
          CHECK(same_space(e.space().spaces()[d], b.space().spaces()[d]));
        }
      }
      // Each elevated direction adds its own error, the bound composing them.
      const double bound = elevation_error_bound<T>(b, std::span<const long long>(inc));
      const double error = exact_difference<T>(b, e);
      CHECK(error <= bound);
    }
  }
  const std::vector<Dir> vol = {
      {clamped(1, {0.5}), 1}, {clamped(2, {0.5}), 2}, {clamped(2, {}), 2}};
  const bs::Bspline<T> v = scaled<T>(make_spline<T>(vol, 1, false, 5U), 1.0 / 3.0);
  const std::vector<long long> all = {1, 1, 1};
  const bs::Bspline<T> ev = elevate<T>(v, all);
  const double bound = elevation_error_bound<T>(v, std::span<const long long>(all));
  const double error = exact_difference<T>(v, ev);
  CHECK(error <= bound);
}

TEST_CASE_TEMPLATE("degree elevation: a periodic direction is elevated through its open form", T,
                   double, float) {
  for (const int degree : {2, 3}) {
    for (const long long inc : {1LL, 2LL}) {
      CAPTURE(degree);
      CAPTURE(inc);
      const std::vector<Dir> dirs = {{periodic_knots(4, degree), degree, true}};
      const bs::Bspline<T> b = make_spline<T>(dirs, 2, false, 17U + static_cast<unsigned>(degree));
      const bs::Bspline<T> e = elevate<T>(b, {inc});
      const auto space = e.space().spaces()[0];
      CHECK(space.periodic());
      CHECK(space.degree() == degree + inc);
      // Every in-domain multiplicity grows by the increment (the seam's included).
      const auto before = b.space().spaces()[0].unique_knots_and_multiplicity(true).second;
      const auto after = space.unique_knots_and_multiplicity(true).second;
      REQUIRE(after.size() == before.size());
      for (std::size_t i = 0; i < before.size(); ++i) {
        CHECK(after[i] == before[i] + inc);
      }
      CHECK(exact_difference<T>(b, e) <= tier_tolerance(b));
    }
  }
  // A mixed surface: the periodic direction elevated, the open one left alone.
  const std::vector<Dir> mixed = {{periodic_knots(4, 2), 2, true}, {clamped(2, {0.5}), 2}};
  const bs::Bspline<T> b = make_spline<T>(mixed, 1, true, 23U);
  const bs::Bspline<T> e = elevate<T>(b, {1, 0});
  CHECK(e.space().spaces()[0].periodic());
  CHECK(same_space(e.space().spaces()[1], b.space().spaces()[1]));
  CHECK(exact_difference<T>(b, e) <= tier_tolerance(b));
}

TEST_CASE("degree elevation: the largest degree it accepts, and one past it") {
  // A quadratic elevated past 61, the binomial envelope, is the same mapping, within the bound.
  const std::vector<Dir> dirs = {{clamped(2, {}), 2}};
  const bs::Bspline<double> b = make_spline<double>(dirs, 1, false, 2U);
  constexpr int high = 70;
  const bs::Bspline<double> e = elevate<double>(b, {high - 2});
  REQUIRE(e.degrees()[0] == static_cast<std::size_t>(high));
  CHECK(exact_difference<double>(b, e) <=
        elevation_error_bound<double>(2, high - 2, oracle::max_abs_control_point<double>(b)));

  // The limit is where the rounding bound stops holding from degree 0: `3 n^2 - n < 2^53`.
  constexpr long long limit = bs::elevation_max_degree;
  static_assert(limit == 54'794'158);
  // At the limit the degree check passes and the next check, on the order of the knots, refuses
  // the deliberately unsorted vector before any work; one past it, the degree check refuses.
  const std::vector<double> unsorted = {0, 0, 0, 1, 1, 0.5};
  const std::vector<double> ones(3, 1.0);
  const auto raw = [&](long long elevated) {
    return message_of([&] {
      static_cast<void>(
          bs::elevate_degree_1d<double>(2, pantr::mdview<const double, 2>(ones.data(), 3, 1),
                                        sp(unsorted), static_cast<int>(elevated - 2)));
    });
  };
  CHECK(raw(limit) == "knots must be non-decreasing");
  const std::string tail =
      " exceeds the largest degree that B-spline elevation accepts, 54794158, the largest at "
      "which its rounding bound holds from any starting degree.";
  CHECK(raw(limit + 1) == "Degree elevation to degree 54794159" + tail);

  const auto message = [](long long inc) {
    const std::vector<Dir> d = {{clamped(2, {}), 2}};
    const bs::Bspline<double> s = make_spline<double>(d, 1, false, 2U);
    return message_of([&] { static_cast<void>(elevate<double>(s, {inc})); });
  };
  CHECK(message(limit - 1) == "Degree elevation to degree 54794159 in direction 0" + tail);
  // A degree that is exactly the largest `long long` is refused with that number, which is true.
  constexpr long long top = (std::numeric_limits<long long>::max)();
  CHECK(message(top - 2).find("Degree elevation to degree 9223372036854775807 in direction 0 "
                              "exceeds the largest degree") == 0);
  // An increment past what a degree can hold is refused, not wrapped, and the message states the
  // bound the request exceeds and not a degree it is not: `2 + top` is not `top`.
  CHECK(message(top) ==
        "Degree elevation to a degree above 9223372036854775807 in direction 0 is far beyond the "
        "largest degree that B-spline elevation accepts, 54794158, the largest at which its "
        "rounding bound holds from any starting degree.");

  // The direction is named: the second of two.
  const std::vector<Dir> two = {{clamped(2, {}), 2}, {clamped(2, {}), 2}};
  const bs::Bspline<double> s = make_spline<double>(two, 1, false, 2U);
  CHECK(message_of([&] {
          static_cast<void>(elevate<double>(s, {0, limit - 1}));
        }).find("Degree elevation to degree 54794159 in direction 1 exceeds") == 0);
}

TEST_CASE("degree elevation: refusals and their messages") {
  const std::vector<Dir> dirs = {{clamped(2, {0.5}), 2}, {clamped(2, {0.5}), 2}};
  const bs::Bspline<double> b = make_spline<double>(dirs, 1, false, 1U);
  const auto msg = [&](const std::vector<long long>& inc) {
    return message_of([&] { static_cast<void>(elevate<double>(b, inc)); });
  };
  CHECK(msg({1}) == "Number of degree increments (1) must match dimension (2).");
  CHECK(msg({1, -1}) == "Degree increments must be non-negative.");
  CHECK(msg({0, 0}) == "At least one degree increment must be positive.");

  // An unclamped direction is refused, naming the direction; so is an unclamped end at either side.
  const std::vector<Dir> open_first = {{clamped(2, {0.5}), 2}, {{0, 1, 2, 3, 4, 5, 6, 7}, 2}};
  const bs::Bspline<double> unclamped = make_spline<double>(open_first, 1, false, 1U);
  CHECK(message_of([&] { static_cast<void>(elevate<double>(unclamped, {1, 0})); }) ==
        "<no exception>");
  const std::string got =
      message_of([&] { static_cast<void>(elevate<double>(unclamped, {0, 1})); });
  CHECK(got.find("Degree elevation in direction 1 needs a clamped knot vector: elevation raises "
                 "the multiplicity of every knot, the end knots included") == 0);
  CHECK(got.find("this vector does not open or close with one.") != std::string::npos);
  const std::vector<Dir> half = {{{0, 0, 0, 0.5, 1, 2, 3}, 2}};
  const bs::Bspline<double> half_open = make_spline<double>(half, 1, false, 1U);
  CHECK(message_of([&] {
          static_cast<void>(elevate<double>(half_open, {1}));
        }).find("this vector does not close with one.") != std::string::npos);

  // A space refuses a knot that repeats more than degree + 1 times, so no spline holds one; the
  // kernel, which takes the knots as a span, still refuses to walk it.
  const std::vector<double> over = {0, 0, 0, 0.5, 0.5, 0.5, 0.5, 1, 1, 1};
  const std::vector<double> cp_d(7, 1.0);
  CHECK(message_of([&] {
          static_cast<void>(bs::elevate_degree_1d<double>(
              2, pantr::mdview<const double, 2>(cp_d.data(), 7, 1), sp(over), 1));
        }) ==
        "Degree elevation cannot walk a knot vector that repeats the knot 0.5 4 "
        "times at degree 2: a knot may repeat at most degree + 1 = 3 times.");
  // At degree 0 a space accepts a repeated knot, so the N-D path reaches the refusal, naming the
  // direction.
  const std::vector<Dir> zero = {{{0, 0.5, 0.5, 1}, 0}};
  const bs::Bspline<double> double_knot = make_spline<double>(zero, 1, false, 1U);
  CHECK(message_of([&] { static_cast<void>(elevate<double>(double_knot, {1})); }) ==
        "Degree elevation in direction 0 cannot walk a knot vector that repeats the knot 0.5 2 "
        "times at degree 0: a knot may repeat at most degree + 1 = 1 times.");

  // The knot is spelled in the storage type: a float32 0.1 reads back as `0.1`, not as the double
  // it widens to.
  const std::vector<float> over_f = {0.0F, 0.0F, 0.0F, 0.1F, 0.1F, 0.1F, 0.1F, 1.0F, 1.0F, 1.0F};
  const std::vector<float> cp_f(7, 1.0F);
  CHECK(message_of([&] {
          static_cast<void>(bs::elevate_degree_1d<float>(
              2, pantr::mdview<const float, 2>(cp_f.data(), 7, 1), sp(over_f), 1));
        }) ==
        "Degree elevation cannot walk a knot vector that repeats the knot 0.1 4 times at "
        "degree 2: a knot may repeat at most degree + 1 = 3 times.");
}

namespace {

/// What the raw 1D elevation entry says to `knots` at `degree` over a net of ones of the matching
/// number of rows (so that only the knots can be refused), or the marker of no refusal.
template <class T>
std::string raw_elevation_message(const std::vector<T>& knots, int degree) {
  const std::size_t rows = knots.size() - static_cast<std::size_t>(degree) - 1;
  const std::vector<T> ctrl(rows, T{1});
  return message_of([&] {
    static_cast<void>(bs::elevate_degree_1d<T>(
        degree, pantr::mdview<const T, 2>(ctrl.data(), rows, 1), sp(knots), 1));
  });
}

/// A knot vector a raw call can be handed, with a name for the failure message.
struct RawKnots {
  std::string name;
  std::vector<double> knots;
  int degree;
};

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();

}  // namespace

TEST_CASE_TEMPLATE("raw degree elevation: unsorted knots and NaN are refused", T, double, float) {
  // The kernel finds pieces by binary search, which an unsorted vector (one no space holds) sends
  // the wrong way, and a NaN knot ends every ordering. Each vector below is clamped and of a size
  // that matches its net, so only the order check can refuse it; the same vector sorted, the
  // control, is accepted.
  const std::string message = "knots must be non-decreasing";
  for (const RawKnots& c : {RawKnots{"decreasing interior", {0, 0, 0, 0.75, 0.5, 1, 1, 1}, 2},
                            RawKnots{"NaN interior", {0, 0, 0, 0.25, kNaN, 1, 1, 1}, 2},
                            RawKnots{"NaN first", {kNaN, 0, 0, 0.5, 0.75, 1, 1, 1}, 2},
                            RawKnots{"NaN last", {0, 0, 0, 0.5, 0.75, 1, 1, kNaN}, 2}}) {
    CAPTURE(c.name);
    CHECK(raw_elevation_message<T>(cast_all<T>(c.knots), c.degree) == message);
  }
  const std::vector<T> sorted = cast_all<T>({0, 0, 0, 0.5, 0.75, 1, 1, 1});
  CHECK(raw_elevation_message<T>(sorted, 2) == "<no exception>");
}

TEST_CASE_TEMPLATE("raw degree elevation: knots that span no finite length are refused", T, double,
                   float) {
  // An infinite knot ends in a weight `inf / inf`, a NaN that then spreads over the new control
  // points; the vectors are sorted and clamped, so only the span check can refuse them.
  const std::string prefix = "knots must span a finite length";
  for (const RawKnots& c :
       {RawKnots{"+inf last run", {0, 0, 0, 0.5, kInf, kInf, kInf}, 2},
        RawKnots{"-inf first run", {-kInf, -kInf, -kInf, 0, 1, 1, 1}, 2},
        RawKnots{"both ends infinite", {-kInf, -kInf, -kInf, 0, kInf, kInf, kInf}, 2}}) {
    CAPTURE(c.name);
    CHECK(raw_elevation_message<T>(cast_all<T>(c.knots), c.degree).find(prefix) == 0);
  }
}

TEST_CASE(
    "raw degree elevation: a span past the double range is refused and one inside it is not") {
  // Every knot is finite and the vector is sorted and clamped, yet `back - front` overflows to
  // infinity, a denominator no weight survives (issue #163). A span of 1.4e308, which
  // is finite, is elevated: the net of ones stays ones, the exact elevation of a constant.
  const std::vector<double> past = {-1.5e308, -1.5e308, -1.5e308, -1.5e308, 5e307,
                                    1e308,    1.5e308,  1.5e308,  1.5e308,  1.5e308};
  CHECK(raw_elevation_message<double>(past, 3).find("knots must span a finite length") == 0);

  const std::vector<double> inside = {-7e307, -7e307, -7e307, -7e307, 2.5e307,
                                      5e307,  7e307,  7e307,  7e307,  7e307};
  CHECK(raw_elevation_message<double>(inside, 3) == "<no exception>");
  const std::vector<double> ones(6, 1.0);
  const bs::KnotsAndCtrl<double> res = bs::elevate_degree_1d<double>(
      3, pantr::mdview<const double, 2>(ones.data(), 6, 1), sp(inside), 1);
  const double bound = elevation_error_bound<double>(3, 1, 1.0);
  for (std::size_t i = 0; i < res.ctrl.size(); ++i) {
    CHECK(std::abs(res.ctrl.data()[i] - 1.0) <= bound);
  }
}

TEST_CASE_TEMPLATE("raw degree elevation: a high-degree elevation within the derived bound", T,
                   double, float) {
  // The raw entry returns knots and control points, which are read back as a spline and compared
  // with the original in exact arithmetic, as the checks of `elevate_degree` are.
  struct Raw {
    int degree;
    std::vector<bspline_test::KnotRun> runs;
    int increment;
  };
  for (const Raw& c : {Raw{16, {{0.3, 1}, {0.6, 8}}, 1}, Raw{15, {{0.2, 15}}, 2}}) {
    CAPTURE(c.degree);
    CAPTURE(c.increment);
    const std::vector<Dir> dirs = {{clamped_runs(c.degree, c.runs), c.degree}};
    const bs::Bspline<T> b = scaled<T>(make_spline<T>(dirs, 2, false, 71U), 1.0 / 3.0);
    const std::span<const T> net = b.control_points();
    const bs::KnotsAndCtrl<T> res =
        bs::elevate_degree_1d<T>(c.degree, pantr::mdview<const T, 2>(net.data(), b.shape()[0], 2),
                                 b.space().spaces()[0].knots(), c.increment);

    // Every multiplicity grew by the increment.
    const auto before = multiplicities<T>(knots_of<T>(b, 0));
    const auto after = multiplicities<T>(res.knots);
    REQUIRE(after.size() == before.size());
    for (const auto& [value, mult] : before) {
      CHECK(after.at(value) == mult + c.increment);
    }

    const std::vector<Dir> elevated_dirs = {
        {std::vector<double>(res.knots.begin(), res.knots.end()), c.degree + c.increment}};
    const bs::Bspline<T> e(bspline_test::space_of<T>(elevated_dirs),
                           std::span<const T>(res.ctrl.data(), res.ctrl.size()), false);
    const double bound =
        elevation_error_bound<T>(c.degree, c.increment, oracle::max_abs_control_point<T>(b));
    const double error = exact_difference<T>(b, e);
    CHECK(error <= bound);
  }
}

TEST_CASE("degree elevation bound: the counts of its derivation evaluated exactly") {
  // The helper that every elevation test above is held to is itself held to the closed forms of
  // its derivation, in exact rationals: `gamma_K` for `K = 6 p t + 3 t^2 - t` (the counts below
  // are those of the derivation, 20 for (3, 1), 46 for (3, 2), 114 for (5, 3), 11092 for (2, 59)),
  // and for two directions `(1 + gamma_K1) (1 + gamma_K2) - 1`. The helper evaluates in `double`
  // with a few chained operations, each within `u` relative: eight `u` bound the whole.
  const oracle::Rational u(oracle::Integer(1), oracle::power_of_two(53));
  const auto gamma = [&u](long long k) {
    return oracle::Rational(k) * u / (1 - oracle::Rational(k) * u);
  };
  const double slack = 8.0 * 0x1p-53;
  struct Counts {
    int degree;
    long long increment;
    long long k;
  };
  for (const Counts& c :
       {Counts{3, 1, 20}, Counts{3, 2, 46}, Counts{5, 3, 114}, Counts{2, 59, 11092}}) {
    CAPTURE(c.degree);
    CAPTURE(c.increment);
    const oracle::Rational want = gamma(c.k);
    CHECK(oracle::within(elevation_error_bound<double>(c.degree, c.increment, 1.0), want,
                         slack * static_cast<double>(want)));
  }
  // Two directions: the second starts from control points within `1 + E` of the first.
  const std::vector<bspline_test::ElevationStep> two = {{.degree = 3, .increment = 1},
                                                        {.degree = 3, .increment = 2}};
  const oracle::Rational both = (1 + gamma(20)) * (1 + gamma(46)) - 1;
  CHECK(oracle::within(
      elevation_error_bound<double>(std::span<const bspline_test::ElevationStep>(two), 1.0), both,
      slack * static_cast<double>(both)));
  // `float` rounds once more: `gamma_K (1 + u32) + u32`, and half the smallest subnormal.
  const oracle::Rational u32(oracle::Integer(1), oracle::power_of_two(24));
  const oracle::Rational half_subnormal(oracle::Integer(1), oracle::power_of_two(150));
  const oracle::Rational single = gamma(20) * (1 + u32) + u32 + half_subnormal;
  CHECK(oracle::within(elevation_error_bound<float>(3, 1, 1.0), single,
                       slack * static_cast<double>(single)));
  // The bound scales with `M`, and a direction left alone costs nothing.
  CHECK(elevation_error_bound<double>(3, 0, 1.0) == 0.0);
  CHECK(oracle::within(elevation_error_bound<double>(3, 1, 4.0), 4 * gamma(20),
                       slack * 4.0 * static_cast<double>(gamma(20))));
}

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

TEST_CASE("degree kernels: the clamped-ends test is by bit identity") {
  const std::vector<double> k = {0, 0, 0, 0.5, 1, 1, 1};
  const auto ends = bs::clamped_ends<double>(sp(k), 2);
  CHECK(ends.first);
  CHECK(ends.second);
  const std::vector<double> nearly = {0, 0, 1e-300, 0.5, 1, 1, 1};
  CHECK_FALSE(bs::clamped_ends<double>(sp(nearly), 2).first);
  // At degree 0 both runs are one knot long: any vector passes.
  const std::vector<double> any = {0.0, 0.25, 1.0};
  CHECK(bs::clamped_ends<double>(sp(any), 0).first);
  CHECK(bs::clamped_ends<double>(sp(any), 0).second);
  CHECK_NOTHROW(bs::check_clamped_knots<double>(sp(any), 0, "x"));
}

namespace {

/// A random clamped knot vector: degree 0 to 5, up to four distinct interior breakpoints on the
/// grid of sixteenths, each of a multiplicity from 1 to `degree + 1`; and an increment from 1 to 3.
/// The generator is a fixed xorshift, so a failure repeats.
struct RandomCase {
  std::vector<double> knots;
  int degree;
  long long increment;
};

RandomCase random_case(std::uint32_t& state) {
  const auto next = [&state](std::uint32_t bound) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state % bound;
  };
  RandomCase c;
  c.degree = static_cast<int>(next(6));
  c.increment = 1 + static_cast<long long>(next(3));
  std::vector<double> interior;
  std::uint32_t grid = 0;
  const std::uint32_t breaks = next(5);
  for (std::uint32_t b = 0; b < breaks; ++b) {
    grid += 1 + next(3);
    if (grid >= 16) {
      break;
    }
    const std::uint32_t mult = 1 + next(static_cast<std::uint32_t>(c.degree) + 1);
    interior.insert(interior.end(), mult, static_cast<double>(grid) / 16.0);
  }
  c.knots = clamped(c.degree, interior);
  return c;
}

}  // namespace

TEST_CASE_TEMPLATE("degree elevation and reduction: random knot vectors, every multiplicity", T,
                   double, float) {
  // The kernels' index arithmetic is intricate (the amended loop bound, the first coefficient a
  // segment contributes, the inverse insertions), so a sweep over random clamped vectors with
  // interior multiplicities from 1 to degree + 1 is the test the sanitizer builds are for: an
  // out-of-range read or write fails there. Each case also keeps the mapping, in exact arithmetic.
  std::uint32_t state = 0x9E3779B9U;
  for (int n = 0; n < 150; ++n) {
    const RandomCase c = random_case(state);
    CAPTURE(n);
    CAPTURE(c.degree);
    CAPTURE(c.increment);
    const bs::Bspline<T> b =
        make_spline<T>({{c.knots, c.degree}}, 2, (n % 3) == 0, static_cast<unsigned>(n));
    const std::vector<long long> inc = {c.increment};
    const bs::Bspline<T> e = elevate<T>(b, inc);
    REQUIRE(e.control_points().size() ==
            static_cast<std::size_t>(e.space().spaces()[0].num_basis()) * e.cp_size());
    CHECK(exact_difference<T>(b, e) <=
          elevation_error_bound<T>(b, std::span<const long long>(inc)));
    if (c.degree >= 1) {
      const bs::Bspline<T> back = reduce<T>(e, {c.increment});
      CHECK(knots_of<T>(back, 0) == knots_of<T>(b, 0));
      CHECK(exact_difference<T>(back, b) <= tier_tolerance(b));
      // And a reduction of the original, which is only an approximation, must still be a
      // well-formed spline: as many control points as functions. (A rational reduction may be
      // refused for a weight it drives through zero, which the weight test below pins.)
      if (!b.rational()) {
        const bs::Bspline<T> r = reduce<T>(b, {1});
        CHECK(r.control_points().size() ==
              static_cast<std::size_t>(r.space().spaces()[0].num_basis()) * r.cp_size());
      }
    }
  }
}
