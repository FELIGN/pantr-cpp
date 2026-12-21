// Degree elevation and reduction over random clamped knot vectors, held to the bounds of
// test_bspline_degree.cpp (elevation) and test_bspline_degree_reduction.cpp (reduction).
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
using bspline_degree_test::elevate;
using bspline_degree_test::multiplicities;
using bspline_degree_test::reduce;
using bspline_test::clamped;
using bspline_test::elevation_error_bound;
using bspline_test::exact_difference;
using bspline_test::knots_of;
using bspline_test::make_spline;
using bspline_test::tier_tolerance;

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
