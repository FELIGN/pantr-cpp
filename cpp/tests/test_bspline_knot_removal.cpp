// Knot removal of a B-spline: what the default removes, what a tolerance removes, the tolerance
// helpers, and the refusals with their messages.
//
// Oracles. A knot just inserted (by the exact Oslo refinement the library already tests against
// Boehm's insertion) is redundant by construction, so removing it must give back the knot vector
// bit for bit and the control points to round-off; and the removed spline must be the same
// mapping, which the exact-rational Cox-de Boor evaluation of bspline_exact_eval.hpp decides with
// no rounding of its own. A knot the curve needs must stay under the default and go under a
// budget larger than the geometry. The tolerance helpers are checked against the closed forms of
// their derivations (specification pins, not a second implementation of the algorithm).
//
// Tolerances are the conservative tier of `pantr::tolerance` (a long accumulation, or a
// condition number up to about 1e3) times the control-point scale: a removal runs the one-sided
// reconstructions of A5.8 over at most `degree + 1` points from each side, and the knot spans of
// the cases below keep the `1 / alpha` amplification of those steps far under a thousand.
#include <doctest/doctest.h>

#include "bspline_test_support.hpp"

#include <pantr/bspline/bspline.hpp>
#include <pantr/bspline/knot_insertion.hpp>
#include <pantr/bspline/knot_removal.hpp>
#include <pantr/core/errors.hpp>
#include <pantr/core/format.hpp>
#include <pantr/tolerance.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace bs = pantr::bspline;
namespace oracle = bspline_oracle;
using bspline_test::cast_all;
using bspline_test::clamped;
using bspline_test::Dir;
using bspline_test::exact_difference;
using bspline_test::insert_in;
using bspline_test::knots_of;
using bspline_test::make_spline;
using bspline_test::max_difference;
using bspline_test::message_of;
using bspline_test::remove_in;
using bspline_test::sp;
using bspline_test::tier_tolerance;
using bspline_test::values;

TEST_CASE_TEMPLATE("knot removal: a knot just inserted comes out, knots bit for bit", T, double,
                   float) {
  // Oracle: the original spline. The knot vector must come back identical; the control points to
  // the conservative tier (the insertion and the removal each run a short convex or affine chain);
  // and the mapping is the same one, decided in exact arithmetic.
  for (int p = 1; p <= 5; ++p) {
    CAPTURE(p);
    const auto dirs = std::vector<Dir>{{clamped(p, {0.25, 0.5, 0.75}), p}};
    const bs::Bspline<T> original = make_spline<T>(dirs, 3, false, 11U + static_cast<unsigned>(p));
    const bs::Bspline<T> inserted = insert_in<T>(original, 0, {0.375});
    REQUIRE(inserted.space().spaces()[0].knots().size() ==
            original.space().spaces()[0].knots().size() + 1);

    const bs::Bspline<T> back = remove_in<T>(inserted, 0, {0.375}, std::nullopt, std::nullopt);
    CHECK(knots_of<T>(back, 0) == knots_of<T>(original, 0));
    REQUIRE(back.control_points().size() == original.control_points().size());
    CHECK(max_difference<T>(back.control_points(), original.control_points()) <=
          tier_tolerance(original));
    CHECK(exact_difference<T>(back, inserted) <= tier_tolerance(original));
  }
}

TEST_CASE_TEMPLATE("knot removal: a repeated knot comes out as often as it was inserted", T, double,
                   float) {
  // A knot of multiplicity s is removed s times by the default (the count is capped at the degree,
  // which is also the largest multiplicity an interior knot of a continuous spline has), and
  // `num` limits it. Every (degree, multiplicity) pair up to degree 6 reaches the kernel's
  // scratch buffer at its bound, which is what the sanitizer builds of this test are for.
  for (int p = 1; p <= 6; ++p) {
    for (int s = 1; s <= p; ++s) {
      CAPTURE(p);
      CAPTURE(s);
      const auto dirs = std::vector<Dir>{{clamped(p, {0.25, 0.75}), p}};
      const bs::Bspline<T> original =
          make_spline<T>(dirs, 2, false, 31U * static_cast<unsigned>(p) + static_cast<unsigned>(s));
      const bs::Bspline<T> inserted =
          insert_in<T>(original, 0, std::vector<double>(static_cast<std::size_t>(s), 0.5));

      const bs::Bspline<T> all = remove_in<T>(inserted, 0, {0.5}, std::nullopt, std::nullopt);
      CHECK(knots_of<T>(all, 0) == knots_of<T>(original, 0));
      CHECK(max_difference<T>(all.control_points(), original.control_points()) <=
            tier_tolerance(original));

      const bs::Bspline<T> one = remove_in<T>(inserted, 0, {0.5}, 1, std::nullopt);
      CHECK(knots_of<T>(one, 0).size() == knots_of<T>(inserted, 0).size() - 1);
      // A request for more than the multiplicity is capped, not refused.
      const bs::Bspline<T> capped = remove_in<T>(inserted, 0, {0.5}, 1000, std::nullopt);
      CHECK(knots_of<T>(capped, 0) == knots_of<T>(original, 0));
    }
  }
}

TEST_CASE_TEMPLATE(
    "knot removal: a knot the curve needs stays under the default and goes under a "
    "large budget",
    T, double, float) {
  for (int p = 2; p <= 4; ++p) {
    CAPTURE(p);
    const auto dirs = std::vector<Dir>{{clamped(p, {0.25, 0.5, 0.75}), p}};
    const bs::Bspline<T> b = make_spline<T>(dirs, 2, false, 5U + static_cast<unsigned>(p));

    // The default is lossless: nothing is removed, and the control points are returned unchanged.
    const bs::Bspline<T> kept = remove_in<T>(b, 0, {0.5}, std::nullopt, std::nullopt);
    CHECK(knots_of<T>(kept, 0) == knots_of<T>(b, 0));
    CHECK(max_difference<T>(kept.control_points(), b.control_points()) == 0.0);

    // A budget larger than the geometry removes it (one removal: the knot has multiplicity one).
    const bs::Bspline<T> gone = remove_in<T>(b, 0, {0.5}, std::nullopt, 1.0e6);
    CHECK(knots_of<T>(gone, 0).size() == knots_of<T>(b, 0).size() - 1);

    // A tolerance of zero accepts only a removal that reconstructs the points exactly.
    const bs::Bspline<T> zero = remove_in<T>(b, 0, {0.5}, std::nullopt, 0.0);
    CHECK(knots_of<T>(zero, 0) == knots_of<T>(b, 0));
    // An infinite budget accepts any, a NaN none.
    CHECK(knots_of<T>(
              remove_in<T>(b, 0, {0.5}, std::nullopt, std::numeric_limits<double>::infinity()), 0)
              .size() == knots_of<T>(b, 0).size() - 1);
    CHECK(knots_of<T>(
              remove_in<T>(b, 0, {0.5}, std::nullopt, std::numeric_limits<double>::quiet_NaN()),
              0) == knots_of<T>(b, 0));
  }
}

TEST_CASE_TEMPLATE(
    "knot removal: surfaces and volumes remove per direction, the floor spanning the "
    "stacked points",
    T, double, float) {
  const std::vector<Dir> dirs = {
      {clamped(3, {0.25, 0.5, 0.75}), 3}, {clamped(2, {0.5}), 2}, {clamped(2, {0.25, 0.75}), 2}};
  const bs::Bspline<T> original = make_spline<T>(dirs, 2, false, 77U);

  bs::Bspline<T> refined = insert_in<T>(original, 0, {0.375, 0.375});
  refined = insert_in<T>(refined, 1, {0.25});
  refined = insert_in<T>(refined, 2, {0.5});

  const std::vector<T> v0 = cast_all<T>({0.375});
  const std::vector<T> v1 = cast_all<T>({0.25});
  const std::vector<T> v2 = cast_all<T>({0.5});
  const std::vector<std::span<const T>> per = {sp(v0), sp(v1), sp(v2)};
  const bs::Bspline<T> back = bs::remove_knots<T>(refined, per, std::nullopt, std::nullopt);

  for (std::size_t d = 0; d < 3; ++d) {
    CHECK(knots_of<T>(back, d) == knots_of<T>(original, d));
  }
  CHECK(max_difference<T>(back.control_points(), original.control_points()) <=
        tier_tolerance(original));
  CHECK(exact_difference<T>(back, refined) <= tier_tolerance(original));

  // A direction with no values is left as it was, sharing its space.
  const bs::Bspline<T> only_one = remove_in<T>(refined, 1, {0.25}, std::nullopt, std::nullopt);
  CHECK(knots_of<T>(only_one, 0) == knots_of<T>(refined, 0));
  CHECK(knots_of<T>(only_one, 2) == knots_of<T>(refined, 2));
  CHECK(knots_of<T>(only_one, 1) == knots_of<T>(original, 1));
}

TEST_CASE_TEMPLATE("knot removal: a rational spline is graded in projected space", T, double,
                   float) {
  const auto dirs = std::vector<Dir>{{clamped(3, {0.25, 0.5, 0.75}), 3}};
  const bs::Bspline<T> original = make_spline<T>(dirs, 2, true, 9U);
  const bs::Bspline<T> inserted = insert_in<T>(original, 0, {0.375});

  // Exactly redundant: out under the default floor, and under an explicit tolerance.
  for (const std::optional<double> tol : {std::optional<double>{}, std::optional<double>{1.0e-3}}) {
    const bs::Bspline<T> back = remove_in<T>(inserted, 0, {0.375}, std::nullopt, tol);
    CHECK(knots_of<T>(back, 0) == knots_of<T>(original, 0));
    CHECK(exact_difference<T>(back, inserted) <= tier_tolerance(original));
  }

  // A weight that is not strictly positive cannot be converted to a homogeneous budget.
  std::vector<double> cp(original.control_points().begin(), original.control_points().end());
  cp[2] = 0.0;  // the weight of the first control point
  const std::vector<T> cpt = cast_all<T>(cp);
  const bs::Bspline<T> degenerate(original.space(), sp(cpt), true);
  CHECK_THROWS_WITH_AS(
      static_cast<void>(remove_in<T>(degenerate, 0, {0.5}, std::nullopt, 1.0e-3)),
      "Knot removal with an explicit tolerance needs strictly positive weights to convert the "
      "tolerance into homogeneous coordinates; the smallest is 0.0.",
      pantr::value_error);
  // The default floor needs no conversion: it is a statement about the arithmetic.
  CHECK_NOTHROW(static_cast<void>(remove_in<T>(degenerate, 0, {0.5}, std::nullopt, std::nullopt)));
}

TEST_CASE("knot removal: the round-off floor is the derivation's closed form") {
  // Specification pin: floor = 2 * strict * (degree + 1) * scale * sqrt(num_stacked), and the
  // scale is max(bounding-box diagonal, largest norm) of the rows.
  const std::vector<double> flat = {3.0, 4.0, -1.0, 0.0, 0.5, -6.0};  // three rows of two
  const std::span<const double> ctrl(flat);
  // Diagonal: extents (4, 10) -> sqrt(116); largest norm: sqrt(37).
  const double diagonal = std::sqrt(4.0 * 4.0 + 10.0 * 10.0);
  CHECK(bs::control_point_scale<double>(ctrl, 2) == diagonal);
  const double strict = static_cast<double>(pantr::tolerance::get_strict<double>());
  for (int degree : {1, 3, 7}) {
    CHECK(bs::roundoff_deviation_floor<double>(ctrl, 2, degree, 1) ==
          2.0 * strict * static_cast<double>(degree + 1) * diagonal);
  }
  // The stacking factor is a square root: 10000 stacked points is a factor of 100. Relative, with
  // no absolute floor: the values are below 1e-11, under doctest's default scale of 1.
  CHECK(bs::roundoff_deviation_floor<double>(ctrl, 2, 3, 10000) ==
        doctest::Approx(100.0 * bs::roundoff_deviation_floor<double>(ctrl, 2, 3, 1))
            .epsilon(1e-14)
            .scale(0.0));
  // A row larger than the diagonal wins; a NaN coordinate makes the scale NaN, as NumPy's max does.
  const std::vector<double> one_row = {3.0, 4.0};
  CHECK(bs::control_point_scale<double>(std::span<const double>(one_row), 2) == 5.0);
  const std::vector<double> with_nan = {3.0, std::numeric_limits<double>::quiet_NaN(), 1.0, 2.0};
  CHECK(std::isnan(bs::control_point_scale<double>(std::span<const double>(with_nan), 2)));
}

TEST_CASE("knot removal: the stacked point count is the product of the other extents") {
  // Asserted on the count itself, because the removal tests above are not built to separate the
  // two natural mistakes (the reduced axis instead of the others): they would change the floor by a
  // factor the exactly redundant knots of those tests may or may not notice. A lopsided net
  // separates the two mistakes by three orders of magnitude.
  const std::vector<std::size_t> lopsided = {7, 4003, 3};
  CHECK(bs::num_stacked_control_points(lopsided, 0) == 4003);
  CHECK(bs::num_stacked_control_points(lopsided, 1) == 7);
  CHECK(bs::num_stacked_control_points(std::vector<std::size_t>{9, 3}, 0) == 1);
  const std::vector<std::size_t> volume = {5, 6, 7, 3};
  CHECK(bs::num_stacked_control_points(volume, 0) == 42);
  CHECK(bs::num_stacked_control_points(volume, 1) == 35);
  CHECK(bs::num_stacked_control_points(volume, 2) == 30);
}

TEST_CASE("knot removal: the homogeneous tolerance is Eq. (5.30) of The NURBS Book") {
  // Specification pin: TOL = d * w_min / (1 + |P|_max), |P|_max the largest projected norm.
  const std::vector<double> flat = {2.0, 4.0, 2.0,   // P = (1, 2), w = 2
                                    3.0, 0.0, 0.5,   // P = (6, 0), w = 0.5
                                    1.0, 1.0, 1.0};  // P = (1, 1), w = 1
  const double p_max = 6.0;
  CHECK(bs::homogeneous_deviation_tolerance<double>(std::span<const double>(flat), 3, 1.0e-3) ==
        1.0e-3 * 0.5 / (1.0 + p_max));
  const std::vector<double> bad = {1.0, 1.0, 0.0};
  CHECK_THROWS_WITH_AS(static_cast<void>(bs::homogeneous_deviation_tolerance<double>(
                           std::span<const double>(bad), 3, 1.0)),
                       "Knot removal with an explicit tolerance needs strictly positive weights to "
                       "convert the tolerance into homogeneous coordinates; the smallest is 0.0.",
                       pantr::value_error);
}

TEST_CASE("knot removal: the knot lookup is absolute and compares in the storage type") {
  const std::vector<double> kd = {0, 0, 0, 1, 2, 3, 3, 3};
  // An exact hit, a near miss relative 1e-6 away, and a value within the absolute tolerance.
  for (const double base : {1.0, 100.0, 1.0e6}) {
    std::vector<double> scaled = kd;
    for (double& v : scaled) {
      v *= base;
    }
    const std::pair<std::size_t, std::int64_t> hit =
        bs::detail::find_knot_index_and_multiplicity<double>(sp(scaled), 2, base, 1.0e-15);
    CHECK(hit.first == 3);
    CHECK(hit.second == 1);
    CHECK_THROWS_AS(static_cast<void>(bs::detail::find_knot_index_and_multiplicity<double>(
                        sp(scaled), 2, base * (1.0 + 1.0e-6), 1.0e-15)),
                    pantr::value_error);
  }
  // The last index of a repeated knot, and the message with the Python spellings.
  const std::pair<std::size_t, std::int64_t> end =
      bs::detail::find_knot_index_and_multiplicity<double>(sp(kd), 2, 3.0, 1.0e-12);
  CHECK(end.first == 7);
  CHECK(end.second == 3);
  CHECK_THROWS_WITH_AS(static_cast<void>(bs::detail::find_knot_index_and_multiplicity<double>(
                           sp(kd), 2, 1.5, 1.0e-12)),
                       "Knot value 1.5 not found in knot vector (tolerance=1e-12).",
                       pantr::value_error);
  // A float tolerance is rounded to float before the comparison, as NumPy compares a float32 array
  // with a Python float. The two float knots below are 2^-23 apart; a tolerance a hair under that
  // gap rounds to it as a float, so the lookup finds the knot, where a comparison made in double
  // would not; and a tolerance of half the gap finds nothing under either.
  const float one = 1.0F;
  const float next = std::nextafter(one, 2.0F);
  const double gap = static_cast<double>(next - one);
  const std::vector<float> kf = {0.0F, 0.0F, 0.0F, one, 5.0F, 5.0F, 5.0F};
  CHECK_NOTHROW(static_cast<void>(bs::detail::find_knot_index_and_multiplicity<float>(
      std::span<const float>(kf), 2, static_cast<double>(next), gap * (1.0 - 1.0e-8))));
  CHECK_THROWS_AS(static_cast<void>(bs::detail::find_knot_index_and_multiplicity<float>(
                      std::span<const float>(kf), 2, static_cast<double>(next), gap / 2.0)),
                  pantr::value_error);
}

TEST_CASE("knot removal: refusals and their messages") {
  const std::vector<double> k = clamped(3, {0.25, 0.5, 0.75});
  const auto dirs = std::vector<Dir>{{k, 3}};
  const bs::Bspline<double> b = make_spline<double>(dirs, 2, false, 3U);
  const double tol_space = b.space().spaces()[0].tolerance();
  const auto call = [&](const std::vector<double>& drop,
                        std::optional<long long> num = std::nullopt) {
    return [&b, drop, num] { static_cast<void>(remove_in<double>(b, 0, drop, num, std::nullopt)); };
  };
  const auto what = [](const std::function<void()>& f) { return message_of(f); };

  CHECK(what(call({0.5}, 0)) == "num must be a positive integer or None, got 0.");
  CHECK(what(call({0.5}, -3)) == "num must be a positive integer or None, got -3.");
  CHECK(what(call({0.3})) ==
        "Knot value 0.3 not found in knot vector (tolerance=" + pantr::py_repr(tol_space) + ").");
  CHECK(what(call({0.0})) == "Cannot remove boundary knot 0.0 (domain start).");
  CHECK(what(call({1.0})) == "Cannot remove boundary knot 1.0 (domain end).");

  // A periodic direction is refused first, with its direction.
  const std::vector<double> per_knots = {-0.75, -0.5, -0.25, 0.0, 0.25, 0.5,
                                         0.75,  1.0,  1.25,  1.5, 1.75};
  std::vector<bs::BsplineSpace1D<double>> spaces;
  spaces.emplace_back(sp(per_knots), 2, true);
  const std::vector<double> cp = values(static_cast<std::size_t>(spaces[0].num_basis()), 5U);
  const bs::Bspline<double> periodic(bs::BsplineSpace<double>(std::move(spaces)), sp(cp), false);
  CHECK(message_of([&] {
          static_cast<void>(remove_in<double>(periodic, 0, {0.25}, std::nullopt, std::nullopt));
        }) == "Knot removal is not supported for periodic B-splines (direction 0 is periodic).");

  // The dimension, and a request that names nothing.
  const std::vector<double> v = {0.5};
  const std::vector<std::span<const double>> two = {sp(v), sp(v)};
  CHECK(message_of([&] {
          static_cast<void>(bs::remove_knots<double>(b, two, std::nullopt, std::nullopt));
        }) == "knot_values sequence length (2) must match dim (1).");
  const std::vector<std::span<const double>> none = {std::span<const double>()};
  CHECK(message_of([&] {
          static_cast<void>(bs::remove_knots<double>(b, none, std::nullopt, std::nullopt));
        }) == "At least one direction must have a non-empty array of knot values to remove.");
}

TEST_CASE("knot removal: a knot outside the domain is refused, not read out of bounds") {
  // The ghost knots of an unclamped vector are knots of the vector, and the previous
  // implementation removed them by reading and writing outside its arrays. They are refused now.
  const std::vector<double> k = {0, 1, 2, 3, 4, 5, 6, 7, 8};
  const auto dirs = std::vector<Dir>{{k, 2}};
  const bs::Bspline<double> b = make_spline<double>(dirs, 1, false, 8U);
  for (const double v : {0.0, 1.0, 7.0, 8.0}) {
    CAPTURE(v);
    const std::string msg =
        message_of([&] { static_cast<void>(remove_in<double>(b, 0, {v}, std::nullopt, 1.0e9)); });
    CHECK(msg.find("is not an interior knot of the domain [2.0, 6.0].") != std::string::npos);
  }
  // The interior knots of the same vector are fine: they are the ordinary case.
  for (const double v : {3.0, 4.0, 5.0}) {
    CAPTURE(v);
    const bs::Bspline<double> r = remove_in<double>(b, 0, {v}, std::nullopt, 1.0e9);
    CHECK(knots_of<double>(r, 0).size() == k.size() - 1);
  }
}

TEST_CASE("knot removal: the default removes every copy of a repeated knot that was inserted") {
  // Oracle: the original knot vector, and the explicit tolerance of the conservative tier on the
  // same input. Every copy is redundant by construction (the inserted knots are exactly
  // removable), so the default must remove as many as the explicit tolerance does: all of them.
  //
  // For a rational degree-5 curve with three copies of a knot a sixteenth from the start of the
  // domain, the second and third copies amplify the rounding the insertion left in the net about
  // twenty and forty times as much as the first does (`removal_floor_safety` in
  // knot_removal.hpp). A floor that did not grow with that amplification left one or two copies in
  // some seeds; the rounding of the insertion decides which, so they differ between
  // instruction-set rungs. The sweep asks that no seed does.
  constexpr int degree = 5;
  constexpr int copies = 3;
  int left_a_copy = 0;
  for (unsigned seed = 0; seed < 128; ++seed) {
    CAPTURE(seed);
    const auto dirs = std::vector<Dir>{{clamped(degree, {0.25, 0.75}), degree}};
    const bs::Bspline<double> original = make_spline<double>(dirs, 2, true, seed);
    const bs::Bspline<double> inserted =
        insert_in<double>(original, 0, std::vector<double>(copies, 0.0625));

    // An explicit tolerance of the conservative tier removes every copy: they are redundant.
    const bs::Bspline<double> explicit_tol =
        remove_in<double>(inserted, 0, {0.0625}, std::nullopt, tier_tolerance(original));
    CHECK(knots_of<double>(explicit_tol, 0) == knots_of<double>(original, 0));

    // The default removes as many.
    const bs::Bspline<double> by_default =
        remove_in<double>(inserted, 0, {0.0625}, std::nullopt, std::nullopt);
    if (knots_of<double>(by_default, 0).size() > knots_of<double>(original, 0).size()) {
      ++left_a_copy;
    }
  }
  CHECK(left_a_copy == 0);
}

TEST_CASE("knot removal: the default removes a single copy a sixty-fourth from a clamped end") {
  // Oracle: the original knot vector, and the explicit tolerance of the conservative tier on the
  // same input, which removes the copy: it is redundant by construction.
  //
  // Degree 4, interior knots 1/4 and 3/4, one copy of 1/64 (issue #61). The deviation
  // A5.8 measures there is the net's rounding sent through a map whose norm grows towards a clamped
  // end, and it exceeded the first-copy floor in most seeds, although removing the copy moves the
  // curve by a small fraction of that floor. The rounding of the insertion decides which seeds, so
  // they differ between instruction-set rungs: the sweep asks that no seed keeps the copy.
  //
  // The support's nets are multiples of 1/64, on which inserting a dyadic knot rounds nothing; a
  // third of them is not dyadic, so the insertion leaves the rounding the issue is about. Scaling
  // a whole row, the weight included, leaves a rational curve's points where they were.
  //
  // The start of the domain only: its mirror image, a copy at 63/64, gets the same verdict
  // (issue #135) and is pinned by the Python sweep in `tests/test_knot_removal.py`.
  constexpr int degree = 4;
  constexpr double knot = 1.0 / 64.0;
  constexpr double third = 1.0 / 3.0;
  for (const bool rational : {false, true}) {
    CAPTURE(rational);
    int left_a_copy = 0;
    for (unsigned seed = 0; seed < 128; ++seed) {
      CAPTURE(seed);
      const auto dirs = std::vector<Dir>{{clamped(degree, {0.25, 0.75}), degree}};
      const bs::Bspline<double> dyadic = make_spline<double>(dirs, 2, rational, seed);
      std::vector<double> cp(dyadic.control_points().begin(), dyadic.control_points().end());
      for (double& x : cp) {
        x *= third;
      }
      const bs::Bspline<double> original(dyadic.space(), sp(cp), rational);
      const bs::Bspline<double> inserted = insert_in<double>(original, 0, {knot});

      const bs::Bspline<double> explicit_tol =
          remove_in<double>(inserted, 0, {knot}, std::nullopt, tier_tolerance(original));
      CHECK(knots_of<double>(explicit_tol, 0) == knots_of<double>(original, 0));

      const bs::Bspline<double> by_default =
          remove_in<double>(inserted, 0, {knot}, std::nullopt, std::nullopt);
      if (knots_of<double>(by_default, 0).size() > knots_of<double>(original, 0).size()) {
        ++left_a_copy;
      }
    }
    CHECK(left_a_copy == 0);
  }
}

TEST_CASE("knot removal: the change bound bounds the move and is the net's change") {
  // Oracles. The exact-rational evaluation of the curves before and after a removal, which the
  // bound must not undercut beyond its own rounding: the knot inserted back into the result is one
  // two-term convex combination per row, then a subtraction, at most 3 eps times the scale, within
  // the strict tier. And a net moved at one row by a known vector, whose bound is that vector's
  // length, to the same rounding.
  constexpr int degree = 4;
  constexpr double knot = 1.0 / 64.0;
  const double strict = static_cast<double>(pantr::tolerance::get_strict<double>());
  const auto dirs = std::vector<Dir>{{clamped(degree, {0.25, 0.75}), degree}};
  for (unsigned seed = 0; seed < 8; ++seed) {
    CAPTURE(seed);
    const bs::Bspline<double> dyadic = make_spline<double>(dirs, 2, false, seed);
    std::vector<double> cp(dyadic.control_points().begin(), dyadic.control_points().end());
    for (double& x : cp) {
      x /= 3.0;
    }
    const bs::Bspline<double> original(dyadic.space(), sp(cp), false);
    const bs::Bspline<double> inserted = insert_in<double>(original, 0, {knot});
    const std::vector<double> fine = knots_of<double>(inserted, 0);
    const std::vector<double> net(inserted.control_points().begin(),
                                  inserted.control_points().end());
    const std::size_t rows = net.size() / 2;
    const pantr::mdview<const double, 2> view(net.data(), rows, std::size_t{2});
    const double scale = bs::control_point_scale<double>(sp(net), 2);

    // A removal forced by an infinite budget, then its bound against the exact move of the curve.
    const bs::Bspline<double> removed = remove_in<double>(inserted, 0, {knot}, std::nullopt,
                                                          std::numeric_limits<double>::infinity());
    REQUIRE(knots_of<double>(removed, 0) == knots_of<double>(original, 0));
    pantr::NdArray<double> removed_net({rows - 1, std::size_t{2}});
    std::copy(removed.control_points().begin(), removed.control_points().end(), removed_net.data());
    const bs::RemovalResult<double> forced{knots_of<double>(removed, 0), std::move(removed_net), 1};
    const double bound = bs::detail::removal_change_bound<double>(degree, sp(fine), view, forced);
    CHECK(exact_difference<double>(removed, inserted) <= bound + strict * scale);

    // Moving one row of the fine net by (3, 4) eps * scale moves the bound to that length.
    std::vector<double> moved = net;
    const double unit = std::numeric_limits<double>::epsilon() * scale;
    moved[4 * 2] += 3.0 * unit;
    moved[4 * 2 + 1] += 4.0 * unit;
    const pantr::mdview<const double, 2> moved_view(moved.data(), rows, std::size_t{2});
    const std::vector<double> coarse_knots = knots_of<double>(original, 0);
    pantr::NdArray<double> coarse_net({rows - 1, std::size_t{2}});
    std::copy(cp.begin(), cp.end(), coarse_net.data());
    const bs::RemovalResult<double> coarse{coarse_knots, std::move(coarse_net), 1};
    const double moved_bound =
        bs::detail::removal_change_bound<double>(degree, sp(fine), moved_view, coarse);
    CHECK(std::abs(moved_bound - 5.0 * unit) <= strict * scale);
  }
}

TEST_CASE_TEMPLATE("knot removal: the discrepancy norms are the exact ones", T, double, float) {
  // Oracle: kappa_t computed in exact rational arithmetic, by running A5.8 on the identity net with
  // the knots of each case (an independent replica, not this file's kernel). The kernel's float64
  // recurrence reproduces them to the conservative tier relative (a chain of at most 2 (degree + 1)
  // steps per pass, with the `1 / alpha` amplification of these knot spans far under a thousand).
  // The knots are dyadic, so they are the same in float.
  struct Case {
    int degree;
    std::vector<double> interior;
    double knot;
    int multiplicity;
    std::vector<double> kappa;  // one per pass: the number of passes is its size
  };
  const std::vector<Case> cases = {
      // Degree 5, three copies a sixteenth from a clamped end: the case of issue #15.
      {5,
       {0.0625, 0.0625, 0.0625, 0.25, 0.75},
       0.0625,
       3,
       {338.0 / 45.0, 36514.0 / 225.0, 70204.0 / 225.0}},
      // Degree 3, two copies: the second copy's map is smaller than the first's (ratio 440/549).
      {3, {0.25, 0.4375, 0.4375, 0.5, 0.75}, 0.4375, 2, {122.0 / 35.0, 176.0 / 63.0}},
      // Degree 4, three copies and two passes: the row window depends on both counts.
      {4, {0.25, 0.375, 0.375, 0.375, 0.75}, 0.375, 3, {22.0 / 5.0, 27.0 / 5.0}},
  };
  const double tol = static_cast<double>(pantr::tolerance::get_conservative<double>());
  for (const Case& c : cases) {
    CAPTURE(c.degree);
    const std::vector<T> knots = cast_all<T>(clamped(c.degree, c.interior));
    const auto passes = static_cast<int>(c.kappa.size());
    const std::size_t r =
        static_cast<std::size_t>(c.degree) + 1 +
        static_cast<std::size_t>(std::find(c.interior.begin(), c.interior.end(), c.knot) -
                                 c.interior.begin()) +
        static_cast<std::size_t>(c.multiplicity) - 1;
    REQUIRE(static_cast<double>(knots[r]) == c.knot);
    REQUIRE(static_cast<double>(knots[r + 1]) != c.knot);
    const std::vector<double> norms = bs::detail::removal_discrepancy_norms<T>(
        c.degree, sp(knots), c.knot, r, c.multiplicity, passes);
    REQUIRE(norms.size() == c.kappa.size());
    for (std::size_t t = 0; t < norms.size(); ++t) {
      CAPTURE(t);
      CHECK(norms[t] == doctest::Approx(c.kappa[t]).epsilon(tol));
    }
  }
}

TEST_CASE("knot removal: the floor grows by the norm ratio, clamped to [1, the cap]") {
  // Oracle: the exact kappa of the case above and the closed form of the cap.
  const double conservative = pantr::tolerance::conservative_eps_factor;
  for (const int degree : {1, 5, 7}) {
    CAPTURE(degree);
    // The cap is the conservative tier over the first-copy floor's factor, 2 * 4 * (degree + 1).
    CHECK(bs::removal_floor_growth_cap(degree) == conservative / (8.0 * (degree + 1)));
    // So the capped floor is the conservative tier times the scale.
    const std::vector<double> flat = {3.0, 4.0, -1.0, 0.0, 0.5, -6.0};
    const double scale = bs::control_point_scale<double>(sp(flat), 2);
    CHECK(bs::roundoff_deviation_floor<double>(sp(flat), 2, degree, 1) *
              bs::removal_floor_growth_cap(degree) ==
          doctest::Approx(pantr::tolerance::get_conservative<double>() * scale)
              .epsilon(static_cast<double>(pantr::tolerance::get_strict<double>()))
              .scale(0.0));
  }
  // The cap reaches 1 at degree 511 and is below it from 512, where the lower clamp wins.
  CHECK(bs::removal_floor_growth_cap(511) == 1.0);
  CHECK(bs::removal_floor_growth_cap(512) < 1.0);

  const double tol = static_cast<double>(pantr::tolerance::get_conservative<double>());
  // Inside the clamp: degree 5, the case of issue #15. The first pass is exactly 1.
  const std::vector<double> k5 = clamped(5, {0.0625, 0.0625, 0.0625, 0.25, 0.75});
  const std::vector<double> g5 =
      bs::detail::removal_floor_growth<double>(5, sp(k5), 0.0625, 8, 3, 3);
  REQUIRE(g5.size() == 3);
  CHECK(g5[0] == 1.0);
  CHECK(g5[1] == doctest::Approx((36514.0 / 225.0) / (338.0 / 45.0)).epsilon(tol));
  CHECK(g5[2] == doctest::Approx((70204.0 / 225.0) / (338.0 / 45.0)).epsilon(tol));
  // The lower clamp: the second copy's ratio is 440/549 < 1, and the factor stays at 1.
  const std::vector<double> k3 = clamped(3, {0.25, 0.4375, 0.4375, 0.5, 0.75});
  const std::vector<double> g3 =
      bs::detail::removal_floor_growth<double>(3, sp(k3), 0.4375, 6, 2, 2);
  CHECK(g3 == std::vector<double>{1.0, 1.0});
  // The cap: degree 7, seven copies 1/1024 from a clamped end, whose exact ratios are about 256,
  // 511, 3.9e5, 7.8e5, 8.0e8 and 1.6e9 after the first, all above the cap of 64.
  std::vector<double> interior7(7, 1.0 / 1024.0);
  interior7.push_back(0.25);
  interior7.push_back(0.75);
  const std::vector<double> k7 = clamped(7, interior7);
  const std::vector<double> g7 =
      bs::detail::removal_floor_growth<double>(7, sp(k7), 1.0 / 1024.0, 14, 7, 7);
  REQUIRE(g7.size() == 7);
  CHECK(g7[0] == 1.0);
  for (std::size_t t = 1; t < g7.size(); ++t) {
    CAPTURE(t);
    CHECK(g7[t] == bs::removal_floor_growth_cap(7));
  }
}

TEST_CASE("knot removal: a copy whose norm ratio is below 1 is graded at the first-copy floor") {
  // Oracle: the explicit tolerance at the first-copy floor, which grades every copy against that
  // floor. Degree 3, two copies of 0.4375: the second copy's discrepancy map has 440/549 of the
  // first's norm. Perturbing the control row only the second pass reads (row r - s + 2 = 6) moves
  // the second copy's deviation and leaves the first's at round-off; a sweep of perturbation sizes
  // across four decades of the floor puts some second-copy deviations between 440/549 of the floor
  // and the floor itself, where a floor lowered by the ratio would refuse the copy. The default
  // must give the explicit tolerance's verdict at every size.
  const auto dirs = std::vector<Dir>{{clamped(3, {0.25, 0.5, 0.75}), 3}};
  const bs::Bspline<double> original = make_spline<double>(dirs, 2, false, 23U);
  const bs::Bspline<double> inserted = insert_in<double>(original, 0, {0.4375, 0.4375});
  const std::vector<double> base(inserted.control_points().begin(),
                                 inserted.control_points().end());
  const double floor_0 = bs::roundoff_deviation_floor<double>(sp(base), 2, 3, 1);
  constexpr double ratio = 440.0 / 549.0;
  int discriminating = 0;
  for (int k = -100; k <= 100; ++k) {
    CAPTURE(k);
    std::vector<double> cp = base;
    cp[6 * 2] += floor_0 * std::pow(10.0, static_cast<double>(k) / 50.0);
    const bs::Bspline<double> b(inserted.space(), sp(cp), false);
    const double floor = bs::roundoff_deviation_floor<double>(sp(cp), 2, 3, 1);
    const auto by_default =
        knots_of<double>(remove_in<double>(b, 0, {0.4375}, std::nullopt, std::nullopt), 0);
    const auto at_floor =
        knots_of<double>(remove_in<double>(b, 0, {0.4375}, std::nullopt, floor), 0);
    const auto lowered =
        knots_of<double>(remove_in<double>(b, 0, {0.4375}, std::nullopt, floor * ratio), 0);
    CHECK(by_default == at_floor);
    if (at_floor.size() < lowered.size()) {
      ++discriminating;
    }
  }
  CHECK(discriminating > 0);
}

TEST_CASE(
    "knot removal: each copy is graded at its own floor, and an explicit tolerance is not grown") {
  // Oracle: the exact discrepancy coefficients of the case of issue #15 (degree 5, three copies of
  // 1/16, interior knots 1/4 and 3/4), from the same exact replica as the norms above. Control row
  // 4 enters pass 0 alone, with coefficient 1; row 0 enters pass 2 alone, with coefficient -495/16.
  // Bumping one coordinate of one of those rows sets that pass's deviation to the bump times the
  // coefficient (plus round-off), and leaves the other passes at round-off.
  //
  // An explicit tolerance also removes a copy whose removal changes the net by less than it.
  // Without the first two copies the third is removed over knots 0 (six times), 1/16, 1/4, 3/4:
  // every row's weight is at most 1/4, so the reconstructions meet at row 1, of weight (1/16) /
  // (1/4), and a bump of row 0 changes the net by 1 - 1/4 of it.
  constexpr int degree = 5;
  constexpr double knot = 0.0625;
  constexpr double row0_coefficient = 495.0 / 16.0;
  constexpr double row0_change = 0.75;
  constexpr double growth_2 =
      (70204.0 / 225.0) / (338.0 / 45.0);  // kappa_2 / kappa_0, under the cap
  for (unsigned seed = 0; seed < 8; ++seed) {
    CAPTURE(seed);
    const auto dirs = std::vector<Dir>{{clamped(degree, {0.25, 0.75}), degree}};
    const bs::Bspline<double> original = make_spline<double>(dirs, 2, false, seed);
    const bs::Bspline<double> inserted =
        insert_in<double>(original, 0, std::vector<double>(3, knot));
    const std::vector<double> base(inserted.control_points().begin(),
                                   inserted.control_points().end());
    const double floor_0 = bs::roundoff_deviation_floor<double>(sp(base), 2, degree, 1);
    const auto removed = [&](std::size_t row, double bump, std::optional<double> tol) {
      std::vector<double> cp = base;
      cp[row * 2] += bump;
      const bs::Bspline<double> b(inserted.space(), sp(cp), false);
      return knots_of<double>(inserted, 0).size() -
             knots_of<double>(remove_in<double>(b, 0, {knot}, std::nullopt, tol), 0).size();
    };
    // The first copy is graded at the first-copy floor: three floors refuse it, half a floor not.
    CHECK(removed(4, 3.0 * floor_0, std::nullopt) == 0);
    CHECK(removed(4, 0.5 * floor_0, std::nullopt) == 3);
    // The third copy is graded at the grown floor, on both sides of it and within 20% of it, so a
    // kernel reading the second copy's factor (about half the third's) is caught. The deviation of
    // the inside case is above the first-copy floor, its change far below it.
    const double grown_2 = growth_2 * floor_0;
    CHECK(removed(0, 0.8 * grown_2 / row0_coefficient, std::nullopt) == 3);
    CHECK(removed(0, 0.8 * grown_2 / row0_coefficient, floor_0) == 3);
    CHECK(removed(0, 1.2 * grown_2 / row0_coefficient, std::nullopt) == 2);
    // An explicit tolerance grades every copy at itself, on the deviation or on the change.
    const double tau = 1000.0 * floor_0;
    CHECK(removed(0, 1.2 * tau / row0_change, tau) == 2);
    CHECK(removed(0, 0.8 * tau / row0_change, tau) == 3);
    CHECK(removed(0, 0.5 * tau / row0_coefficient, tau) == 3);
  }
}

TEST_CASE("knot removal: the grown floor is capped at the conservative tier") {
  // Oracle: the exact-rational evaluation of the curve before and after. Degree 7, seven copies of
  // a knot 1/1024 from a clamped end: each copy is exactly removable, but the later ones amplify
  // the insertion's rounding by up to 1.6e9, so removing them all changes the curve far above
  // round-off. The capped default may remove fewer copies than were inserted, and for some seeds
  // does. Each copy it removes was accepted at a deviation within the capped floor, the
  // conservative tier times the control-point scale, and the bound below is that tier times the
  // number of copies removed. That the curve's change stays within the sum of the accepted
  // deviations is observed, not proved (one later pass can move the curve by a few times its own
  // deviation); the uncapped floor exceeds the bound by orders of magnitude.
  constexpr int degree = 7;
  int kept_a_copy = 0;
  for (unsigned seed = 0; seed < 16; ++seed) {
    CAPTURE(seed);
    const auto dirs = std::vector<Dir>{{clamped(degree, {0.25, 0.75}), degree}};
    const bs::Bspline<double> original = make_spline<double>(dirs, 2, false, seed);
    const bs::Bspline<double> inserted =
        insert_in<double>(original, 0, std::vector<double>(7, 1.0 / 1024.0));
    const bs::Bspline<double> by_default =
        remove_in<double>(inserted, 0, {1.0 / 1024.0}, std::nullopt, std::nullopt);
    const std::size_t removed =
        knots_of<double>(inserted, 0).size() - knots_of<double>(by_default, 0).size();
    CHECK(removed > 0);
    if (removed < 7) {
      ++kept_a_copy;
    }
    // The policy tier itself, not the cap function under test.
    const double capped_floor = static_cast<double>(pantr::tolerance::get_conservative<double>()) *
                                bs::control_point_scale<double>(inserted.control_points(), 2);
    CHECK(exact_difference<double>(by_default, inserted) <=
          static_cast<double>(removed) * capped_floor);
  }
  // The cap binds for some seed, so the test exercises it.
  CHECK(kept_a_copy > 0);
}

TEST_CASE_TEMPLATE("knot removal: the grown floor still keeps a copy the curve needs", T, double,
                   float) {
  // Oracle: the original knot vector. The knot 1/16 has two copies the curve needs (a random net on
  // a double knot is not smoother there), and two more are inserted. The default removes the two
  // inserted copies and must stop at the original two, although the passes that would remove those
  // are graded against a grown floor (the growth near a clamped end is large, up to the cap).
  for (int p = 3; p <= 6; ++p) {
    CAPTURE(p);
    const auto dirs = std::vector<Dir>{{clamped(p, {0.0625, 0.0625, 0.25, 0.75}), p}};
    const bs::Bspline<T> original = make_spline<T>(dirs, 2, false, 41U + static_cast<unsigned>(p));
    const bs::Bspline<T> inserted = insert_in<T>(original, 0, {0.0625, 0.0625});
    const bs::Bspline<T> back = remove_in<T>(inserted, 0, {0.0625}, std::nullopt, std::nullopt);
    CHECK(knots_of<T>(back, 0) == knots_of<T>(original, 0));
  }
}

TEST_CASE("knot removal: at degree 0 the default removes nothing and grows no floor") {
  // Oracle: the input knot vector. At degree 0 the removal count is capped at the degree, so the
  // kernel runs no pass and the floor's growth is empty (the sanitizer builds check that nothing
  // reads past it).
  const auto dirs = std::vector<Dir>{{clamped(0, {0.5}), 0}};
  const bs::Bspline<double> b = make_spline<double>(dirs, 2, false, 5U);
  const bs::Bspline<double> back = remove_in<double>(b, 0, {0.5}, std::nullopt, std::nullopt);
  CHECK(knots_of<double>(back, 0) == knots_of<double>(b, 0));
}

TEST_CASE("knot removal: a knot repeated more than degree + 1 times is refused, not walked") {
  // A space refuses such a vector, so only the raw 1D entry point, which takes the knots as a
  // span, reaches the refusal. The kernel seeds its scratch row `degree - s + 2` for a knot of
  // multiplicity `s`: from `s = degree + 3` that row is below the buffer (the sanitizer builds of
  // this test report the write), and at `s = degree + 2` it is the other seed's row. The Numba
  // kernel this replaces survived only because a negative index wraps there. Multiplicity
  // `degree + 1` itself (a C^-1 knot) is served, by the spline entry point and by the raw one.
  for (int p = 1; p <= 4; ++p) {
    for (const int extra : {1, 2, 3}) {
      const int s = p + extra;
      CAPTURE(p);
      CAPTURE(s);
      // A knot vector with exactly `s` copies of 0.5.
      std::vector<double> interior{0.25};
      interior.insert(interior.end(), static_cast<std::size_t>(s), 0.5);
      interior.push_back(0.75);
      const std::vector<double> k = clamped(p, interior);
      const std::vector<double> cp = values(k.size() - static_cast<std::size_t>(p) - 1, 17U);
      for (const double tol : {1.0e9, std::numeric_limits<double>::infinity()}) {
        for (const std::optional<long long> num :
             {std::optional<long long>{}, std::optional<long long>{1}}) {
          const std::string msg = message_of([&] {
            static_cast<void>(bs::remove_knot_1d<double>(
                sp(k), p, pantr::mdview<const double, 2>(cp.data(), cp.size(), 1), 0.5, num, 1e-12,
                tol));
          });
          if (s > p + 1) {
            CHECK(msg == "Knot removal cannot remove the knot 0.5, which the knot vector repeats " +
                             std::to_string(s) + " times at degree " + std::to_string(p) +
                             ": a knot may repeat at most degree + 1 = " + std::to_string(p + 1) +
                             " times.");
          } else {
            CHECK(msg == "<no exception>");
          }
        }
      }
      if (s == p + 1) {
        const auto many = std::vector<Dir>{{clamped(p, interior), p}};
        const bs::Bspline<double> b = make_spline<double>(many, 2, false, 17U);
        CHECK(message_of([&] {
                static_cast<void>(
                    remove_in<double>(b, 0, {0.5}, std::nullopt, std::optional<double>{1.0e9}));
              }) == "<no exception>");
      }
    }
  }
  // Degree 0 is the one space that holds such a knot: the spline entry point refuses it for the
  // default tolerance, an explicit one and an explicit count alike, from `degree + 2` copies to
  // past `degree + 3`, where the scratch row would lie below the buffer.
  for (const std::size_t copies : {2U, 3U, 4U}) {
    CAPTURE(copies);
    std::vector<double> k0{0.0};
    k0.insert(k0.end(), copies, 0.5);
    k0.push_back(1.0);
    const bs::Bspline<double> b0 = make_spline<double>({Dir{k0, 0}}, 2, false, 17U);
    for (const std::optional<double> tol :
         {std::optional<double>{}, std::optional<double>{1.0e9}}) {
      for (const std::optional<long long> num :
           {std::optional<long long>{}, std::optional<long long>{1}}) {
        CHECK(message_of([&] { static_cast<void>(remove_in<double>(b0, 0, {0.5}, num, tol)); }) ==
              "Knot removal cannot remove the knot 0.5, which the knot vector repeats " +
                  std::to_string(copies) +
                  " times at degree 0: a knot may repeat at most degree + 1 = 1 times.");
      }
    }
  }
}

TEST_CASE_TEMPLATE("knot removal: random meshes, every multiplicity, are removed as inserted", T,
                   double, float) {
  // Insert a random multiset of grid knots, then remove them under a budget of the conservative
  // tier: the knot vector must be the original again, whatever the multiplicities and the degree
  // (the sanitizer builds run this sweep over every index the kernel touches). The budget is not
  // the default floor: on a mesh like this one (several copies of knots close to the end of the
  // domain) a late copy can amplify the insertion's rounding past the floor's cap at the
  // conservative tier, where the default keeps the copy by design.
  std::uint32_t state = 0x85EBCA6BU;
  const auto next = [&state](std::uint32_t bound) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state % bound;
  };
  for (int n = 0; n < 120; ++n) {
    const int p = 1 + static_cast<int>(next(5));
    CAPTURE(n);
    CAPTURE(p);
    const std::vector<double> base_interior = {0.25, 0.75};
    const bs::Bspline<T> original =
        make_spline<T>({{clamped(p, base_interior), p}}, 2, (n % 4) == 0, static_cast<unsigned>(n));
    // Up to three new distinct knots on the grid of sixteenths, each p or fewer times.
    std::vector<double> added;
    std::vector<double> distinct;
    for (std::uint32_t k = 0; k < 1 + next(3); ++k) {
      const double v = static_cast<double>(1 + next(15)) / 16.0;
      if (v == 0.25 || v == 0.75 ||
          std::find(distinct.begin(), distinct.end(), v) != distinct.end()) {
        continue;
      }
      distinct.push_back(v);
      added.insert(added.end(), 1 + next(static_cast<std::uint32_t>(p)), v);
    }
    if (added.empty()) {
      continue;
    }
    std::sort(added.begin(), added.end());
    const bs::Bspline<T> inserted = insert_in<T>(original, 0, added);
    const bs::Bspline<T> back =
        remove_in<T>(inserted, 0, distinct, std::nullopt, tier_tolerance(original));
    CHECK(knots_of<T>(back, 0) == knots_of<T>(original, 0));
    CHECK(max_difference<T>(back.control_points(), original.control_points()) <=
          tier_tolerance(original));
    // The default floor on the same mesh, with a removal count between 1 and the degree (taken
    // from `n`, so the sweep's draws above are unchanged): its verdicts are not asserted (see
    // above), but the sanitizer builds walk the rows the floor's growth reads.
    const long long num = 1 + static_cast<long long>(n % p);
    CHECK_NOTHROW(static_cast<void>(remove_in<T>(inserted, 0, distinct, num, std::nullopt)));
  }
}

namespace {

/// The knot lookup as it stood before it searched locally: every class of `classify_knots`, the
/// first whose representative is within `tol`. The oracle of the local search.
template <class T>
std::optional<std::pair<std::size_t, std::int64_t>> classified_lookup(std::span<const T> knots,
                                                                      double value, double tol) {
  const bs::KnotClasses<T> classes = bs::unique_knots_and_multiplicity<T>(knots, 0, tol, false);
  const T v = static_cast<T>(value);
  const T limit = bs::detail::tolerance_in<T>(tol);
  std::size_t end = 0;
  for (std::size_t i = 0; i < classes.knots.size(); ++i) {
    end += static_cast<std::size_t>(classes.multiplicities[i]);
    if (std::abs(static_cast<T>(classes.knots[i] - v)) <= limit) {
      return std::pair<std::size_t, std::int64_t>{end - 1, classes.multiplicities[i]};
    }
  }
  return std::nullopt;
}

/// A xorshift draw in `[0, bound)`.
std::uint32_t draw(std::uint32_t& state, std::uint32_t bound) {
  state ^= state << 13;
  state ^= state >> 17;
  state ^= state << 5;
  return state % bound;
}

}  // namespace

TEST_CASE_TEMPLATE("knot removal: the local lookup finds the class the classification finds", T,
                   double, float) {
  // Oracle: the classification of the whole vector. The vectors chain knots within the tolerance
  // into one class (so a class's first knot can lie below the value while a later one does not),
  // repeat knots, and put classes between one and two tolerances apart (so a value can be within
  // the tolerance of two representatives); the values probe every knot, and each knot plus or
  // minus a fraction of the tolerance.
  std::uint32_t state = 0x27D4EB2DU;
  const double tol = 1.0e-3;
  for (int n = 0; n < 200; ++n) {
    CAPTURE(n);
    std::vector<T> knots;
    double x = 0.0;
    const std::uint32_t count = 2 + draw(state, 14);
    for (std::uint32_t i = 0; i < count; ++i) {
      // A step of 0 (a repeat), within the tolerance (a chain), between one and two tolerances,
      // or well apart.
      const std::uint32_t kind = draw(state, 4);
      const double step = kind == 0 ? 0.0 : kind == 1 ? 0.6 * tol : kind == 2 ? 1.5 * tol : 0.25;
      x += i == 0 ? 0.0 : step;
      knots.push_back(static_cast<T>(x));
    }
    std::vector<double> probes;
    for (const T k : knots) {
      for (const double shift : {-1.25, -0.9, -0.5, 0.0, 0.5, 0.9, 1.25}) {
        probes.push_back(static_cast<double>(k) + shift * tol);
      }
    }
    for (const double value : probes) {
      CAPTURE(value);
      const auto expected = classified_lookup<T>(sp(knots), value, tol);
      if (expected.has_value()) {
        CHECK(bs::detail::find_knot_index_and_multiplicity<T>(sp(knots), 0, value, tol) ==
              *expected);
      } else {
        CHECK_THROWS_AS(static_cast<void>(bs::detail::find_knot_index_and_multiplicity<T>(
                            sp(knots), 0, value, tol)),
                        pantr::value_error);
      }
    }
  }
}

namespace {

/// What a sequence of removals left: the knots, the net, each call's removal count, and the message
/// of the refusal that ended it early (empty when none did).
template <class T>
struct OneAtATime {
  std::vector<T> knots;
  std::vector<T> ctrl;
  std::vector<int> removals;
  std::string refusal;
};

/// The removals of `drop` from the only direction of `b`, one call of `remove_knot_1d` each on the
/// whole knot vector and net: the oracle of `KnotRemovalSweep`.
template <class T>
OneAtATime<T> one_at_a_time(const bs::Bspline<T>& b, const std::vector<double>& drop,
                            std::optional<long long> num, double tol, bs::RemovalBudget budget) {
  const bs::BsplineSpace<T> whole = b.space();
  const bs::BsplineSpace1D<T>& space = whole.spaces()[0];
  std::vector<T> knots(space.knots().begin(), space.knots().end());
  const std::size_t cols = b.cp_size();
  pantr::NdArray<T> ctrl({b.control_points().size() / cols, cols});
  std::ranges::copy(b.control_points(), ctrl.data());
  OneAtATime<T> out;
  for (const double v : drop) {
    try {
      bs::RemovalResult<T> r =
          bs::remove_knot_1d<T>(sp(knots), space.degree(), ctrl.template view<2>(), v, num,
                                space.tolerance(), tol, budget);
      knots = std::move(r.knots);
      ctrl = std::move(r.ctrl);
      out.removals.push_back(r.removals);
    } catch (const pantr::value_error& e) {
      out.refusal = e.what();
      break;
    }
  }
  out.knots = knots;
  out.ctrl.assign(ctrl.data(), ctrl.data() + ctrl.size());
  return out;
}

/// The same removals on one `KnotRemovalSweep`.
template <class T>
OneAtATime<T> swept(const bs::Bspline<T>& b, const std::vector<double>& drop,
                    std::optional<long long> num, double tol, bs::RemovalBudget budget) {
  const bs::BsplineSpace<T> whole = b.space();
  const bs::BsplineSpace1D<T>& space = whole.spaces()[0];
  const std::size_t cols = b.cp_size();
  bs::detail::KnotRemovalSweep<T> sweep(
      std::vector<T>(space.knots().begin(), space.knots().end()),
      pantr::mdview<const T, 2>(b.control_points().data(), b.control_points().size() / cols, cols),
      space.degree());
  OneAtATime<T> out;
  for (const double v : drop) {
    try {
      out.removals.push_back(sweep.remove(v, num, space.tolerance(), tol, budget));
    } catch (const pantr::value_error& e) {
      out.refusal = e.what();
      break;
    }
  }
  bs::RemovalResult<T> r = std::move(sweep).take();
  out.knots = std::move(r.knots);
  out.ctrl.assign(r.ctrl.data(), r.ctrl.data() + r.ctrl.size());
  return out;
}

}  // namespace

TEST_CASE_TEMPLATE("knot removal: a sweep of removals is the removals one at a time", T, double,
                   float) {
  // Oracle: `remove_knot_1d` called once per value on the whole knot vector and net, which is how
  // `remove_knots` and the degree reduction removed before the sweep. Each verdict (the removal
  // counts, the refusal and its message) and the knot vector (copies of input knots, never
  // computed) must agree exactly; the control points to the strict tier times the net's scale,
  // since both run the same operations on the same values. The splines are long (sixteen interior
  // knots), their nets off the dyadic grid, and the removed values include knots inserted next to
  // a clamped end, knots that are not removable, values out of order, a value that is not a knot
  // and a boundary knot. Every budget: an explicit tolerance, an infinite one, and the default
  // floor. (The change bound decides none of these removals: the next case reaches it.)
  std::uint32_t state = 0x165667B1U;
  std::vector<double> interior;
  for (int i = 1; i <= 16; ++i) {
    interior.push_back(static_cast<double>(i) / 17.0);
  }
  for (int n = 0; n < 60; ++n) {
    const int p = 1 + static_cast<int>(draw(state, 5));
    CAPTURE(n);
    CAPTURE(p);
    const bs::Bspline<T> original = bspline_test::scaled<T>(
        make_spline<T>({{clamped(p, interior), p}}, 2, false, static_cast<unsigned>(n)), 1.0 / 3.0);
    std::vector<double> added = {1.0 / 64.0, 0.3, 0.3, 0.5, 63.0 / 64.0};
    const bs::Bspline<T> inserted = insert_in<T>(original, 0, added);
    std::vector<double> drop = {1.0 / 64.0, 0.3, 0.5, 63.0 / 64.0};
    for (const double v : interior) {
      drop.push_back(v);
    }
    // Shuffle (Fisher-Yates on the draws), and sometimes end on a value no removal can take.
    for (std::size_t i = drop.size() - 1; i > 0; --i) {
      std::swap(drop[i], drop[draw(state, static_cast<std::uint32_t>(i + 1))]);
    }
    if (n % 5 == 0) {
      drop.push_back(n % 10 == 0 ? 0.123 : 1.0);
    }
    const std::optional<long long> num =
        n % 3 == 0 ? std::nullopt : std::optional<long long>(1 + n % 2);
    const double scale = bs::control_point_scale<T>(inserted.control_points(), 2);
    const double floor = bs::roundoff_deviation_floor<T>(inserted.control_points(), 2, p, 1);
    for (const auto& budgeted :
         {std::pair{tier_tolerance(original), bs::RemovalBudget::fixed},
          std::pair{std::numeric_limits<double>::infinity(), bs::RemovalBudget::fixed},
          std::pair{floor, bs::RemovalBudget::roundoff_floor}}) {
      const double tol = budgeted.first;
      const bs::RemovalBudget budget = budgeted.second;
      CAPTURE(tol);
      const OneAtATime<T> expected = one_at_a_time<T>(inserted, drop, num, tol, budget);
      const OneAtATime<T> actual = swept<T>(inserted, drop, num, tol, budget);
      CHECK(actual.removals == expected.removals);
      CHECK(actual.refusal == expected.refusal);
      CHECK(actual.knots == expected.knots);
      REQUIRE(actual.ctrl.size() == expected.ctrl.size());
      CHECK(max_difference<T>(sp(actual.ctrl), sp(expected.ctrl)) <=
            static_cast<double>(pantr::tolerance::get_strict<T>()) * scale);
    }
  }
}

TEST_CASE_TEMPLATE("knot removal: a sweep's change bound is the whole net's next to a cut class", T,
                   double, float) {
  // Oracle: `remove_knot_1d` on the whole knot vector and net, as above. A C^0 spline of degree 4
  // (every interior class repeated four times) with one knot inserted near a clamped end: removing
  // it under the default floor is decided by the change bound for most of these insertions, on a
  // window cut inside a repeated class, the net going on past the cut. The window's re-insertion
  // ends there as if the domain did, so its rows at the cut came back as zero and the bound
  // refused copies the whole net's bound removes. The near-left insertions put the cut on the
  // window's right, the near-right ones on its left.
  constexpr int p = 4;
  int removed = 0;
  for (int classes = 3; classes <= 6; ++classes) {
    std::vector<double> interior;
    for (int i = 1; i <= classes; ++i) {
      for (int m = 0; m < p; ++m) {
        interior.push_back(static_cast<double>(i) / (classes + 1));
      }
    }
    for (int k = 7; k <= 11; ++k) {
      for (const bool left : {true, false}) {
        const double at = left ? std::ldexp(1.0, -k) : 1.0 - std::ldexp(1.0, -k);
        CAPTURE(classes);
        CAPTURE(k);
        CAPTURE(left);
        const bs::Bspline<T> original = bspline_test::scaled<T>(
            make_spline<T>({{clamped(p, interior), p}}, 2, false,
                           static_cast<unsigned>(100 * classes + 10 * k + (left ? 1 : 0))),
            1.0 / 3.0);
        const bs::Bspline<T> inserted = insert_in<T>(original, 0, {at});
        const double floor = bs::roundoff_deviation_floor<T>(inserted.control_points(), 2, p, 1);
        const OneAtATime<T> expected = one_at_a_time<T>(inserted, {at}, std::nullopt, floor,
                                                        bs::RemovalBudget::roundoff_floor);
        const OneAtATime<T> actual =
            swept<T>(inserted, {at}, std::nullopt, floor, bs::RemovalBudget::roundoff_floor);
        CHECK(actual.removals == expected.removals);
        CHECK(actual.knots == expected.knots);
        removed += expected.removals.empty() ? 0 : expected.removals[0];
      }
    }
  }
  // The premise: the oracle removes most of these copies.
  CHECK(removed >= 20);
}

namespace {

/// The interior knots `i / 32` with, at each of `at`, `copies` copies of the knot and two more
/// knots `2^-16` past it.
///
/// Removing one copy at such a site re-inserts into a row with a blending weight of about `2^-11`:
/// on a net that needs the knot, the change of the net is that much smaller than A5.8's deviation.
std::vector<double> paired_interior(const std::vector<double>& at, int copies) {
  std::vector<double> interior;
  for (int i = 1; i < 32; ++i) {
    interior.push_back(i / 32.0);
  }
  for (const double x : at) {
    interior.insert(interior.end(), static_cast<std::size_t>(copies - 1), x);
    interior.insert(interior.end(), 2, x + 0x1p-16);
  }
  std::ranges::sort(interior);
  return interior;
}

/// `b`, a curve, with the first coordinate of control point `row` replaced by `value`.
template <class T>
bs::Bspline<T> with_coordinate(const bs::Bspline<T>& b, std::size_t row, double value) {
  std::vector<T> net(b.control_points().begin(), b.control_points().end());
  net[row * b.cp_size()] = static_cast<T>(value);
  return bs::Bspline<T>(b.space(), sp(net), false);
}

}  // namespace

TEST_CASE_TEMPLATE("knot removal: a sweep's change bound is graded at the whole net's scale", T,
                   double, float) {
  // Oracle: `remove_knot_1d` on the whole net. One coordinate of one control point is made large.
  // Away from the knot it enters nothing but the net's scale, whose rounding term it sets to twice
  // the tolerance (the copy must stay) or to half of it (the copy goes), or to NaN. The window's
  // own scale accepts the copy in all three: only the rows outside it can decide.
  constexpr int p = 3;
  constexpr double tol = 4.0;
  const bs::Bspline<T> b =
      make_spline<T>({{clamped(p, paired_interior({0.5}, 2)), p}}, 2, false, 208U);
  const std::size_t rows = b.control_points().size() / b.cp_size();
  const double decisive = 2.0 * tol / static_cast<double>(pantr::tolerance::get_strict<T>());
  const auto verdict = [&](const bs::Bspline<T>& net) {
    const OneAtATime<T> expected =
        one_at_a_time<T>(net, {0.5}, 1, tol, bs::RemovalBudget::roundoff_floor);
    const OneAtATime<T> actual = swept<T>(net, {0.5}, 1, tol, bs::RemovalBudget::roundoff_floor);
    CHECK(actual.removals == expected.removals);
    CHECK(actual.knots == expected.knots);
    REQUIRE(expected.removals.size() == 1);
    return expected.removals[0];
  };
  CHECK(verdict(b) == 1);
  for (std::size_t row = 0; row < rows; ++row) {
    CAPTURE(row);
    const int refused = verdict(with_coordinate<T>(b, row, decisive));
    const int accepted = verdict(with_coordinate<T>(b, row, decisive / 4.0));
    const int nan = verdict(with_coordinate<T>(b, row, std::numeric_limits<double>::quiet_NaN()));
    // Rows on either side of the ones the removal reads, the net's first and last among them.
    if (row < 8 || row + 8 >= rows) {
      CHECK(refused == 0);
      CHECK(accepted == 1);
      CHECK(nan == 0);
    }
  }
}

TEST_CASE_TEMPLATE(
    "knot removal: a sweep's change bound sees the rows as earlier removals left "
    "them",
    T, double, float) {
  // Oracle: `remove_knot_1d` on the whole net. A knot inserted halfway between two others spreads a
  // large control point `m` over two rows of `3/4 m` (degree 2, exact), so removing it raises the
  // net's largest norm from `3/4 m` to `m`. The tolerance lies between the rounding terms of the
  // two scales. The first removal, decided at the whole net's scale, reads the rows around that
  // knot; the second changes them; the third must then be refused, and would be accepted on the
  // extent the first one read. Both ways round, so on both sides of the window.
  constexpr int p = 2;
  constexpr double tol = 64.0;
  const double m = 1.25 * tol / static_cast<double>(pantr::tolerance::get_strict<T>());
  const bs::Bspline<T> plain =
      make_spline<T>({{clamped(p, paired_interior({0.25, 0.5, 0.75}, 1)), p}}, 2, false, 209U);
  const std::size_t rows = plain.control_points().size() / plain.cp_size();
  for (const bool before : {true, false}) {
    CAPTURE(before);
    // The control point over the middle of the span `[4, 5] / 32`, or of its mirror image.
    const std::size_t row = before ? 5 : rows - 6;
    const double inserted_at = before ? 4.5 / 32.0 : 27.5 / 32.0;
    bs::Bspline<T> spiked = plain;
    for (std::size_t near_row = row - 3; near_row <= row + 3; ++near_row) {
      spiked = with_coordinate<T>(spiked, near_row, near_row == row ? m : 0.0);
    }
    const bs::Bspline<T> net = insert_in<T>(spiked, 0, {inserted_at});
    REQUIRE(bs::control_point_scale<T>(net.control_points(), 2) < 0.76 * m);
    const std::vector<double> drop = {before ? 0.75 : 0.25, inserted_at, 0.5};
    // The premise: the first removal is decided at the whole net's scale, so a NaN in a row it does
    // not otherwise read refuses it.
    const bs::Bspline<T> far_nan =
        with_coordinate<T>(net, before ? 0 : rows, std::numeric_limits<double>::quiet_NaN());
    REQUIRE(
        one_at_a_time<T>(far_nan, {drop[0]}, 1, tol, bs::RemovalBudget::roundoff_floor).removals ==
        std::vector<int>{0});
    const OneAtATime<T> expected =
        one_at_a_time<T>(net, drop, 1, tol, bs::RemovalBudget::roundoff_floor);
    const OneAtATime<T> actual = swept<T>(net, drop, 1, tol, bs::RemovalBudget::roundoff_floor);
    CHECK(expected.removals == std::vector<int>{1, 1, 0});
    CHECK(actual.removals == expected.removals);
    CHECK(actual.knots == expected.knots);
  }
}

TEST_CASE_TEMPLATE("knot removal: a sweep reuses what an earlier change bound read", T, double,
                   float) {
  // Oracle: `remove_knot_1d` on the whole net. Two copies in one sweep, both decided at the whole
  // net's scale, one control point large. The second window lies within the rows the first copy's
  // bound read beyond its own window, so its scale comes from what the sweep kept of them: the
  // rows after the window in increasing order, those before it in decreasing order.
  constexpr int p = 3;
  constexpr double tol = 4.0;
  const double decisive = 2.0 * tol / static_cast<double>(pantr::tolerance::get_strict<T>());
  for (const bool increasing : {true, false}) {
    CAPTURE(increasing);
    const std::vector<double> drop =
        increasing ? std::vector<double>{0.25, 0.5} : std::vector<double>{0.75, 0.5};
    const bs::Bspline<T> b =
        make_spline<T>({{clamped(p, paired_interior(drop, 2)), p}}, 2, false, 208U);
    const std::size_t rows = b.control_points().size() / b.cp_size();
    std::size_t accepted = 0;
    std::size_t refused = 0;
    for (std::size_t row = 0; row < rows; ++row) {
      CAPTURE(row);
      for (const double value : {decisive, decisive / 4.0}) {
        CAPTURE(value);
        const bs::Bspline<T> net = with_coordinate<T>(b, row, value);
        const OneAtATime<T> expected =
            one_at_a_time<T>(net, drop, 1, tol, bs::RemovalBudget::roundoff_floor);
        const OneAtATime<T> actual = swept<T>(net, drop, 1, tol, bs::RemovalBudget::roundoff_floor);
        CHECK(actual.removals == expected.removals);
        CHECK(actual.knots == expected.knots);
        REQUIRE(expected.removals.size() == 2);
        ++(expected.removals[1] > 0 ? accepted : refused);
      }
    }
    // The premise: the large control point decides the second copy, either way.
    CHECK(accepted >= rows / 2);
    CHECK(refused >= rows / 2);
  }
}

TEST_CASE_TEMPLATE("knot removal: a sweep over paired knots is the removals one at a time", T,
                   double, float) {
  // Oracle: `remove_knot_1d` on the whole net. Every knot of a net of close pairs is inserted once
  // more, which sends many of the first copies to the change bound at the whole net's scale. A few
  // control points are larger than the rest, so the scale is set by rows away from most knots, and
  // the tolerance is from a half to a few times the scale's own rounding term, which then decides
  // many of the copies. In increasing, decreasing and shuffled order.
  std::uint32_t state = 0x208208U;
  int removed = 0;
  int kept = 0;
  for (int n = 0; n < 90; ++n) {
    const int p = 1 + static_cast<int>(draw(state, 5));
    const double gap = std::ldexp(1.0, -5 - static_cast<int>(draw(state, 8)));
    CAPTURE(n);
    CAPTURE(p);
    CAPTURE(gap);
    std::vector<double> interior;
    for (int i = 1; i <= 24; ++i) {
      interior.push_back(i / 25.0);
      interior.push_back((i + gap) / 25.0);
    }
    bs::Bspline<T> original = bspline_test::scaled<T>(
        make_spline<T>({{clamped(p, interior), p}}, 2, false, static_cast<unsigned>(n)), 1.0 / 3.0);
    const std::size_t rows = original.control_points().size() / original.cp_size();
    for (int spike = 0; spike < 3; ++spike) {
      const std::size_t row = draw(state, static_cast<std::uint32_t>(rows));
      original = with_coordinate<T>(original, row, draw(state, 100) / 50.0);
    }
    const bs::Bspline<T> inserted = insert_in<T>(original, 0, interior);
    std::vector<double> drop = interior;
    if (n % 3 == 1) {
      std::ranges::reverse(drop);
    } else if (n % 3 == 2) {
      for (std::size_t i = drop.size() - 1; i > 0; --i) {
        std::swap(drop[i], drop[draw(state, static_cast<std::uint32_t>(i + 1))]);
      }
    }
    const double tol = static_cast<double>(pantr::tolerance::get_strict<T>()) *
                       bs::control_point_scale<T>(inserted.control_points(), 2) *
                       (0.5 + draw(state, 24) / 8.0);
    const OneAtATime<T> expected =
        one_at_a_time<T>(inserted, drop, 1, tol, bs::RemovalBudget::roundoff_floor);
    const OneAtATime<T> actual =
        swept<T>(inserted, drop, 1, tol, bs::RemovalBudget::roundoff_floor);
    CHECK(actual.removals == expected.removals);
    CHECK(actual.refusal == expected.refusal);
    CHECK(actual.knots == expected.knots);
    for (const int count : expected.removals) {
      ++(count > 0 ? removed : kept);
    }
  }
  // The premise: neither verdict is rare.
  CHECK(removed >= 100);
  CHECK(kept >= 50);
}

TEST_CASE_TEMPLATE("knot removal: an explicit tolerance at the floor removes at high degree", T,
                   double, float) {
  // Oracles. The knot vector before the insertion: every inserted copy is redundant, so an explicit
  // tolerance just above the round-off floor, at the larger of the scales of the nets with and
  // without the copies, removes each. The deviation of A5.8 there is that rounding amplified by
  // a factor exponential in the degree, far above the tolerance, so the recomputed change decides
  // (issue #213). And `remove_knot_1d` on the whole net for the sweep, as above: the change is read
  // off the rows near the knot, so the window gives the same verdicts and, to the strict tier, the
  // same net.
  for (const int p : {30, 41, 70}) {
    CAPTURE(p);
    std::vector<double> interior;
    for (int i = 1; i <= 4 * p; ++i) {
      interior.push_back(static_cast<double>(i) / (4 * p + 1));
    }
    for (const bool long_net : {false, true}) {
      CAPTURE(long_net);
      const std::vector<Dir> dirs = {
          Dir{clamped(p, long_net ? interior : std::vector<double>{0.4}), p}};
      const bs::Bspline<T> original =
          bspline_test::scaled<T>(make_spline<T>(dirs, 2, false, 213U), 1.0 / 3.0);
      const std::vector<double> added = {1.0 / 64.0, 0.25, 0.5, 63.0 / 64.0};
      const bs::Bspline<T> inserted = insert_in<T>(original, 0, added);
      const double tol =
          1.001 * (std::max)(bs::roundoff_deviation_floor<T>(original.control_points(), 2, p, 1),
                             bs::roundoff_deviation_floor<T>(inserted.control_points(), 2, p, 1));
      const OneAtATime<T> expected =
          one_at_a_time<T>(inserted, added, std::nullopt, tol, bs::RemovalBudget::fixed);
      const OneAtATime<T> actual =
          swept<T>(inserted, added, std::nullopt, tol, bs::RemovalBudget::fixed);
      CHECK(expected.removals == std::vector<int>{1, 1, 1, 1});
      CHECK(expected.knots == knots_of<T>(original, 0));
      CHECK(actual.removals == expected.removals);
      CHECK(actual.knots == expected.knots);
      REQUIRE(actual.ctrl.size() == expected.ctrl.size());
      CHECK(max_difference<T>(sp(actual.ctrl), sp(expected.ctrl)) <= tol);
    }
  }
}

TEST_CASE("knot removal: a knot span that overflows keeps the knot") {
  // Oracle: the net needs the knot. Over the spans the weights are 1/2, and the second difference
  // of the net is not zero, so removing the copy moves it by a number of order one. A
  // `BsplineSpace1D` refuses these knots; `remove_knot_1d` takes them.
  const double big = 0.75 * (std::numeric_limits<double>::max)();
  const std::vector<double> knots = {-big, -big, -big, 0.0, big, big, big};
  const std::vector<double> net = {0.0, 0.0, 1.0, 3.0};
  const auto result = bs::remove_knot_1d<double>(
      sp(knots), 2, pantr::mdview<const double, 2>(net.data(), net.size(), 1), 0.0, 1, 1e-9, 1e-12);
  CHECK(result.removals == 0);
}

TEST_CASE_TEMPLATE("knot removal: repeated copies graded on their change leave in one call", T,
                   double, float) {
  // Oracles as above, for the copies after a first one the deviation of A5.8 refuses: the knots
  // before the insertion, and the whole net for the sweep. The knots after the value are dense, so
  // the sweep's window ends inside the net; the value is next to the clamped end, so the deviation
  // is amplified past the tolerance at every multiplicity here. The degrees and the copies give
  // even and odd numbers of rows to reconstruct.
  for (const int p : {30, 41, 70}) {
    for (const int copies : {2, 3, p / 3}) {
      CAPTURE(p);
      CAPTURE(copies);
      std::vector<double> interior;
      for (int i = 0; i < 4 * p; ++i) {
        interior.push_back(0.6 + 0.3 * i / (4 * p));
      }
      const bs::Bspline<T> original = bspline_test::scaled<T>(
          make_spline<T>({Dir{clamped(p, interior), p}}, 2, false, 213U), 1.0 / 3.0);
      const bs::Bspline<T> inserted = insert_in<T>(
          original, 0, std::vector<double>(static_cast<std::size_t>(copies), 1.0 / 64.0));
      const double floor =
          (std::max)(bs::roundoff_deviation_floor<T>(original.control_points(), 2, p, 1),
                     bs::roundoff_deviation_floor<T>(inserted.control_points(), 2, p, 1));
      // Heuristic: a copy's change is at most `degree` times what the net before it is off by, a
      // floor or less, and no growth from copy to copy is derived.
      const double tol = p * floor;
      const std::vector<double> value = {1.0 / 64.0};
      const OneAtATime<T> expected =
          one_at_a_time<T>(inserted, value, std::nullopt, tol, bs::RemovalBudget::fixed);
      const OneAtATime<T> actual =
          swept<T>(inserted, value, std::nullopt, tol, bs::RemovalBudget::fixed);
      CHECK(expected.removals == std::vector<int>{copies});
      CHECK(expected.knots == knots_of<T>(original, 0));
      CHECK(actual.removals == expected.removals);
      CHECK(actual.knots == expected.knots);
      REQUIRE(actual.ctrl.size() == expected.ctrl.size());
      // Coordinates up to 1/3 in magnitude: the same operations on the same rows.
      CHECK(max_difference<T>(sp(actual.ctrl), sp(expected.ctrl)) <=
            static_cast<double>(pantr::tolerance::get_strict<T>()));
    }
  }
}

TEST_CASE_TEMPLATE("knot removal: a value a few ulps off keeps a knot the curve needs", T, double,
                   float) {
  // The reproduction of issue #226, at both entry points (`remove_knot_1d` and the sweep). Oracle:
  // the removal asked with the stored knot. The middle control value is the one that would make the
  // knot redundant if it were the requested value, so a removal computed with that value takes it.
  const std::vector<double> knots = {1.0, 1.0, 1.005, 1.01, 1.01};
  const auto stored = static_cast<T>(knots[2]);
  T off = stored;
  for (int i = 0; i < 8; ++i) {
    off = std::nextafter(off, T{2});
  }
  const auto lo = static_cast<double>(static_cast<T>(knots[1]));
  const auto hi = static_cast<double>(static_cast<T>(knots[3]));
  const std::vector<T> cp = cast_all<T>({0.0, (static_cast<double>(off) - lo) / (hi - lo), 1.0});
  const bs::Bspline<T> b(bspline_test::space_of<T>({Dir{knots, 1}}), sp(cp), false);
  const double floor = bs::roundoff_deviation_floor<T>(b.control_points(), 1, 1, 1);
  const bs::RemovalBudget budget = bs::RemovalBudget::roundoff_floor;

  for (const double value : {static_cast<double>(stored), static_cast<double>(off)}) {
    CAPTURE(value);
    for (const OneAtATime<T>& result : {one_at_a_time<T>(b, {value}, std::nullopt, floor, budget),
                                        swept<T>(b, {value}, std::nullopt, floor, budget)}) {
      CHECK(result.refusal.empty());
      CHECK(result.removals == std::vector<int>{0});
      CHECK(result.knots == knots_of<T>(b, 0));
    }
  }
}

TEST_CASE_TEMPLATE("knot removal: every value naming a knot removes as the stored knot does", T,
                   double, float) {
  // Oracle: the removal asked with the stored knot, at each entry point. The comparisons are exact:
  // both calls run the same arithmetic on the same inputs. The values are `double`, as the entry
  // points take them, so for a `float` spline they include values no `float` holds. The knot is far
  // enough along the vector that the sweep's window starts inside it, where the knot's index in the
  // window differs from its index in the vector.
  std::vector<double> interior;
  for (int i = 1; i <= 16; ++i) {
    interior.push_back(static_cast<double>(i) / 17.0);
  }
  const double target = 0.9;
  for (const int p : {1, 2, 3, 5}) {
    for (const int copies : {1, (std::max)(2, p)}) {
      for (const bool redundant : {true, false}) {
        CAPTURE(p);
        CAPTURE(copies);
        CAPTURE(redundant);
        const unsigned seed = 226U + static_cast<unsigned>(10 * p + copies);
        CAPTURE(seed);
        const std::vector<double> added(static_cast<std::size_t>(copies), target);
        std::vector<double> with_target = interior;
        if (!redundant) {
          with_target.insert(with_target.end(), added.begin(), added.end());
          std::sort(with_target.begin(), with_target.end());
        }
        const bs::Bspline<T> drawn = bspline_test::scaled<T>(
            make_spline<T>({{clamped(p, with_target), p}}, 2, false, seed), 1.0 / 3.0);
        const bs::Bspline<T> b = redundant ? insert_in<T>(drawn, 0, added) : drawn;
        const double tol_space = b.space().spaces()[0].tolerance();
        const auto stored = static_cast<double>(static_cast<T>(target));
        const std::vector<double> values = {
            std::nextafter(stored, 0.0), std::nextafter(stored, 1.0), stored - 0.9 * tol_space,
            stored - 0.5 * tol_space,    stored + 0.5 * tol_space,    stored + 0.9 * tol_space};
        const double floor = bs::roundoff_deviation_floor<T>(b.control_points(), 2, p, 1);

        for (const auto& budgeted : {std::pair{1.0e9, bs::RemovalBudget::fixed},
                                     std::pair{floor, bs::RemovalBudget::roundoff_floor}}) {
          const double tol = budgeted.first;
          const bs::RemovalBudget budget = budgeted.second;
          CAPTURE(tol);
          const OneAtATime<T> one = one_at_a_time<T>(b, {stored}, std::nullopt, tol, budget);
          const OneAtATime<T> sweep = swept<T>(b, {stored}, std::nullopt, tol, budget);
          REQUIRE(one.removals.size() == 1);
          REQUIRE(sweep.removals.size() == 1);
          // Something is removed, but for a needed knot under the default floor.
          if (redundant || budget == bs::RemovalBudget::fixed) {
            CHECK(one.removals[0] >= 1);
          }
          for (const double value : values) {
            CAPTURE(value);
            const OneAtATime<T> one_off = one_at_a_time<T>(b, {value}, std::nullopt, tol, budget);
            const OneAtATime<T> sweep_off = swept<T>(b, {value}, std::nullopt, tol, budget);
            CHECK(one_off.removals == one.removals);
            CHECK(one_off.knots == one.knots);
            CHECK(one_off.ctrl == one.ctrl);
            CHECK(sweep_off.removals == sweep.removals);
            CHECK(sweep_off.knots == sweep.knots);
            CHECK(sweep_off.ctrl == sweep.ctrl);
          }
        }
      }
    }
  }
}

TEST_CASE_TEMPLATE("knot removal: a value near a domain end is judged by the knot it matches", T,
                   double, float) {
  // Oracle: the removal asked with the stored knot, or the refusal of the domain end itself. The
  // knot is one and a half tolerances from an end, so a value halfway between is within the
  // tolerance of both, and matches the lower one: the interior knot at the domain's end, the
  // boundary knot at its start. The comparisons are exact: both calls run the same arithmetic on
  // the same inputs.
  const int p = 2;
  const double tol_space =
      bspline_test::space_of<T>({Dir{clamped(p, {0.5}), p}}).spaces()[0].tolerance();
  for (const bool at_end : {true, false}) {
    CAPTURE(at_end);
    const double knot = at_end ? 1.0 - 1.5 * tol_space : 1.5 * tol_space;
    const std::vector<double> interior =
        at_end ? std::vector<double>{0.5, knot} : std::vector<double>{knot, 0.5};
    const bs::Bspline<T> b = make_spline<T>({{clamped(p, interior), p}}, 2, false, 226U);
    REQUIRE(b.space().spaces()[0].tolerance() == tol_space);
    REQUIRE(static_cast<double>(static_cast<T>(knot)) == knot);
    const double between = at_end ? 1.0 - 0.75 * tol_space : 0.75 * tol_space;
    const double beyond = at_end ? knot - 0.75 * tol_space : knot + 0.75 * tol_space;
    const auto remove = [&b](bool sweep, double value) {
      return sweep ? swept<T>(b, {value}, std::nullopt, 1.0e9, bs::RemovalBudget::fixed)
                   : one_at_a_time<T>(b, {value}, std::nullopt, 1.0e9, bs::RemovalBudget::fixed);
    };
    for (const bool sweep : {false, true}) {
      CAPTURE(sweep);
      const OneAtATime<T> stored = remove(sweep, knot);
      CHECK(stored.refusal.empty());
      CHECK(stored.removals == std::vector<int>{1});
      std::vector<double> same = {beyond};
      if (at_end) {
        same.push_back(between);
      } else {
        CHECK(remove(sweep, between).refusal ==
              "Cannot remove boundary knot " + pantr::py_repr(between) + " (domain start).");
      }
      for (const double value : same) {
        CAPTURE(value);
        const OneAtATime<T> off = remove(sweep, value);
        CHECK(off.refusal.empty());
        CHECK(off.removals == stored.removals);
        CHECK(off.knots == stored.knots);
        CHECK(off.ctrl == stored.ctrl);
      }
      const double end = at_end ? 1.0 : 0.0;
      CHECK(remove(sweep, end).refusal == "Cannot remove boundary knot " + pantr::py_repr(end) +
                                              (at_end ? " (domain end)." : " (domain start)."));
    }
  }
}
