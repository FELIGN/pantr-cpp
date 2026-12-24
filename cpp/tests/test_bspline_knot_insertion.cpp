// Knot insertion, conversion to open and periodic form, subdivision, restriction, splitting and the
// blossom of a B-spline.
//
// Oracles: Boehm's one-knot insertion (Piegl and Tiller A5.1) applied repeatedly in exact rational
// arithmetic (every knot and control point is a float or a double, hence a dyadic rational, so the
// reference carries no rounding), which is the definition of knot insertion and not the discrete
// B-spline recurrence the library runs; the exact-rational Cox-de Boor sum of the control points
// (bspline_oracle.hpp) for "the curve is preserved"; and, for the blossom, its defining
// properties (diagonal equals the curve, symmetry, multi-affinity), the curve being the exact sum.
// Tolerances are derived where they are used from the unit roundoff of the storage type.
#include <doctest/doctest.h>

#include "bspline_oracle.hpp"

#include <pantr/bezier/detail/along_axis.hpp>
#include <pantr/bspline/blossom.hpp>
#include <pantr/bspline/bspline.hpp>
#include <pantr/bspline/degree.hpp>
#include <pantr/bspline/derivative_rational.hpp>
#include <pantr/bspline/evaluate.hpp>
#include <pantr/bspline/knot_factories.hpp>
#include <pantr/bspline/knot_insertion.hpp>
#include <pantr/bspline/periodic.hpp>
#include <pantr/bspline/restrict.hpp>
#include <pantr/core/format.hpp>
#include <pantr/tolerance.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace bs = pantr::bspline;
namespace oracle = bspline_oracle;
using oracle::Rational;
using pantr::mdview;
using pantr::NdArray;

namespace {

template <class T>
double unit_roundoff() {
  return 0.5 * static_cast<double>(std::numeric_limits<T>::epsilon());
}

template <class T>
std::vector<T> cast_all(const std::vector<double>& v) {
  std::vector<T> out;
  out.reserve(v.size());
  for (const double x : v) {
    out.push_back(static_cast<T>(x));
  }
  return out;
}

template <class T>
std::span<const T> sp(const std::vector<T>& v) {
  return std::span<const T>(v);
}

/// Deterministic values in [-1, 1], multiples of 1/64 (exact in float).
std::vector<double> values(std::size_t count, unsigned seed) {
  std::vector<double> v(count);
  std::uint32_t s = 2463534242U + seed;
  for (double& x : v) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    x = static_cast<double>(static_cast<int>(s % 129U) - 64) / 64.0;
  }
  return v;
}

/// A knot vector with `ends` copies of 0 and of `hi` and the given interior knots.
std::vector<double> clamped(int degree, const std::vector<double>& interior, double hi) {
  std::vector<double> k(static_cast<std::size_t>(degree) + 1, 0.0);
  k.insert(k.end(), interior.begin(), interior.end());
  k.insert(k.end(), static_cast<std::size_t>(degree) + 1, hi);
  return k;
}

// ---- the exact reference: Boehm's one-knot insertion --------------------------------------------

struct ExactNet {
  std::vector<Rational> u;
  int p;
  std::vector<std::vector<Rational>> P;  // one row of coordinates per control point
};

ExactNet exact_net(const std::vector<double>& knots, int p, const std::vector<double>& flat,
                   std::size_t cols) {
  ExactNet net{{}, p, {}};
  for (const double k : knots) {
    net.u.push_back(oracle::exact(k));
  }
  for (std::size_t i = 0; i + cols <= flat.size(); i += cols) {
    std::vector<Rational> row;
    for (std::size_t c = 0; c < cols; ++c) {
      row.push_back(oracle::exact(flat[i + c]));
    }
    net.P.push_back(std::move(row));
  }
  return net;
}

/// Insert `t` once (Piegl and Tiller A5.1 with r = 1): `u_k <= t < u_{k+1}` for the last such `k`
/// in
/// `[p, n]`, `s` the multiplicity of `t` at `k`.
ExactNet boehm_insert(const ExactNet& in, const Rational& t) {
  const auto p = static_cast<std::size_t>(in.p);
  const std::size_t n = in.P.size() - 1;
  std::size_t k = p;
  for (std::size_t j = p; j <= n; ++j) {
    if (in.u[j] <= t) {
      k = j;
    }
  }
  std::size_t s = 0;
  for (std::size_t j = 0; j <= k; ++j) {
    if (in.u[j] == t) {
      ++s;
    }
  }
  ExactNet out;
  out.p = in.p;
  out.u.assign(in.u.begin(), in.u.begin() + static_cast<std::ptrdiff_t>(k) + 1);
  out.u.push_back(t);
  out.u.insert(out.u.end(), in.u.begin() + static_cast<std::ptrdiff_t>(k) + 1, in.u.end());
  const std::size_t cols = in.P[0].size();
  out.P.assign(n + 2, std::vector<Rational>(cols, Rational(0)));
  for (std::size_t i = 0; i + p <= k; ++i) {
    out.P[i] = in.P[i];
  }
  for (std::size_t i = k - s; i <= n; ++i) {
    out.P[i + 1] = in.P[i];
  }
  for (std::size_t i = k - p + 1; i <= k - s; ++i) {
    const Rational alpha = (t - in.u[i]) / (in.u[i + p] - in.u[i]);
    for (std::size_t c = 0; c < cols; ++c) {
      out.P[i][c] = alpha * in.P[i][c] + (1 - alpha) * in.P[i - 1][c];
    }
  }
  return out;
}

ExactNet boehm_insert_all(ExactNet net, const std::vector<double>& knots) {
  for (const double t : knots) {
    net = boehm_insert(net, oracle::exact(t));
  }
  return net;
}

/// The exact value of the curve `sum_i P_i N_i(x)` of a 1D net (the points taken as stored when
/// `wrap` is nonzero: `P[i mod wrap]`).
std::vector<Rational> exact_curve(const ExactNet& net, const Rational& x, std::size_t wrap = 0) {
  oracle::BasisAt at(net.u, net.p, x);
  const std::size_t cols = net.P[0].size();
  std::vector<Rational> out(cols, Rational(0));
  const std::size_t first = at.span() - static_cast<std::size_t>(net.p);
  for (std::size_t j = 0; j <= static_cast<std::size_t>(net.p); ++j) {
    const std::size_t i = first + j;
    const Rational w = at.deriv(i, 0);
    if (w != 0) {
      const auto& row = net.P[wrap == 0 ? i : i % wrap];
      for (std::size_t c = 0; c < cols; ++c) {
        out[c] += w * row[c];
      }
    }
  }
  return out;
}

template <class T>
bs::BsplineSpace1D<T> space_1d(const std::vector<double>& knots, int p, bool periodic = false) {
  const std::vector<T> k = cast_all<T>(knots);
  return bs::BsplineSpace1D<T>(sp(k), p, periodic);
}

template <class T>
bs::Bspline<T> curve(const std::vector<double>& knots, int p, const std::vector<double>& flat,
                     bool periodic = false) {
  std::vector<bs::BsplineSpace1D<T>> spaces;
  spaces.push_back(space_1d<T>(knots, p, periodic));
  const std::vector<T> cp = cast_all<T>(flat);
  return bs::Bspline<T>(bs::BsplineSpace<T>(std::move(spaces)), sp(cp), false);
}

/// The largest |got - want| over a flat array against exact rationals, as a double.
template <class T>
double max_error(std::span<const T> got, const std::vector<std::vector<Rational>>& want) {
  double worst = 0.0;
  std::size_t at = 0;
  for (const auto& row : want) {
    for (const Rational& w : row) {
      Rational d = oracle::exact(static_cast<double>(got[at++])) - w;
      if (d < 0) {
        d = -d;
      }
      worst = (std::max)(worst, static_cast<double>(d));
    }
  }
  return worst;
}

struct Case1D {
  std::vector<double> knots;
  int p;
  std::vector<double> insert;
};

// Clamped and unclamped vectors; interior and repeated insertions; a knot added at a domain end of
// the unclamped one (multiplicity one there).
const std::vector<Case1D> kCases = {
    {clamped(2, {0.25, 0.75, 0.75}, 1.0), 2, {0.125, 0.5, 0.75}},
    {clamped(3, {0.25, 0.5, 0.75}, 1.0), 3, {0.375, 0.375, 0.875, 0.5}},
    {clamped(1, {0.5}, 1.0), 1, {0.25, 0.75}},
    {clamped(4, {0.5}, 1.0), 4, {0.25, 0.25, 0.25, 0.75}},
    {{-1, -0.5, 0, 0.5, 1, 1.5, 2, 2.5}, 2, {0.25, 1.0, 0.25}},
    {{-1, -0.5, 0, 0.5, 1, 1.5, 2, 2.5}, 2, {0.0, 1.5}},
    {clamped(0, {0.5}, 1.0), 0, {0.25, 0.75}},
};

}  // namespace

TEST_CASE_TEMPLATE("knot insertion: the Oslo matrix equals repeated Boehm insertion", T, double,
                   float) {
  // Oracle: Boehm's insertion applied to the columns of the identity, in exact rationals. Each
  // entry of a row is a convex combination built by p levels of three roundings (subtract, divide,
  // multiply) and one addition on nonnegative terms, so it is within 4 p u of the exact entry
  // (the carried sum is formed in double for float, which only tightens it); 6 p u keeps a margin
  // of 50 percent for contraction and vector width.
  for (const Case1D& c : kCases) {
    const std::vector<T> old_knots = cast_all<T>(c.knots);
    const std::size_t n1 = old_knots.size() - static_cast<std::size_t>(c.p) - 1;
    std::vector<double> eye(n1 * n1, 0.0);
    for (std::size_t i = 0; i < n1; ++i) {
      eye[i * n1 + i] = 1.0;
    }
    const ExactNet refined = boehm_insert_all(exact_net(c.knots, c.p, eye, n1), c.insert);
    const std::vector<T> merged = bs::compute_inserted_knot_vector<T>(
        sp(old_knots), c.p, sp(cast_all<T>(c.insert)), bs::knot_tolerance<T>(sp(old_knots)));
    const NdArray<T> oslo = bs::oslo_matrix<T>(c.p, sp(old_knots), sp(merged));
    REQUIRE(oslo.shape()[0] == refined.P.size());
    REQUIRE(oslo.shape()[1] == n1);
    const double tol = 6.0 * static_cast<double>(c.p) * unit_roundoff<T>();
    CHECK(max_error<T>(oslo.flat(), refined.P) <= tol);
  }
}

TEST_CASE_TEMPLATE("knot insertion: the refined control points equal repeated Boehm insertion", T,
                   double, float) {
  // The rows' entries are within 6 p u (above), the dot product of p + 1 terms adds (p + 1) u of
  // the sum of magnitudes: 8 (p + 1) u max|P| covers both with the same margin.
  for (const Case1D& c : kCases) {
    const std::size_t n1 = c.knots.size() - static_cast<std::size_t>(c.p) - 1;
    const std::size_t cols = 2;
    const std::vector<double> flat = values(n1 * cols, 7);
    const std::vector<T> knots = cast_all<T>(c.knots);
    const std::vector<T> cp = cast_all<T>(flat);
    const std::vector<T> add = cast_all<T>(c.insert);
    const double tol_k = bs::knot_tolerance<T>(sp(knots));
    const bs::KnotsAndCtrl<T> got = bs::insert_knots_1d<T>(
        sp(knots), c.p, mdview<const T, 2>(cp.data(), n1, cols), sp(add), tol_k);
    const ExactNet want = boehm_insert_all(exact_net(c.knots, c.p, flat, cols), c.insert);
    REQUIRE(got.ctrl.shape()[0] == want.P.size());
    const double tol =
        8.0 * (static_cast<double>(c.p) + 1.0) * unit_roundoff<T>() * 1.0 /* max |P| <= 1 */;
    CHECK(max_error<T>(got.ctrl.flat(), want.P) <= tol);
    // The knot vector is the sorted union.
    REQUIRE(got.knots.size() == want.u.size());
    for (std::size_t i = 0; i < want.u.size(); ++i) {
      CHECK(oracle::exact(static_cast<double>(got.knots[i])) == want.u[i]);
    }
  }
}

TEST_CASE_TEMPLATE("knot insertion: the refined curve equals the original at other parameters", T,
                   double, float) {
  // Oracle: the exact Cox-de Boor sum on the original and the refined knot vector; the two exact
  // sums differ by the rounding of the refined control points only, 8 (p + 1) u max|P| as above.
  for (const Case1D& c : kCases) {
    if (c.p == 0) {
      continue;
    }
    const std::size_t n1 = c.knots.size() - static_cast<std::size_t>(c.p) - 1;
    const std::vector<double> flat = values(n1 * 3, 11);
    const bs::Bspline<T> before = curve<T>(c.knots, c.p, flat);
    const std::vector<T> add = cast_all<T>(c.insert);
    const bs::Bspline<T> after =
        bs::insert_knots<T>(before, std::span<const std::span<const T>>(
                                        std::vector<std::span<const T>>{std::span<const T>(add)}));
    const auto sp_after = after.space().spaces()[0];
    const auto sp_before = before.space().spaces()[0];
    const std::vector<double> after_knots(sp_after.knots().begin(), sp_after.knots().end());
    const std::vector<double> before_knots(sp_before.knots().begin(), sp_before.knots().end());
    const std::vector<double> after_cp(after.control_points().begin(),
                                       after.control_points().end());
    const ExactNet a = exact_net(before_knots, c.p, flat, 3);
    const ExactNet b = exact_net(after_knots, c.p, after_cp, 3);
    const auto lo = static_cast<double>(sp_before.domain().first);
    const auto hi = static_cast<double>(sp_before.domain().second);
    const double tol = 8.0 * (static_cast<double>(c.p) + 1.0) * unit_roundoff<T>();
    for (int j = 0; j <= 16; ++j) {
      const double x = lo + (hi - lo) * static_cast<double>(j) / 16.0 * 0.999;
      const Rational xr = oracle::exact(x);
      const auto va = exact_curve(a, xr);
      const auto vb = exact_curve(b, xr);
      for (std::size_t k = 0; k < 3; ++k) {
        Rational d = va[k] - vb[k];
        if (d < 0) {
          d = -d;
        }
        CHECK(static_cast<double>(d) <= tol);
      }
    }
  }
}

TEST_CASE("knot insertion: refusals and their messages") {
  const std::vector<double> k = clamped(2, {0.5}, 1.0);
  const std::vector<double> cp = values((k.size() - 3) * 1, 3);
  const bs::Bspline<double> b = curve<double>(k, 2, cp);
  const auto call = [&](std::vector<double> add) {
    const std::span<const double> s(add);
    return bs::insert_knots<double>(b, std::vector<std::span<const double>>{s});
  };
  const auto message_of = [&](const std::vector<double>& add) -> std::string {
    try {
      static_cast<void>(call(add));
    } catch (const pantr::value_error& e) {
      return e.what();
    }
    return {};
  };
  CHECK(message_of({}) == "At least one direction must have a non-empty array of knots to insert.");
  CHECK(message_of({1.5, -0.25})
            .starts_with("new_knots contains values outside the domain [0.0, 1.0]: ["));
  CHECK(message_of({0.5, 0.5, 0.5})
            .starts_with("Inserting these knots would exceed the maximum "
                         "multiplicity of 3. Maximum multiplicity found: 4."));
  // Two more copies of the one at 0.5 make three: allowed.
  CHECK(message_of({0.5, 0.5}).empty());
  // A knot count that does not match the dimension.
  CHECK_THROWS_WITH_AS(
      (static_cast<void>(bs::insert_knots<double>(b, std::vector<std::span<const double>>{}))),
      "new_knots sequence length (0) must match dim (1).", pantr::value_error);
  // The control points must match the knots, in the 1D entry point.
  const std::vector<double> few(3, 0.0);
  const std::vector<double> add{0.25};
  CHECK_THROWS_AS(static_cast<void>(bs::insert_knots_1d<double>(
                      sp(k), 2, mdview<const double, 2>(few.data(), 3, 1), sp(add), 1e-12)),
                  pantr::value_error);
  CHECK_THROWS_AS(static_cast<void>(bs::compute_inserted_knot_vector<double>(
                      sp(k), 2, std::span<const double>(), 1e-12)),
                  pantr::value_error);
  // The Oslo matrix refuses only what would read out of bounds.
  CHECK_THROWS_AS(static_cast<void>(bs::oslo_matrix<double>(-1, sp(k), sp(k))), pantr::value_error);
  const std::vector<double> tiny{0.0, 1.0};
  CHECK_THROWS_AS(static_cast<void>(bs::oslo_matrix<double>(2, sp(tiny), sp(k))),
                  pantr::value_error);
}

TEST_CASE_TEMPLATE("knot insertion: the largest multiplicity agrees with the knot classes", T,
                   double, float) {
  // The merge test counts runs itself (no allocation); it must group as the classes do.
  const std::vector<std::vector<double>> vectors = {
      {0, 0, 0, 0.5, 0.5, 1, 1, 1},
      {0, 0, 0, 0.25, 0.5, 0.75, 1, 1, 1},
      {0, 0, 0, 0, 0.5, 0.5, 0.5, 0.5, 0.5, 1, 1, 1, 1},
      {-1, -0.5, 0, 0.5, 1, 1.5, 2},
  };
  for (const auto& v : vectors) {
    const std::vector<T> k = cast_all<T>(v);
    const double tol = bs::knot_tolerance<T>(sp(k));
    const bs::KnotClasses<T> c = bs::unique_knots_and_multiplicity<T>(sp(k), 1, tol, false);
    const std::int64_t want = *std::max_element(c.multiplicities.begin(), c.multiplicities.end());
    CHECK(bs::detail::max_multiplicity<T>(sp(k), tol) == want);
  }
  CHECK(bs::detail::max_multiplicity<T>(std::span<const T>(), 1e-12) == 0);
}

TEST_CASE_TEMPLATE("knot insertion: the first class wider than the tolerance is found", T, double,
                   float) {
  // On [0, 1] the knot tolerance is 8 eps = 16 units in the last place at 0.5, in both types, and
  // the steps below, formed in `T`, are exact (Sterbenz): a class of width 16 ulp is not wider than
  // the tolerance, one of 17 ulp is. Each expected range is the first such class, by hand.
  const double tol = bs::knot_tolerance<T>(sp(cast_all<T>(std::vector<double>{0.0, 1.0})));
  const double u = static_cast<double>(std::numeric_limits<T>::epsilon()) / 2.0;
  REQUIRE(tol == 16.0 * u);
  const double m = 0.5;
  struct Row {
    std::vector<double> knots;
    std::optional<std::pair<std::size_t, std::size_t>> want;
  };
  const std::vector<Row> rows = {
      {{0, 0, 0, m, m, 1, 1, 1}, std::nullopt},
      {{0, 0, 0, m, m + 8 * u, 1, 1, 1}, std::nullopt},
      {{0, 0, 0, m, m + 8 * u, m + 16 * u, 1, 1, 1}, std::nullopt},
      {{0, 0, 0, m, m + 8 * u, m + 17 * u, 1, 1, 1}, std::pair<std::size_t, std::size_t>{3, 5}},
      {{0, 0, 0, 0.25, m, m + 10 * u, m + 20 * u, 0.75, 0.75 + 10 * u, 0.75 + 20 * u, 1, 1, 1},
       std::pair<std::size_t, std::size_t>{4, 6}},
      {{0, 8 * u, 17 * u, m, 1, 1, 1}, std::pair<std::size_t, std::size_t>{0, 2}},
      {{0, 0, 0, m, 1 - 17 * u, 1 - 9 * u, 1}, std::pair<std::size_t, std::size_t>{4, 6}},
  };
  for (const Row& row : rows) {
    const std::vector<T> k = cast_all<T>(row.knots);
    const std::optional<bs::detail::KnotRun> got =
        bs::detail::first_class_wider_than<T>(sp(k), tol);
    REQUIRE(got.has_value() == row.want.has_value());
    if (got.has_value()) {
      CHECK(got->first == row.want->first);
      CHECK(got->last == row.want->second);
    }
  }
  CHECK_FALSE(bs::detail::first_class_wider_than<T>(std::span<const T>(), 1e-12).has_value());
}

TEST_CASE_TEMPLATE("knot insertion: a knot joining two knots into one is refused", T, double,
                   float) {
  // With the tolerance 16 ulp at 0.5 (see above): two new knots 8 and 16 ulp past an interior knot
  // make one class of width 16 ulp, accepted and stored as the existing knot, its multiplicity
  // raised to 3; at 8 and 17 ulp the class is wider than the tolerance and the insertion is
  // refused, naming the knots that made it.
  const double tol = bs::knot_tolerance<T>(sp(cast_all<T>(std::vector<double>{0.0, 1.0})));
  const double u = static_cast<double>(std::numeric_limits<T>::epsilon()) / 2.0;
  REQUIRE(tol == 16.0 * u);
  const std::vector<T> k = cast_all<T>(std::vector<double>{0, 0, 0, 0.5, 1, 1, 1});
  const std::vector<T> tie = cast_all<T>(std::vector<double>{0.5 + 8 * u, 0.5 + 16 * u});
  CHECK(bs::compute_inserted_knot_vector<T>(sp(k), 2, sp(tie), tol) ==
        cast_all<T>(std::vector<double>{0, 0, 0, 0.5, 0.5, 0.5, 1, 1, 1}));
  // A new knot below the existing one is the first of the class, and the existing value is kept.
  const std::vector<T> below = cast_all<T>(std::vector<double>{0.5 - 8 * u});
  CHECK(bs::compute_inserted_knot_vector<T>(sp(k), 2, sp(below), tol) ==
        cast_all<T>(std::vector<double>{0, 0, 0, 0.5, 0.5, 1, 1, 1}));
  // New knots alone in a class are stored as its first.
  const std::vector<T> fresh = cast_all<T>(std::vector<double>{0.25, 0.25 + 4 * u});
  CHECK(bs::compute_inserted_knot_vector<T>(sp(k), 2, sp(fresh), tol) ==
        cast_all<T>(std::vector<double>{0, 0, 0, 0.25, 0.25, 0.5, 1, 1, 1}));
  // Existing knots stored apart within the tolerance (a space built without snapping) keep their
  // values, so the result still contains the input vector; a new knot as near to both joins the
  // lower.
  const std::vector<T> apart = cast_all<T>(std::vector<double>{0, 0, 0, 0.5, 0.5 + 4 * u, 1, 1, 1});
  const std::vector<T> beside_apart = cast_all<T>(std::vector<double>{0.25, 0.5 + 2 * u});
  CHECK(bs::compute_inserted_knot_vector<T>(sp(apart), 2, sp(beside_apart), tol) ==
        cast_all<T>(std::vector<double>{0, 0, 0, 0.25, 0.5, 0.5, 0.5 + 4 * u, 1, 1, 1}));
  const std::vector<T> wide = cast_all<T>(std::vector<double>{0.5 + 8 * u, 0.5 + 17 * u});
  CHECK_THROWS_WITH_AS(
      static_cast<void>(bs::compute_inserted_knot_vector<T>(sp(k), 2, sp(wide), tol)),
      doctest::Contains("] would join the knots from 0.5 to "), pantr::value_error);
  // A vector that already holds such a class refuses any insertion, and says so.
  const std::vector<T> held =
      cast_all<T>(std::vector<double>{0, 0, 0, 0.5, 0.5 + 8 * u, 0.5 + 17 * u, 1, 1, 1});
  const std::vector<T> elsewhere = cast_all<T>(std::vector<double>{0.25});
  CHECK_THROWS_WITH_AS(
      static_cast<void>(bs::compute_inserted_knot_vector<T>(sp(held), 2, sp(elsewhere), tol)),
      doctest::Contains("The knot vector holds the knots from 0.5 to "), pantr::value_error);
}

TEST_CASE("knot insertion: a value equal to the second knot of a class keeps the knots in order") {
  // Two stored knots within the tolerance, as a space built without snapping holds them (#227).
  // Oracle: Boehm's insertion of the stored knot, in exact rationals; 8 (p + 1) u max|P| as above.
  const std::vector<double> knots{0, 0, 0, 0.5, 0.5 + 1e-15, 1, 1, 1};
  const std::vector<double> ctrl{0, 1, 2, 3, 4};
  const std::vector<double> add{knots[4]};
  const double tol_k = bs::knot_tolerance<double>(sp(knots));
  REQUIRE(knots[4] - knots[3] <= tol_k);
  const bs::KnotsAndCtrl<double> got = bs::insert_knots_1d<double>(
      sp(knots), 2, mdview<const double, 2>(ctrl.data(), 5, 1), sp(add), tol_k);
  CHECK(got.knots == std::vector<double>{0, 0, 0, 0.5, knots[4], knots[4], 1, 1, 1});
  const ExactNet want = boehm_insert_all(exact_net(knots, 2, ctrl, 1), add);
  REQUIRE(got.ctrl.shape()[0] == want.P.size());
  CHECK(max_error<double>(got.ctrl.flat(), want.P) <= 8.0 * 3.0 * unit_roundoff<double>() * 4.0);
}

TEST_CASE_TEMPLATE("knot insertion: a new knot is stored as the nearest knot of its class", T,
                   double, float) {
  // The class {0.5, 0.5 + 6u, 0.5 + 14u} under the tolerance of [0, 1], 16u. Each expected knot is
  // the stored one nearest the value, by hand, the lower on a tie, and every sum is exact in `T`.
  const double u = static_cast<double>(std::numeric_limits<T>::epsilon()) / 2.0;
  const double tol = 16.0 * u;
  const double m = 0.5;
  const std::vector<T> k = cast_all<T>(
      std::vector<double>{0, 0, 0, 0, 0, 0, m, m + 6 * u, m + 14 * u, 1, 1, 1, 1, 1, 1});
  const auto insert = [&](const std::vector<double>& add) {
    return bs::compute_inserted_knot_vector<T>(sp(k), 5, sp(cast_all<T>(add)), tol);
  };
  const auto with = [&](const std::vector<double>& stored) {
    std::vector<T> out = k;
    for (const double s : stored) {
      out.push_back(static_cast<T>(s));
    }
    std::sort(out.begin(), out.end());
    return out;
  };
  CHECK(insert({m - u}) == with({m}));
  CHECK(insert({m + 2 * u}) == with({m}));
  CHECK(insert({m + 3 * u}) == with({m}));
  CHECK(insert({m + 4 * u}) == with({m + 6 * u}));
  CHECK(insert({m + 10 * u}) == with({m + 6 * u}));
  CHECK(insert({m + 11 * u}) == with({m + 14 * u}));
  CHECK(insert({m + 15 * u}) == with({m + 14 * u}));
  // Several at once, out of order, on both sides of two stored knots.
  CHECK(insert({m + 13 * u, m + u, m + 5 * u}) == with({m, m + 6 * u, m + 14 * u}));
}

TEST_CASE("knot insertion: the multiplicity refusal names the values at every knot above it") {
  const std::vector<double> k = clamped(2, {0.25, 0.5, 0.5}, 1.0);
  const std::vector<double> add{0.75, 0.5, 0.5};
  CHECK_THROWS_WITH_AS(
      static_cast<void>(bs::compute_inserted_knot_vector<double>(sp(k), 2, sp(add), 1e-15)),
      "Inserting these knots would exceed the maximum multiplicity of 3. Maximum multiplicity "
      "found: 4. Inserted at the knots above the maximum: [0.5 0.5].",
      pantr::value_error);
  // Two knots above the limit, the second of them a tie with the first.
  const std::vector<double> twice{0.5, 0.75, 0.5, 0.75, 0.25, 0.25, 0.25};
  CHECK_THROWS_WITH_AS(
      static_cast<void>(bs::compute_inserted_knot_vector<double>(sp(k), 2, sp(twice), 1e-15)),
      "Inserting these knots would exceed the maximum multiplicity of 3. Maximum multiplicity "
      "found: 4. Inserted at the knots above the maximum: [0.25 0.25 0.25 0.5 0.5].",
      pantr::value_error);
  // An unsnapped space of degree 0 holds classes above its limit: the value is named although a
  // class it is not in is as large.
  const double e = 0x1p-52;
  const std::vector<double> flat{0, 0.25, 0.25 + e, 0.25 + 2 * e, 0.5, 0.5 + e, 1};
  const std::vector<double> second{0.5 + e};
  CHECK_THROWS_WITH_AS(
      static_cast<void>(bs::compute_inserted_knot_vector<double>(sp(flat), 0, sp(second), 8 * e)),
      doctest::Contains("Inserted at the knots above the maximum: [0.5000000000000002]."),
      pantr::value_error);
  // A vector over the limit already is refused wherever the value lies, with no value to name.
  const std::vector<double> over = clamped(2, {0.5, 0.5, 0.5, 0.5}, 1.0);
  const std::vector<double> elsewhere{0.25};
  CHECK_THROWS_WITH_AS(
      static_cast<void>(
          bs::compute_inserted_knot_vector<double>(sp(over), 2, sp(elsewhere), 1e-15)),
      "Inserting these knots would exceed the maximum multiplicity of 3. Maximum multiplicity "
      "found: 4.",
      pantr::value_error);
}

TEST_CASE_TEMPLATE("knot insertion: a multiplicity past degree + 1 is refused at every degree", T,
                   double, float) {
  for (int p = 1; p <= 4; ++p) {
    const std::vector<double> k = clamped(p, {0.5}, 1.0);
    const std::vector<T> kt = cast_all<T>(k);
    const std::vector<T> add(static_cast<std::size_t>(p) + 1, static_cast<T>(0.5));
    // One more than the existing single copy: p + 2 copies in all.
    CHECK_THROWS_AS(static_cast<void>(bs::compute_inserted_knot_vector<T>(
                        sp(kt), p, sp(add), bs::knot_tolerance<T>(sp(kt)))),
                    pantr::value_error);
    const std::vector<T> ok(static_cast<std::size_t>(p), static_cast<T>(0.5));
    CHECK_NOTHROW(static_cast<void>(
        bs::compute_inserted_knot_vector<T>(sp(kt), p, sp(ok), bs::knot_tolerance<T>(sp(kt)))));
  }
}

TEST_CASE_TEMPLATE("to_open: a periodic and an unclamped direction give the same curve", T, double,
                   float) {
  // Periodic: uniform C^1 quadratic, 5 intervals; the exact curve of the periodic space is the sum
  // over the full (ghost-extended) knot vector with the stored points wrapped.
  {
    const std::vector<T> kt =
        bs::uniform_periodic_knots<T>(5, 2, 1, static_cast<T>(0), static_cast<T>(1));
    const std::vector<double> knots(kt.begin(), kt.end());
    const bs::BsplineSpace1D<T> ps(sp(kt), 2, true);
    const auto n_stored = static_cast<std::size_t>(ps.num_basis());
    const std::vector<double> flat = values(n_stored * 2, 5);
    const bs::Bspline<T> b = curve<T>(knots, 2, flat, true);
    const bs::Bspline<T> open = bs::to_open_bspline<T>(b);
    CHECK_FALSE(open.space().spaces()[0].periodic());
    CHECK(open.space().spaces()[0].has_open_knots());
    const ExactNet per = exact_net(knots, 2, flat, 2);
    const auto os = open.space().spaces()[0];
    const std::vector<double> ok(os.knots().begin(), os.knots().end());
    const std::vector<double> ocp(open.control_points().begin(), open.control_points().end());
    const ExactNet on = exact_net(ok, 2, ocp, 2);
    const double tol = 8.0 * 3.0 * unit_roundoff<T>();
    for (int j = 0; j <= 20; ++j) {
      const Rational x = oracle::exact(static_cast<double>(j) / 20.0 * 0.999);
      const auto vp = exact_curve(per, x, n_stored);
      const auto vo = exact_curve(on, x);
      for (std::size_t k = 0; k < 2; ++k) {
        Rational d = vp[k] - vo[k];
        if (d < 0) {
          d = -d;
        }
        CHECK(static_cast<double>(d) <= tol);
      }
    }
  }
  // Unclamped, non-periodic.
  {
    const std::vector<double> knots = {-1, -0.5, 0, 0.5, 1, 1.5, 2, 2.5};
    const std::vector<double> flat = values((knots.size() - 3) * 2, 9);
    const bs::Bspline<T> b = curve<T>(knots, 2, flat);
    const bs::Bspline<T> open = bs::to_open_bspline<T>(b);
    CHECK(open.space().spaces()[0].has_open_knots());
    const auto os = open.space().spaces()[0];
    CHECK(static_cast<double>(os.domain().first) == 0.0);
    CHECK(static_cast<double>(os.domain().second) == 1.5);
    const std::vector<double> ok(os.knots().begin(), os.knots().end());
    const std::vector<double> ocp(open.control_points().begin(), open.control_points().end());
    const ExactNet a = exact_net(knots, 2, flat, 2);
    const ExactNet on = exact_net(ok, 2, ocp, 2);
    const double tol = 8.0 * 3.0 * unit_roundoff<T>();
    for (int j = 0; j <= 20; ++j) {
      const Rational x = oracle::exact(static_cast<double>(j) / 20.0 * 1.4);
      const auto va = exact_curve(a, x);
      const auto vo = exact_curve(on, x);
      for (std::size_t k = 0; k < 2; ++k) {
        Rational d = va[k] - vo[k];
        if (d < 0) {
          d = -d;
        }
        CHECK(static_cast<double>(d) <= tol);
      }
    }
  }
}

TEST_CASE("to_open: an open B-spline is refused, direction by direction") {
  const std::vector<double> k = clamped(2, {0.5}, 1.0);
  const bs::Bspline<double> b = curve<double>(k, 2, values(4, 1));
  CHECK_THROWS_WITH_AS(static_cast<void>(bs::to_open_bspline<double>(b)),
                       "B-spline is already open in every direction.", pantr::value_error);
  const std::vector<double> cp = values(4, 1);
  CHECK_THROWS_WITH_AS(
      (static_cast<void>(bs::to_open_1d<double>(sp(k), 2, mdview<const double, 2>(cp.data(), 4, 1),
                                                false, 1e-12))),
      "B-spline is already open (both boundary knots have multiplicity degree + 1).",
      pantr::value_error);
}

TEST_CASE_TEMPLATE("to_periodic: the round trip of a periodic spline returns its control points", T,
                   double, float) {
  // The conservative tier (4096 eps) bounds the closure residual of the backward-stable QR solve
  // by max|x|; the solution error adds the condition number of M, a few units for uniform spaces
  // (covered: the tier pays for a condition number up to about 1e3).
  for (const int p : {2, 3, 4}) {
    for (const int continuity : {p - 1, 1}) {
      if (continuity > p - 1 || continuity < 0) {
        continue;
      }
      const long long n_int = 2 * p + 3;
      const std::vector<T> kt =
          bs::uniform_periodic_knots<T>(n_int, p, continuity, static_cast<T>(0), static_cast<T>(1));
      const std::vector<double> knots(kt.begin(), kt.end());
      const bs::BsplineSpace1D<T> ps(sp(kt), p, true);
      const auto n_stored = static_cast<std::size_t>(ps.num_basis());
      const std::vector<double> flat = values(n_stored * 2, 21 + static_cast<unsigned>(p));
      const bs::Bspline<T> per = curve<T>(knots, p, flat, true);
      const bs::Bspline<T> open = bs::to_open_bspline<T>(per);
      const std::vector<std::optional<long long>> cont{static_cast<long long>(continuity)};
      const bs::Bspline<T> back = bs::to_periodic<T>(open, cont);
      REQUIRE(back.space().spaces()[0].periodic());
      REQUIRE(back.control_points().size() == flat.size());
      const double tol = static_cast<double>(pantr::tolerance::get_conservative<T>());
      double worst = 0.0;
      for (std::size_t i = 0; i < flat.size(); ++i) {
        worst =
            (std::max)(worst, std::abs(static_cast<double>(back.control_points()[i]) - flat[i]));
      }
      CHECK(worst <= tol);
      // The in-domain knots are the original ones (the factory's ghost knots are spaced singly
      // while the conversion extends the tile periodically, so only the domain is compared).
      const auto bk = back.space().spaces()[0].knots();
      REQUIRE(bk.size() == knots.size());
      for (std::size_t i = static_cast<std::size_t>(p);
           i + static_cast<std::size_t>(p) < knots.size(); ++i) {
        CHECK(static_cast<double>(bk[i]) == doctest::Approx(knots[i]).epsilon(1e-6));
      }
    }
  }
}

TEST_CASE_TEMPLATE("to_periodic: ghost knots outside a clamped domain are clamped away", T, double,
                   float) {
  // The input is a B-spline whose knot vector is the clamped one of a periodic spline with `p`
  // extra knots outside the domain on each side: boundary multiplicity `p + 1`, but not open
  // (`knots[0] != knots[p]`). The conversion clamps its input to the domain first, so the `p`
  // basis functions at each end that lie wholly outside the domain drop out and their
  // coefficients are never read. The existing round trips pass through `to_open_bspline` and so
  // never reach an input of this shape.
  //
  // Oracle, independent of the conversion. The function on the domain is that of the clamped
  // spline `O`, and the stored control points of the periodic spline it came from are the
  // expected result. Metamorphic part: the ghost coefficients are arbitrary values unrelated to
  // the curve, so a conversion that read them would return something else.
  struct Layout {
    int degree;
    int continuity;
  };
  for (const Layout lay : {Layout{1, 0}, Layout{2, 0}, Layout{2, 1}}) {
    const int p = lay.degree;
    CAPTURE(p);
    CAPTURE(lay.continuity);
    const long long n_int = 2 * p + 3;
    const std::vector<T> kt = bs::uniform_periodic_knots<T>(n_int, p, lay.continuity,
                                                            static_cast<T>(0), static_cast<T>(1));
    const std::vector<double> knots(kt.begin(), kt.end());
    const bs::BsplineSpace1D<T> ps(sp(kt), p, true);
    const auto n_stored = static_cast<std::size_t>(ps.num_basis());
    const std::vector<double> stored = values(n_stored, 41 + static_cast<unsigned>(p));
    const bs::Bspline<T> open = bs::to_open_bspline<T>(curve<T>(knots, p, stored, true));
    const auto os = open.space().spaces()[0];
    const std::vector<T> ok(os.knots().begin(), os.knots().end());
    const std::vector<double> clamped_pts(open.control_points().begin(),
                                          open.control_points().end());
    const auto up = static_cast<std::size_t>(p);

    // The input: p ghost knots on each side, spaced as the first and last spans.
    const double a = static_cast<double>(ok[up]);
    const double b = static_cast<double>(ok[ok.size() - up - 1]);
    std::vector<T> v;
    for (std::size_t j = 0; j < up; ++j) {
      v.push_back(static_cast<T>(a - 0.25 * static_cast<double>(up - j)));
    }
    v.insert(v.end(), ok.begin(), ok.end());
    for (std::size_t j = 0; j < up; ++j) {
      v.push_back(static_cast<T>(b + 0.25 * static_cast<double>(j + 1)));
    }
    // Ghost coefficients: arbitrary, far from the curve's values (at most 1 in magnitude).
    std::vector<double> u_pts;
    for (std::size_t j = 0; j < up; ++j) {
      u_pts.push_back(3.0 + static_cast<double>(j));
    }
    u_pts.insert(u_pts.end(), clamped_pts.begin(), clamped_pts.end());
    for (std::size_t j = 0; j < up; ++j) {
      u_pts.push_back(-5.0 - static_cast<double>(j));
    }
    REQUIRE(u_pts.size() == v.size() - up - 1);
    const std::vector<T> u_cast = cast_all<T>(u_pts);

    const double knot_tol = bs::BsplineSpace1D<T>(sp(v), p).tolerance();
    const bs::KnotsAndCtrl<T> per =
        bs::to_periodic_1d<T>(sp(v), p, mdview<const T, 2>(u_cast.data(), u_cast.size(), 1),
                              p - lay.continuity, knot_tol);
    REQUIRE(per.ctrl.shape()[0] == n_stored);

    // The stored control points come back, within the conservative tier the closure budget uses
    // (values are at most 1 in magnitude).
    const double tier = static_cast<double>(pantr::tolerance::get_conservative<T>());
    double worst = 0.0;
    for (std::size_t i = 0; i < n_stored; ++i) {
      worst = (std::max)(worst, std::abs(static_cast<double>(per.ctrl.data()[i]) - stored[i]));
    }
    CHECK(worst <= tier);

    // The periodic result equals the input on the domain: the exact curves, the input over its
    // own knots and the result over its ghost-extended knots with its points wrapped.
    const std::vector<double> vk(v.begin(), v.end());
    const std::vector<double> rk(per.knots.begin(), per.knots.end());
    const std::vector<double> rp(per.ctrl.data(), per.ctrl.data() + n_stored);
    const ExactNet input_net =
        exact_net(vk, p, std::vector<double>(u_cast.begin(), u_cast.end()), 1);
    const ExactNet result_net = exact_net(rk, p, rp, 1);
    const double curve_tol = 8.0 * 3.0 * unit_roundoff<T>() + tier;
    for (int j = 0; j <= 20; ++j) {
      const Rational x = oracle::exact(a + (b - a) * static_cast<double>(j) / 20.0 * 0.999);
      Rational d = exact_curve(input_net, x)[0] - exact_curve(result_net, x, n_stored)[0];
      if (d < 0) {
        d = -d;
      }
      CHECK(static_cast<double>(d) <= curve_tol);
    }
  }
}

TEST_CASE("to_periodic: refusals and their messages") {
  const std::vector<double> k = clamped(2, {0.25, 0.5, 0.75}, 1.0);
  const std::size_t n = k.size() - 3;
  std::vector<double> cp = values(n, 4);
  // The end points differ: the seam test.
  cp[0] = 0.5;
  cp[n - 1] = -0.5;
  const bs::Bspline<double> not_closed = curve<double>(k, 2, cp);
  const std::vector<std::optional<long long>> def{bs::convert_default_continuity};
  try {
    static_cast<void>(bs::to_periodic<double>(not_closed, def));
    FAIL("expected value_error");
  } catch (const pantr::value_error& e) {
    const std::string m = e.what();
    CHECK(m.starts_with(
        "Function values do not match at the domain endpoints (max deviation 1.00e+00, "
        "tolerance "));
    CHECK(m.ends_with("). The B-spline is not periodic."));
  }
  // Closed ends but not smooth across the seam: the residual test.
  cp[n - 1] = cp[0];
  const bs::Bspline<double> kinked = curve<double>(k, 2, cp);
  try {
    static_cast<void>(bs::to_periodic<double>(kinked, def));
    FAIL("expected value_error");
  } catch (const pantr::value_error& e) {
    const std::string m = e.what();
    CHECK(m.starts_with("Residual "));
    CHECK(m.find(" exceeds tolerance ") != std::string::npos);
    CHECK(
        m.ends_with(". The B-spline does not have sufficient smoothness at the seam for the "
                    "requested periodic regularity."));
  }
  // The continuity range, the tuple length, nothing to convert.
  CHECK_THROWS_WITH_AS((static_cast<void>(bs::to_periodic<double>(
                           kinked, std::vector<std::optional<long long>>{2}))),
                       "continuity must be in [0, degree-1]=[0, 1] for direction 0, got 2.",
                       pantr::value_error);
  CHECK_THROWS_WITH_AS((static_cast<void>(bs::to_periodic<double>(
                           kinked, std::vector<std::optional<long long>>{0, 0}))),
                       "continuity tuple length 2 != dimension 1.", pantr::value_error);
  CHECK_THROWS_WITH_AS(
      (static_cast<void>(
          bs::to_periodic<double>(kinked, std::vector<std::optional<long long>>{std::nullopt}))),
      "No direction to convert: all directions are either already periodic or explicitly skipped.",
      pantr::value_error);
  // The boundary multiplicity range of the 1D entry point.
  CHECK_THROWS_AS((bs::check_boundary_multiplicity(0, 2)), pantr::value_error);
  CHECK_THROWS_AS((bs::check_boundary_multiplicity(3, 2)), pantr::value_error);
  CHECK_NOTHROW(bs::check_boundary_multiplicity(2, 2));
  CHECK_THROWS_AS((bs::check_boundary_multiplicity(1, 0)), pantr::value_error);
  // The degree-0 explanation only at degree 0; a multiplicity above a positive degree is a
  // discontinuous seam, pointed to the open form; below 1, the range alone.
  CHECK_THROWS_WITH_AS(
      (bs::check_boundary_multiplicity(1, 0)),
      "A periodic knot vector needs a boundary multiplicity in [1, degree] = [1, 0], got 1. At "
      "degree 0 that range is empty: with no ghost knots there is nothing to wrap, and the "
      "periodic "
      "form of a piecewise constant is its open form. Work in the open representation instead.",
      pantr::value_error);
  CHECK_THROWS_WITH_AS(
      (bs::check_boundary_multiplicity(3, 2)),
      "A periodic knot vector needs a boundary multiplicity in [1, degree] = [1, 2], got 3. A "
      "boundary multiplicity above the degree makes the seam discontinuous (C^-1), which a "
      "periodic space cannot represent. Use the open form instead: a non-periodic space, as "
      "to_open_bspline returns.",
      pantr::value_error);
  CHECK_THROWS_WITH_AS(
      (bs::check_boundary_multiplicity(0, 2)),
      "A periodic knot vector needs a boundary multiplicity in [1, degree] = [1, 2], got 0.",
      pantr::value_error);
}

TEST_CASE("to_periodic: the budgets are the conservative tier times the magnitude") {
  const std::vector<double> c{0.5, -2.0, 1.0};
  const double cons = static_cast<double>(pantr::tolerance::get_conservative<double>());
  CHECK(bs::control_point_magnitude<double>(sp(c)) == 2.0);
  CHECK(bs::seam_deviation_budget<double>(sp(c)) == cons * 2.0);
  const std::vector<double> per{4.0, 1.0};
  CHECK(bs::closure_deviation_budget<double>(sp(c), sp(per), std::nullopt) == cons * 4.0);
  // The caller's budget raises the floor, never lowers it.
  CHECK(bs::closure_deviation_budget<double>(sp(c), sp(per), 1e-30) == cons * 4.0);
  CHECK(bs::closure_deviation_budget<double>(sp(c), sp(per), 1e3) == 1e3);
  CHECK(bs::control_point_magnitude<double>(std::span<const double>()) == 0.0);
  const std::vector<double> nan{1.0, std::numeric_limits<double>::quiet_NaN()};
  CHECK(std::isnan(bs::control_point_magnitude<double>(sp(nan))));
  // The float budget reads eps from float.
  const std::vector<float> cf{1.0F};
  CHECK(bs::seam_deviation_budget<float>(sp(cf)) ==
        static_cast<double>(pantr::tolerance::get_conservative<float>()));
}

namespace {

/// The exact `k`-th derivative of the homogeneous coordinates of a periodic net at `x`.
std::vector<Rational> exact_hom(const ExactNet& net, const Rational& x, std::size_t wrap, int k) {
  oracle::BasisAt at(net.u, net.p, x);
  const std::size_t cols = net.P[0].size();
  std::vector<Rational> out(cols, Rational(0));
  const std::size_t first = at.span() - static_cast<std::size_t>(net.p);
  for (std::size_t j = 0; j <= static_cast<std::size_t>(net.p); ++j) {
    const std::size_t i = first + j;
    const Rational w = at.deriv(i, k);
    if (w != 0) {
      for (std::size_t c = 0; c < cols; ++c) {
        out[c] += w * net.P[i % wrap][c];
      }
    }
  }
  return out;
}

/// The knots of the reproduction spline of the far-from-the-origin tests over `start`: degree 2,
/// `C^1`, 11 intervals of a length that is not dyadic.
std::vector<double> far_knots(double start) {
  return bs::uniform_periodic_knots<double>(11, 2, 1, start, start + 0.015914817195152864);
}

const std::vector<double> kFarNet = {-2.645487450979539,  -1.8692509416647929, 0.6080829130314829,
                                     1.4067418536557301,  0.81913899529762,    0.8817397837044753,
                                     0.02424519493729997, -0.6639941433448656, -0.1447436490984641,
                                     0.903088589276971,   -0.5947862241469354};

ExactNet exact_net_of(const bs::Bspline<double>& b, std::size_t cols) {
  const auto space = b.space().spaces()[0];
  return exact_net(std::vector<double>(space.knots().begin(), space.knots().end()), space.degree(),
                   std::vector<double>(b.control_points().begin(), b.control_points().end()), cols);
}

Rational abs_rational(const Rational& v) {
  if (v < 0) {
    return Rational(-v);
  }
  return v;
}

}  // namespace

TEST_CASE("reduce_degree: a periodic spline far from the origin is not refused") {
  // Metamorphic relation: the reduction is an approximation, so the oracle is that reducing the
  // spline translated to the origin gives the same function translated back, to the effect of the
  // knot defect (taken as the exact end-value gap of the input plus the tolerance of the
  // refinement test above). Observed, not proved.
  const double length = 0.015914817195152864;
  const std::vector<long long> dec{1};
  const bs::Bspline<double> origin = curve<double>(far_knots(0.0), 2, kFarNet, true);
  const bs::Bspline<double> origin_reduced =
      bs::reduce_degree<double>(origin, std::span<const long long>(dec));
  const ExactNet at_origin = exact_net_of(origin_reduced, 1);
  const auto origin_n = static_cast<std::size_t>(origin_reduced.space().spaces()[0].num_basis());
  for (const double start : {1e3, 99999.98545362042}) {
    CAPTURE(start);
    const std::vector<double> knots = far_knots(start);
    const bs::Bspline<double> per = curve<double>(knots, 2, kFarNet, true);
    bs::Bspline<double> reduced = per;
    REQUIRE_NOTHROW(reduced = bs::reduce_degree<double>(per, std::span<const long long>(dec)));
    const auto space = reduced.space().spaces()[0];
    REQUIRE(space.periodic());
    CHECK(space.degree() == 1);
    const ExactNet got = exact_net_of(reduced, 1);
    const ExactNet input = exact_net(knots, 2, kFarNet, 1);
    const auto [lo, hi] = per.space().spaces()[0].domain();
    const Rational gap = abs_rational(exact_curve(input, oracle::exact(lo), kFarNet.size())[0] -
                                      exact_curve(input, oracle::exact(hi), kFarNet.size())[0]);
    const double bound = 1e-12 + static_cast<double>(gap);
    for (int j = 0; j < 100; ++j) {
      const Rational offset = oracle::exact(length) * Rational(j, 100);
      const Rational x = oracle::exact(lo) + offset;
      const Rational d =
          abs_rational(exact_curve(got, x, static_cast<std::size_t>(space.num_basis()))[0] -
                       exact_curve(at_origin, offset, origin_n)[0]);
      CHECK(static_cast<double>(d) <= bound);
    }
  }
}

TEST_CASE("derivative_rational: a periodic spline far from the origin is not refused") {
  // The oracle is the exact quotient rule over the stored knots, f' = (N' - f W') / W. The result
  // is exactly periodic, so it cannot agree with f' at both ends better than f' does with itself:
  // the bound is that gap plus the conservative tier times the derivative's magnitude.
  const std::vector<double> weights = {1.002738500170148,  1.8574042765875693, 1.0335855753054644,
                                       1.729655446429944,  1.175655620602559,  1.8631789223498867,
                                       1.5414612202490918, 1.2997118905373848, 1.4226872211976584,
                                       1.028319671145463,  1.1242832764995638};
  const std::vector<double> net = {0.1257302210933933,  -0.1321048632913019, 0.6404226504432821,
                                   0.10490011715303971, -0.535669373161111,  0.36159505490948474,
                                   1.3040000451301372,  0.9470809631292422,  -0.7037352358069926,
                                   -1.2654214710460525, -0.6232744625373522};
  std::vector<double> hom;
  for (std::size_t i = 0; i < net.size(); ++i) {
    hom.push_back(net[i] * weights[i]);
    hom.push_back(weights[i]);
  }
  const double tier = static_cast<double>(pantr::tolerance::get_conservative<double>());
  for (const double start : {1e3, 99999.98545362042}) {
    CAPTURE(start);
    const std::vector<double> knots = far_knots(start);
    std::vector<bs::BsplineSpace1D<double>> spaces;
    spaces.push_back(space_1d<double>(knots, 2, true));
    const bs::Bspline<double> f(bs::BsplineSpace<double>(std::move(spaces)), sp(hom), true);
    bs::Bspline<double> d = f;
    REQUIRE_NOTHROW(d = bs::derivative_rational<double>(f, 0));
    const auto ds = d.space().spaces()[0];
    REQUIRE(ds.periodic());
    const ExactNet input = exact_net(knots, 2, hom, 2);
    const ExactNet got = exact_net_of(d, 2);
    const auto [lo, hi] = f.space().spaces()[0].domain();
    const auto want_at = [&](const Rational& x) -> Rational {
      const auto h0 = exact_hom(input, x, net.size(), 0);
      const auto h1 = exact_hom(input, x, net.size(), 1);
      return (h1[0] - h0[0] / h0[1] * h1[1]) / h0[1];
    };
    const Rational a = oracle::exact(lo);
    const Rational b = oracle::exact(hi);
    const Rational gap = abs_rational(want_at(a) - want_at(b));
    std::vector<Rational> want;
    std::vector<Rational> xs;
    double scale = 0.0;
    for (int j = 0; j <= 100; ++j) {
      xs.push_back(a + (b - a) * Rational(j, 100));
      want.push_back(want_at(xs.back()));
      scale = (std::max)(scale, std::abs(static_cast<double>(want.back())));
    }
    const double bound = tier * scale + static_cast<double>(gap);
    for (std::size_t j = 0; j < xs.size(); ++j) {
      const auto h = exact_hom(got, xs[j], static_cast<std::size_t>(ds.num_basis()), 0);
      CHECK(static_cast<double>(abs_rational(h[0] / h[1] - want[j])) <= bound);
    }
  }
}

TEST_CASE(
    "periodic_knot_allowance: zero for exact knots, an upper bound on the seam gap otherwise") {
  const std::vector<double> net = {-2.645487450979539,  -1.8692509416647929, 0.6080829130314829,
                                   1.4067418536557301,  0.81913899529762,    0.8817397837044753,
                                   0.02424519493729997, -0.6639941433448656, -0.1447436490984641,
                                   0.903088589276971,   -0.5947862241469354};
  const double length = 0.015914817195152864;
  const double magnitude = bs::control_point_magnitude<double>(sp(net));
  // Dyadic knots are exactly periodic: nothing to allow for (an exactly representable case).
  {
    const std::vector<double> exact = bs::uniform_periodic_knots<double>(8, 2, 1, 0.0, 1.0);
    const std::vector<double> cp = values(8, 1);
    CHECK(bs::periodic_knot_allowance<double>(bs::BsplineSpace1D<double>(sp(exact), 2, true),
                                              sp(cp)) == 0.0);
  }
  double allowance_far = 0.0;
  for (const double start : {0.0, 1e3, 99999.98545362042}) {
    CAPTURE(start);
    const std::vector<double> knots =
        bs::uniform_periodic_knots<double>(11, 2, 1, start, start + length);
    const bs::BsplineSpace1D<double> space(sp(knots), 2, true);
    const double allowance = bs::periodic_knot_allowance<double>(space, sp(net));
    // The oracle: the exact gap between the end values of the spline over the stored knots.
    const ExactNet input = exact_net(knots, 2, net, 1);
    const auto [lo, hi] = space.domain();
    Rational gap = exact_curve(input, oracle::exact(lo), net.size())[0] -
                   exact_curve(input, oracle::exact(hi), net.size())[0];
    if (gap < 0) {
      gap = -gap;
    }
    CHECK(static_cast<double>(gap) <= allowance);
    // Metamorphic: the allowance scales with the control-point magnitude (a power of two is exact).
    std::vector<double> doubled = net;
    for (double& v : doubled) {
      v *= 2.0;
    }
    CHECK(bs::periodic_knot_allowance<double>(space, sp(doubled)) == 2.0 * allowance);
    // Short of the `1e-6 max|ctrl|` of a seam that is genuinely open.
    CHECK(allowance < 1e-6 * magnitude);
    allowance_far = allowance;
  }
  CHECK(allowance_far > 0.0);
}

namespace {

/// The largest exact periodicity defect of stored knots, `max |knots[i + n] - knots[i] - L|`.
Rational exact_defect(const std::vector<double>& knots, int degree) {
  const auto p = static_cast<std::size_t>(degree);
  const std::size_t n = knots.size() - 2 * p - 1;
  const Rational length = oracle::exact(knots[n + p]) - oracle::exact(knots[p]);
  Rational defect = 0;
  for (std::size_t i = 0; i + n < knots.size(); ++i) {
    const Rational shift = oracle::exact(knots[i + n]) - oracle::exact(knots[i]);
    defect = (std::max)(defect, abs_rational(shift - length));
  }
  return defect;
}

/// Check the allowance of a net of magnitude 1 against `32 degree E / h`, `E` and `h` exact.
///
/// The allowance rounds at most eight times, each to a relative `2^-53`: the defect at most four
/// times (`periodic_knot_allowance`, *The defect*), the gap `h`, the two products and the quotient.
/// The defect it takes also exceeds `E` by up to `1.5 eps |r|` (`eps |r|` added, `r` rounded once),
/// `r` the difference of two rounding errors of differences near the domain length `L`, each at
/// most `eps L / 2`: under `2 eps^2 L`.
void check_allowance(const std::vector<double>& knots, int degree) {
  const bs::BsplineSpace1D<double> space(sp(knots), degree, true, false);
  REQUIRE(std::vector<double>(space.knots().begin(), space.knots().end()) == knots);
  std::vector<double> net(static_cast<std::size_t>(space.num_basis()), 0.0);
  net[0] = 1.0;
  const auto [lo, hi] = space.domain();
  std::optional<Rational> h;
  for (std::size_t i = 0; i + 1 < knots.size(); ++i) {
    const Rational gap = oracle::exact(knots[i + 1]) - oracle::exact(knots[i]);
    if (gap > oracle::exact(space.tolerance()) && (!h.has_value() || gap < *h)) {
      h = gap;
    }
  }
  REQUIRE(h.has_value());
  const Rational eps = oracle::exact(std::numeric_limits<double>::epsilon());
  const Rational defect = exact_defect(knots, degree);
  const Rational bound = 32 * degree * defect / *h;
  const Rational excess =
      32 * degree * 2 * eps * eps * (oracle::exact(hi) - oracle::exact(lo)) / *h;
  const double allowance = bs::periodic_knot_allowance<double>(space, sp(net));
  const Rational got = oracle::exact(allowance);
  CHECK(got >= bound * (1 - 4 * eps));
  CHECK(got <= (bound + excess) * (1 + 4 * eps));
  // Zero exactly where the knots are exactly periodic.
  CHECK((allowance == 0.0) == (defect == 0));
  // And what it is for: the exact gap between the end values over the stored knots.
  const ExactNet input = exact_net(knots, degree, net, 1);
  const Rational gap = abs_rational(exact_curve(input, oracle::exact(lo), net.size())[0] -
                                    exact_curve(input, oracle::exact(hi), net.size())[0]);
  CHECK(gap <= got);
}

/// The narrow-seam knots of degree 2 whose ghost past the seam is off the period by 8.3e-18.
std::vector<double> narrow_seam_knots() {
  return {-0.5, 0.9999999999 - 1.0, 0.0, 1e-10, 0.5, 0.9999999999, 1.0, 1.0 + 1e-10, 1.5};
}

}  // namespace

TEST_CASE("periodic_knot_allowance: a defect no difference of rounded doubles shows") {
  // Oracle: the defect, the gaps and the end values in exact rational arithmetic.
  const auto rounds_to_no_defect = [](const std::vector<double>& t, std::size_t n, std::size_t p) {
    for (std::size_t i = 0; i + n < t.size(); ++i) {
      if ((t[i + n] - t[i]) - (t[n + p] - t[p]) != 0.0) {
        return false;
      }
    }
    return true;
  };
  SUBCASE("below half an ulp of the period, next to a seam interval of 1e-10") {
    const std::vector<double> knots = narrow_seam_knots();
    REQUIRE(rounds_to_no_defect(knots, 4, 2));
    REQUIRE(exact_defect(knots, 2) > 0);
    check_allowance(knots, 2);
  }
  SUBCASE("exactly periodic with a length no double holds: zero") {
    const double t = std::ldexp(1.0, -60);
    const double w = std::ldexp(1.0, -10);
    const std::vector<double> knots = {-w - t, -t, w - t, 1.0 - w, 1.0, 1.0 + w};
    REQUIRE(oracle::exact(1.0 + t) != 1 + oracle::exact(t));
    REQUIRE(exact_defect(knots, 1) == 0);
    check_allowance(knots, 1);
  }
  SUBCASE("two shifts either side of a midpoint, which round a whole ulp apart") {
    // `L = 1 + 2^-53 - 2^-70` rounds to 1 and the last shift `1 + 2^-53 + 2^-70` to `1 + 2^-52`.
    const double half = std::ldexp(1.0, -53);
    const double t = std::ldexp(1.0, -70);
    const double w = std::ldexp(1.0, -20);
    const std::vector<double> knots = {-w - (half - t), -(half - t), w - (half + t),
                                       1.0 - w,         1.0,         1.0 + w};
    REQUIRE((knots[5] - knots[2]) - (knots[4] - knots[1]) == 2.0 * half);
    REQUIRE(exact_defect(knots, 1) == oracle::exact(std::ldexp(1.0, -69)));
    check_allowance(knots, 1);
  }
  SUBCASE("over random cycles near and far from the origin") {
    // `values` draws multiples of 1/64: divided by 3 and scaled, the knots carry rounding.
    std::size_t hidden = 0;
    for (unsigned seed = 0; seed < 60; ++seed) {
      CAPTURE(seed);
      const int degree = 1 + static_cast<int>(seed % 4);
      const auto p = static_cast<std::size_t>(degree);
      const std::size_t n = p + 2;
      const std::vector<double> draws = values(n + 1, seed);
      const double start = (seed % 3 == 0) ? 0.0 : draws[n] * ((seed % 3 == 1) ? 1.0 : 1e4) / 3.0;
      const double length = 1.0 + std::abs(draws[0]) / 3.0;
      std::vector<double> cycle = {0.0, 1e-9 / 3.0};
      for (std::size_t i = 2; i < n; ++i) {
        cycle.push_back((static_cast<double>(i) + 0.5 * draws[i]) / static_cast<double>(n + 1) *
                        length);
      }
      std::vector<double> knots;
      for (std::size_t i = 0; i < n + 2 * p + 1; ++i) {
        const std::size_t shifted = i + n - p;  // one period up, so that it is not negative
        knots.push_back(start + cycle[shifted % n] +
                        (static_cast<double>(shifted / n) - 1.0) * length);
      }
      if (rounds_to_no_defect(knots, n, p) && exact_defect(knots, degree) > 0) {
        ++hidden;
      }
      check_allowance(knots, degree);
    }
    CHECK(hidden > 0);  // the sweep reaches the case it is for
  }
}

TEST_CASE("exact_difference, distance_bound: the bound holds where every rounded sum cancels") {
  // `x = 1 + 2^-53` and `y = 1 + 2^-53 + 2^-106` round to 1 and `1 + 2^-52`; the difference of
  // their errors rounds to `2^-52` exactly, so the rounded sum is 0 and only the `eps |r|` term
  // is left of the distance `2^-106`. Oracle: exact rational arithmetic.
  const double half = std::ldexp(1.0, -53);
  const double tiny = std::ldexp(1.0, -106);
  const auto check_exact = [](double a, double b, const bs::detail::ExactDifference& d) {
    CHECK(oracle::exact(d.value) + oracle::exact(d.error) == oracle::exact(a) - oracle::exact(b));
  };
  const bs::detail::ExactDifference x = bs::detail::exact_difference(1.0, -half);
  const bs::detail::ExactDifference y = bs::detail::exact_difference(1.0 + 2.0 * half, half - tiny);
  check_exact(1.0, -half, x);
  check_exact(1.0 + 2.0 * half, half - tiny, y);
  REQUIRE((x.value - y.value) + (x.error - y.error) == 0.0);
  CHECK(bs::detail::distance_bound(x, y) >= tiny);
  CHECK(bs::detail::distance_bound(y, x) >= tiny);
  CHECK(bs::detail::distance_bound(y, y) == 0.0);
}

TEST_CASE("to_periodic: a narrow-seam net opened by 1e-3 is refused with its knot allowance") {
  const std::vector<double> knots = narrow_seam_knots();
  const std::vector<double> net = {1.0, 0.0, 0.0, 0.0};
  const bs::BsplineSpace1D<double> space(sp(knots), 2, true, false);
  const double tol = space.tolerance();
  bs::KnotsAndCtrl<double> open = bs::to_open_1d<double>(
      sp(knots), 2, mdview<const double, 2>(net.data(), net.size(), 1), true, tol);
  const auto convert = [&] {
    return bs::to_periodic_1d<double>(sp(open.knots), 2, open.ctrl.template view<2>(), 1, tol,
                                      std::nullopt,
                                      bs::periodic_knot_allowance<double>(space, sp(net)));
  };
  CHECK_NOTHROW(static_cast<void>(convert()));
  open.ctrl.data()[open.ctrl.flat().size() - 1] += 1e-3;
  CHECK_THROWS_WITH_AS(static_cast<void>(convert()),
                       doctest::Contains("Function values do not match at the domain endpoints"),
                       pantr::value_error);
}

TEST_CASE("to_periodic: a seam open by 1e-6 max|ctrl| is refused with the knot allowance") {
  const std::vector<double> net = {-2.645487450979539,  -1.8692509416647929, 0.6080829130314829,
                                   1.4067418536557301,  0.81913899529762,    0.8817397837044753,
                                   0.02424519493729997, -0.6639941433448656, -0.1447436490984641,
                                   0.903088589276971,   -0.5947862241469354};
  const double length = 0.015914817195152864;
  const double magnitude = bs::control_point_magnitude<double>(sp(net));
  for (const double start : {0.0, 99999.98545362042}) {
    CAPTURE(start);
    const std::vector<double> knots =
        bs::uniform_periodic_knots<double>(11, 2, 1, start, start + length);
    const bs::BsplineSpace1D<double> space(sp(knots), 2, true);
    const double allowance = bs::periodic_knot_allowance<double>(space, sp(net));
    const double tol = space.tolerance();
    const bs::KnotsAndCtrl<double> open = bs::to_open_1d<double>(
        sp(knots), 2, mdview<const double, 2>(net.data(), net.size(), 1), true, tol);
    std::vector<double> cp(open.ctrl.flat().begin(), open.ctrl.flat().end());
    const auto convert = [&](const std::vector<double>& c) {
      return bs::to_periodic_1d<double>(sp(open.knots), 2,
                                        mdview<const double, 2>(c.data(), c.size(), 1), 2, tol,
                                        std::nullopt, allowance);
    };
    // The control: with the end control points equal the conversion at C^0 succeeds.
    cp.back() = cp.front();
    CHECK_NOTHROW(static_cast<void>(convert(cp)));
    // The ends differ by 1e-6 max|ctrl|: refused as not periodic, allowance and all.
    cp.back() = cp.front() + 1e-6 * magnitude;
    CHECK_THROWS_WITH_AS(static_cast<void>(convert(cp)),
                         doctest::Contains("The B-spline is not periodic"), pantr::value_error);
  }
}

TEST_CASE("to_periodic: the ghost knots of a vector with fewer entries than ghosts") {
  // A tile of one entry and three ghosts per side: the left loop takes three passes and keeps
  // them in the order they were made (a vector no space accepts; see build_periodic_knot_vector).
  const std::vector<double> open = clamped(3, {}, 1.0);
  const std::vector<double> kv = bs::build_periodic_knot_vector<double>(
      sp(open), 3, std::span<const double>(), std::span<const std::int64_t>(), 1);
  const std::vector<double> want{-1, -2, -3, 0, 1, 2, 3, 4};
  CHECK(kv == want);
  // The ordinary case: the tile covers the ghosts.
  const std::vector<double> open2 = clamped(2, {0.5}, 1.0);
  const std::vector<double> ip{0.5};
  const std::vector<std::int64_t> im{1};
  const std::vector<double> kv2 =
      bs::build_periodic_knot_vector<double>(sp(open2), 2, sp(ip), sp(im), 1);
  // n_ghost = 2 per side: the left ghosts are the tile shifted by -1, the right ones the interior
  // knot and the next tile's leading knot.
  const std::vector<double> want2{-1, -0.5, 0, 0.5, 1, 1.5, 2};
  CHECK(kv2 == want2);
}

TEST_CASE_TEMPLATE("insert_knots: a periodic direction stays periodic and keeps its curve", T,
                   double, float) {
  const std::vector<T> kt =
      bs::uniform_periodic_knots<T>(6, 2, 1, static_cast<T>(0), static_cast<T>(1));
  const std::vector<double> knots(kt.begin(), kt.end());
  const bs::BsplineSpace1D<T> ps(sp(kt), 2, true);
  const auto n_stored = static_cast<std::size_t>(ps.num_basis());
  const std::vector<double> flat = values(n_stored * 2, 17);
  const bs::Bspline<T> per = curve<T>(knots, 2, flat, true);
  const std::vector<T> add = cast_all<T>({0.125, 0.5});
  const bs::Bspline<T> refined =
      bs::insert_knots<T>(per, std::vector<std::span<const T>>{std::span<const T>(add)});
  const auto rs = refined.space().spaces()[0];
  REQUIRE(rs.periodic());
  CHECK(rs.num_basis() == ps.num_basis() + 2);
  const std::vector<double> rk(rs.knots().begin(), rs.knots().end());
  const std::vector<double> rcp(refined.control_points().begin(), refined.control_points().end());
  const ExactNet a = exact_net(knots, 2, flat, 2);
  const ExactNet b = exact_net(rk, 2, rcp, 2);
  const double tol = static_cast<double>(pantr::tolerance::get_conservative<T>());
  for (int j = 0; j <= 24; ++j) {
    const Rational x = oracle::exact(static_cast<double>(j) / 24.0 * 0.999);
    const auto va = exact_curve(a, x, n_stored);
    const auto vb = exact_curve(b, x, static_cast<std::size_t>(rs.num_basis()));
    for (std::size_t k = 0; k < 2; ++k) {
      Rational d = va[k] - vb[k];
      if (d < 0) {
        d = -d;
      }
      CHECK(static_cast<double>(d) <= tol);
    }
  }
}

TEST_CASE_TEMPLATE("insert_knots_space: the space insert_knots gives a spline over it", T, double,
                   float) {
  // Oracle: `insert_knots` on a spline over the space, whose space is the definition; and, near
  // the seam, the knots written out (the copy of a value `x` across the seam is `x` shifted by the
  // period, 6).
  const std::vector<T> kt =
      bs::uniform_periodic_knots<T>(6, 2, 1, static_cast<T>(0), static_cast<T>(6));
  const std::vector<double> knots(kt.begin(), kt.end());
  const bs::BsplineSpace1D<T> ps(sp(kt), 2, true);
  const auto n_stored = static_cast<std::size_t>(ps.num_basis());
  const bs::Bspline<T> per = curve<T>(knots, 2, values(n_stored, 5), true);
  for (const std::vector<double>& add_d :
       {std::vector<double>{2.5}, std::vector<double>{0.5}, std::vector<double>{5.5, 0.25},
        std::vector<double>{0.0}}) {
    CAPTURE(add_d.front());
    const std::vector<T> add = cast_all<T>(add_d);
    const bs::BsplineSpace1D<T> got = bs::insert_knots_space<T>(ps, std::span<const T>(add));
    const bs::Bspline<T> refined =
        bs::insert_knots<T>(per, std::vector<std::span<const T>>{std::span<const T>(add)});
    const auto want = refined.space().spaces()[0];
    REQUIRE(got.periodic());
    CHECK(got.degree() == want.degree());
    CHECK(got.tolerance() == want.tolerance());
    CHECK(std::vector<T>(got.knots().begin(), got.knots().end()) ==
          std::vector<T>(want.knots().begin(), want.knots().end()));
  }
  const std::vector<T> near_seam = cast_all<T>({0.5});
  const bs::BsplineSpace1D<T> seam = bs::insert_knots_space<T>(ps, std::span<const T>(near_seam));
  CHECK(std::vector<T>(seam.knots().begin(), seam.knots().end()) ==
        cast_all<T>({-2, -1, 0, 0.5, 1, 2, 3, 4, 5, 6, 6.5, 7}));
  CHECK(seam.num_basis() == ps.num_basis() + 1);

  // A non-periodic space takes the merged knot vector.
  const std::vector<T> open_kt = cast_all<T>({0, 0, 0, 1, 2, 2, 2});
  const bs::BsplineSpace1D<T> os(sp(open_kt), 2);
  const std::vector<T> one = cast_all<T>({0.5});
  const bs::BsplineSpace1D<T> oref = bs::insert_knots_space<T>(os, std::span<const T>(one));
  CHECK_FALSE(oref.periodic());
  CHECK(std::vector<T>(oref.knots().begin(), oref.knots().end()) ==
        cast_all<T>({0, 0, 0, 0.5, 1, 2, 2, 2}));
}

TEST_CASE_TEMPLATE("open_knot_vector: the knots to_open_1d gives", T, double, float) {
  // Oracle: `to_open_1d`, which builds the open knots by inserting the end copies and trimming,
  // where `open_knot_vector` pads the kept span directly. A C^0 periodic vector has two copies of
  // each end (`m_left = m_right = 2`), a C^1 one a single copy.
  for (const int continuity : {0, 1}) {
    CAPTURE(continuity);
    const std::vector<T> kt =
        bs::uniform_periodic_knots<T>(5, 2, continuity, static_cast<T>(0), static_cast<T>(5));
    const bs::BsplineSpace1D<T> ps(sp(kt), 2, true);
    const auto n = static_cast<std::size_t>(ps.num_basis());
    const std::vector<T> cp = cast_all<T>(values(n, 3));
    const double tol = ps.tolerance();
    const bs::KnotsAndCtrl<T> open =
        bs::to_open_1d<T>(sp(kt), 2, mdview<const T, 2>(cp.data(), n, 1), true, tol);
    const std::vector<T> got =
        bs::detail::open_knot_vector<T>(sp(kt), 2, bs::detail::open_ends<T>(sp(kt), 2, true, tol));
    CHECK(got == std::vector<T>(open.knots.begin(), open.knots.end()));
  }
}

TEST_CASE("insert_knots_space: refusals match insert_knots") {
  const std::vector<double> kt = bs::uniform_periodic_knots<double>(6, 2, 1, 0.0, 6.0);
  const bs::BsplineSpace1D<double> ps(sp(kt), 2, true);
  const bs::Bspline<double> per =
      curve<double>(kt, 2, values(static_cast<std::size_t>(ps.num_basis()), 5), true);
  for (const std::vector<double>& add : {std::vector<double>{0.0, 6.0}, std::vector<double>{7.0},
                                         std::vector<double>{3.0, 3.0, 3.0, 3.0}}) {
    CAPTURE(add.front());
    std::string want;
    try {
      static_cast<void>(bs::insert_knots<double>(
          per, std::vector<std::span<const double>>{std::span<const double>(add)}));
    } catch (const pantr::value_error& e) {
      want = e.what();
    }
    REQUIRE_FALSE(want.empty());
    CHECK_THROWS_WITH_AS(
        static_cast<void>(bs::insert_knots_space<double>(ps, std::span<const double>(add))),
        want.c_str(), pantr::value_error);
  }
}

TEST_CASE("insert_knots and elevate_degree: a periodic spline far from the origin is not refused") {
  // 11 intervals of the length below, whose knots are not dyadic: at an offset the stored knots
  // are periodic only up to the rounding of their coordinates, so the spline over them has two
  // end values that differ by far more than round-off, and the conversion back to periodic form
  // refused it as "not periodic". The net is the first of `default_rng(424242)`, refused at both.
  const double length = 0.015914817195152864;
  const std::vector<double> net = {-2.645487450979539,  -1.8692509416647929, 0.6080829130314829,
                                   1.4067418536557301,  0.81913899529762,    0.8817397837044753,
                                   0.02424519493729997, -0.6639941433448656, -0.1447436490984641,
                                   0.903088589276971,   -0.5947862241469354};
  const double tier = static_cast<double>(pantr::tolerance::get_conservative<double>());
  const double magnitude = 2.65;  // the largest entry of the net in modulus, rounded up
  for (const double start : {1e3, 99999.98545362042}) {
    CAPTURE(start);
    const std::vector<double> knots =
        bs::uniform_periodic_knots<double>(11, 2, 1, start, start + length);
    const bs::Bspline<double> per = curve<double>(knots, 2, net, true);
    const ExactNet input = exact_net(knots, 2, net, 1);
    // The exact end values of the input over its stored knots, and how far apart they are.
    const auto [lo, hi] = per.space().spaces()[0].domain();
    const Rational a = oracle::exact(lo);
    const Rational b = oracle::exact(hi);
    Rational defect = exact_curve(input, a, net.size())[0] - exact_curve(input, b, net.size())[0];
    if (defect < 0) {
      defect = -defect;
    }
    // Beyond the former budget, so this is the input's own property, not an arithmetic error.
    CHECK(static_cast<double>(defect) > tier * magnitude);
    // A result is exactly periodic, so it cannot agree with the input at both ends better than
    // the input's own defect: the bound is that defect plus the conservative tier.
    const double bound = static_cast<double>(defect) + tier * magnitude;

    const std::vector<double> mid = {0.5 * (lo + hi)};
    bs::Bspline<double> inserted = per;
    REQUIRE_NOTHROW(inserted = bs::insert_knots<double>(
                        per, std::vector<std::span<const double>>{std::span<const double>(mid)}));
    const std::vector<long long> inc{1};
    bs::Bspline<double> elevated = per;
    REQUIRE_NOTHROW(elevated = bs::elevate_degree<double>(per, std::span<const long long>(inc)));
    for (const bs::Bspline<double>& result : {inserted, elevated}) {
      const auto space = result.space().spaces()[0];
      REQUIRE(space.periodic());
      const std::vector<double> rk(space.knots().begin(), space.knots().end());
      const std::vector<double> rcp(result.control_points().begin(), result.control_points().end());
      const ExactNet got = exact_net(rk, space.degree(), rcp, 1);
      for (int j = 0; j <= 100; ++j) {
        const Rational x = a + (b - a) * Rational(j, 100);
        Rational d = exact_curve(input, x, net.size())[0] -
                     exact_curve(got, x, static_cast<std::size_t>(space.num_basis()))[0];
        if (d < 0) {
          d = -d;
        }
        CHECK(static_cast<double>(d) <= bound);
      }
    }
  }
}

TEST_CASE("subdivide: the knots, the counts and the refusals") {
  const std::vector<double> k = clamped(3, {0.5}, 1.0);
  const std::vector<double> cp = values((k.size() - 4) * 1, 2);
  const bs::Bspline<double> b = curve<double>(k, 3, cp);
  const bs::Bspline<double> sub = bs::subdivide<double>(b, std::vector<long long>{4});
  // Two intervals of 4 sub-spans at regularity degree - 1: 3 new knots in each.
  CHECK(sub.space().spaces()[0].num_basis() == b.space().spaces()[0].num_basis() + 6);
  const std::vector<double> kk =
      bs::compute_uniform_subdivision_knots<double>(sp(k), 3, 1e-12, 2, 1);
  REQUIRE(kk.size() == 4);  // 2 intervals, 1 value each, repeated degree - regularity = 2 times
  CHECK(kk[0] == 0.25);
  CHECK(kk[1] == 0.25);
  CHECK(kk[2] == 0.75);
  CHECK(kk[3] == 0.75);
  // Messages.
  CHECK_THROWS_WITH_AS((static_cast<void>(bs::subdivide<double>(b, std::vector<long long>{1}))),
                       "At least one direction must have n_subdivisions >= 2.", pantr::value_error);
  CHECK_THROWS_WITH_AS((static_cast<void>(bs::subdivide<double>(b, std::vector<long long>{0}))),
                       "n_subdivisions must be >= 1, got 0", pantr::value_error);
  CHECK_THROWS_WITH_AS((static_cast<void>(bs::subdivide<double>(b, std::vector<long long>{2, 2}))),
                       "n_subdivisions sequence length (2) must match dim (1).",
                       pantr::value_error);
  CHECK_THROWS_WITH_AS((static_cast<void>(bs::subdivide<double>(b, std::vector<long long>{2}, 3))),
                       "regularity must be in [-1, degree - 1] = [-1, 2] for direction 0, got 3",
                       pantr::value_error);
  CHECK_THROWS_WITH_AS(
      (static_cast<void>(bs::compute_uniform_subdivision_knots<double>(sp(k), 3, 1e-12, 1))),
      "n_subdivisions must be >= 2, got 1", pantr::value_error);
  // Regularity -1 repeats each knot degree + 1 times.
  const std::vector<double> kk1 =
      bs::compute_uniform_subdivision_knots<double>(sp(k), 3, 1e-12, 2, -1);
  CHECK(kk1.size() == 8);
}

TEST_CASE_TEMPLATE("restrict and split: the pieces carry the curve of the original", T, double,
                   float) {
  const std::vector<double> k = clamped(3, {0.25, 0.5, 0.75}, 1.0);
  const std::size_t n1 = k.size() - 4;
  const std::vector<double> flat = values(n1 * 2, 31);
  const bs::Bspline<T> b = curve<T>(k, 3, flat);
  const ExactNet orig = exact_net(k, 3, flat, 2);
  const double tol = 16.0 * 4.0 * unit_roundoff<T>();

  const auto check_piece = [&](const bs::Bspline<T>& piece, double lo, double hi) {
    const auto s = piece.space().spaces()[0];
    CHECK(static_cast<double>(s.domain().first) == lo);
    CHECK(static_cast<double>(s.domain().second) == hi);
    CHECK(s.has_open_knots());
    const std::vector<double> pk(s.knots().begin(), s.knots().end());
    const std::vector<double> pc(piece.control_points().begin(), piece.control_points().end());
    const ExactNet net = exact_net(pk, 3, pc, 2);
    for (int j = 0; j <= 12; ++j) {
      const Rational x = oracle::exact(lo + (hi - lo) * static_cast<double>(j) / 12.0 * 0.99);
      const auto va = exact_curve(orig, x);
      const auto vb = exact_curve(net, x);
      for (std::size_t c = 0; c < 2; ++c) {
        Rational d = va[c] - vb[c];
        if (d < 0) {
          d = -d;
        }
        CHECK(static_cast<double>(d) <= tol);
      }
    }
  };

  const bs::Bspline<T> mid =
      bs::restrict<T>(b, std::vector<std::optional<bs::Bounds>>{bs::Bounds{0.125, 0.625}});
  check_piece(mid, 0.125, 0.625);
  const bs::Bspline<T> left_only =
      bs::restrict<T>(b, std::vector<std::optional<bs::Bounds>>{bs::Bounds{0.0, 0.5}});
  check_piece(left_only, 0.0, 0.5);

  const auto [l, r] = bs::split<T>(b, 0, 0.375);
  check_piece(l, 0.0, 0.375);
  check_piece(r, 0.375, 1.0);
  // Splitting at an existing knot inserts nothing more than needed.
  const auto [l2, r2] = bs::split<T>(b, 0, 0.5);
  check_piece(l2, 0.0, 0.5);
  check_piece(r2, 0.5, 1.0);
}

TEST_CASE("restrict and split: refusals and their messages") {
  const std::vector<double> k = clamped(2, {0.5}, 1.0);
  const bs::Bspline<double> b = curve<double>(k, 2, values(4, 1));
  const auto one = [&](double lo, double hi) {
    return bs::restrict<double>(b, std::vector<std::optional<bs::Bounds>>{bs::Bounds{lo, hi}});
  };
  CHECK_THROWS_WITH_AS(static_cast<void>(one(0.5, 0.5)),
                       "Lower bound (0.5) must be strictly less than upper bound (0.5).",
                       pantr::value_error);
  CHECK_THROWS_WITH_AS(static_cast<void>(one(-0.5, 0.5)),
                       "Lower bound (-0.5) is below the domain start (0.0).", pantr::value_error);
  CHECK_THROWS_WITH_AS(static_cast<void>(one(0.5, 1.5)),
                       "Upper bound (1.5) is above the domain end (1.0).", pantr::value_error);
  CHECK_THROWS_WITH_AS(static_cast<void>(one(0.0, 1.0)),
                       "Bounds match the full domain and both its ends are already open (a "
                       "periodic direction is converted to open form first), so there is "
                       "nothing to restrict.",
                       pantr::value_error);
  CHECK_THROWS_WITH_AS((static_cast<void>(bs::restrict<double>(
                           b, std::vector<std::optional<bs::Bounds>>{std::nullopt}))),
                       "At least one direction must have non-None bounds that restrict the domain.",
                       pantr::value_error);
  CHECK_THROWS_WITH_AS(
      (static_cast<void>(bs::restrict<double>(b, std::vector<std::optional<bs::Bounds>>{}))),
      "bounds sequence length (0) must match dim (1).", pantr::value_error);
  CHECK_THROWS_WITH_AS(static_cast<void>(bs::split<double>(b, 1, 0.5)),
                       "direction must be in [0, 1), got 1.", pantr::value_error);
  CHECK_THROWS_WITH_AS(static_cast<void>(bs::split<double>(b, -1, 0.5)),
                       "direction must be in [0, 1), got -1.", pantr::value_error);
  CHECK_THROWS_WITH_AS(static_cast<void>(bs::split<double>(b, 0, 1.0)),
                       "value must be strictly inside the domain (0.0, 1.0), got 1.0.",
                       pantr::value_error);
  CHECK_THROWS_WITH_AS(static_cast<void>(bs::split<double>(b, 0, 0.0)),
                       "value must be strictly inside the domain (0.0, 1.0), got 0.0.",
                       pantr::value_error);
}

TEST_CASE("knot kernels refuse a degree the knot vector cannot hold, before indexing it") {
  // Six knots, exactly sized: an index past them is a heap overread that AddressSanitizer reports.
  // Degree 9 needs 20 knots, degree -1 has no meaning; both used to index `knots[degree]` and
  // `knots[size - degree - 1]` unchecked.
  const std::vector<double> k{0.0, 0.0, 0.0, 1.0, 1.0, 1.0};
  const std::vector<double> add{0.5};
  const std::vector<double> cp = values(3, 8);
  const mdview<const double, 2> ctrl(cp.data(), 3, 1);
  const std::string too_few = "knots must have at least 2*degree+2 elements";
  const std::string negative = "degree must be non-negative";
  const bs::Bounds bounds{0.25, 0.75};

  const auto refused = [&](auto&& call, const std::string& message) {
    CHECK_THROWS_WITH_AS(static_cast<void>(call()), message.c_str(), pantr::value_error);
  };
  for (const int degree : {9, 3}) {
    // Three is the first degree for which six knots are too few (2 * 3 + 2 = 8).
    refused([&] { return bs::compute_inserted_knot_vector<double>(sp(k), degree, sp(add), 1e-12); },
            too_few);
    refused([&] { return bs::validate_restrict_bounds<double>(sp(k), degree, 1e-12, bounds); },
            too_few);
    refused(
        [&] { return bs::compute_boundary_knots_to_insert<double>(sp(k), degree, 1e-12, bounds); },
        too_few);
  }
  refused([&] { return bs::compute_inserted_knot_vector<double>(sp(k), -1, sp(add), 1e-12); },
          negative);
  refused([&] { return bs::validate_restrict_bounds<double>(sp(k), -1, 1e-12, bounds); }, negative);
  refused([&] { return bs::compute_boundary_knots_to_insert<double>(sp(k), -1, 1e-12, bounds); },
          negative);
  // Exactly 2 * degree + 2 knots is accepted: degree 2 on six knots.
  CHECK_NOTHROW(
      static_cast<void>(bs::compute_inserted_knot_vector<double>(sp(k), 2, sp(add), 1e-12)));
  CHECK_NOTHROW(static_cast<void>(bs::validate_restrict_bounds<double>(sp(k), 2, 1e-12, bounds)));

  // The raw conversions and the subdivision knots indexed before they checked: `to_open_1d` read
  // `knots[SIZE_MAX]` at degree -1, the subdivision dereferenced an empty vector, and
  // `to_periodic_1d` built Oslo matrices of no space on 13 knots at degree 7.
  const std::vector<double> five{0.0, 1.0, 2.0, 3.0, 4.0};
  const std::vector<double> cp7 = values(7, 1);
  const mdview<const double, 2> ctrl7(cp7.data(), 7, 1);
  refused([&] { return bs::to_open_1d<double>(sp(five), -1, ctrl7, true, 1e-12); }, negative);
  refused([&] { return bs::to_open_1d<double>(sp(k), 9, ctrl, true, 1e-12); }, too_few);
  refused([&] { return bs::to_open_1d<double>(sp(k), 9, ctrl, false, 1e-12); }, too_few);
  const std::vector<double> none;
  refused([&] { return bs::compute_uniform_subdivision_knots<double>(sp(none), 2, 1e-12, 2); },
          too_few);
  refused([&] { return bs::compute_uniform_subdivision_knots<double>(sp(k), -1, 1e-12, 2); },
          negative);
  const std::vector<double> thirteen{0.0, 1.0, 2.0, 3.0,  4.0,  5.0, 6.0,
                                     7.0, 8.0, 9.0, 10.0, 11.0, 12.0};
  const std::vector<double> cp5 = values(5, 1);
  const mdview<const double, 2> ctrl5(cp5.data(), 5, 1);
  refused([&] { return bs::to_periodic_1d<double>(sp(thirteen), 7, ctrl5, 1, 1e-12); }, too_few);
  refused([&] { return bs::to_periodic_1d<double>(sp(thirteen), -1, ctrl5, 1, 1e-12); }, negative);

  // The whole-direction entry points, which check the control net first.
  for (const int degree : {9, -1}) {
    const std::string& message = degree < 0 ? negative : too_few;
    // A net that matches no knot vector at that degree is refused as a mismatch (degree 9), and a
    // negative degree is refused outright, in either case before the bounds or the value are read.
    CHECK_THROWS_AS(static_cast<void>(bs::restrict_1d<double>(sp(k), degree, ctrl, false, 1e-12,
                                                              bs::Bounds{0.75, 0.25})),
                    pantr::value_error);
    CHECK_THROWS_AS(static_cast<void>(bs::split_1d<double>(sp(k), degree, ctrl, false, 1e-12, 0.5)),
                    pantr::value_error);
    // A periodic direction skips the net check, so the knot vector's own size is what refuses.
    refused(
        [&] {
          return bs::restrict_1d<double>(sp(k), degree, ctrl, true, 1e-12, bs::Bounds{0.25, 0.5});
        },
        message);
  }
  // The net is checked before the bounds: a mismatched net and bounds out of order report the net.
  const std::vector<double> few(2, 0.0);
  CHECK_THROWS_WITH_AS((static_cast<void>(bs::restrict_1d<double>(
                           sp(k), 2, mdview<const double, 2>(few.data(), 2, 1), false, 1e-12,
                           bs::Bounds{0.75, 0.25}))),
                       "restrict: 2 control-point rows do not match 6 knots at degree 2.",
                       pantr::value_error);
  // The Oslo kernels' sizes.
  CHECK_THROWS_WITH_AS((bs::detail::check_oslo_sizes(-1, 6, 6)), "degree must be non-negative",
                       pantr::value_error);
  CHECK_THROWS_WITH_AS((bs::detail::check_oslo_sizes(2, 3, 6)),
                       "Both knot vectors need at least degree + 2 = 4 knots, got 3 and 6.",
                       pantr::value_error);
  CHECK_NOTHROW(bs::detail::check_oslo_sizes(2, 4, 4));
}

TEST_CASE("restrict and split: a two-direction B-spline keeps its other direction") {
  const std::vector<double> k = clamped(2, {0.5}, 1.0);
  std::vector<bs::BsplineSpace1D<double>> spaces;
  spaces.push_back(space_1d<double>(k, 2));
  spaces.push_back(space_1d<double>(clamped(1, {0.25, 0.75}, 1.0), 1));
  const bs::BsplineSpace<double> space(spaces);
  const std::vector<double> cp = values(4 * 4 * 3, 5);
  const bs::Bspline<double> b(space, sp(cp), false);
  const auto [l, r] = bs::split<double>(b, 1, 0.5);
  CHECK(l.space().spaces()[0].num_basis() == 4);
  CHECK(r.space().spaces()[0].num_basis() == 4);
  CHECK(l.space().spaces()[1].domain().second == 0.5);
  CHECK(r.space().spaces()[1].domain().first == 0.5);
  CHECK(l.shape()[2] == 3);
  const bs::Bspline<double> x = bs::restrict<double>(
      b, std::vector<std::optional<bs::Bounds>>{std::nullopt, bs::Bounds{0.25, 0.75}});
  CHECK(x.space().spaces()[0].num_basis() == 4);
  CHECK(x.space().spaces()[1].domain().first == 0.25);
}

TEST_CASE_TEMPLATE("blossom: the diagonal is the curve, symmetric and multi-affine", T, double,
                   float) {
  // Oracle: the defining properties of the blossom. The curve is the exact Cox-de Boor sum; the
  // diagonal agrees with it to the rounding of the recurrence, 8 (p + 1) u max|P|.
  for (const int p : {1, 2, 3, 4}) {
    const std::vector<double> kd = clamped(p, {0.25, 0.5, 0.75}, 1.0);
    const std::size_t n1 = kd.size() - static_cast<std::size_t>(p) - 1;
    const std::vector<double> flat = values(n1 * 2, 40 + static_cast<unsigned>(p));
    const std::vector<T> kt = cast_all<T>(kd);
    const std::vector<T> cp = cast_all<T>(flat);
    const mdview<const T, 2> ctrl(cp.data(), n1, 2);
    const double tol_k = bs::knot_tolerance<T>(sp(kt));
    const double tol = 8.0 * (static_cast<double>(p) + 1.0) * unit_roundoff<T>();
    const ExactNet net = exact_net(kd, p, flat, 2);
    for (const double t : {0.0, 0.125, 0.3125, 0.5, 0.875, 1.0}) {
      const std::vector<T> diag(static_cast<std::size_t>(p), static_cast<T>(t));
      const std::vector<T> got = bs::blossom<T>(sp(kt), p, ctrl, sp(diag), tol_k);
      const auto want = exact_curve(net, oracle::exact(t));
      for (std::size_t c = 0; c < 2; ++c) {
        Rational d = oracle::exact(static_cast<double>(got[c])) - want[c];
        if (d < 0) {
          d = -d;
        }
        CHECK(static_cast<double>(d) <= tol);
      }
    }
    // Symmetry: reversing the arguments.
    std::vector<T> args = cast_all<T>({0.125, 0.375, 0.5, 0.625});
    args.resize(static_cast<std::size_t>(p));
    std::vector<T> rev(args.rbegin(), args.rend());
    const std::vector<T> f = bs::blossom<T>(sp(kt), p, ctrl, sp(args), tol_k);
    const std::vector<T> g = bs::blossom<T>(sp(kt), p, ctrl, sp(rev), tol_k);
    for (std::size_t c = 0; c < 2; ++c) {
      CHECK(std::abs(static_cast<double>(f[c]) - static_cast<double>(g[c])) <= tol);
    }
    // Multi-affinity in the first argument: f[(1 - s) a + s b, rest] = (1 - s) f[a, rest] + s f[b,
    // rest] for s = 1/2 inside one knot span.
    std::vector<T> aa = args;
    std::vector<T> bb = args;
    std::vector<T> mm = args;
    aa[0] = static_cast<T>(0.0625);
    bb[0] = static_cast<T>(0.1875);
    mm[0] = static_cast<T>(0.125);
    const std::vector<T> fa = bs::blossom<T>(sp(kt), p, ctrl, sp(aa), tol_k);
    const std::vector<T> fb = bs::blossom<T>(sp(kt), p, ctrl, sp(bb), tol_k);
    const std::vector<T> fm = bs::blossom<T>(sp(kt), p, ctrl, sp(mm), tol_k);
    for (std::size_t c = 0; c < 2; ++c) {
      const double mid = 0.5 * (static_cast<double>(fa[c]) + static_cast<double>(fb[c]));
      CHECK(std::abs(static_cast<double>(fm[c]) - mid) <= tol);
    }
  }
}

TEST_CASE("blossom: refusals, degree zero and the span search") {
  const std::vector<double> k = clamped(2, {0.5}, 1.0);
  const std::vector<double> cp = values(4, 6);
  const mdview<const double, 2> ctrl(cp.data(), 4, 1);
  const std::vector<double> one{0.5};
  const std::vector<double> one2{0.5, 0.5};
  CHECK_THROWS_WITH_AS((static_cast<void>(bs::blossom<double>(sp(k), 2, ctrl, sp(one), 1e-12))),
                       "u_values must have length degree=2, got 1.", pantr::value_error);
  const std::vector<double> out{0.5, 1.5};
  CHECK_THROWS_WITH_AS((static_cast<void>(bs::blossom<double>(sp(k), 2, ctrl, sp(out), 1e-12))),
                       "u_values entry 1.5 is outside domain [0.0, 1.0] (tol=1e-12).",
                       pantr::value_error);
  // Degree zero: the last control point, whatever the (empty) arguments.
  const std::vector<double> k0 = clamped(0, {0.5}, 1.0);
  const std::vector<double> cp0 = values(2, 6);
  const std::vector<double> r0 = bs::blossom<double>(
      sp(k0), 0, mdview<const double, 2>(cp0.data(), 2, 1), std::span<const double>(), 1e-12);
  REQUIRE(r0.size() == 1);
  CHECK(r0[0] == cp0[1]);
  // Fewer knots than a space has: refused, not read past.
  const std::vector<double> short_knots{0.0, 0.0, 1.0, 1.0};
  CHECK_THROWS_WITH_AS(
      (static_cast<void>(bs::blossom<double>(
          sp(short_knots), 2, mdview<const double, 2>(cp.data(), 1, 1), sp(one2), 1e-12))),
      "knots must have at least 2*degree+2 elements", pantr::value_error);
  // A non-clamped vector and a value inside the tolerance below its domain start: the first span,
  // not a window that reaches before the first control point.
  const std::vector<double> kn_open{0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
  const std::vector<double> cp_open{1.0, 2.0, 3.0, 4.0};
  const std::vector<double> edge{2.0 - 1e-13, 2.0 - 1e-13};
  const std::vector<double> inside{2.0, 2.0};
  const std::vector<double> got_edge = bs::blossom<double>(
      sp(kn_open), 2, mdview<const double, 2>(cp_open.data(), 4, 1), sp(edge), 1e-9);
  const std::vector<double> got_in = bs::blossom<double>(
      sp(kn_open), 2, mdview<const double, 2>(cp_open.data(), 4, 1), sp(inside), 1e-9);
  // The two values are the curve at parameters 1e-13 apart, so they differ by at most that shift
  // times the largest slope, plus rounding. Slope: the derivative of a degree-p B-spline is
  // p (P_i - P_{i-1}) / (t_{i+p} - t_i) on its pieces; here p = 2, consecutive points differ by 1
  // and the knots are 1 apart, so it is at most 2 * 1 / 2 = 1. Rounding: the recurrence forms two
  // levels of convex combinations of points of magnitude at most 4, taken as 8 * 4 units of
  // roundoff.
  constexpr double shift = 1e-13;
  constexpr double max_slope = 1.0;
  CHECK(std::abs(got_edge[0] - got_in[0]) <=
        max_slope * shift + 8.0 * 4.0 * unit_roundoff<double>());
  // The span of the largest value: the last knot not above it, the rightmost span past the end.
  const std::vector<double> kn{0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0};
  CHECK(bs::detail::blossom_span<double>(sp(kn), 0.25, 3) == 2);
  CHECK(bs::detail::blossom_span<double>(sp(kn), 0.5, 3) == 3);
  CHECK(bs::detail::blossom_span<double>(sp(kn), 1.0, 3) == 3);
  CHECK(bs::detail::blossom_span<double>(sp(kn), std::numeric_limits<double>::quiet_NaN(), 3) == 3);
  // Below the first knot: the span of the first knot itself, the one 0.0 gets (the regression
  // cases below).
}

// ---- below a clamped start (regression) -------------------------------------------------------

TEST_CASE("inherited: blossom span below a clamped start") {
  // The first span of a clamped vector holds the parameters below its start (the blossom of a
  // value within the tolerance below the domain start must be that of the start), which is the
  // span `degree`, here 2. The search used to return the last span.
  const std::vector<double> kn{0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0};
  CHECK(bs::detail::blossom_span<double>(sp(kn), -8.9e-16, 3) == 2);
}

TEST_CASE("inherited: blossom value below a clamped start") {
  // Control points 1..4 of a clamped quadratic: a parameter 4 eps below the start (accepted with a
  // tolerance of 8 eps) must give the value at the start, 1, up to the shift times the slope plus
  // rounding. Slope at most p * max|dP| / min span = 2 * 1 / 0.5 = 4; rounding 8 * 4 units of
  // roundoff for points of magnitude at most 4. The last span's polynomial, which the search used
  // to pick, gives 2.
  const std::vector<double> kn{0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0};
  const std::vector<double> cp{1.0, 2.0, 3.0, 4.0};
  const double eps = std::numeric_limits<double>::epsilon();
  const double u = -8.9e-16;
  const std::vector<double> at_start = {0.0, 0.0};
  const std::vector<double> below = {u, u};
  const mdview<const double, 2> ctrl(cp.data(), 4, 1);
  const std::vector<double> want = bs::blossom<double>(sp(kn), 2, ctrl, sp(at_start), 8.0 * eps);
  const std::vector<double> got = bs::blossom<double>(sp(kn), 2, ctrl, sp(below), 8.0 * eps);
  CHECK(want[0] == 1.0);
  CHECK(std::abs(got[0] - want[0]) <= 4.0 * std::abs(u) + 8.0 * 4.0 * unit_roundoff<double>());
}

TEST_CASE("blossom: a parameter at an end beside an empty span takes the last non-empty span") {
  // Regression. Knots [0, 0, 0, 1, 2, 2, 2, 3, 3] at degree 2: the domain ends at 2, and the last
  // span the search reached there, n = 5, is the empty [2, 2). The blossom now starts from the
  // last non-empty span [1, 2), index 3. Oracle (de Boor on that span by hand, control points
  // P_i = i + 1): f[1.5, 2] takes alpha 0.5 and 0.75 at level 1 (u = 1.5) and 1 at level 2
  // (u = 2), so it is (P2 + P3) / 2 = 3.5; f[2, 2] = P3 = 4, the end value. Rounding: two levels
  // of convex combinations of values at most 6, taken as 8 * 6 units of roundoff.
  const std::vector<double> kn{0.0, 0.0, 0.0, 1.0, 2.0, 2.0, 2.0, 3.0, 3.0};
  CHECK(bs::detail::blossom_span<double>(sp(kn), 2.0, 5) == 3);
  CHECK(bs::detail::blossom_span<double>(sp(kn), 1.5, 5) == 3);
  const std::vector<double> cp{1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
  const mdview<const double, 2> ctrl(cp.data(), 6, 1);
  const double tol = 8.0 * std::numeric_limits<double>::epsilon();
  const double r = 8.0 * 6.0 * unit_roundoff<double>();
  const std::vector<double> mixed = {1.5, 2.0};
  const std::vector<double> end = {2.0, 2.0};
  CHECK(std::abs(bs::blossom<double>(sp(kn), 2, ctrl, sp(mixed), tol)[0] - 3.5) <= r);
  CHECK(std::abs(bs::blossom<double>(sp(kn), 2, ctrl, sp(end), tol)[0] - 4.0) <= r);
}

TEST_CASE_TEMPLATE("blossom: a parameter in the band below a start beside an empty span", T, double,
                   float) {
  // Regression. Knots [-1, 0 x (p + 1), 1 x (p + 1)]: the domain is [0, 1], span p = [0, 0) is
  // empty and the first non-empty span is p + 1. Started from span p, the weights that carry to
  // the result had zero denominators and the blossom returned P_0. Oracle: control points
  // P_i = i + 1; on [0, 1) the spline is the Bezier piece of P_1 .. P_{p + 1} = 2 .. p + 2,
  // equally spaced, so by linear precision it is the polynomial 2 + p t, whose polar form is
  // 2 + (u_1 + ... + u_p). `got - 2` is exact (Sterbenz) and the sum of the arguments carries
  // rounding far below the bound. Rounding: p levels of convex combinations of values at most
  // p + 2, 8 p (p + 2) units of roundoff, the bound TestBlossomAgainstThePolarForm
  // asserts in tests/test_bspline_blossom.py.
  for (std::int32_t p = 1; p <= 3; ++p) {
    const auto pz = static_cast<std::size_t>(p);
    std::vector<T> kn(1, T{-1});
    kn.insert(kn.end(), pz + 1, T{0});
    kn.insert(kn.end(), pz + 1, T{1});
    std::vector<T> cp(pz + 2);
    for (std::size_t i = 0; i < cp.size(); ++i) {
      cp[i] = static_cast<T>(i + 1);
    }
    const mdview<const T, 2> ctrl(cp.data(), pz + 2, 1);
    const double band = 8.0 * static_cast<double>(std::numeric_limits<T>::epsilon());
    const double bound =
        8.0 * static_cast<double>(p) * static_cast<double>(p + 2) * unit_roundoff<T>();
    for (const double u : {-1e-17, -0.5 * band, -band}) {
      const std::vector<T> args(pz, static_cast<T>(u));
      const std::vector<T> got = bs::blossom<T>(sp(kn), p, ctrl, sp(args), band);
      double sum = 0.0;
      for (const T a : args) {
        sum += static_cast<double>(a);
      }
      CAPTURE(p);
      CAPTURE(u);
      CHECK(std::abs((static_cast<double>(got[0]) - 2.0) - sum) <= bound);
    }
    // A wider band, chosen by the caller: distinct arguments whose sum is far above the bound, so
    // the check sees the slope of the piece and not only which span the recurrence started from.
    std::vector<T> wide(pz);
    double wide_sum = 0.0;
    for (std::size_t i = 0; i < pz; ++i) {
      wide[i] = static_cast<T>(-0.0625 * static_cast<double>(i + 1));
      wide_sum += static_cast<double>(wide[i]);
    }
    const std::vector<T> got_wide = bs::blossom<T>(sp(kn), p, ctrl, sp(wide), 0.25);
    CAPTURE(p);
    CHECK(std::abs((static_cast<double>(got_wide[0]) - 2.0) - wide_sum) <= bound);
    // Outside the band, which only the unvalidated recurrence reaches, the span stays `degree`
    // and the value P_0 = 1 as before (the polar form there is 2 - p / 4).
    const std::vector<T> outside(pz, T{-0.25});
    const std::vector<T> kept = bs::detail::blossom_core<T>(sp(kn), p, ctrl, sp(outside));
    CAPTURE(p);
    CHECK(std::abs(static_cast<double>(kept[0]) - 1.0) <= bound);
  }
}

TEST_CASE("blossom: refuses unsorted knots and a NaN, infinite or negative tol") {
  // The inputs of issue #94's reproduction. Unsorted knots used to return a plausible value (0.75
  // here, the sorted vector giving 1) and a NaN tol disabled the domain test, extrapolating 7 to
  // 14.
  const std::vector<double> cp{0.0, 1.0, 2.0};
  const mdview<const double, 2> ctrl(cp.data(), 3, 1);
  const std::vector<double> sorted_knots{0.0, 0.0, 0.0, 1.0, 1.0, 1.0};
  const std::vector<double> unsorted_knots{0.0, 5.0, 0.0, 1.0, 1.0, 1.0};
  const std::vector<double> half{0.5, 0.5};
  const std::vector<double> beyond_end{7.0, 7.0};
  const double nan = std::numeric_limits<double>::quiet_NaN();
  CHECK(bs::blossom<double>(sp(sorted_knots), 2, ctrl, sp(half), 1e-12)[0] == 1.0);
  CHECK_THROWS_WITH_AS(
      (static_cast<void>(bs::blossom<double>(sp(unsorted_knots), 2, ctrl, sp(half), 1e-12))),
      "knots must be non-decreasing", pantr::value_error);
  CHECK_THROWS_WITH_AS(
      (static_cast<void>(bs::blossom<double>(sp(sorted_knots), 2, ctrl, sp(beyond_end), nan))),
      "tol must be finite and non-negative, got nan", pantr::value_error);
  CHECK_THROWS_WITH_AS(
      (static_cast<void>(bs::blossom<double>(sp(sorted_knots), 2, ctrl, sp(half), -1e-12))),
      "tol must be finite and non-negative, got -1e-12", pantr::value_error);
  // An infinite tol switches the domain test off as a NaN one does: `v > b + inf` is never true.
  const double inf = std::numeric_limits<double>::infinity();
  CHECK_THROWS_WITH_AS(
      (static_cast<void>(bs::blossom<double>(sp(sorted_knots), 2, ctrl, sp(beyond_end), inf))),
      "tol must be finite and non-negative, got inf", pantr::value_error);
  // A NaN knot is no more ordered than a decreasing one.
  const std::vector<double> nan_knots{0.0, 0.0, nan, 1.0, 1.0, 1.0};
  CHECK_THROWS_WITH_AS(
      (static_cast<void>(bs::blossom<double>(sp(nan_knots), 2, ctrl, sp(half), 1e-12))),
      "knots must be non-decreasing", pantr::value_error);
  // Degree zero returns the last control point whatever the knots, and still takes the same
  // preconditions.
  const std::vector<double> unsorted0{1.0, 0.0, 1.0};
  const mdview<const double, 2> ctrl0(cp.data(), 2, 1);
  CHECK_THROWS_WITH_AS((static_cast<void>(bs::blossom<double>(sp(unsorted0), 0, ctrl0,
                                                              std::span<const double>(), 1e-12))),
                       "knots must be non-decreasing", pantr::value_error);
}

TEST_CASE("blossom: a parameter below the start by more than the tolerance is refused") {
  // The C++ twin of test_outside_the_band_is_still_refused: knots [-1, 0 x (p + 1), 1 x (p + 1)],
  // domain [0, 1], every argument 2 band below the start.
  for (std::int32_t p = 1; p <= 3; ++p) {
    const auto pz = static_cast<std::size_t>(p);
    std::vector<double> kn(1, -1.0);
    kn.insert(kn.end(), pz + 1, 0.0);
    kn.insert(kn.end(), pz + 1, 1.0);
    std::vector<double> cp(pz + 2);
    for (std::size_t i = 0; i < cp.size(); ++i) {
      cp[i] = static_cast<double>(i + 1);
    }
    const mdview<const double, 2> ctrl(cp.data(), pz + 2, 1);
    const double band = 8.0 * std::numeric_limits<double>::epsilon();
    const std::vector<double> args(pz, -2.0 * band);
    CAPTURE(p);
    CHECK_THROWS_WITH_AS((static_cast<void>(bs::blossom<double>(sp(kn), p, ctrl, sp(args), band))),
                         doctest::Contains("is outside domain [0.0, 1.0]"), pantr::value_error);
  }
}

namespace {

/// The polar form of a scalar Bezier piece on [0, 1] at `args`, in exact rationals: de Casteljau
/// with one argument per level, `b_i <- (1 - u) b_i + u b_{i+1}`. It is the blossom of the Bezier
/// form, not the de Boor recurrence over the B-spline's knots.
Rational bezier_polar_form(std::vector<Rational> b, const std::vector<Rational>& args) {
  for (const Rational& u : args) {
    for (std::size_t i = 0; i + 1 < b.size(); ++i) {
      b[i] = (1 - u) * b[i] + u * b[i + 1];
    }
    b.pop_back();
  }
  return b.front();
}

/// Knots `[-1, 0 x (p + 1), 0.5, 1 x (p + 1)]` (domain `[0, 1]`, span `p` empty) with the first
/// `p + 3` of the control points 3, 1, 4, 1, 5, 9, and the Bezier points of its two pieces, by
/// exact Boehm insertion of 0.5 until it has multiplicity `p + 1`.
struct InteriorKnotFixture {
  std::vector<double> knots;
  std::vector<double> ctrl;
  std::vector<Rational> first_piece;   // The Bezier points on [0, 0.5].
  std::vector<Rational> second_piece;  // The Bezier points on [0.5, 1].
};

InteriorKnotFixture interior_knot_fixture(int p) {
  const auto pz = static_cast<std::size_t>(p);
  InteriorKnotFixture f;
  f.knots.push_back(-1.0);
  f.knots.insert(f.knots.end(), pz + 1, 0.0);
  f.knots.push_back(0.5);
  f.knots.insert(f.knots.end(), pz + 1, 1.0);
  f.ctrl = {3.0, 1.0, 4.0, 1.0, 5.0, 9.0};
  f.ctrl.resize(pz + 3);
  const ExactNet refined =
      boehm_insert_all(exact_net(f.knots, p, f.ctrl, 1), std::vector<double>(pz, 0.5));
  // Row 0's function lives on [-1, 0], rows 1 .. p + 1 are the Bezier points on [0, 0.5] and rows
  // p + 2 .. 2 p + 2 those on [0.5, 1].
  REQUIRE(refined.P.size() == 2 * pz + 3);
  for (std::size_t i = 1; i <= pz + 1; ++i) {
    f.first_piece.push_back(refined.P[i][0]);
  }
  for (std::size_t i = pz + 2; i <= 2 * pz + 2; ++i) {
    f.second_piece.push_back(refined.P[i][0]);
  }
  return f;
}

}  // namespace

TEST_CASE_TEMPLATE("blossom: with an interior knot the first non-empty span below a start is used",
                   T, double, float) {
  // The C++ twin of test_with_an_interior_knot_the_first_non_empty_span_is_used. Starting from the
  // last span, the end of the curve, gives a value of order 1 off, which the fixture without the
  // interior knot cannot see. Oracle: the Bezier points of the piece on [0, 0.5], by exact Boehm
  // insertion of 0.5, and their polar form at 2 u, all in exact rationals. Tolerance: every
  // argument is in the band or inside that piece, so the weights stay in [0, 1] up to the band and
  // the bound is the convex-combination one the other blossom tests use: p levels, each within 6
  // units of roundoff of the exact level, so 8 p u max|P| with u the unit roundoff of T.
  for (int p = 1; p <= 3; ++p) {
    const auto pz = static_cast<std::size_t>(p);
    const InteriorKnotFixture f = interior_knot_fixture(p);
    const std::vector<T> kn = cast_all<T>(f.knots);
    const std::vector<T> cp = cast_all<T>(f.ctrl);
    const mdview<const T, 2> ctrl(cp.data(), pz + 3, 1);
    const double band = 8.0 * static_cast<double>(std::numeric_limits<T>::epsilon());
    double max_point = 0.0;
    for (const double c : f.ctrl) {
      max_point = (std::max)(max_point, std::abs(c));
    }
    const double bound = 8.0 * static_cast<double>(p) * unit_roundoff<T>() * max_point;
    std::vector<std::vector<double>> cases;
    for (const double u : {-1e-17, -band}) {
      cases.emplace_back(pz, u);
    }
    std::vector<double> spread;
    for (std::size_t i = 0; i < pz; ++i) {
      spread.push_back(-band * static_cast<double>(i + 1) / static_cast<double>(p));
    }
    cases.push_back(spread);
    // Mixed: the smallest arguments below the start, the largest inside the first piece.
    std::vector<double> mixed(pz - 1, -band);
    mixed.push_back(0.25);
    cases.push_back(mixed);
    for (const std::vector<double>& c : cases) {
      const std::vector<T> args = cast_all<T>(c);
      std::vector<Rational> local;
      for (const T a : args) {
        local.push_back(2 * oracle::exact(static_cast<double>(a)));
      }
      const std::vector<T> got = bs::blossom<T>(sp(kn), p, ctrl, sp(args), band);
      Rational d =
          oracle::exact(static_cast<double>(got[0])) - bezier_polar_form(f.first_piece, local);
      if (d < 0) {
        d = -d;
      }
      CAPTURE(p);
      CAPTURE(c);
      CHECK(static_cast<double>(d) <= bound);
    }
  }
}

TEST_CASE_TEMPLATE("blossom: the largest argument in a later piece beside one below the start", T,
                   double, float) {
  // Kills the mutant that takes `sorted.front()` for `sorted.back()` in the below-start test of
  // `blossom` (the largest value decides the span, the smallest is the one below the start): the
  // mutant starts from the first non-empty span [0, 0.5) and extrapolates the polar form of that
  // piece to the largest argument, a value of order 1 off. Needs p >= 2 (one argument gives no
  // second one to tell the two apart) and the largest argument in a piece after the first.
  //
  // Oracle: the Bezier points of the piece on [0.5, 1], by exact Boehm insertion of 0.5, and their
  // polar form at 2 u - 1, in exact rationals. The recurrence runs from the span [0.5, 1) with an
  // argument about 0.5 below its left end, so its weights leave [0, 1] and the convex-combination
  // bound of the other blossom tests (8 p u max|P|) does not cover it.
  //
  // Tolerance. Level l of the recurrence forms d' = (1 - a) lo + a hi with a = (u - t_j) / (t_{j+m}
  // - t_j), u the argument of the level and r the unit roundoff of T. Let w = |a| + |1 - a| (1 for
  // a in [0, 1], 1 + 2 |a| outside it), A the largest w over the recurrence and M = max|P|, so
  // |d| <= A^l M at level l. To first order in r, one level adds at most:
  //   - 6 r |a| A^l M for the weight: three roundings in T (two differences, one quotient) move a
  //     by 3 r |a|, times |hi - lo| <= 2 A^l M;
  //   - 4 r w A^l M for the evaluation in double (the complement, two products, the sum), taken at
  //     the unit roundoff of T, which double does not exceed;
  //   - r w A^l M for the rounding of the level to T.
  // Together at most 11 r A^{l+1} M, as |a| <= w <= A. The error of the level before is multiplied
  // by at most A, so e_{l+1} <= A e_l + 11 r A^{l+1} M, e_0 = 0, and e_p <= 11 p A^p r M.
  // Derived: that count. Admitted as a heuristic: the twelfth unit in the bound 12 p A^p r M, for
  // the second-order terms the count drops (of relative size p r, far below it). A for this data:
  // the nonzero knot differences of the window are 0.5 or 1 (a zero one gives a = 0), and
  // |u - t_j| <= 1 + band for u in [-band, 0.75] and t_j in [0, 1], so |a| <= 2 (1 + band) and
  // A <= 1 + 4 (1 + band). The mutant's error is of order 1, far above the bound.
  for (const int p : {2, 3}) {
    const auto pz = static_cast<std::size_t>(p);
    const InteriorKnotFixture f = interior_knot_fixture(p);
    const std::vector<T> kn = cast_all<T>(f.knots);
    const std::vector<T> cp = cast_all<T>(f.ctrl);
    const mdview<const T, 2> ctrl(cp.data(), pz + 3, 1);
    const double band = 8.0 * static_cast<double>(std::numeric_limits<T>::epsilon());
    double max_point = 0.0;
    for (const double c : f.ctrl) {
      max_point = (std::max)(max_point, std::abs(c));
    }
    const double weight_norm = 1.0 + 4.0 * (1.0 + band);
    double growth = 1.0;
    for (std::size_t l = 0; l < pz; ++l) {
      growth *= weight_norm;
    }
    const double bound = 12.0 * static_cast<double>(p) * growth * unit_roundoff<T>() * max_point;
    std::vector<std::vector<double>> cases;
    std::vector<double> mid(pz, 0.25);  // below the start, then 0.25 x (p - 2), then 0.75
    mid.front() = -band;
    mid.back() = 0.75;
    cases.push_back(mid);
    std::vector<double> late(pz, 0.75);
    late.front() = -band;
    cases.push_back(late);
    std::vector<double> below(pz, 0.75);
    for (std::size_t i = 0; i + 1 < pz; ++i) {
      below[i] = -band * static_cast<double>(i + 1) / static_cast<double>(p);
    }
    cases.push_back(below);
    for (const std::vector<double>& c : cases) {
      const std::vector<T> args = cast_all<T>(c);
      std::vector<Rational> local;
      for (const T a : args) {
        local.push_back(2 * oracle::exact(static_cast<double>(a)) - 1);
      }
      const std::vector<T> got = bs::blossom<T>(sp(kn), p, ctrl, sp(args), band);
      Rational d =
          oracle::exact(static_cast<double>(got[0])) - bezier_polar_form(f.second_piece, local);
      if (d < 0) {
        d = -d;
      }
      CAPTURE(p);
      CAPTURE(c);
      CHECK(static_cast<double>(d) <= bound);
    }
  }
}

// ---- a float32 bound within the tolerance of a knot
// -----------------------------------------------------
//
// The previous release counted such a bound as the knot (a `float` difference) and cut the refined
// vector as if it were not (a `double` one), and refused with "knots must have at least
// 2*degree+2 elements". The bound is now snapped onto the knot once, up front.

namespace {

/// A float quadratic on [0, 1] with one interior knot at 0.5, and a bound 2^-20 + 2e-8 above it.
/// The space's tolerance is 8 eps(float) = 2^-20 (span 1), so in `float` the bound rounds to
/// 0.5 + 2^-20, which is within the tolerance of the knot, while in `double` it is 2e-8 beyond it.
constexpr double kNearKnot = 0.5 + 0x1p-20 + 2e-8;

bs::Bspline<float> near_knot_curve() {
  return curve<float>(clamped(2, {0.5}, 1.0), 2, {1.0, 2.0, 3.0, 4.0});
}

/// The knot vector of direction `d`, copied.
std::vector<float> knots_of(const bs::Bspline<float>& b, std::size_t d) {
  const bs::BsplineSpace<float> s = b.space();
  const auto k = s.spaces()[d].knots();
  return {k.begin(), k.end()};
}

/// The control points, copied flat.
std::vector<float> points_of(const bs::Bspline<float>& b) {
  return {b.control_points().begin(), b.control_points().end()};
}

}  // namespace

TEST_CASE("restrict and split: the near-knot float32 bound is the knot by one test only") {
  // The control of the cases below: the two comparisons disagree on the bound, and double knots
  // succeed.
  const bs::Bspline<float> bf = near_knot_curve();
  CHECK(bf.space().spaces()[0].tolerance() == 0x1p-20);
  CHECK(static_cast<double>(static_cast<float>(kNearKnot) - 0.5F) <=
        bf.space().spaces()[0].tolerance());
  CHECK(kNearKnot - 0.5 > bf.space().spaces()[0].tolerance());
  const bs::Bspline<double> bd = curve<double>(clamped(2, {0.5}, 1.0), 2, {1.0, 2.0, 3.0, 4.0});
  CHECK_NOTHROW(static_cast<void>(bs::restrict<double>(
      bd, std::vector<std::optional<bs::Bounds>>{bs::Bounds{kNearKnot, 0.9}})));
  CHECK_NOTHROW(static_cast<void>(bs::split<double>(bd, 0, kNearKnot)));
}

TEST_CASE("inherited: restrict with a float32 bound near a knot") {
  // The restriction at a bound within the tolerance of the knot 0.5 (by the float difference) is
  // the restriction at the knot: same inputs to the same code, so equal knots and points.
  const bs::Bspline<float> bf = near_knot_curve();
  using B = std::vector<std::optional<bs::Bounds>>;
  const bs::Bspline<float> by_bound = bs::restrict<float>(bf, B{bs::Bounds{kNearKnot, 0.9}});
  const bs::Bspline<float> at = bs::restrict<float>(bf, B{bs::Bounds{0.5, 0.9}});
  CHECK(knots_of(by_bound, 0) == knots_of(at, 0));
  CHECK(points_of(by_bound) == points_of(at));
}

TEST_CASE("inherited: split of a float32 spline at a value near a knot") {
  const bs::Bspline<float> bf = near_knot_curve();
  const auto by_bound = bs::split<float>(bf, 0, kNearKnot);
  const auto at = bs::split<float>(bf, 0, 0.5);
  CHECK(knots_of(by_bound.first, 0) == knots_of(at.first, 0));
  CHECK(points_of(by_bound.first) == points_of(at.first));
  CHECK(knots_of(by_bound.second, 0) == knots_of(at.second, 0));
  CHECK(points_of(by_bound.second) == points_of(at.second));
}

TEST_CASE("split: a float32 value that is a domain end is refused as one") {
  // 1 - 2^-20 - 7e-9 is more than the tolerance 2^-20 inside the end 1 in double, and rounds in
  // float to 1 - 2^-20, within it: it is the end, by the comparison that decides which knot a value
  // is, and the split must refuse it as not strictly inside rather than cut an empty part.
  const bs::Bspline<float> bf = near_knot_curve();
  const double near_end = 1.0 - 0x1p-20 - 7e-9;
  REQUIRE(near_end < 1.0 - bf.space().spaces()[0].tolerance());
  REQUIRE(static_cast<double>(1.0F - static_cast<float>(near_end)) <=
          bf.space().spaces()[0].tolerance());
  CHECK_THROWS_WITH_AS(static_cast<void>(bs::split<float>(bf, 0, near_end)),
                       doctest::Contains("value must be strictly inside the domain"),
                       pantr::value_error);
  // The message names the end the value was taken as, since the value itself is inside.
  CHECK_THROWS_WITH_AS(static_cast<void>(bs::split<float>(bf, 0, near_end)),
                       doctest::Contains("of the end knot 1.0."), pantr::value_error);
}

TEST_CASE("restrict: a bound within the tolerance of two knots is the nearer, the first on a tie") {
  // Float knots 0.5 and 0.5 + 1.5 tol. The bound 0.5 + 0.9 tol rounds to 0.5 + 0.875 tol, within
  // the tolerance of both and nearer the second; 0.5 + 0.6 tol rounds to 0.5 + 0.625 tol, nearer
  // the first. 0.5 + 0.75 tol is exact in float and equally far from both (12 ulp): a tie, which
  // goes to the first knot. Each restriction starts with a clamped copy of the knot chosen.
  const double tol = 0x1p-20;
  const double second = static_cast<double>(static_cast<float>(0.5 + 1.5 * tol));
  const std::vector<float> k = {0, 0, 0, 0.5F, static_cast<float>(second), 1, 1, 1};
  std::vector<bs::BsplineSpace1D<float>> spaces;
  spaces.emplace_back(sp(k), 2, false, false);
  const std::vector<float> cp = {1, 2, 3, 4, 5};
  const bs::Bspline<float> b(bs::BsplineSpace<float>(std::move(spaces)), sp(cp), false);
  REQUIRE(b.space().spaces()[0].tolerance() == tol);
  REQUIRE(second - 0.5 == 1.5 * tol);
  for (const auto& [factor, want] :
       {std::pair{0.9, second}, std::pair{0.6, 0.5}, std::pair{0.75, 0.5}}) {
    CAPTURE(factor);
    const double bound = 0.5 + factor * tol;
    const auto rounded = static_cast<double>(static_cast<float>(bound));
    REQUIRE(rounded - 0.5 <= tol);
    REQUIRE(second - rounded <= tol);
    const bs::Bspline<float> r =
        bs::restrict<float>(b, std::vector<std::optional<bs::Bounds>>{bs::Bounds{bound, 0.9}});
    const std::vector<float> got = knots_of(r, 0);
    REQUIRE(got.size() >= 3);
    CHECK(static_cast<double>(got[0]) == want);
    CHECK(static_cast<double>(got[2]) == want);
  }
}

// Refining an axis in place of the axis must give, value for value, what refining the axis moved to
// the front gives (`flatten_along_axis`, `insert_knots_1d`, `unflatten_along_axis`, the route the
// periodic branch still takes): the same bands, applied in the same order. It is compared on a 3D
// net along each axis, for every per-point width from one coordinate to five (one to four run a
// body with the width fixed at compile time, five the run-time one), with a negative zero among
// the control points. Values are compared, not bits: `0 + (-0.0)` is `+0.0` and an assigned first
// term keeps `-0.0`, a difference of sign that compares equal.
TEST_CASE_TEMPLATE(
    "knot insertion: refining an axis in place equals refining it moved to the front", T, double,
    float) {
  const std::vector<T> k0 = {0, 0, 0, T(0.5), 1, 1, 1};
  const std::vector<T> k1 = {0, 0, 1, 1};
  const std::vector<T> k2 = {0, 0, 0, 0, 1, 1, 1, 1};
  const bs::BsplineSpace1D<T> s0(std::span<const T>(k0), 2);
  const bs::BsplineSpace1D<T> s1(std::span<const T>(k1), 1);
  const bs::BsplineSpace1D<T> s2(std::span<const T>(k2), 3);
  const bs::BsplineSpace<T> space(std::vector<bs::BsplineSpace1D<T>>{s0, s1, s2});
  const std::vector<T> ins0 = {T(0.25), T(0.5), T(0.75)};
  const std::vector<T> ins1 = {T(0.125), T(0.375), T(0.625), T(0.875)};
  const std::vector<T> ins2 = {T(0.5), T(0.5)};
  const std::vector<std::vector<T>> inserted = {ins0, ins1, ins2};
  for (std::size_t width = 1; width <= 5; ++width) {
    const std::size_t total = 4 * 2 * 4 * width;
    std::vector<T> cp(total);
    for (std::size_t i = 0; i < total; ++i) {
      cp[i] = static_cast<T>(static_cast<double>((i * 37) % 23) / 7.0 - 1.5);
    }
    cp[1] = T(-0.0);
    const bs::Bspline<T> b(space, std::span<const T>(cp), false);
    for (std::size_t axis = 0; axis < 3; ++axis) {
      CAPTURE(width);
      CAPTURE(axis);
      std::vector<std::span<const T>> per(3);
      per[axis] = inserted[axis];
      const bs::Bspline<T> got =
          bs::insert_knots<T>(b, std::span<const std::span<const T>>(per.data(), per.size()));

      const std::vector<std::size_t> shape(b.shape().begin(), b.shape().end());
      const NdArray<T> flat =
          pantr::bezier::detail::flatten_along_axis<T>(b.control_points(), shape, axis);
      const bs::BsplineSpace1D<T>& dir = space.spaces()[axis];
      const bs::KnotsAndCtrl<T> ref = bs::insert_knots_1d<T>(
          dir.knots(), dir.degree(), flat.template view<2>(), per[axis], dir.tolerance());
      const NdArray<T> want =
          pantr::bezier::detail::unflatten_along_axis<T>(ref.ctrl.template view<2>(), shape, axis);
      REQUIRE(got.size() == want.size());
      const std::span<const T> g = got.control_points();
      for (std::size_t i = 0; i < want.size(); ++i) {
        REQUIRE(g[i] == want.data()[i]);
      }
      const std::span<const T> gk = got.space().spaces()[axis].knots();
      REQUIRE(std::equal(gk.begin(), gk.end(), ref.knots.begin(), ref.knots.end()));
    }
  }
}

// ---- the knots at a restriction or split bound are decided by one rule
// ----------------------------------------------------------------------
//
// The count of the bound's multiplicity and the cut of the refined vector used to classify the
// knots beside the bound separately (a storage-type difference against `tol`, a `double`
// `lower_bound` on `at -+ tol`), and where they disagreed the result was not clamped at the bound
// or had a wrong domain. The four cases are those of the issue, verbatim; each result must have
// `degree + 1` bitwise-equal knots at both ends and the requested domain, or refuse where a
// distinct knot of an unsnapped space within the tolerance of the bound would end up inside it.

namespace {

/// One direction on `knots` at `degree`, snapped or not, control points `i^2 + 1`.
template <class T>
bs::Bspline<T> squares_curve(const std::vector<double>& knots, int degree, bool snap) {
  const std::vector<T> k = cast_all<T>(knots);
  std::vector<bs::BsplineSpace1D<T>> spaces;
  spaces.emplace_back(sp(k), degree, false, snap);
  const auto n = static_cast<std::size_t>(spaces[0].num_basis());
  std::vector<T> cp(n);
  for (std::size_t i = 0; i < n; ++i) {
    cp[i] = static_cast<T>(static_cast<double>(i * i) + 1.0);
  }
  return bs::Bspline<T>(bs::BsplineSpace<T>(std::move(spaces)), sp(cp), false);
}

/// Check the first and the last `degree + 1` knots are bitwise equal, exactly that many, and the
/// domain is `[lo, hi]` exactly.
template <class T>
void check_clamped_on(const bs::Bspline<T>& b, double lo, double hi) {
  const bs::BsplineSpace<T> s = b.space();
  const auto k = s.spaces()[0].knots();
  const auto p = static_cast<std::size_t>(s.spaces()[0].degree());
  REQUIRE(k.size() >= 2 * p + 2);
  const std::size_t n = k.size();
  for (std::size_t i = 0; i <= p; ++i) {
    CAPTURE(i);
    CHECK(k[i] == k[0]);
    CHECK(k[n - 1 - i] == k[n - 1]);
  }
  CHECK(k[p + 1] != k[0]);
  CHECK(k[n - p - 2] != k[n - 1]);
  CHECK(static_cast<double>(k[0]) == lo);
  CHECK(static_cast<double>(k[n - 1]) == hi);
}

using BoundsList = std::vector<std::optional<bs::Bounds>>;

}  // namespace

TEST_CASE("restrict and split: over-collection, a left key that rounds onto a knot (double)") {
  // fl(at - tol) == 0.3 for at = 0.3 + 26 ulp, which the count does not take as the knot.
  const bs::Bspline<double> b = squares_curve<double>({0, 0, 0, 0.3, 0.8, 0.8, 0.8}, 2, true);
  const double ulp = std::nextafter(0.3, 1.0) - 0.3;
  for (const int k : {26, 27}) {
    CAPTURE(k);
    const double at = 0.3 + k * ulp;
    check_clamped_on(bs::restrict<double>(b, BoundsList{bs::Bounds{at, 0.8}}), at, 0.8);
    const auto [left, right] = bs::split<double>(b, 0, at);
    check_clamped_on(left, 0.0, at);
    check_clamped_on(right, at, 0.8);
  }
}

TEST_CASE("restrict and split: over-collection, a float bound within tol of a knot in double") {
  const auto s = static_cast<double>(1.2375F);
  const bs::Bspline<float> b = squares_curve<float>({0, 0, 0, 0.5, s, s, s}, 2, true);
  const double tol = b.space().spaces()[0].tolerance();
  for (const double f : {1.0, 2.0}) {
    CAPTURE(f);
    const double bound = 0.5 + f * tol;
    const auto at = static_cast<double>(static_cast<float>(bound));
    check_clamped_on(bs::restrict<float>(b, BoundsList{bs::Bounds{bound, s}}), at, s);
    const auto [left, right] = bs::split<float>(b, 0, bound);
    check_clamped_on(left, 0.0, at);
    check_clamped_on(right, at, s);
  }
}

TEST_CASE("restrict and split: under-collection, an unsnapped knot exactly tol above the bound") {
  const double eps = std::numeric_limits<double>::epsilon();
  for (const double m : {32.0, 34.0}) {
    CAPTURE(m);
    const bs::Bspline<double> b =
        squares_curve<double>({0, 0, 0, 1.0, 2.0, 2.0 + m * eps, 4.0, 4.0, 4.0}, 2, false);
    check_clamped_on(bs::restrict<double>(b, BoundsList{bs::Bounds{0.0, 2.0}}), 0.0, 2.0);
  }
  // At 32 eps the knot above 2 is within the tolerance of the bound: a piece starting at 2 would
  // hold it beside its clamped start, and the call refuses, naming the bound.
  const bs::Bspline<double> b =
      squares_curve<double>({0, 0, 0, 1.0, 2.0, 2.0 + 32 * eps, 4.0, 4.0, 4.0}, 2, false);
  CHECK_THROWS_WITH_AS(static_cast<void>(bs::split<double>(b, 0, 2.0)),
                       doctest::Contains("The bound 2.0 is within the tolerance"),
                       pantr::value_error);
  CHECK_THROWS_WITH_AS(static_cast<void>(bs::restrict<double>(b, BoundsList{bs::Bounds{2.0, 4.0}})),
                       doctest::Contains("The bound 2.0 is within the tolerance"),
                       pantr::value_error);
}

TEST_CASE("restrict and split: under-collection, a float count that rounds a knot onto the bound") {
  const double k3 = -(0x1p-20 + 0x1p-43);
  const bs::Bspline<float> b =
      squares_curve<float>({-1, -1, -1, k3, 0x1p-20, 0.5, 0.75, 1, 1, 1}, 2, false);
  check_clamped_on(bs::restrict<float>(b, BoundsList{bs::Bounds{0x1p-20, 1.0}}), 0x1p-20, 1.0);
  CHECK_THROWS_WITH_AS(static_cast<void>(bs::split<float>(b, 0, 0x1p-20)),
                       doctest::Contains("The bound 9.5367431640625e-07 is within the tolerance"),
                       pantr::value_error);
  // Without the knots 0.5 and 0.75 the previous release refused with the knot-count error.
  const bs::Bspline<float> short_b =
      squares_curve<float>({-1, -1, -1, k3, 0x1p-20, 1, 1, 1}, 2, false);
  check_clamped_on(bs::restrict<float>(short_b, BoundsList{bs::Bounds{0x1p-20, 1.0}}), 0x1p-20,
                   1.0);
}

TEST_CASE("restrict and split: a NaN bound is refused, not cut as if every knot were at it") {
  // No knot equals a NaN and every comparison with one is false, so a search for the knots at it
  // has no meaning: it is refused before any count or cut.
  const bs::Bspline<double> b = squares_curve<double>({0, 0, 0, 0.5, 1, 1, 1}, 2, true);
  const double nan = std::numeric_limits<double>::quiet_NaN();
  CHECK_THROWS_WITH_AS(static_cast<void>(bs::restrict<double>(b, BoundsList{bs::Bounds{nan, 0.7}})),
                       doctest::Contains("Lower bound (nan) is outside the domain"),
                       pantr::value_error);
  CHECK_THROWS_WITH_AS(static_cast<void>(bs::restrict<double>(b, BoundsList{bs::Bounds{0.2, nan}})),
                       doctest::Contains("Upper bound (nan) is outside the domain"),
                       pantr::value_error);
  CHECK_THROWS_WITH_AS(static_cast<void>(bs::split<double>(b, 0, nan)),
                       doctest::Contains("value must be strictly inside the domain"),
                       pantr::value_error);
}

// ---- the pieces of restrict and split keep the parent's tolerance
// -----------------------------------------------------------------
//
// The result's space used to be built with a tolerance derived from its own knots. Where the far
// knot `1e6` set the parent's, the window [0, 2] derived a smaller one. `BsplineSpace1D::restrict`
// keeps the parent's tolerance, and so must these. The unsnapped parent reads `1` and `1 + 1e-12`
// as stored, two knots, so the window [0, 2] has three intervals, as the parent has over it.

TEST_CASE("restrict and split: the pieces keep the parent direction's tolerance") {
  const bs::Bspline<double> b =
      squares_curve<double>({0, 0, 0, 1, 1 + 1e-12, 2, 3, 4, 1e6, 1e6, 1e6}, 2, false);
  const double tol = b.space().spaces()[0].tolerance();
  // 8 eps max(span, |k0|, |k_last|) = 8 eps 1e6, as the issue prints it.
  REQUIRE(tol == 1.7763568394002505e-09);
  const bs::Bspline<double> r = bs::restrict<double>(b, BoundsList{bs::Bounds{0.0, 2.0}});
  CHECK(r.space().spaces()[0].tolerance() == tol);
  CHECK(r.space().spaces()[0].num_intervals() == 3);
  const auto [left, right] = bs::split<double>(b, 0, 2.0);
  CHECK(left.space().spaces()[0].tolerance() == tol);
  CHECK(left.space().spaces()[0].num_intervals() == 3);
  CHECK(right.space().spaces()[0].tolerance() == tol);
}

TEST_CASE("restrict and split: a direction not cut keeps its space") {
  // Direction 1 has its own tolerance; the pieces cut along direction 0 keep it unchanged.
  const std::vector<double> k0 = {0, 0, 0, 1, 1 + 1e-12, 2, 3, 4, 1e6, 1e6, 1e6};
  const std::vector<double> k1 = {0, 0, 0.5, 3, 3};
  std::vector<bs::BsplineSpace1D<double>> spaces;
  spaces.emplace_back(sp(k0), 2, false, false);
  spaces.emplace_back(sp(k1), 1, false, false);
  const auto n = static_cast<std::size_t>(spaces[0].num_basis() * spaces[1].num_basis());
  const std::vector<double> cp(n, 1.0);
  const bs::Bspline<double> b(bs::BsplineSpace<double>(std::move(spaces)), sp(cp), false);
  const double tol0 = b.space().spaces()[0].tolerance();
  const double tol1 = b.space().spaces()[1].tolerance();
  const bs::Bspline<double> r =
      bs::restrict<double>(b, BoundsList{bs::Bounds{0.0, 2.0}, std::nullopt});
  CHECK(r.space().spaces()[0].tolerance() == tol0);
  CHECK(r.space().spaces()[1].tolerance() == tol1);
  const auto [left, right] = bs::split<double>(b, 0, 2.0);
  CHECK(left.space().spaces()[1].tolerance() == tol1);
  CHECK(right.space().spaces()[1].tolerance() == tol1);
}

TEST_CASE("restrict and split: the ends the review pinned, one by one") {
  const double eps = std::numeric_limits<double>::epsilon();
  // The upper end of a restriction refuses an unsnapped knot just below it, as the lower end does
  // one just above.
  const bs::Bspline<double> below =
      squares_curve<double>({0, 0, 0, 1.0, 2.0 - 32 * eps, 2.0, 4.0, 4.0, 4.0}, 2, false);
  CHECK_THROWS_WITH_AS(
      static_cast<void>(bs::restrict<double>(below, BoundsList{bs::Bounds{0.5, 2.0}})),
      doctest::Contains("The bound 2.0 is within the tolerance"), pantr::value_error);
  check_clamped_on(bs::restrict<double>(below, BoundsList{bs::Bounds{2.0, 4.0}}), 2.0, 4.0);

  // Two bounds within the tolerance of each other enclose no interval.
  const bs::Bspline<double> b = squares_curve<double>({0, 0, 0, 0.5, 1, 1, 1}, 2, true);
  const double tol = b.space().spaces()[0].tolerance();
  CHECK_THROWS_WITH_AS(
      static_cast<void>(bs::restrict<double>(b, BoundsList{bs::Bounds{0.3, 0.3 + 0.5 * tol}})),
      doctest::Contains("enclose no interval"), pantr::value_error);
  check_clamped_on(bs::restrict<double>(b, BoundsList{bs::Bounds{0.3, 0.3 + 2 * tol}}), 0.3,
                   0.3 + 2 * tol);

  // A direct split_1d at NaN, which no knot equals, refuses rather than cutting at index 0.
  const std::vector<double> k = {0, 0, 0, 0.5, 1, 1, 1};
  const std::vector<double> cp = {1, 2, 3, 4};
  const mdview<const double, 2> ctrl(cp.data(), 4, 1);
  CHECK_THROWS_WITH_AS(static_cast<void>(bs::split_1d<double>(
                           sp(k), 2, ctrl, false, tol, std::numeric_limits<double>::quiet_NaN())),
                       doctest::Contains("NaN"), pantr::value_error);
}

// ---- a periodic space whose seam knot is repeated -----------------------------------------------
//
// A periodic knot vector whose seam knot is repeated and whose domain starts at the first copy
// holds copies of the domain start `a = knots[p]` past index `p`: inside the domain, outside the
// first `p + 1` knots. A non-periodic vector can hold copies of an end inside its domain past an
// external knot too. Opening either counts every copy of a domain end.

namespace {

/// The periodic knot vector of period 1 whose domain knots are `cycle` and `1`:
/// `cycle.size() + 2 p + 1` knots, `p` ghost knots on each side of `[0, 1]`, `knots[p]` the first
/// copy of the seam `0`.
std::vector<double> periodic_knots(const std::vector<double>& cycle, int p) {
  const auto len = static_cast<long long>(cycle.size());
  const auto n = len + 2 * static_cast<long long>(p) + 1;
  std::vector<double> k;
  for (long long i = 0; i < n; ++i) {
    const long long j = i - p;
    const long long period = j >= 0 ? j / len : -((-j + len - 1) / len);
    k.push_back(cycle[static_cast<std::size_t>(j - period * len)] + static_cast<double>(period));
  }
  return k;
}

/// Check that `piece` is clamped on `[lo, hi]` and agrees with the periodic net `per` (of
/// `n_stored` stored points) there, at 19 interior points, within `tol`.
template <class T>
void check_agrees(const ExactNet& per, std::size_t n_stored, const bs::Bspline<T>& piece, double lo,
                  double hi, double tol) {
  CHECK_FALSE(piece.space().spaces()[0].periodic());
  check_clamped_on(piece, lo, hi);
  const auto ps = piece.space().spaces()[0];
  const std::vector<double> pk(ps.knots().begin(), ps.knots().end());
  const std::vector<double> pc(piece.control_points().begin(), piece.control_points().end());
  const ExactNet on = exact_net(pk, per.p, pc, 1);
  for (int j = 1; j < 20; ++j) {
    const Rational x = oracle::exact(lo + (hi - lo) * static_cast<double>(j) / 20.0);
    Rational d = exact_curve(per, x, n_stored)[0] - exact_curve(on, x)[0];
    if (d < 0) {
      d = -d;
    }
    CHECK(static_cast<double>(d) <= tol);
  }
}

}  // namespace

TEST_CASE_TEMPLATE("to_open, restrict and split: a periodic space with a repeated seam knot", T,
                   double, float) {
  struct SeamCase {
    std::vector<double> cycle;
    int p;
    std::size_t copies;
  };
  // At most p copies: a seam of p + 1 copies (degree 1, a double seam) is refused at construction
  // (`space1d: a periodic seam may repeat degree times, not more, at positive degree`).
  for (const SeamCase& c :
       {SeamCase{{0.0, 0.0, 0.25, 0.5, 0.75}, 2, 2}, SeamCase{{0.0, 0.0, 0.25, 0.5, 0.75}, 3, 2},
        SeamCase{{0.0, 0.0, 0.0, 0.25, 0.5, 0.75}, 3, 3}}) {
    CAPTURE(c.p);
    CAPTURE(c.copies);
    const std::vector<double> knots = periodic_knots(c.cycle, c.p);
    const auto p = static_cast<std::size_t>(c.p);
    // The premise: copies of `a = 0` past index p.
    for (std::size_t i = 0; i < c.copies; ++i) {
      REQUIRE(knots[p + i] == 0.0);
    }
    REQUIRE(knots[p + c.copies] > 0.0);
    REQUIRE(knots[p - 1] < 0.0);
    const bs::BsplineSpace1D<T> ps = space_1d<T>(knots, c.p, true);
    // One function per knot of the cycle, as the oracle wraps the stored points.
    REQUIRE(static_cast<std::size_t>(ps.num_basis()) == c.cycle.size());
    const std::size_t n_stored = c.cycle.size();
    const std::vector<double> flat = values(n_stored, 11);
    const bs::Bspline<T> b = curve<T>(knots, c.p, flat, true);
    const ExactNet per = exact_net(knots, c.p, flat, 1);
    // One insertion pass rounds the control points by 8 (p + 1) u max|P| (the knot insertion
    // tests above), and max|P| <= 1. `restrict` and `split` insert once more on the opened
    // points: the exact refinement is a convex combination, so it carries the first pass's error
    // without growth and adds its own, two passes in all (to first order in u).
    const double pass = 8.0 * (static_cast<double>(c.p) + 1.0) * unit_roundoff<T>();
    check_agrees(per, n_stored, bs::to_open_bspline<T>(b), 0.0, 1.0, pass);
    const auto lo = static_cast<double>(static_cast<T>(0.3));
    const auto hi = static_cast<double>(static_cast<T>(0.6));
    check_agrees(per, n_stored, bs::restrict<T>(b, BoundsList{bs::Bounds{0.3, 0.6}}), lo, hi,
                 2.0 * pass);
    const auto [left, right] = bs::split<T>(b, 0, 0.5);
    check_agrees(per, n_stored, left, 0.0, 0.5, 2.0 * pass);
    check_agrees(per, n_stored, right, 0.5, 1.0, 2.0 * pass);
  }
}

TEST_CASE("to_open, restrict and split: an unsnapped knot within the tolerance of the seam") {
  // The cycle holds a knot distinct from the seam and within the space's tolerance of it (the
  // knot vector spans 1.75, so the tolerance is about 3e-15): next to the start. A knot next to
  // the end, below it, would put the domain end on the second copy of its class: a space refuses
  // that at construction (`a periodic domain must end on the first copy of its end knot`).
  struct NearCase {
    std::vector<double> cycle;
    std::size_t near_index;
    double seam;
    const char* message;
  };
  for (const NearCase& c :
       {NearCase{{0.0, 1e-15, 0.25, 0.5, 0.75}, 3, 0.0, "The seam 0.0 is within the tolerance "}}) {
    CAPTURE(c.seam);
    const std::vector<double> knots = periodic_knots(c.cycle, 2);
    const bs::BsplineSpace1D<double> ps(sp(knots), 2, true, false);
    // The premise: the near knot is kept, distinct and within the tolerance.
    REQUIRE(ps.knots()[c.near_index] != c.seam);
    REQUIRE(std::abs(ps.knots()[c.near_index] - c.seam) <= ps.tolerance());
    const auto n_stored = static_cast<std::size_t>(ps.num_basis());
    const std::vector<double> cp = values(n_stored, 5);
    const bs::Bspline<double> b(bs::BsplineSpace<double>({ps}), sp(cp), false);
    const std::string by_seam = "distinct knot " + pantr::py_repr(ps.knots()[c.near_index]) + ",";
    const auto message_of = [&](auto&& call) -> std::string {
      try {
        call();
      } catch (const pantr::value_error& e) {
        return e.what();
      }
      return {};
    };
    for (const std::string& m :
         {message_of([&] { static_cast<void>(bs::to_open_bspline<double>(b)); }), message_of([&] {
            static_cast<void>(bs::restrict<double>(b, BoundsList{bs::Bounds{0.3, 0.6}}));
          }),
          message_of([&] { static_cast<void>(bs::split<double>(b, 0, 0.5)); })}) {
      CAPTURE(m);
      CHECK(m.starts_with(c.message));
      CHECK(m.find(by_seam) != std::string::npos);
      CHECK(m.ends_with("build the space with snap_knots=True."));
    }
  }
  // The knot next to the end, below it: the domain end is the second copy of its class.
  const std::vector<double> below = periodic_knots({0.0, 0.25, 0.5, 0.75, 1.0 - 1e-15}, 2);
  CHECK_THROWS_WITH_AS(
      static_cast<void>(bs::BsplineSpace1D<double>(sp(below), 2, true, false)),
      doctest::Contains("the domain end knots[7] = 1.0 is copy 2 of it (the first is knots[6])"),
      pantr::value_error);
}

TEST_CASE_TEMPLATE("insert_knots: a knot at a periodic seam raises the seam multiplicity", T,
                   double, float) {
  // A periodic space holds its seam knot at most `degree` times, so a seam of `m <= p - 1` copies
  // takes one more, whichever end of the domain names it, and the spline is the same mapping.
  // Oracle: the exact-rational Cox-de Boor value of the input's periodic net (stored points
  // wrapped by their count) against the result's, at 19 points of the domain; tolerance the
  // conservative tier of `pantr::tolerance` (the knot insertion tests above), the change of basis
  // back to periodic form being a QR solve of a system of condition well under 1e3. A second
  // value in the same call (an interior knot) is inserted as usual.
  const double tol = static_cast<double>(pantr::tolerance::get_conservative<T>());
  for (const int p : {2, 3}) {
    for (std::size_t m = 1; m < static_cast<std::size_t>(p); ++m) {
      for (const std::vector<double>& add :
           {std::vector<double>{0.0}, std::vector<double>{1.0}, std::vector<double>{0.0, 0.3}}) {
        CAPTURE(p);
        CAPTURE(m);
        CAPTURE(add.size());
        CAPTURE(add.back());
        std::vector<double> cycle(m, 0.0);
        cycle.insert(cycle.end(), {0.25, 0.5, 0.75});
        const std::vector<double> knots = periodic_knots(cycle, p);
        const bs::BsplineSpace1D<T> ps = space_1d<T>(knots, p, true);
        const auto n_stored = static_cast<std::size_t>(ps.num_basis());
        REQUIRE(n_stored == cycle.size());
        const std::vector<double> flat = values(n_stored, 13);
        const bs::Bspline<T> b = curve<T>(knots, p, flat, true);
        const std::vector<T> at = cast_all<T>(add);
        const bs::Bspline<T> refined =
            bs::insert_knots<T>(b, std::vector<std::span<const T>>{std::span<const T>(at)});
        const auto rs = refined.space().spaces()[0];
        REQUIRE(rs.periodic());
        CHECK(rs.num_basis() == ps.num_basis() + static_cast<long long>(add.size()));
        const std::vector<double> rk(rs.knots().begin(), rs.knots().end());
        // The seam knot 0 now has `m + 1` copies, and the interior knot, if any, one.
        CHECK(static_cast<std::size_t>(std::count(rk.begin(), rk.end(), 0.0)) == m + 1);
        const std::vector<double> rcp(refined.control_points().begin(),
                                      refined.control_points().end());
        const ExactNet before = exact_net(knots, p, flat, 1);
        const ExactNet after = exact_net(rk, p, rcp, 1);
        for (int j = 1; j < 20; ++j) {
          const Rational x = oracle::exact(static_cast<double>(j) / 20.0);
          Rational d = exact_curve(before, x, n_stored)[0] -
                       exact_curve(after, x, static_cast<std::size_t>(rs.num_basis()))[0];
          if (d < 0) {
            d = -d;
          }
          CHECK(static_cast<double>(d) <= tol);
        }
      }
    }
  }
}

TEST_CASE("insert_knots: a knot at a periodic seam of degree copies is refused by the seam rule") {
  // At `m = p` copies one more is `p + 1`, a discontinuous (C^-1) seam, which a periodic space
  // cannot hold: the refusal is the seam rule's (`detail::check_periodic_seam`), naming the seam
  // knot and the count the result would have, before any knot is inserted. Both ends, degrees 1 to
  // 3.
  for (const int p : {1, 2, 3}) {
    for (const double end : {0.0, 1.0}) {
      CAPTURE(p);
      CAPTURE(end);
      std::vector<double> cycle(static_cast<std::size_t>(p), 0.0);
      cycle.insert(cycle.end(), {0.25, 0.5, 0.75});
      const std::vector<double> knots = periodic_knots(cycle, p);
      const bs::Bspline<double> b = curve<double>(knots, p, values(cycle.size(), 14), true);
      const std::vector<double> at = {end};
      const std::string d = std::to_string(p);
      const std::string want =
          "insert_knots: with the inserted seam knots, a periodic space of degree " + d +
          " repeats its seam knot 0.0 " + std::to_string(p + 1) +
          " times, more than degree = " + d +
          ": the basis is discontinuous (C^-1) at the seam, which a periodic space cannot "
          "represent. Use the open form instead: a non-periodic space, as to_open_bspline "
          "returns.";
      CHECK_THROWS_WITH_AS(
          static_cast<void>(bs::insert_knots<double>(
              b, std::vector<std::span<const double>>{std::span<const double>(at)})),
          want.c_str(), pantr::value_error);
    }
  }
}

TEST_CASE("to_open_1d: copies of a domain end outside its first or last degree + 1 knots") {
  const auto open_of = [](const std::vector<double>& k, double tol) {
    static const std::vector<double> cp = {1.0, 2.0, 3.0, 4.0, 5.0};
    return bs::to_open_1d<double>(sp(k), 2, mdview<const double, 2>(cp.data(), k.size() - 3, 1),
                                  false, tol);
  };
  const auto rows = [](const bs::KnotsAndCtrl<double>& r) {
    return std::vector<double>(r.ctrl.data(), r.ctrl.data() + r.ctrl.size());
  };
  // Three copies of the start at indices 1 to 3 after an external knot, and three of the end at 4
  // to 6 before one: nothing is inserted, the external knot and its control point are trimmed.
  const bs::KnotsAndCtrl<double> start = open_of({-1.0, 0.0, 0.0, 0.0, 1.0, 2.0, 2.0, 2.0}, 1e-12);
  CHECK(start.knots == std::vector<double>{0.0, 0.0, 0.0, 1.0, 2.0, 2.0, 2.0});
  CHECK(rows(start) == std::vector<double>{2.0, 3.0, 4.0, 5.0});
  const bs::KnotsAndCtrl<double> end = open_of({0.0, 0.0, 0.0, 1.0, 2.0, 2.0, 2.0, 3.0}, 1e-12);
  CHECK(end.knots == std::vector<double>{0.0, 0.0, 0.0, 1.0, 2.0, 2.0, 2.0});
  CHECK(rows(end) == std::vector<double>{1.0, 2.0, 3.0, 4.0});
  // An external knot within the tolerance below the start is not a copy of it: the result starts
  // at 0 (counted under the tolerance it started at -1e-15). The knots are those of inserting 0
  // once and 1.5 twice and trimming one knot left and two right.
  const bs::KnotsAndCtrl<double> near_start =
      open_of({-1e-15, 0.0, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0}, 1e-12);
  CHECK(near_start.knots == std::vector<double>{0.0, 0.0, 0.0, 0.5, 1.0, 1.5, 1.5, 1.5});
  // A distinct knot within the tolerance of a non-periodic end, inside the domain, is refused
  // naming the domain end.
  CHECK_THROWS_WITH_AS(
      static_cast<void>(open_of({-1.0, 0.0, 0.0, 1e-15, 1.0, 2.0, 3.0, 4.0}, 1e-12)),
      doctest::Contains("The domain end 0.0 is within the tolerance 1e-12 of the "
                        "distinct knot 1e-15,"),
      pantr::value_error);
  // More than degree + 1 copies of a domain end is not a knot vector of that degree, at either end.
  const std::vector<double> cp = {1.0, 2.0, 3.0, 4.0, 5.0};
  for (const auto& [over, message] :
       {std::pair{std::vector<double>{0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0},
                  "to_open: the domain end 0.0 has 4 copies, more than degree + 1 = 3."},
        std::pair{std::vector<double>{0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0},
                  "to_open: the domain end 1.0 has 4 copies, more than degree + 1 = 3."}}) {
    CHECK_THROWS_WITH_AS(static_cast<void>(bs::to_open_1d<double>(
                             sp(over), 2, mdview<const double, 2>(cp.data(), 2, 1), true, 1e-12)),
                         message, pantr::value_error);
  }
}

TEST_CASE("to_open_1d: the end mirror of an external knot near a domain end, and the tolerance") {
  const std::vector<double> cp = {1.0, 2.0, 3.0, 4.0, 5.0};
  const auto open_of = [&](const std::vector<double>& k) {
    return bs::to_open_1d<double>(sp(k), 2, mdview<const double, 2>(cp.data(), 5, 1), false, 1e-12);
  };
  // An external knot within the tolerance above the end is not a copy of it: the result ends at
  // 1.5, the knots those of inserting 0 once and 1.5 twice and trimming one knot left and two
  // right.
  CHECK(open_of({-1.0, 0.0, 0.0, 0.5, 1.0, 1.5, 1.5 + 1e-15, 3.0}).knots ==
        std::vector<double>{0.0, 0.0, 0.0, 0.5, 1.0, 1.5, 1.5, 1.5});
  // A distinct knot inside the domain at exactly the tolerance from the start is refused, and one
  // an ulp further is kept.
  CHECK_THROWS_WITH_AS(static_cast<void>(open_of({-1.0, 0.0, 0.0, 1e-12, 1.0, 2.0, 2.0, 2.0})),
                       doctest::Contains("The domain end 0.0 is within the tolerance 1e-12"),
                       pantr::value_error);
  const double above = std::nextafter(1e-12, 1.0);
  CHECK(open_of({-1.0, 0.0, 0.0, above, 1.0, 2.0, 2.0, 2.0}).knots ==
        std::vector<double>{0.0, 0.0, 0.0, above, 1.0, 2.0, 2.0, 2.0});
}
