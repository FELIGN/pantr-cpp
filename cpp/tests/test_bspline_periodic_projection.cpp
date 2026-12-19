// The least-squares problem of the conversion to periodic form (`to_periodic_1d`): the structure of
// its matrix, the identity but for one block, and its solution by a dense QR of that block.
//
// Oracles: a dense Householder QR (Eigen's) of the whole matrix assembled from the dense Oslo
// matrix and the wrapping, the solver of the conversion before the block was split off; and the
// periodic control points a problem was built from, through `to_open_1d`, which no least-squares
// solver takes part in.
// Tolerances are derived where they are used.
#include <doctest/doctest.h>

#include "bspline_test_support.hpp"

#include <pantr/bspline/knot_insertion.hpp>
#include <pantr/bspline/periodic.hpp>
#include <pantr/bspline/space_1d.hpp>
#include <pantr/core/errors.hpp>
#include <pantr/core/ndarray.hpp>
#include <pantr/tolerance.hpp>

#include <Eigen/Core>
#include <Eigen/QR>
#include <Eigen/SVD>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace bs = pantr::bspline;
using bspline_test::sp;
using bspline_test::values;
using Eigen::Index;
using Eigen::MatrixXd;
using pantr::mdview;

namespace {

constexpr double kEps = std::numeric_limits<double>::epsilon();

/// The knot vectors of one conversion, as `to_periodic_1d` derives them from the open one.
template <class T>
struct Problem {
  std::vector<T> open;
  std::vector<T> periodic;
  std::vector<T> inter;
  int degree = 0;
  long long m_bdy = 0;
  double tol = 0.0;
  std::size_t ghosts = 0;
  std::size_t n_open = 0;
  std::size_t n_per = 0;

  /// The intermediate vector without its ghost knots: the clamped form of the periodic one.
  [[nodiscard]] std::span<const T> trimmed() const {
    return sp(inter).subspan(ghosts, inter.size() - 2 * ghosts);
  }

  [[nodiscard]] bs::detail::PeriodicRows rows() const {
    return bs::detail::periodic_rows<T>(degree, sp(periodic), trimmed(), n_per);
  }
};

template <class T>
Problem<T> problem(const std::vector<double>& open_knots, int degree, long long m_bdy, double tol) {
  Problem<T> s;
  s.open = bspline_test::cast_all<T>(open_knots);
  s.degree = degree;
  s.m_bdy = m_bdy;
  s.tol = tol;
  const auto width = static_cast<std::size_t>(degree) + 1;
  s.periodic = bs::detail::periodic_knots_from_open<T>(sp(s.open), degree, m_bdy, tol);
  s.ghosts = width - static_cast<std::size_t>(m_bdy);
  s.inter = s.periodic;
  s.inter.insert(s.inter.end(), s.ghosts, s.open[width - 1]);
  s.inter.insert(s.inter.end(), s.ghosts, s.open[s.open.size() - width]);
  std::sort(s.inter.begin(), s.inter.end());
  s.n_open = s.open.size() - width;
  s.n_per = static_cast<std::size_t>(bs::num_basis<T>(sp(s.periodic), degree, true, tol));
  return s;
}

/// `M = oslo W` from the dense Oslo matrix of the periodic vector into the one with the ends
/// inserted, its rows of the clamped functions, and the wrapping applied as a sum of columns.
template <class T>
MatrixXd dense_matrix(const Problem<T>& s) {
  using RowMatrix = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  const auto dense = [&](std::span<const T> from, std::span<const T> to) {
    const pantr::NdArray<T> a = bs::detail::oslo_matrix_dense<T>(s.degree, from, to);
    return RowMatrix(Eigen::Map<const RowMatrix>(a.data(), static_cast<Index>(a.shape()[0]),
                                                 static_cast<Index>(a.shape()[1])));
  };
  const RowMatrix full = dense(sp(s.periodic), sp(s.inter));
  const RowMatrix oslo = full.middleRows(static_cast<Index>(s.ghosts), full.cols());
  MatrixXd m = MatrixXd::Zero(oslo.rows(), static_cast<Index>(s.n_per));
  for (Index c = 0; c < oslo.cols(); ++c) {
    m.col(c % m.cols()) += oslo.col(c).template cast<double>();
  }
  return m;
}

MatrixXd scatter(const bs::detail::PeriodicRows& m) {
  MatrixXd out = MatrixXd::Zero(static_cast<Index>(m.rows()), static_cast<Index>(m.n_per));
  for (std::size_t r = 0; r < m.rows(); ++r) {
    for (std::size_t e = m.start[r]; e < m.start[r + 1]; ++e) {
      out(static_cast<Index>(r), static_cast<Index>(m.cols[e])) += m.values[e];
    }
  }
  return out;
}

/// A graded clamped knot vector on [0, 1]: `count` interior breakpoints at `(i / (count + 1))^1.5`,
/// every third one of multiplicity `min(2, degree)`. The breakpoints are not dyadic, so the Oslo
/// recurrence rounds.
std::vector<double> graded(int degree, int count) {
  std::vector<bspline_test::KnotRun> runs;
  for (int i = 1; i <= count; ++i) {
    const double x = static_cast<double>(i) / static_cast<double>(count + 1);
    runs.push_back({x * std::sqrt(x), i % 3 == 0 ? (std::min)(2, degree) : 1});
  }
  return bspline_test::clamped_runs(degree, runs);
}

/// A clamped knot vector on [0, 1] of `count` interior breakpoints drawn uniformly from `seed`,
/// each of a multiplicity drawn from `[1, degree]`.
std::vector<double> random_knots(int degree, int count, unsigned seed) {
  std::mt19937 gen(seed);
  std::uniform_real_distribution<double> where(0.0, 1.0);
  std::uniform_int_distribution<int> mult(1, degree);
  std::vector<double> at(static_cast<std::size_t>(count));
  for (double& x : at) {
    x = where(gen);
  }
  std::sort(at.begin(), at.end());
  std::vector<bspline_test::KnotRun> runs;
  for (const double x : at) {
    runs.push_back({x, mult(gen)});
  }
  return bspline_test::clamped_runs(degree, runs);
}

/// Compare `to_periodic_1d` with the dense Householder solution of the same least-squares problem,
/// for right-hand sides far from the periodic subspace, whose residual is of the order of `b`.
///
/// Tolerance: both are the exact solutions of problems whose data are off, in the 2-norm and
/// relative to `||M||_2` and `||b||_2`, by at most `e = sqrt(n) gamma`, `gamma` about `(m n + n)
/// eps` for a Householder QR of `m` rows and `n` columns and its triangular solve (Higham, Accuracy
/// and Stability of Numerical Algorithms, 2nd ed., Theorems 19.4 and 20.3; they hold up to a small
/// constant the theorem leaves open, taken as 1, a heuristic): the whole matrix for the oracle, the
/// `2 g` by `g` block for the conversion, whose other rows are copied exactly. Wedin's theorem
/// (20.1 there) bounds each
/// solution's distance from the exact one by `kappa e (2 + (kappa + 1) rho) ||x||_2`, over
/// `1 - kappa e`, which the factor 2 covers while `kappa e <= 1/2`. Storing the result in `T`
/// rounds each entry once more.
template <class T>
void check_against_dense(const Problem<T>& s, unsigned seed) {
  CAPTURE(s.degree);
  CAPTURE(s.m_bdy);
  CAPTURE(s.n_open);
  const std::size_t cols = 2;
  std::vector<T> b = bspline_test::cast_all<T>(values(s.n_open * cols, seed));
  // The seam test is not under test: close the ends.
  std::copy(b.begin(), b.begin() + static_cast<std::ptrdiff_t>(cols),
            b.end() - static_cast<std::ptrdiff_t>(cols));
  const mdview<const T, 2> net(b.data(), s.n_open, cols);
  const bs::KnotsAndCtrl<T> got = bs::to_periodic_1d<T>(sp(s.open), s.degree, net, s.m_bdy, s.tol,
                                                        std::numeric_limits<double>::infinity());
  REQUIRE(got.knots == s.periodic);
  REQUIRE(got.ctrl.shape()[0] == s.n_per);

  const MatrixXd m = dense_matrix(s);
  const Eigen::HouseholderQR<MatrixXd> qr(m);
  const Eigen::JacobiSVD<MatrixXd> svd(m);
  const double s_max = svd.singularValues()(0);
  const double kappa = s_max / svd.singularValues()(m.cols() - 1);
  const auto md = static_cast<double>(m.rows());
  const auto nd = static_cast<double>(m.cols());
  const double eps_t = static_cast<double>(std::numeric_limits<T>::epsilon());
  const auto gd = static_cast<double>(s.ghosts);
  const double e_block = std::sqrt(gd) * (2.0 * gd * gd + gd) * kEps;
  const double e_dense = std::sqrt(nd) * (md * nd + nd) * kEps;
  REQUIRE(kappa * (std::max)(e_block, e_dense) <= 0.5);
  for (std::size_t j = 0; j < cols; ++j) {
    Eigen::VectorXd rhs(m.rows());
    for (std::size_t r = 0; r < s.n_open; ++r) {
      rhs(static_cast<Index>(r)) = static_cast<double>(net(r, j));
    }
    const Eigen::VectorXd want = qr.solve(rhs);
    const double norm = want.norm();
    const double rho = (rhs - m * want).norm() / (s_max * norm);
    const double bound =
        2.0 * kappa * (e_block + e_dense) * (2.0 + (kappa + 1.0) * rho) * norm + eps_t * norm;
    double off = 0.0;
    for (std::size_t i = 0; i < s.n_per; ++i) {
      off = std::hypot(
          off, static_cast<double>(got.ctrl.data()[i * cols + j]) - want(static_cast<Index>(i)));
    }
    CHECK(off <= bound);
    // The bound says something: it holds at least one digit of the solution (a heuristic bar).
    CHECK(bound <= 0.1 * norm);
  }
}

/// The residual a unit move of the second open control point leaves: `max |(I - P) e_1|`, `P` the
/// projection onto the columns of `M`, from the dense matrix's Householder QR (the oracle). A move
/// `d` of that point leaves the residual `d` times it, the rest of the net being periodic.
template <class T>
double second_point_gain(const Problem<T>& s) {
  const MatrixXd m = dense_matrix(s);
  Eigen::VectorXd e1 = Eigen::VectorXd::Zero(m.rows());
  e1(1) = 1.0;
  const Eigen::VectorXd off = e1 - m * Eigen::HouseholderQR<MatrixXd>(m).solve(e1);
  return off.cwiseAbs().maxCoeff();
}

/// Where a budget test moves the open net: its second point, graded by the closure, or its last,
/// graded by the seam test.
enum class Site : std::uint8_t { closure, seam };

/// The words of the refusal at `site`.
const char* refusal_at(Site site) {
  return site == Site::closure ? "exceeds tolerance" : "The B-spline is not periodic.";
}

/// The dyadic cubic problem the budget tests share: its open form is periodic to rounding far below
/// either budget.
template <class T = double>
Problem<T> dyadic_cubic() {
  return problem<T>(bspline_test::clamped_runs(3, {{0.25, 1}, {0.5, 1}, {0.625, 1}, {0.75, 1}}), 3,
                    1, 1e-9);
}

}  // namespace

TEST_CASE_TEMPLATE(
    "periodic projection: the matrix of a clamped vector is diagonal but for a block", T, double,
    float) {
  // Derived in `detail/periodic_projection.hpp`. The zeros and ones are exact by construction (a
  // difference of equal knots, a quotient of equal differences), so bit equality is the bar for
  // them. Graded knots, and random ones (seeds 1 to 4) of every multiplicity up to the degree.
  for (int p = 1; p <= 10; ++p) {
    for (long long m_bdy = 1; m_bdy <= p; ++m_bdy) {
      for (unsigned seed = 0; seed <= 4; ++seed) {
        CAPTURE(p);
        CAPTURE(m_bdy);
        CAPTURE(seed);
        const std::vector<double> knots =
            seed == 0 ? graded(p, 2 * p + 1)
                      : random_knots(p, p + 2 + static_cast<int>(seed), seed);
        const Problem<T> s = problem<T>(knots, p, m_bdy, 1e-9);
        const bs::detail::PeriodicRows rows = s.rows();
        const MatrixXd m = scatter(rows);
        const auto g = static_cast<Index>(s.ghosts);
        REQUIRE(m.rows() == m.cols() + g);
        CHECK((m.array() == dense_matrix(s).array()).all());
        const Index rest = m.cols() - g;
        CHECK(m.block(g, g, rest, rest) == MatrixXd::Identity(rest, rest));
        CHECK(m.block(g, 0, rest, g).isZero(0.0));
        CHECK(m.topRightCorner(g, rest).isZero(0.0));
        CHECK(m.bottomRightCorner(g, rest).isZero(0.0));
        // Non-negative entries, so relative errors do not cancel or grow: each level of the
        // recurrence rounds an entry five times (two differences, a quotient, a product, a sum),
        // and summing the row here `p` times more, `6 p` roundings of `eps / 2` each; the one more
        // covers their products.
        CHECK(m.minCoeff() >= 0.0);
        const double eps_t = static_cast<double>(std::numeric_limits<T>::epsilon());
        CHECK((m.rowwise().sum().array() - 1.0).abs().maxCoeff() <= 3.0 * (p + 1) * eps_t);
      }
    }
  }
}

TEST_CASE_TEMPLATE("periodic projection: the least-squares solution is the dense QR's", T, double,
                   float) {
  for (int p = 1; p <= 6; ++p) {
    for (long long m_bdy = 1; m_bdy <= p; ++m_bdy) {
      for (const int count : {p, 2 * p + 5}) {
        check_against_dense(problem<T>(graded(p, count), p, m_bdy, 1e-6),
                            static_cast<unsigned>(100 * p + count));
      }
    }
  }
}

TEST_CASE_TEMPLATE("periodic projection: the knots of an elevated spline", T, double, float) {
  // An elevation by `t` gives each breakpoint, the seam included, multiplicity `t + 1`.
  for (const auto& [p, mult] : std::vector<std::pair<int, int>>{{3, 2}, {5, 3}, {3, 3}, {4, 4}}) {
    std::vector<bspline_test::KnotRun> runs;
    for (int i = 1; i <= 8; ++i) {
      runs.push_back({static_cast<double>(i) / 9.0, mult});
    }
    const Problem<T> s = problem<T>(bspline_test::clamped_runs(p, runs), p, mult, 1e-6);
    check_against_dense(s, static_cast<unsigned>(10 * p + mult));
  }
}

TEST_CASE_TEMPLATE("periodic projection: the periodic points an open form came from are recovered",
                   T, double, float) {
  // Tolerance: `x - y = M^+ ((M x - b) - (M y - b))`, for `x` the result and `y` the points the
  // open form was computed from. The first residual is within the closure budget, or the call
  // would have refused; the second is the rounding of `to_open_1d`, which that budget covers too.
  // Both are zero but for the `2 g` rows of the block, hence the 2-norm. The result in `T` is
  // rounded once more.
  for (int p = 1; p <= 8; ++p) {
    for (long long m_bdy = 1; m_bdy <= p; ++m_bdy) {
      CAPTURE(p);
      CAPTURE(m_bdy);
      const Problem<T> s = problem<T>(graded(p, 2 * p + 1), p, m_bdy, 1e-6);
      const std::vector<T> y = bspline_test::cast_all<T>(values(s.n_per, 7));
      const bs::KnotsAndCtrl<T> open = bs::to_open_1d<T>(
          sp(s.periodic), p, mdview<const T, 2>(y.data(), s.n_per, 1), true, s.tol);
      REQUIRE(open.knots == s.open);
      const bs::BsplineSpace1D<T> space(sp(s.periodic), p, true);
      const bs::KnotsAndCtrl<T> back =
          bs::to_periodic_1d<T>(sp(open.knots), p, open.ctrl.template view<2>(), m_bdy, s.tol,
                                std::nullopt, bs::periodic_knot_allowance<T>(space, sp(y)));
      const Eigen::JacobiSVD<MatrixXd> svd(dense_matrix(s));
      const double budget = static_cast<double>(pantr::tolerance::get_conservative<T>()) +
                            bs::periodic_knot_allowance<T>(space, sp(y));
      const double bound = 2.0 * std::sqrt(2.0 * static_cast<double>(s.ghosts)) * budget /
                               svd.singularValues().minCoeff() +
                           static_cast<double>(std::numeric_limits<T>::epsilon());
      CHECK(bspline_test::max_difference<T>(back.ctrl.flat(), sp(y)) <= bound);
    }
  }
}

TEST_CASE_TEMPLATE("periodic projection: a non-finite control point makes its coordinate NaN", T,
                   double, float) {
  // The policy the dense solve had: the whole coordinate, wherever the point lies, and no other.
  for (const double special :
       {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity()}) {
    for (const auto& [p, m_bdy] :
         std::vector<std::pair<int, long long>>{{1, 1}, {3, 1}, {3, 3}, {6, 2}}) {
      CAPTURE(p);
      CAPTURE(m_bdy);
      const Problem<T> s = problem<T>(graded(p, 2 * p + 3), p, m_bdy, 1e-6);
      const std::vector<T> y = bspline_test::cast_all<T>(values(s.n_per * 2, 5));
      const bs::KnotsAndCtrl<T> open = bs::to_open_1d<T>(
          sp(s.periodic), p, mdview<const T, 2>(y.data(), s.n_per, 2), true, s.tol);
      // The allowance only has to exceed the seam a `float` knot vector opens (a heuristic value).
      const auto convert = [&](const pantr::NdArray<T>& net) {
        return bs::to_periodic_1d<T>(sp(s.open), p, net.template view<2>(), m_bdy, s.tol,
                                     std::nullopt, 1e-3);
      };
      const bs::KnotsAndCtrl<T> clean = convert(open.ctrl);
      // Two solves of one coordinate agree to the tier the conversion is graded on; a coordinate
      // the special value reached would be NaN.
      const double tol = static_cast<double>(pantr::tolerance::get_conservative<T>());
      for (const std::size_t bad : {std::size_t{0}, std::size_t{1}}) {
        for (std::size_t at = 0; at < s.n_open; ++at) {
          CAPTURE(special);
          CAPTURE(bad);
          CAPTURE(at);
          pantr::NdArray<T> net = open.ctrl;
          net.data()[2 * at + bad] = static_cast<T>(special);
          const bs::KnotsAndCtrl<T> got = convert(net);
          // Neither test refuses then, even with the caller's budget at zero and no allowance:
          // the clean coordinate's rounding residual would exceed it.
          CHECK_NOTHROW(static_cast<void>(bs::to_periodic_1d<T>(
              sp(s.open), p, net.template view<2>(), m_bdy, s.tol, 0.0, 0.0)));
          for (std::size_t i = 0; i < s.n_per; ++i) {
            const std::size_t other = 2 * i + 1 - bad;
            CHECK(std::isnan(got.ctrl.data()[2 * i + bad]));
            CHECK(std::abs(static_cast<double>(got.ctrl.data()[other]) -
                           static_cast<double>(clean.ctrl.data()[other])) <= tol);
          }
        }
      }
    }
  }
}

TEST_CASE("periodic projection: an end the conversion cannot close is refused clamped or not") {
  // A knot within the tolerance of a domain end, beside its `degree + 1` copies, would join their
  // class, one more than the periodic vector repeats: `to_open_1d` refuses it in a vector that is
  // not clamped, and the conversion refuses it alike in one that is.
  const double tol = 1e-6;
  const auto convert = [&](const std::vector<double>& knots) {
    const std::vector<double> net(knots.size() - 4, 1.0);
    return bs::to_periodic_1d<double>(sp(knots), 3,
                                      mdview<const double, 2>(net.data(), net.size(), 1), 1, tol);
  };
  const std::vector<double> inner{0.25, 0.5, 0.75};
  const auto with = [&](std::vector<double> left, std::vector<double> right) {
    left.insert(left.end(), inner.begin(), inner.end());
    left.insert(left.end(), right.begin(), right.end());
    return left;
  };
  const std::vector<std::vector<double>> cases{
      with({0, 0, 0, 0, 1e-9}, {1, 1, 1, 1}), with({-1, 0, 0, 0, 1e-9}, {1, 1, 1, 1}),
      with({0, 0, 0, 0}, {1 - 1e-9, 1, 1, 1, 1}), with({0, 0, 0, 0}, {1 - 1e-9, 1, 1, 1, 2})};
  for (std::size_t i = 0; i < cases.size(); ++i) {
    const std::vector<double>& knots = cases[i];
    CAPTURE(i);
    CHECK_THROWS_WITH_AS(static_cast<void>(convert(knots)),
                         doctest::Contains("is within the tolerance 1e-06 of the distinct knot"),
                         pantr::value_error);
  }
  // A fifth copy of an end: a function of no support, which no periodic function maps to.
  CHECK_THROWS_WITH_AS(static_cast<void>(convert(with({0, 0, 0, 0, 0}, {1, 1, 1, 1}))),
                       "to_periodic: the domain end 0.0 has 5 copies, more than degree + 1 = 4.",
                       pantr::value_error);
  CHECK_THROWS_WITH_AS(static_cast<void>(convert(with({0, 0, 0, 0}, {1, 1, 1, 1, 1}))),
                       "to_periodic: the domain end 1.0 has 5 copies, more than degree + 1 = 4.",
                       pantr::value_error);
  // On a vector that is not clamped the end class keeps the words of `to_open_1d`, which clamps it.
  CHECK_THROWS_WITH_AS(static_cast<void>(convert({-1, 0, 0, 0, 0, 0, 0.25, 0.5, 0.75, 1, 1, 1, 1})),
                       "to_open: the domain end 0.0 has 5 copies, more than degree + 1 = 4.",
                       pantr::value_error);
  CHECK_THROWS_WITH_AS(static_cast<void>(convert({0, 0, 0, 0, 0.25, 0.5, 0.75, 1, 1, 1, 1, 1, 2})),
                       "to_open: the domain end 1.0 has 5 copies, more than degree + 1 = 4.",
                       pantr::value_error);
  // The control: the same vectors without the extra knot convert.
  CHECK_NOTHROW(static_cast<void>(convert(with({0, 0, 0, 0}, {1, 1, 1, 1}))));
  CHECK_NOTHROW(static_cast<void>(convert(with({-1, 0, 0, 0}, {1, 1, 1, 1}))));
}

TEST_CASE("periodic projection: knots a space refuses are refused in its words") {
  // Only a direct call passes either. Knots out of order: every test of the ends and every class
  // reads a sorted vector. An interior knot of more than `degree + 1` copies, equal or within
  // `tol` of each other: a function of no support, whose column of the change of basis is zero;
  // a periodic knot vector holding it defines no space. Clamped or not, the knot is named. A
  // constant net, so that nothing else refuses.
  const double tol = 1e-9;
  const auto convert = [&](const std::vector<double>& knots, long long m_bdy) {
    const std::vector<double> net(knots.size() - 4, 1.0);
    return bs::to_periodic_1d<double>(
        sp(knots), 3, mdview<const double, 2>(net.data(), net.size(), 1), m_bdy, tol);
  };
  const std::vector<std::vector<double>> unsorted{{0, 0, 0, 0, 0.75, 0.25, 0.5, 1, 1, 1, 1},
                                                  {0, 0, 0, 0, 0.6, 0.5, 0.4, 1, 1, 1, 1},
                                                  {0, 0, 0, 0, 0.5, 0, 0.75, 1, 1, 1, 1},
                                                  {-0.2, 0, 0, 0, 0.75, 0.25, 0.5, 1, 1, 1, 1.2}};
  for (std::size_t i = 0; i < unsorted.size(); ++i) {
    CAPTURE(i);
    CHECK_THROWS_WITH_AS(static_cast<void>(convert(unsorted[i], 1)), "knots must be non-decreasing",
                         pantr::value_error);
  }
  const std::string repeated =
      "the knot 0.4 repeats 5 times at degree 3: a knot may repeat at most degree + 1 = 4 times.";
  for (const double last : {0.4, 0.4 + 1e-12}) {
    for (const auto& [lo, hi] : std::vector<std::pair<double, double>>{{0, 1}, {-0.1, 1.1}}) {
      for (long long m_bdy = 1; m_bdy <= 3; ++m_bdy) {
        CAPTURE(last);
        CAPTURE(lo);
        CAPTURE(m_bdy);
        const std::vector<double> knots{lo,  0,    0,   0, 0.2, 0.4, 0.4, 0.4,
                                        0.4, last, 0.7, 1, 1,   1,   hi};
        CHECK_THROWS_WITH_AS(static_cast<void>(convert(knots, m_bdy)), repeated.c_str(),
                             pantr::value_error);
      }
    }
  }
  // The control: four copies, `degree + 1`, convert.
  CHECK_NOTHROW(
      static_cast<void>(convert({0, 0, 0, 0, 0.2, 0.4, 0.4, 0.4, 0.4, 0.7, 1, 1, 1, 1}, 1)));
}

TEST_CASE("periodic projection: a ghost knot in the class of the domain start is refused") {
  // The ghost knots are `degree + 1 - m_bdy` at each end, and the block is cut by that count; the
  // number of periodic functions counts them from the copies of the domain start under `tol`.
  // In `float`, the period `b - a` of a domain from about 0.1 to 1000 rounds by up to half an ulp
  // of 1000, so the left ghost knot `bp - (b - a)` of a breakpoint `bp` one ulp below `b` can land
  // closer to `a` than `bp` lies to `b`: with `tol` between the two, `bp` stays a knot of its own
  // and the ghost joins the class of `a`, which then holds two knots for a boundary multiplicity
  // of one. The two counts disagree, and no periodic space holds the vector.
  const float a = 0.1005F;
  const float b = 1000.0F;
  const std::vector<float> knots{a, a, a, 500.0F, std::nextafter(b, 0.0F), b, b, b};
  const std::vector<float> net(knots.size() - 3, 1.0F);
  CHECK_THROWS_WITH_AS(
      static_cast<void>(bs::to_periodic_1d<float>(
          sp(knots), 2, mdview<const float, 2>(net.data(), net.size(), 1), 1, 4e-5)),
      "to_periodic: a ghost knot of the periodic knot vector lies within the tolerance 4e-05 of "
      "the domain start 0.1005, whose class then holds 2 knots where the boundary multiplicity is "
      "1; no periodic space holds that vector. Moving the breakpoint next to the seam farther than "
      "the tolerance plus the rounding of the period away from it, or using double precision, "
      "avoids it.",
      pantr::value_error);
  // Two ghost knots (degree 2, `g = 2`): the breakpoint one ulp below `b`, repeated, shifts to two
  // ghost knots under `tol` from `a`, and the class holds three knots for a multiplicity of one.
  const std::vector<float> twice{a, a, a, 500.0F, std::nextafter(b, 0.0F), std::nextafter(b, 0.0F),
                                 b, b, b};
  const std::vector<float> net_twice(twice.size() - 3, 1.0F);
  CHECK_THROWS_WITH_AS(
      static_cast<void>(bs::to_periodic_1d<float>(
          sp(twice), 2, mdview<const float, 2>(net_twice.data(), net_twice.size(), 1), 1, 4e-5)),
      "to_periodic: a ghost knot of the periodic knot vector lies within the tolerance 4e-05 of "
      "the domain start 0.1005, whose class then holds 3 knots where the boundary multiplicity is "
      "1; no periodic space holds that vector. Moving the breakpoint next to the seam farther than "
      "the tolerance plus the rounding of the period away from it, or using double precision, "
      "avoids it.",
      pantr::value_error);
}

TEST_CASE("periodic projection: a ghost knot in the class of the domain end is refused") {
  // The mirror of the test above: the right ghost knot `bp + (b - a)` of the breakpoint `bp` next
  // to the seam can round into the class of the domain end `b`, which then holds two knots for a
  // boundary multiplicity of one, and the vector defines no periodic space (`BsplineSpace1D`
  // refuses it). Here `bp` lies just over `tol` from `a`, so it is a knot of its own, and the
  // period `b - a` rounds up by an ulp of 1000: the ghost lands under `tol` from `b`.
  const float a = 1.28141391F;
  const float b = 1000.0F;
  const double tol = 0.000953674316;
  const auto convert = [&](float bp) {
    const std::vector<float> knots{a, a, bp, 560.359314F, b, b};
    const std::vector<float> net(knots.size() - 2, 1.0F);
    return bs::to_periodic_1d<float>(sp(knots), 1,
                                     mdview<const float, 2>(net.data(), net.size(), 1), 1, tol);
  };
  CHECK_THROWS_WITH_AS(
      static_cast<void>(convert(1.28236949F)),
      "to_periodic: a ghost knot of the periodic knot vector lies within the tolerance "
      "0.000953674316 of the domain end 1000.0, whose class then holds 2 knots where the boundary "
      "multiplicity is 1; no periodic space holds that vector. Moving the breakpoint next to the "
      "seam farther than the tolerance plus the rounding of the period away from it, or using "
      "double precision, avoids it.",
      pantr::value_error);
  // The control: the breakpoint farther from the seam converts.
  CHECK_NOTHROW(static_cast<void>(convert(1.29F)));
}

TEST_CASE("periodic projection: an end class a space holds is not refused") {
  // A space holds a periodic vector whose seam classes each hold at most `degree` knots
  // (`check_periodic_seam`), equal or not. Here the right ghost knot of a breakpoint just over
  // `tol` above `a` rounds into the class of `b`, which then holds two knots at degree 2 for a
  // boundary multiplicity of one: a space holds that vector, so the conversion is not refused.
  // Oracle: `BsplineSpace1D::from_state` at the same tolerance, the space the knot insertion
  // builds from the result.
  const double tol = 1.7763568394002505e-15;
  const std::vector<double> knots{0, 0, 0, 1.788240310362925e-15, 0.1652942535149074, 1, 1, 1};
  const std::vector<double> net(knots.size() - 3, 1.0);
  const auto per = bs::to_periodic_1d<double>(
      sp(knots), 2, mdview<const double, 2>(net.data(), net.size(), 1), 1, tol);
  CHECK_NOTHROW(static_cast<void>(
      bs::BsplineSpace1D<double>::from_state(std::span<const double>(per.knots), 2, true, tol)));
}

TEST_CASE("periodic projection: the residual of periodic data is within the tier at every degree") {
  // The tier the closure budget grades with, 4096 eps times the larger of the two nets' magnitudes,
  // is observed, not proved, to cover the solve (`closure_deviation_budget`): held here up to the
  // largest degree elevation admits, at the largest block (`m_bdy = 1`, `g = degree`), for few and
  // many control points. Dyadic knots, so the periodic vector is periodic exactly and the open form
  // carries no knot defect. Oracle for `M x`: `to_open_1d` of the periodic points, no solver.
  const double tier = static_cast<double>(pantr::tolerance::get_conservative<double>());
  for (const int p : {1, 2, 3, 4, 5, 6, 8, 12, 20, 30, 40, 61}) {
    int few = 4;
    while (few < 2 * p + 2) {
      few *= 2;
    }
    for (const int intervals : {few, p <= 8 ? 1 << 14 : 1 << 11}) {
      CAPTURE(p);
      CAPTURE(intervals);
      std::vector<bspline_test::KnotRun> runs;
      for (int i = 1; i < intervals; ++i) {
        runs.push_back({static_cast<double>(i) / static_cast<double>(intervals),
                        i % 3 == 0 ? (std::min)(2, p) : 1});
      }
      const Problem<double> s = problem<double>(bspline_test::clamped_runs(p, runs), p, 1, 1e-12);
      // Scaled by 1/3: `values` are multiples of 1/64, which dyadic knots would combine exactly.
      std::vector<double> y = values(s.n_per * 2, 11);
      for (double& v : y) {
        v /= 3.0;
      }
      const auto open_of = [&](std::span<const double> x) {
        return bs::to_open_1d<double>(sp(s.periodic), p,
                                      mdview<const double, 2>(x.data(), s.n_per, 2), true, s.tol);
      };
      const bs::KnotsAndCtrl<double> open = open_of(sp(y));
      REQUIRE(open.knots == s.open);
      const bs::KnotsAndCtrl<double> back =
          bs::to_periodic_1d<double>(sp(open.knots), p, open.ctrl.template view<2>(), 1, s.tol,
                                     std::numeric_limits<double>::infinity());
      const bs::KnotsAndCtrl<double> again = open_of(back.ctrl.flat());
      const double size = (std::max)(bs::control_point_magnitude<double>(open.ctrl.flat()),
                                     bs::control_point_magnitude<double>(back.ctrl.flat()));
      CHECK(bspline_test::max_difference<double>(again.ctrl.flat(), open.ctrl.flat()) <=
            tier * size);
    }
  }
}

TEST_CASE("periodic projection: a net periodic but in its second coordinate is refused") {
  // Every curve has several coordinates; the seam and the closure are tested in each. Oracle: the
  // first coordinate of a periodic curve's open form, with the second broken by more than the
  // budget, at its end point (an open seam) or at its second point (a kink at the seam).
  const Problem<double> s = problem<double>(graded(3, 9), 3, 1, 1e-9);
  const std::vector<double> y = values(s.n_per * 2, 3);
  const bs::KnotsAndCtrl<double> open = bs::to_open_1d<double>(
      sp(s.periodic), 3, mdview<const double, 2>(y.data(), s.n_per, 2), true, s.tol);
  const bs::BsplineSpace1D<double> space(sp(s.periodic), 3, true);
  const double allowance = bs::periodic_knot_allowance<double>(space, sp(y));
  const auto convert = [&](const pantr::NdArray<double>& net) {
    return bs::to_periodic_1d<double>(sp(s.open), 3, net.template view<2>(), 1, s.tol, std::nullopt,
                                      allowance);
  };
  CHECK_NOTHROW(static_cast<void>(convert(open.ctrl)));
  pantr::NdArray<double> seam = open.ctrl;
  seam.data()[2 * (s.n_open - 1) + 1] += 1e-3;
  CHECK_THROWS_WITH_AS(static_cast<void>(convert(seam)),
                       doctest::Contains("The B-spline is not periodic."), pantr::value_error);
  pantr::NdArray<double> kink = open.ctrl;
  kink.data()[2 * 1 + 1] += 1e-3;
  CHECK_THROWS_WITH_AS(static_cast<void>(convert(kink)),
                       doctest::Contains("does not have sufficient smoothness at the seam"),
                       pantr::value_error);
}

TEST_CASE("periodic projection: the closure budget refuses just outside it and not inside") {
  // Dyadic knots and a periodic net, so the open form is periodic to rounding far below the budget.
  // A perturbation `d` of the second open point leaves the residual `d (I - P) e_1` on the block,
  // `P` the projection onto its columns: `d rho`, `rho = max |(I - P) e_1|` from the dense matrix's
  // Householder QR (the oracle). Placed at a quarter of the budget and at four times it, the
  // rounding (a few epsilons of the net) cannot move either across. The net is scaled by powers of
  // two (exactly), so that a budget not taken to the coordinate's units moves past one of the two
  // factors; and a caller's budget above the floor is held the same way.
  const Problem<double> s = dyadic_cubic();
  const std::vector<double> y = values(s.n_per, 2);
  const bs::KnotsAndCtrl<double> open = bs::to_open_1d<double>(
      sp(s.periodic), 3, mdview<const double, 2>(y.data(), s.n_per, 1), true, s.tol);
  const double rho = second_point_gain(s);
  REQUIRE(rho > 0.1);
  const double floor = static_cast<double>(pantr::tolerance::get_conservative<double>()) *
                       bs::control_point_magnitude<double>(sp(y));
  for (const auto& [e, caller, factor, refused] :
       std::vector<std::tuple<int, double, double, bool>>{{0, 0.0, 0.25, false},
                                                          {0, 0.0, 4.0, true},
                                                          {-1000, 0.0, 0.25, false},
                                                          {-1000, 0.0, 4.0, true},
                                                          {1000, 0.0, 0.25, false},
                                                          {1000, 0.0, 4.0, true},
                                                          {0, 100.0, 0.25, false},
                                                          {0, 100.0, 4.0, true},
                                                          {-1000, 100.0, 0.25, false},
                                                          {-1000, 100.0, 4.0, true}}) {
    CAPTURE(e);
    CAPTURE(caller);
    CAPTURE(factor);
    // The caller's budget, when given, is `caller` floors: it replaces the floor.
    const double budget = std::ldexp(caller > 0.0 ? caller * floor : floor, e);
    pantr::NdArray<double> net = open.ctrl;
    for (std::size_t i = 0; i < s.n_open; ++i) {
      net.data()[i] = std::ldexp(net.data()[i], e);
    }
    net.data()[1] += factor * budget / rho;
    const auto convert = [&] {
      return bs::to_periodic_1d<double>(
          sp(s.open), 3, net.template view<2>(), 1, s.tol,
          caller > 0.0 ? std::optional<double>(budget) : std::nullopt);
    };
    if (refused) {
      CHECK_THROWS_WITH_AS(static_cast<void>(convert()), doctest::Contains("exceeds tolerance"),
                           pantr::value_error);
    } else {
      CHECK_NOTHROW(static_cast<void>(convert()));
    }
  }
}

TEST_CASE_TEMPLATE(
    "periodic projection: each coordinate is graded in its own units by the whole net", T, double,
    float) {
  // Both budgets are relative to the magnitude of the whole net, each taken to the units of the
  // coordinate it grades. A net of two coordinates `2^60` apart, its open form periodic to
  // rounding: a move of either coordinate by a quarter of a budget converts and by four times it
  // refuses, at the second point (residual `d rho`, `second_point_gain`) and at the last (the
  // seam), whichever coordinate comes first. A budget taken to another coordinate's units is off by
  // `2^60` and moves past one of the two factors. In `float` the budgets are those of `float`: the
  // net is of multiples of 1/64 on dyadic knots, so its open form is periodic to a few `float`
  // epsilons, far below a quarter of a budget of 4096 of them.
  const Problem<T> s = dyadic_cubic<T>();
  const std::vector<T> y = bspline_test::cast_all<T>(values(s.n_per, 2));
  const bs::KnotsAndCtrl<T> open =
      bs::to_open_1d<T>(sp(s.periodic), 3, mdview<const T, 2>(y.data(), s.n_per, 1), true, s.tol);
  const double rho = second_point_gain(s);
  REQUIRE(rho > 0.1);
  // The larger coordinate is the open form at unit scale, so these are the whole net's budgets.
  const double closure = static_cast<double>(pantr::tolerance::get_conservative<T>()) *
                         bs::control_point_magnitude<T>(sp(y));
  const double seam = bs::seam_deviation_budget<T>(open.ctrl.flat());
  for (const bool small_first : {false, true}) {
    for (const std::size_t moved : {std::size_t{0}, std::size_t{1}}) {
      for (const Site site : {Site::closure, Site::seam}) {
        for (const double factor : {0.25, 4.0}) {
          CAPTURE(small_first);
          CAPTURE(moved);
          CAPTURE(site == Site::seam);
          CAPTURE(factor);
          const std::size_t big = small_first ? 1 : 0;
          std::vector<T> net(s.n_open * 2);
          for (std::size_t i = 0; i < s.n_open; ++i) {
            net[2 * i + big] = open.ctrl.data()[i];
            net[2 * i + 1 - big] = std::ldexp(open.ctrl.data()[i], -60);
          }
          const std::size_t at = site == Site::closure ? 2 * 1 + moved : 2 * (s.n_open - 1) + moved;
          const double move = site == Site::closure ? factor * closure / rho : factor * seam;
          net[at] = static_cast<T>(static_cast<double>(net[at]) + move);
          const auto convert = [&] {
            return bs::to_periodic_1d<T>(sp(s.open), 3, mdview<const T, 2>(net.data(), s.n_open, 2),
                                         1, s.tol);
          };
          if (factor > 1.0) {
            CHECK_THROWS_WITH_AS(static_cast<void>(convert()), doctest::Contains(refusal_at(site)),
                                 pantr::value_error);
          } else {
            CHECK_NOTHROW(static_cast<void>(convert()));
          }
        }
      }
    }
  }
}

TEST_CASE("periodic projection: a knot allowance is in control-point units at every scale") {
  // `knot_allowance` is a control-point distance, added to both budgets: with the net scaled by
  // `2^e`, an allowance of a hundred budgets at that scale moves both refusals out a hundredfold.
  // Moves of a quarter of the sum and of four times it, as above; an allowance not taken to the
  // coordinate's units is off by `2^e` and moves past one of the two at `e = -1000` or `1000`.
  const Problem<double> s = dyadic_cubic();
  const std::vector<double> y = values(s.n_per, 2);
  const bs::KnotsAndCtrl<double> open = bs::to_open_1d<double>(
      sp(s.periodic), 3, mdview<const double, 2>(y.data(), s.n_per, 1), true, s.tol);
  const double rho = second_point_gain(s);
  REQUIRE(rho > 0.1);
  const double closure = static_cast<double>(pantr::tolerance::get_conservative<double>()) *
                         bs::control_point_magnitude<double>(sp(y));
  const double seam = bs::seam_deviation_budget<double>(open.ctrl.flat());
  for (const int e : {0, -1000, 1000}) {
    for (const Site site : {Site::closure, Site::seam}) {
      for (const double factor : {0.25, 4.0}) {
        CAPTURE(e);
        CAPTURE(site == Site::seam);
        CAPTURE(factor);
        const double budget = std::ldexp(site == Site::closure ? closure : seam, e);
        const double allowance = 100.0 * budget;
        pantr::NdArray<double> net = open.ctrl;
        for (std::size_t i = 0; i < s.n_open; ++i) {
          net.data()[i] = std::ldexp(net.data()[i], e);
        }
        if (site == Site::closure) {
          net.data()[1] += factor * (budget + allowance) / rho;
        } else {
          net.data()[s.n_open - 1] += factor * (budget + allowance);
        }
        const auto convert = [&] {
          return bs::to_periodic_1d<double>(sp(s.open), 3, net.template view<2>(), 1, s.tol,
                                            std::nullopt, allowance);
        };
        if (factor > 1.0) {
          CHECK_THROWS_WITH_AS(static_cast<void>(convert()), doctest::Contains(refusal_at(site)),
                               pantr::value_error);
        } else {
          CHECK_NOTHROW(static_cast<void>(convert()));
        }
      }
    }
  }
}

TEST_CASE("periodic projection: a non-finite coordinate leaves every seam unrefused") {
  // The policy of `to_periodic_1d`: a NaN or an infinity makes the net's magnitude, and so the seam
  // budget of every coordinate, NaN or infinite, and no coordinate is refused. Oracle: the same net
  // without the special value, its second coordinate's seam open by far more than the budget, is
  // refused (the control); with it, it converts, the special value's coordinate NaN throughout.
  const Problem<double> s = dyadic_cubic();
  const std::vector<double> y = values(s.n_per * 2, 5);
  const bs::KnotsAndCtrl<double> open = bs::to_open_1d<double>(
      sp(s.periodic), 3, mdview<const double, 2>(y.data(), s.n_per, 2), true, s.tol);
  pantr::NdArray<double> net = open.ctrl;
  net.data()[2 * (s.n_open - 1) + 1] += 1e-3;
  const auto convert = [&](const pantr::NdArray<double>& c) {
    return bs::to_periodic_1d<double>(sp(s.open), 3, c.template view<2>(), 1, s.tol);
  };
  CHECK_THROWS_WITH_AS(static_cast<void>(convert(net)),
                       doctest::Contains("The B-spline is not periodic."), pantr::value_error);
  for (const double special :
       {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity()}) {
    CAPTURE(special);
    pantr::NdArray<double> bad = net;
    bad.data()[2 * 4] = special;
    const bs::KnotsAndCtrl<double> got = convert(bad);
    for (std::size_t i = 0; i < s.n_per; ++i) {
      CHECK(std::isnan(got.ctrl.data()[2 * i]));
    }
  }
}

TEST_CASE("periodic projection: degree copies of each end are not clamped and convert") {
  // The frontier of the clamped test, `degree + 1` equal knots at an end. A periodic vector whose
  // breakpoints beside the seam have multiplicity `degree` holds each of its ghost knots `degree`
  // times, one copy short of clamped at both ends. Read as an open vector over the wrapped net, it
  // defines the periodic spline on the domain, and converts back to that vector and those points
  // (oracle: the points it was built from, no solver). Taken for a clamped vector, its rows would
  // be read as those of another.
  const Problem<double> s =
      problem<double>(bspline_test::clamped_runs(3, {{0.25, 3}, {0.5, 1}, {0.75, 3}}), 3, 1, 1e-9);
  const std::vector<double>& knots = s.periodic;
  REQUIRE(knots[0] == knots[2]);
  REQUIRE(knots[2] != knots[3]);
  REQUIRE(knots[knots.size() - 1] == knots[knots.size() - 3]);
  REQUIRE(knots[knots.size() - 3] != knots[knots.size() - 4]);
  // Scaled by 1/3: `values` are multiples of 1/64, which dyadic knots would combine exactly.
  std::vector<double> y = values(s.n_per, 6);
  for (double& v : y) {
    v /= 3.0;
  }
  const std::size_t n_full = knots.size() - 4;
  std::vector<double> wrapped(n_full);
  for (std::size_t i = 0; i < n_full; ++i) {
    wrapped[i] = y[i % s.n_per];
  }
  const bs::KnotsAndCtrl<double> back = bs::to_periodic_1d<double>(
      sp(knots), 3, mdview<const double, 2>(wrapped.data(), n_full, 1), 1, s.tol);
  CHECK(back.knots == s.periodic);
  // As the recovery test above, with no knot allowance: dyadic knots are periodic exactly.
  const Eigen::JacobiSVD<MatrixXd> svd(dense_matrix(s));
  const double bound = 2.0 * std::sqrt(2.0 * static_cast<double>(s.ghosts)) *
                           static_cast<double>(pantr::tolerance::get_conservative<double>()) /
                           svd.singularValues().minCoeff() +
                       kEps;
  CHECK(bspline_test::max_difference<double>(back.ctrl.flat(), sp(y)) <= bound);
}

TEST_CASE_TEMPLATE("periodic projection: a periodic net converts at every finite scale", T, double,
                   float) {
  // Each coordinate is solved and graded in units of a power of two near its own magnitude, so the
  // round trip of the recovery test above holds with the net scaled by a power of two next to the
  // largest finite value or below the smallest normal one, where the budget used to underflow to
  // zero. The open form is made exact, so that scaling it is too: degree 2 on uniform dyadic knots,
  // whose Oslo weights are dyadic (denominators of one and two spans), on a net of multiples of
  // 1/64, short enough in mantissa to keep every bit below the smallest normal number. (An open
  // form computed there carries an absolute rounding, which no budget relative to the net covers.)
  // And a coordinate next to one 2^(max_exp - min_exp) times larger converts as it does alone.
  const Problem<T> s = problem<T>(
      bspline_test::clamped_runs(
          2, {{0.125, 1}, {0.25, 1}, {0.375, 1}, {0.5, 1}, {0.625, 1}, {0.75, 1}, {0.875, 1}}),
      2, 1, 1e-6);
  const int max_exp = std::numeric_limits<T>::max_exponent;
  const int min_exp = std::numeric_limits<T>::min_exponent;
  const std::vector<T> y = bspline_test::cast_all<T>(values(s.n_per, 9));
  const bs::KnotsAndCtrl<T> open =
      bs::to_open_1d<T>(sp(s.periodic), 2, mdview<const T, 2>(y.data(), s.n_per, 1), true, s.tol);
  const Eigen::JacobiSVD<MatrixXd> svd(dense_matrix(s));
  const double budget = static_cast<double>(pantr::tolerance::get_conservative<T>());
  const double bound = 2.0 * std::sqrt(2.0 * static_cast<double>(s.ghosts)) * budget /
                           svd.singularValues().minCoeff() +
                       static_cast<double>(std::numeric_limits<T>::epsilon());
  // The open form at unit scale, scaled per coordinate: exact, as said above.
  const auto convert = [&](const std::vector<int>& exps) {
    const std::size_t cols = exps.size();
    std::vector<T> scaled(s.n_open * cols);
    for (std::size_t i = 0; i < s.n_open; ++i) {
      for (std::size_t j = 0; j < cols; ++j) {
        scaled[i * cols + j] = std::ldexp(open.ctrl.data()[i], exps[j]);
        REQUIRE(std::ldexp(scaled[i * cols + j], -exps[j]) == open.ctrl.data()[i]);
      }
    }
    return bs::to_periodic_1d<T>(sp(open.knots), 2,
                                 mdview<const T, 2>(scaled.data(), s.n_open, cols), 1, s.tol)
        .ctrl;
  };
  // Above `max / sqrt(2 g)` a solve unscaled can overflow; below `2^-1034` the double budget
  // underflowed (a `float` one is formed in `double` and cannot).
  const int tiny = min_exp - (std::is_same_v<T, double> ? 20 : 10);
  for (const int e : {0, max_exp - 1, tiny}) {
    CAPTURE(e);
    const pantr::NdArray<T> back = convert({e});
    for (std::size_t i = 0; i < s.n_per; ++i) {
      // In the coordinate's units: the difference of two multiples of `2^e` is exact, and so is
      // its scaling back, where `bound * 2^e` would underflow.
      CHECK(std::ldexp(std::abs(static_cast<double>(back.data()[i]) -
                                std::ldexp(static_cast<double>(y[i]), e)),
                       -e) <= bound);
    }
  }
  // A constant net next to the largest finite value. The sums of the solve add terms of one sign,
  // which overflowed a solve in the net's own units (the net above has terms of both signs, which
  // cancel). Oracle: the constant itself, which every periodic space reproduces.
  {
    const T top = std::ldexp(T{1}, max_exp - 1);
    const std::vector<T> flat(s.n_open, top);
    const bs::KnotsAndCtrl<T> back = bs::to_periodic_1d<T>(
        sp(open.knots), 2, mdview<const T, 2>(flat.data(), s.n_open, 1), 1, s.tol);
    for (std::size_t i = 0; i < s.n_per; ++i) {
      CHECK(
          std::ldexp(std::abs(static_cast<double>(back.ctrl.data()[i]) - static_cast<double>(top)),
                     1 - max_exp) <= bound);
    }
  }
  const pantr::NdArray<T> alone = convert({tiny});
  const pantr::NdArray<T> mixed = convert({max_exp - 1, tiny});
  for (std::size_t i = 0; i < s.n_per; ++i) {
    CHECK(std::ldexp(std::abs(static_cast<double>(mixed.data()[2 * i]) -
                              std::ldexp(static_cast<double>(y[i]), max_exp - 1)),
                     1 - max_exp) <= bound);
    CHECK(std::ldexp(std::abs(static_cast<double>(mixed.data()[2 * i + 1]) -
                              static_cast<double>(alone.data()[i])),
                     -tiny) <= bound);
  }
}

TEST_CASE_TEMPLATE("periodic projection: a periodic point past the largest finite value is refused",
                   T, double, float) {
  // For `float` the comparison runs before the cast, which is undefined out of range.
  // A finite open net whose least-squares solution exceeds the largest finite value of `T`. On the
  // block rows other than the two ends, the signs of the row of the block's pseudo-inverse with the
  // largest absolute sum `a > 1` over them (from the dense matrix's Householder QR, the oracle)
  // give a vector the solve amplifies by `a`; scaled to 0.99 of the largest value, its solution
  // passes it when `0.99 a > 1`. The ends are zero, so the seam test passes, and the closure test
  // is lifted (an approximate caller): only the overflow refuses it.
  bool found = false;
  for (const int p : {3, 5, 8}) {
    for (long long m_bdy = 1; m_bdy <= 2 && !found; ++m_bdy) {
      const Problem<T> s = problem<T>(graded(p, 2 * p + 1), p, m_bdy, 1e-6);
      const MatrixXd m = dense_matrix(s);
      const Eigen::HouseholderQR<MatrixXd> qr(m);
      std::vector<std::size_t> rows;
      for (std::size_t k = 1; k < s.ghosts; ++k) {
        rows.push_back(k);
        rows.push_back(s.n_open - 1 - k);
      }
      // The pseudo-inverse's columns on those rows.
      MatrixXd pinv(m.cols(), static_cast<Index>(rows.size()));
      for (std::size_t c = 0; c < rows.size(); ++c) {
        Eigen::VectorXd e = Eigen::VectorXd::Zero(m.rows());
        e(static_cast<Index>(rows[c])) = 1.0;
        pinv.col(static_cast<Index>(c)) = qr.solve(e);
      }
      Index best = 0;
      const double a = pinv.cwiseAbs().rowwise().sum().maxCoeff(&best);
      if (0.99 * a <= 1.01) {
        continue;
      }
      found = true;
      CAPTURE(p);
      CAPTURE(m_bdy);
      CAPTURE(a);
      const auto convert = [&](double size) {
        std::vector<T> net(s.n_open, T{0});
        for (std::size_t c = 0; c < rows.size(); ++c) {
          net[rows[c]] = static_cast<T>(pinv(best, static_cast<Index>(c)) < 0.0 ? -size : size);
        }
        return bs::to_periodic_1d<T>(sp(s.open), p, mdview<const T, 2>(net.data(), s.n_open, 1),
                                     m_bdy, s.tol, std::numeric_limits<double>::infinity());
      };
      CHECK_THROWS_WITH_AS(
          static_cast<void>(convert(0.99 * static_cast<double>(std::numeric_limits<T>::max()))),
          doctest::Contains("amplifies them past the largest finite value"), pantr::value_error);
      // The control: the same net with a solution of about half the largest double converts.
      CHECK_NOTHROW(
          static_cast<void>(convert(0.5 * static_cast<double>(std::numeric_limits<T>::max()) / a)));
    }
  }
  REQUIRE(found);
}

TEST_CASE("periodic projection: the seam budget refuses just outside it and not inside") {
  // A periodic net's open form on dyadic knots, its ends equal to rounding far below the budget.
  // Its last point moved by a quarter of the seam budget converts (the closure residual it leaves
  // is at most that move, below the closure budget); moved by four times it, the seam test refuses.
  // At three scales of the net, by powers of two (exact), as the closure test above.
  const Problem<double> s = dyadic_cubic();
  const std::vector<double> y = values(s.n_per, 2);
  const bs::KnotsAndCtrl<double> open = bs::to_open_1d<double>(
      sp(s.periodic), 3, mdview<const double, 2>(y.data(), s.n_per, 1), true, s.tol);
  const double unit_budget = bs::seam_deviation_budget<double>(open.ctrl.flat());
  for (const auto& [e, factor, refused] :
       std::vector<std::tuple<int, double, bool>>{{0, 0.25, false},
                                                  {0, 4.0, true},
                                                  {-1000, 0.25, false},
                                                  {-1000, 4.0, true},
                                                  {1000, 0.25, false},
                                                  {1000, 4.0, true}}) {
    CAPTURE(e);
    CAPTURE(factor);
    pantr::NdArray<double> net = open.ctrl;
    for (std::size_t i = 0; i < s.n_open; ++i) {
      net.data()[i] = std::ldexp(net.data()[i], e);
    }
    net.data()[s.n_open - 1] += factor * std::ldexp(unit_budget, e);
    const auto convert = [&] {
      return bs::to_periodic_1d<double>(sp(s.open), 3, net.template view<2>(), 1, s.tol);
    };
    if (refused) {
      CHECK_THROWS_WITH_AS(static_cast<void>(convert()),
                           doctest::Contains("The B-spline is not periodic."), pantr::value_error);
    } else {
      CHECK_NOTHROW(static_cast<void>(convert()));
    }
  }
}

TEST_CASE("periodic projection: fewer periodic functions than degree + 1 are refused") {
  // One Bezier interval closed at C^(p-1): one periodic function, which no periodic space of
  // degree p holds and whose block would overlap the identity. Refused in the words of the space
  // that would refuse it: at degree 1 the vector is ordered but too short; above, its ghost knots
  // run backwards.
  for (const auto& [p, message] :
       std::vector<std::pair<int, const char*>>{{1, "Not enough knots for the specified degree"},
                                                {3, "knots must be non-decreasing"},
                                                {5, "knots must be non-decreasing"}}) {
    CAPTURE(p);
    const std::vector<double> knots = bspline_test::clamped_runs(p, {});
    const std::vector<double> net(static_cast<std::size_t>(p) + 1, 1.0);
    CHECK_THROWS_WITH_AS(
        static_cast<void>(bs::to_periodic_1d<double>(
            sp(knots), p, mdview<const double, 2>(net.data(), net.size(), 1), 1, 1e-9)),
        doctest::Contains(message), pantr::value_error);
  }
}

TEST_CASE("periodic projection: a zero coordinate stays zero") {
  // A planar curve with its third coordinate zero, and a net of zeros: a zero coordinate has no
  // magnitude to take a unit from, and is solved in units of one. Oracle: zero, exactly (the
  // solve of a zero right-hand side is zero), beside the round trip of the other coordinates.
  const Problem<double> s = problem<double>(graded(3, 9), 3, 1, 1e-9);
  const std::vector<double> y = values(s.n_per * 2, 4);
  std::vector<double> y3(s.n_per * 3, 0.0);
  for (std::size_t i = 0; i < s.n_per; ++i) {
    y3[3 * i] = y[2 * i];
    y3[3 * i + 1] = y[2 * i + 1];
  }
  const bs::KnotsAndCtrl<double> open = bs::to_open_1d<double>(
      sp(s.periodic), 3, mdview<const double, 2>(y3.data(), s.n_per, 3), true, s.tol);
  const bs::KnotsAndCtrl<double> back =
      bs::to_periodic_1d<double>(sp(s.open), 3, open.ctrl.template view<2>(), 1, s.tol);
  for (std::size_t i = 0; i < s.n_per; ++i) {
    CHECK(back.ctrl.data()[3 * i + 2] == 0.0);
    CHECK(std::abs(back.ctrl.data()[3 * i] - y3[3 * i]) <= 1e-12);
  }
  const std::vector<double> zeros(s.n_open * 2, 0.0);
  const bs::KnotsAndCtrl<double> none = bs::to_periodic_1d<double>(
      sp(s.open), 3, mdview<const double, 2>(zeros.data(), s.n_open, 2), 1, s.tol);
  for (std::size_t i = 0; i < s.n_per * 2; ++i) {
    CHECK(none.ctrl.data()[i] == 0.0);
  }
}

TEST_CASE("periodic projection: control points not matching the knots are refused") {
  // One row short and one too many, on clamped knots and on knots that are not: refused before
  // the clamp or the solve reads a row that is not there.
  const Problem<double> s = problem<double>(graded(3, 9), 3, 1, 1e-9);
  std::vector<double> unclamped(s.open.begin() + 1, s.open.end() - 1);
  for (const std::vector<double>& knots : {s.open, unclamped}) {
    const std::size_t rows = knots.size() - 4;
    for (const std::size_t n : {rows - 1, rows + 1}) {
      CAPTURE(knots.size());
      CAPTURE(n);
      const std::vector<double> net(n, 1.0);
      CHECK_THROWS_WITH_AS(static_cast<void>(bs::to_periodic_1d<double>(
                               sp(knots), 3, mdview<const double, 2>(net.data(), n, 1), 1, s.tol)),
                           doctest::Contains("control-point rows do not match"),
                           pantr::value_error);
    }
  }
}
