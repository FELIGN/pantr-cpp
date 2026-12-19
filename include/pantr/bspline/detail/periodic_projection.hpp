/// @file periodic_projection.hpp
/// @brief The least-squares problem that takes a clamped control net to periodic form: the rows of
/// its matrix by their nonzeros, and its solution by a dense QR of the one block that is not the
/// identity.
///
/// `bspline::to_periodic_1d` solves `M x = b`, `M = oslo W`, with one row per clamped control point
/// and one column per periodic one: `oslo` takes the ghost-extended periodic basis to the clamped
/// one, and `W` adds its column `n_per + i` onto column `i`.
///
/// **The block.** The clamped vector is the ghost-extended periodic one with the domain's ends in
/// place of the `g = degree + 1 - m_bdy` ghost knots at each end. The two agree but for those
/// knots, so, with `n_per > degree` as in every periodic space, the functions with an index in
/// `[g, n_per)` are the same in both bases. Such a function has a unit column in `oslo`, and a unit
/// row too, since the entries are non-negative with unit row sums. So `oslo` is block diagonal:
/// `(g, g)`, the identity, `(g, g)`. Its last `g` columns are the ones `W` folds, onto the first
/// `g`: `M` is the identity on the columns `[g, n_per)` and, on the first `g`, a dense block of `2
/// g` rows, the first and the last of the clamped form. `oslo_band` gives those zeros and ones
/// exactly: each is a difference of equal knots or a quotient of equal differences. The
/// least-squares problem splits accordingly: the coefficients `[g, n_per)` are the right-hand
/// side's, and the first `g` solve the `2 g` by `g` block alone.
#pragma once

#include "pantr/bspline/detail/oslo.hpp"
#include "pantr/core/mdspan.hpp"
#include "pantr/core/scalar.hpp"

#include <Eigen/Core>
#include <Eigen/QR>

#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace pantr::bspline::detail {

/// The rows of `M = oslo W`, by their nonzeros.
///
/// Attributes:
///     start (std::vector<std::size_t>): `n_per + ghosts + 1` entries; row `r` holds the nonzeros
///         `[start[r], start[r + 1])`.
///     cols (std::vector<std::size_t>): The column of each nonzero, in `[0, n_per)`.
///     values (std::vector<double>): The nonzeros.
///     n_per (std::size_t): Columns of `M`.
///     ghosts (std::size_t): `g`, the ghost knots at each end: the block is the first `g` and the
///         last `g` rows, on the first `g` columns.
struct PeriodicRows {
  std::vector<std::size_t> start;
  std::vector<std::size_t> cols;
  std::vector<double> values;
  std::size_t n_per = 0;
  std::size_t ghosts = 0;

  /// Get the number of rows.
  [[nodiscard]] std::size_t rows() const { return start.size() - 1; }
};

/// Compute the rows of the periodic change of basis.
///
/// The Oslo matrix from the ghost-extended periodic knot vector to its clamped form, one row at a
/// time in the storage type, its columns folded by `W` in `double`.
///
/// Args:
///     degree (int): Degree, `>= 1`.
///     t_per (std::span<const T>): The periodic knot vector, ghost knots included.
///     clamped (std::span<const T>): `t_per` with the domain's ends in place of its ghost knots.
///     n_per (std::size_t): Number of periodic functions, more than `degree`.
///
/// Returns:
///     PeriodicRows: One row per function of the clamped knot vector, `n_per + g` of them.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed).
template <StorageFloat T>
[[nodiscard]] PeriodicRows periodic_rows(int degree, std::span<const T> t_per,
                                         std::span<const T> clamped, std::size_t n_per) {
  const std::size_t width = static_cast<std::size_t>(degree) + 1;
  const std::size_t n_full = t_per.size() - width;
  const OsloRows<T> oslo = oslo_rows<T>(degree, t_per, clamped);

  std::vector<std::size_t> start;
  std::vector<std::size_t> cols;
  std::vector<double> values;
  start.reserve(n_full + 1);
  start.push_back(0);
  for (std::size_t r = 0; r < n_full; ++r) {
    const T* alpha = oslo.alphas.data() + r * width;
    const std::int64_t base = oslo.first_col[r];
    for (std::size_t l = 0; l < width; ++l) {
      const std::int64_t col = base + static_cast<std::int64_t>(l);
      if (0 <= col && col < static_cast<std::int64_t>(n_full) && alpha[l] != static_cast<T>(0)) {
        cols.push_back(static_cast<std::size_t>(col) % n_per);
        values.push_back(static_cast<double>(alpha[l]));
      }
    }
    start.push_back(cols.size());
  }
  return PeriodicRows{.start = std::move(start),
                      .cols = std::move(cols),
                      .values = std::move(values),
                      .n_per = n_per,
                      .ghosts = n_full - n_per};
}

/// Solve `M x = b` in the least-squares sense, `M` held by its nonzeros.
///
/// The rows `[g, n_per)` of `x` are those of `b`, `M` being the identity there; the first `g` are
/// the least-squares solution of the `2 g` by `g` block, by Eigen's Householder QR and a triangular
/// solve. The block is taken from the nonzeros of its rows in the first `g` columns: the others are
/// zero (see the file comment), and the residual `periodic_residual` forms from every nonzero is
/// what would show it if they were not. Time `O(n c + g^3 + g^2 c)` and memory `O(g (g + c))`
/// beyond the result, for `n` rows and `c` right-hand sides.
///
/// Args:
///     m (const PeriodicRows&): The rows of `M`.
///     b (mdview<const T, 2>): The right-hand sides, extents `(m.rows(), c)`, read in `double`.
///
/// Returns:
///     std::vector<double>: `x`, row-major, extents `(m.n_per, c)`. A column of `b` holding a NaN
///     or an infinity in a block row has non-finite entries in the block rows of `x`; a block with
///     a zero pivot gives non-finite entries in every column. Neither is refused here.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed): `b` has one row per row of `M`.
template <StorageFloat T>
[[nodiscard]] std::vector<double> periodic_solve(const PeriodicRows& m, mdview<const T, 2> b) {
  const std::size_t g = m.ghosts;
  const std::size_t c = b.extent(1);
  std::vector<double> x(m.n_per * c);
  for (std::size_t r = g; r < m.n_per; ++r) {
    for (std::size_t j = 0; j < c; ++j) {
      x[r * c + j] = static_cast<double>(b(r, j));
    }
  }
  const auto gi = static_cast<Eigen::Index>(g);
  const auto ci = static_cast<Eigen::Index>(c);
  Eigen::MatrixXd block = Eigen::MatrixXd::Zero(2 * gi, gi);
  Eigen::MatrixXd rhs(2 * gi, ci);
  for (std::size_t i = 0; i < 2 * g; ++i) {
    const std::size_t r = i < g ? i : m.n_per + (i - g);
    for (std::size_t e = m.start[r]; e < m.start[r + 1]; ++e) {
      if (m.cols[e] < g) {
        block(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(m.cols[e])) += m.values[e];
      }
    }
    for (std::size_t j = 0; j < c; ++j) {
      rhs(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) =
          static_cast<double>(b(r, j));
    }
  }
  const Eigen::MatrixXd y = Eigen::HouseholderQR<Eigen::MatrixXd>(block).solve(rhs);
  for (std::size_t k = 0; k < g; ++k) {
    for (std::size_t j = 0; j < c; ++j) {
      x[k * c + j] = y(static_cast<Eigen::Index>(k), static_cast<Eigen::Index>(j));
    }
  }
  return x;
}

/// Compute `M X - B` from the nonzeros of `M`.
///
/// Args:
///     m (const PeriodicRows&): The rows of `M`.
///     x (std::span<const double>): `X`, row-major, extents `(m.n_per, c)`.
///     b (mdview<const T, 2>): `B`, extents `(m.rows(), c)`.
///
/// Returns:
///     std::vector<double>: The residual of every row, row-major.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed).
template <StorageFloat T>
[[nodiscard]] std::vector<double> periodic_residual(const PeriodicRows& m,
                                                    std::span<const double> x,
                                                    mdview<const T, 2> b) {
  const std::size_t c = b.extent(1);
  std::vector<double> out(m.rows() * c, 0.0);
  for (std::size_t r = 0; r < m.rows(); ++r) {
    for (std::size_t e = m.start[r]; e < m.start[r + 1]; ++e) {
      for (std::size_t j = 0; j < c; ++j) {
        out[r * c + j] += m.values[e] * x[m.cols[e] * c + j];
      }
    }
    for (std::size_t j = 0; j < c; ++j) {
      out[r * c + j] -= static_cast<double>(b(r, j));
    }
  }
  return out;
}

}  // namespace pantr::bspline::detail
