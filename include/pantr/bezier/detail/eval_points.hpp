/// @file eval_points.hpp
/// @brief The inputs of a Bezier evaluation: its parametric points, as arbitrary points or a
///        lattice, and the per-direction Bernstein tables (values or derivative orders) at them.
///
/// None of these helpers validates anything; `evaluate.hpp` checks the arguments first.
#pragma once

#include "pantr/basis/bernstein.hpp"
#include "pantr/config.hpp"
#include "pantr/core/mdspan.hpp"
#include "pantr/core/ndarray.hpp"
#include "pantr/core/scalar.hpp"
#include "pantr/quad/points_lattice.hpp"

#include <cstddef>
#include <span>
#include <utility>
#include <vector>

namespace pantr::bezier::detail {

/// Read access to a matrix of basis values: element `(j, i)` is `data[j * row_stride + i]`. A
/// Bernstein matrix `(m, p + 1)` has stride `p + 1`; one derivative order of an `(m, order + 1,
/// p + 1)` table has stride `(order + 1) (p + 1)`.
template <StorageFloat T>
struct BasisRef {
  const T* data;
  std::size_t row_stride;
};

/// The basis values of one parametric direction at every point of it: the Bernstein basis
/// (`order == 0`, one row of orders) or the table of derivative orders `0..order`.
///
/// Attributes:
///     values (NdArray<T>): `(m, p + 1)` or `(m, order + 1, p + 1)`.
///     width (std::size_t): `p + 1`.
///     orders (std::size_t): The number of derivative orders held, 1 for the plain basis.
template <StorageFloat T>
struct DirBasis {
  NdArray<T> values;
  std::size_t width;
  std::size_t orders;

  /// Get the values of derivative order `k` as a strided matrix.
  [[nodiscard]] BasisRef<T> row(std::size_t k) const {
    return {values.data() + k * width, orders * width};
  }
};

/// Tabulate one direction: the Bernstein basis for `order == 0`, else the derivatives of orders
/// `0..order`.
///
/// Args:
///     degree (std::size_t): The direction's degree.
///     pts (std::span<const T>): The direction's coordinates.
///     order (long long): The highest derivative order, `>= 0`.
///
/// Returns:
///     DirBasis<T>: The table, `degree + 1` functions per row and `order + 1` rows per point.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed).
template <StorageFloat T>
[[nodiscard]] DirBasis<T> tabulate_direction(std::size_t degree, std::span<const T> pts,
                                             long long order) {
  const int p = static_cast<int>(degree);
  if (order == 0) {
    return {basis::tabulate_bernstein_1d<T>(p, pts), degree + 1, 1};
  }
  const auto rows = static_cast<std::size_t>(order) + 1;
  NdArray<T> table({pts.size(), rows, degree + 1}, for_overwrite);
  basis::tabulate_bernstein_derivatives_1d<T>(p, pts, static_cast<int>(order),
                                              table.template view<3>());
  return {std::move(table), degree + 1, rows};
}

/// The parametric points of an evaluation: arbitrary points (one row each) or a lattice.
///
/// Attributes:
///     lattice (bool): Whether the points are the tensor product of `dirs`.
///     count (std::size_t): The number of points.
///     store (std::vector<std::vector<T>>): The columns of an arbitrary point set, copied out of
///         the row-major array (empty for a lattice).
///     dirs (std::vector<std::span<const T>>): One coordinate array per direction, viewing `store`
///         or the lattice.
template <StorageFloat T>
struct EvalPoints {
  bool lattice = false;
  std::size_t count = 0;
  std::vector<std::vector<T>> store;
  std::vector<std::span<const T>> dirs;
};

/// Gather the columns of a `(n, dim)` point array.
///
/// Args:
///     pts (mdview<const T, 2>): The points, one per row.
///
/// Returns:
///     EvalPoints<T>: An arbitrary point set owning a copy of each column.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed).
template <StorageFloat T>
[[nodiscard]] EvalPoints<T> make_points(mdview<const T, 2> pts) {
  EvalPoints<T> e;
  e.lattice = false;
  e.count = pts.extent(0);
  e.store.resize(pts.extent(1));
  for (std::size_t d = 0; d < pts.extent(1); ++d) {
    e.store[d].resize(e.count);
    for (std::size_t j = 0; j < e.count; ++j) {
      e.store[d][j] = pts(j, d);
    }
    e.dirs.emplace_back(e.store[d]);
  }
  return e;
}

/// View a lattice's coordinate arrays.
///
/// Args:
///     lattice (const quad::PointsLattice<T>&): The lattice, which must outlive the result.
///
/// Returns:
///     EvalPoints<T>: A lattice point set viewing the lattice's coordinates.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed).
template <StorageFloat T>
[[nodiscard]] EvalPoints<T> make_points(const quad::PointsLattice<T>& lattice) {
  EvalPoints<T> e;
  e.lattice = true;
  e.count = lattice.num_points();
  for (std::size_t d = 0; d < lattice.dim(); ++d) {
    e.dirs.push_back(lattice.pts(d));
  }
  return e;
}

}  // namespace pantr::bezier::detail
