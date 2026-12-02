/// @file evaluate_values.hpp
/// @brief Evaluation of a Bezier's values: the fused kernel for a curve, the per-direction
///        contraction for more directions, and the division by the weight of a rational Bezier.
///
/// None of these functions validates anything; `evaluate.hpp` checks the arguments first.
#pragma once

#include "pantr/bezier/bezier.hpp"
#include "pantr/bezier/detail/contract.hpp"
#include "pantr/bezier/detail/eval_points.hpp"
#include "pantr/bezier/detail/kernels_1d.hpp"
#include "pantr/config.hpp"
#include "pantr/core/mdspan.hpp"
#include "pantr/core/scalar.hpp"
#include "pantr/quad/points_lattice.hpp"

#include <cstddef>
#include <span>
#include <vector>

namespace pantr::bezier::detail {

/// Divide the coordinates of homogeneous values by their weight: `out(j, r) = raw(j, r) /
/// raw(j, rank)`.
///
/// Args:
///     raw (const T*): `(count, rank + 1)` homogeneous values.
///     count (std::size_t): The number of points.
///     rank (std::size_t): The number of coordinates.
///     out (T*): `(count, rank)` values.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed).
template <StorageFloat T>
void project_rational(const T* raw, std::size_t count, std::size_t rank, T* out) {
  const std::size_t cp = rank + 1;
  for (std::size_t j = 0; j < count; ++j) {
    const T w = raw[j * cp + rank];
    for (std::size_t r = 0; r < rank; ++r) {
      out[j * rank + r] = raw[j * cp + r] / w;
    }
  }
}

/// Evaluate at arbitrary points or on a lattice for `dim >= 2`, into `out` (`(count, rank)`).
///
/// Args:
///     b (const Bezier<T>&): The Bézier.
///     pts (const EvalPoints<T>&): The points, one coordinate array per direction.
///     out (T*): `(pts.count, rank)` values.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed).
template <StorageFloat T>
void evaluate_nd_into(const Bezier<T>& b, const EvalPoints<T>& pts, T* out) {
  const std::size_t dim = b.dim();
  std::vector<DirBasis<T>> tab;
  std::vector<BasisRef<T>> refs;
  tab.reserve(dim);
  for (std::size_t d = 0; d < dim; ++d) {
    tab.push_back(tabulate_direction<T>(b.degree(d), pts.dirs[d], 0));
    refs.push_back(tab.back().row(0));
  }
  if (!b.rational()) {
    contract(b, pts, refs, out);
    return;
  }
  std::vector<T> raw(pts.count * b.cp_size());
  contract(b, pts, refs, raw.data());
  project_rational<T>(raw.data(), pts.count, b.rank(), out);
}

/// Evaluate a 1D Bezier at the points `pts` into `out` (`(pts.size(), rank)`).
///
/// Args:
///     b (const Bezier<T>&): A curve.
///     pts (std::span<const T>): The parameters.
///     out (T*): `(pts.size(), rank)` values.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed).
template <StorageFloat T>
void evaluate_1d_into(const Bezier<T>& b, std::span<const T> pts, T* out) {
  const std::size_t cp = b.cp_size();
  const mdview<const T, 2> ctrl(b.control_points().data(), b.shape()[0], cp);
  if (!b.rational()) {
    evaluate_1d_kernel<T>(ctrl, pts, mdview<T, 2>(out, pts.size(), cp));
    return;
  }
  std::vector<T> raw(pts.size() * cp);
  evaluate_1d_kernel<T>(ctrl, pts, mdview<T, 2>(raw.data(), pts.size(), cp));
  project_rational<T>(raw.data(), pts.size(), b.rank(), out);
}

/// Evaluate at arbitrary points (checked) into a raw buffer.
template <StorageFloat T>
void evaluate_points_into(const Bezier<T>& b, mdview<const T, 2> pts, T* out) {
  if (b.dim() == 1) {
    evaluate_1d_into<T>(b, std::span<const T>(pts.data_handle(), pts.extent(0)), out);
  } else {
    evaluate_nd_into<T>(b, make_points<T>(pts), out);
  }
}

/// Evaluate on a lattice (checked) into a raw buffer.
template <StorageFloat T>
void evaluate_lattice_into(const Bezier<T>& b, const quad::PointsLattice<T>& lattice, T* out) {
  if (b.dim() == 1) {
    evaluate_1d_into<T>(b, lattice.pts(0), out);
  } else {
    evaluate_nd_into<T>(b, make_points<T>(lattice), out);
  }
}

}  // namespace pantr::bezier::detail
