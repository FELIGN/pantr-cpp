/// @file evaluate.hpp
/// @brief Evaluation of a `Bezier` and of its partial derivatives at points or on a lattice.
///
/// The argument checks and the public entry points. The work is in `detail/`: the points and
/// basis tables (`eval_points.hpp`), the contractions (`contract.hpp`), the values
/// (`evaluate_values.hpp`) and the derivatives (`evaluate_derivatives.hpp`).
#pragma once

#include "pantr/bezier/bezier.hpp"
#include "pantr/bezier/detail/eval_points.hpp"
#include "pantr/bezier/detail/evaluate_derivatives.hpp"
#include "pantr/bezier/detail/evaluate_values.hpp"
#include "pantr/config.hpp"
#include "pantr/core/checks.hpp"
#include "pantr/core/errors.hpp"
#include "pantr/core/mdspan.hpp"
#include "pantr/core/ndarray.hpp"
#include "pantr/core/scalar.hpp"
#include "pantr/quad/points_lattice.hpp"

#include <cstddef>
#include <limits>
#include <span>
#include <string>
#include <vector>

namespace pantr::bezier {

namespace detail {

/// Refuse an orders list of the wrong length or with a negative entry, and one too large for the
/// derivative tabulation.
inline void check_orders(std::size_t dim, std::span<const long long> orders) {
  if (orders.size() != dim) {
    throw value_error("len(orders) (" + std::to_string(orders.size()) + ") must match dim (" +
                      std::to_string(dim) + ").");
  }
  for (const long long o : orders) {
    if (o < 0) {
      throw value_error("All derivative orders must be non-negative.");
    }
  }
  for (const long long o : orders) {
    if (o >= (std::numeric_limits<int>::max)()) {
      throw capacity_error("derivative order " + std::to_string(o) + " is too large");
    }
  }
}

/// Refuse a point array whose columns do not match the Bezier.
template <StorageFloat T>
void check_points(const Bezier<T>& b, mdview<const T, 2> pts) {
  if (b.dim() == 1) {
    if (pts.extent(1) != 1) {
      throw value_error("Points must be a 1D array for a 1D Bézier.");
    }
    return;
  }
  if (pts.extent(1) != b.dim()) {
    throw value_error("pts must be a 2D array with " + std::to_string(b.dim()) + " columns.");
  }
}

/// Refuse a lattice whose dimension does not match the Bezier.
template <StorageFloat T>
void check_lattice(const Bezier<T>& b, const quad::PointsLattice<T>& lattice) {
  if (b.dim() == 1) {
    if (lattice.dim() != 1) {
      throw value_error("PointsLattice must be 1D for a 1D Bézier.");
    }
    return;
  }
  if (lattice.dim() != b.dim()) {
    throw value_error("PointsLattice dim (" + std::to_string(lattice.dim()) +
                      ") must match Bézier dim (" + std::to_string(b.dim()) + ").");
  }
}

/// The extents of a lattice evaluation: the points per direction, then the rank.
template <StorageFloat T>
[[nodiscard]] std::vector<std::size_t> lattice_result_shape(const Bezier<T>& b,
                                                            const quad::PointsLattice<T>& lattice) {
  std::vector<std::size_t> shape;
  for (std::size_t d = 0; d < lattice.dim(); ++d) {
    shape.push_back(lattice.pts(d).size());
  }
  shape.push_back(b.rank());
  return shape;
}

}  // namespace detail

/// Evaluate a Bezier at arbitrary parametric points.
///
/// A 1D Bezier uses the fused kernel (Bernstein recurrence and contraction in one pass); a
/// higher-dimensional one tabulates the Bernstein basis per direction and contracts direction by
/// direction, accumulating in `T`. A rational Bezier divides by the interpolated weight.
///
/// Args:
///     b (const Bezier<T>&): The Bezier.
///     pts (mdview<const T, 2>): Points, extents `(n, dim)`; `(n, 1)` for a 1D Bezier.
///
/// Returns:
///     NdArray<T>: Values, extents `(n, rank)` (never squeezed).
///
/// Raises:
///     value_error: `pts.extent(1)` is not `dim` (the message for a 1D Bezier names a 1D array).
template <StorageFloat T>
[[nodiscard]] NdArray<T> evaluate(const Bezier<T>& b, mdview<const T, 2> pts) {
  detail::check_points(b, pts);
  NdArray<T> out({pts.extent(0), b.rank()}, for_overwrite);
  detail::evaluate_points_into<T>(b, pts, out.data());
  return out;
}

/// Evaluate a Bezier at arbitrary parametric points into `out`; see the overload returning the
/// values.
///
/// Args:
///     b (const Bezier<T>&): The Bezier.
///     pts (mdview<const T, 2>): Points, extents `(n, dim)`.
///     out (mdview<T, 2>): Output, extents `(n, rank)`.
///
/// Raises:
///     value_error: `pts.extent(1)` is not `dim`, or `out` has other extents.
template <StorageFloat T>
void evaluate(const Bezier<T>& b, mdview<const T, 2> pts, mdview<T, 2> out) {
  detail::check_points(b, pts);
  pantr::detail::check_out<T, 2>(out, {pts.extent(0), b.rank()});
  detail::evaluate_points_into<T>(b, pts, out.data_handle());
}

/// Evaluate a Bezier on a tensor-product lattice of parametric points.
///
/// Args:
///     b (const Bezier<T>&): The Bezier.
///     lattice (const quad::PointsLattice<T>&): The lattice, of dimension `dim`.
///
/// Returns:
///     NdArray<T>: Values, extents `(n_0, ..., n_{dim-1}, rank)` for `n_d` points in direction
///     `d` (never squeezed).
///
/// Raises:
///     value_error: The lattice dimension is not `dim`.
template <StorageFloat T>
[[nodiscard]] NdArray<T> evaluate(const Bezier<T>& b, const quad::PointsLattice<T>& lattice) {
  detail::check_lattice(b, lattice);
  NdArray<T> out(detail::lattice_result_shape(b, lattice), for_overwrite);
  detail::evaluate_lattice_into<T>(b, lattice, out.data());
  return out;
}

/// Evaluate a Bezier on a lattice into `out`; see the overload returning the values.
///
/// Args:
///     b (const Bezier<T>&): The Bezier.
///     lattice (const quad::PointsLattice<T>&): The lattice, of dimension `dim`.
///     out (mdview<T, 2>): Output, extents `(lattice.num_points(), rank)`, the lattice points in C
///         order (the last direction varies fastest).
///
/// Raises:
///     value_error: The lattice dimension is not `dim`, or `out` has other extents.
template <StorageFloat T>
void evaluate(const Bezier<T>& b, const quad::PointsLattice<T>& lattice, mdview<T, 2> out) {
  detail::check_lattice(b, lattice);
  pantr::detail::check_out<T, 2>(out, {lattice.num_points(), b.rank()});
  detail::evaluate_lattice_into<T>(b, lattice, out.data_handle());
}

/// Evaluate a partial derivative of a Bezier at arbitrary parametric points.
///
/// For a polynomial (non-rational) Bezier an order above the degree in some direction gives
/// exactly zero, and a curve's derivative is evaluated on its hodograph. For a rational Bezier
/// the homogeneous derivatives of every order up to `orders` are formed and the quotient rule
/// (Piegl and Tiller's Algorithm A4.2, in several variables) gives the derivative of the projected
/// map.
///
/// Args:
///     b (const Bezier<T>&): The Bezier.
///     pts (mdview<const T, 2>): Points, extents `(n, dim)`; `(n, 1)` for a 1D Bezier.
///     orders (std::span<const long long>): The derivative order per direction, `dim` values
///         `>= 0`.
///
/// Returns:
///     NdArray<T>: Values, extents `(n, rank)` (never squeezed).
///
/// Raises:
///     value_error: `orders` has the wrong length or a negative entry (checked first), or
///         `pts.extent(1)` is not `dim`.
///     capacity_error: An order is `INT_MAX` or more.
template <StorageFloat T>
[[nodiscard]] NdArray<T> evaluate_derivatives(const Bezier<T>& b, mdview<const T, 2> pts,
                                              std::span<const long long> orders) {
  detail::check_orders(b.dim(), orders);
  detail::check_points(b, pts);
  NdArray<T> out({pts.extent(0), b.rank()}, for_overwrite);
  detail::derivatives_into<T>(b, detail::make_points<T>(pts), orders, out.data());
  return out;
}

/// Evaluate a partial derivative at arbitrary parametric points into `out`; see the overload
/// returning the values.
///
/// Args:
///     b (const Bezier<T>&): The Bezier.
///     pts (mdview<const T, 2>): Points, extents `(n, dim)`.
///     orders (std::span<const long long>): The derivative order per direction.
///     out (mdview<T, 2>): Output, extents `(n, rank)`.
///
/// Raises:
///     value_error: As the overload returning the values, or `out` has other extents.
///     capacity_error: An order is `INT_MAX` or more.
template <StorageFloat T>
void evaluate_derivatives(const Bezier<T>& b, mdview<const T, 2> pts,
                          std::span<const long long> orders, mdview<T, 2> out) {
  detail::check_orders(b.dim(), orders);
  detail::check_points(b, pts);
  pantr::detail::check_out<T, 2>(out, {pts.extent(0), b.rank()});
  detail::derivatives_into<T>(b, detail::make_points<T>(pts), orders, out.data_handle());
}

/// Evaluate a partial derivative of a Bezier on a tensor-product lattice.
///
/// Args:
///     b (const Bezier<T>&): The Bezier.
///     lattice (const quad::PointsLattice<T>&): The lattice, of dimension `dim`.
///     orders (std::span<const long long>): The derivative order per direction.
///
/// Returns:
///     NdArray<T>: Values, extents `(n_0, ..., n_{dim-1}, rank)` (never squeezed).
///
/// Raises:
///     value_error: `orders` has the wrong length or a negative entry (checked first), or the
///         lattice dimension is not `dim`.
///     capacity_error: An order is `INT_MAX` or more.
template <StorageFloat T>
[[nodiscard]] NdArray<T> evaluate_derivatives(const Bezier<T>& b,
                                              const quad::PointsLattice<T>& lattice,
                                              std::span<const long long> orders) {
  detail::check_orders(b.dim(), orders);
  detail::check_lattice(b, lattice);
  NdArray<T> out(detail::lattice_result_shape(b, lattice), for_overwrite);
  detail::derivatives_into<T>(b, detail::make_points<T>(lattice), orders, out.data());
  return out;
}

/// Evaluate a partial derivative on a lattice into `out`; see the overload returning the values.
///
/// Args:
///     b (const Bezier<T>&): The Bezier.
///     lattice (const quad::PointsLattice<T>&): The lattice, of dimension `dim`.
///     orders (std::span<const long long>): The derivative order per direction.
///     out (mdview<T, 2>): Output, extents `(lattice.num_points(), rank)`, the lattice points in C
///         order.
///
/// Raises:
///     value_error: As the overload returning the values, or `out` has other extents.
///     capacity_error: An order is `INT_MAX` or more.
template <StorageFloat T>
void evaluate_derivatives(const Bezier<T>& b, const quad::PointsLattice<T>& lattice,
                          std::span<const long long> orders, mdview<T, 2> out) {
  detail::check_orders(b.dim(), orders);
  detail::check_lattice(b, lattice);
  pantr::detail::check_out<T, 2>(out, {lattice.num_points(), b.rank()});
  detail::derivatives_into<T>(b, detail::make_points<T>(lattice), orders, out.data_handle());
}

}  // namespace pantr::bezier
