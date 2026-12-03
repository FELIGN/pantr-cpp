/// @file blossom.hpp
/// @brief The blossom (polar form) of a 1D B-spline, by the generalized de Boor algorithm.
///
/// The blossom `f[u_0, ..., u_{p-1}]` is the unique symmetric multi-affine function of `p`
/// arguments whose diagonal is the curve, `f[t, ..., t] = f(t)`. It has no public Python API: it is
/// bound in the private test module for the tests that check the algorithm against its defining
/// properties.
#pragma once

#include "pantr/bspline/detail/refine_common.hpp"
#include "pantr/bspline/knots.hpp"
#include "pantr/bspline/space_1d.hpp"
#include "pantr/config.hpp"
#include "pantr/core/errors.hpp"
#include "pantr/core/format.hpp"
#include "pantr/core/mdspan.hpp"
#include "pantr/core/scalar.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <span>
#include <string>
#include <vector>

namespace pantr::bspline {

namespace detail {

/// Return the knot span the blossom's de Boor recurrence starts from.
///
/// The position of the last knot not exceeding `u_last`, found by binary search. For a value inside
/// a non-empty span this is exactly what a scan for the first `idx` with `knots[idx] <= u_last <
/// knots[idx + 1]` returns, repeated knots included, because that first match is the last
/// occurrence of the span's left knot. A `u_last` past span `n` (at or beyond the domain end, or
/// past the domain of a non-clamped knot vector) returns the last non-empty span at most `n` and
/// at least `degree`: `n` itself unless `knots[n] == knots[n + 1]`, where `n` is empty (as an end
/// knot repeated `degree + 1` times before a trailing knot gives; the linear scan this replaced
/// returned `n` there, and the recurrence then met zero denominators and returned a control point).
/// A NaN is ordered after every knot, as NumPy orders it, so it lands past the last span and takes
/// the same walk. A `u_last` below the first knot (the public entry point accepts parameters up to
/// its tolerance outside the domain) returns the span of the first knot itself, the one `knots[0]`
/// gets: `degree` for a clamped vector, the first non-empty span when the first knot is repeated
/// more often. The linear scan fell through to `n` there, giving the blossom of the end of the
/// curve.
///
/// Args:
///     knots (std::span<const T>): Non-decreasing knot vector.
///     u_last (T): The largest of the blossom's parameter values.
///     n (std::ptrdiff_t): Index of the last control point.
///
/// Returns:
///     std::ptrdiff_t: The span index in `[0, n]`.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed).
template <StorageFloat T>
[[nodiscard]] std::ptrdiff_t blossom_span(std::span<const T> knots, T u_last, std::ptrdiff_t n) {
  // `upper_bound` puts a NaN past every knot (each comparison with it is false).
  const auto above = std::upper_bound(knots.begin(), knots.end(), u_last);
  const std::ptrdiff_t span = (above - knots.begin()) - 1;
  if (span < 0) {
    // The last occurrence of the first knot, at most `n` for a vector whose first knot fills more
    // than `n + 1` entries (the public entry point does not refuse one).
    const auto first_end = std::upper_bound(knots.begin(), knots.end(), knots.front());
    return (std::min)((first_end - knots.begin()) - 1, n);
  }
  if (span <= n) {
    return span;
  }
  // Past span `n`: the last non-empty span in `[degree, n]`, with `degree = size - n - 2`.
  const std::ptrdiff_t degree = static_cast<std::ptrdiff_t>(knots.size()) - n - 2;
  std::ptrdiff_t k = n;
  while (k > degree &&
         !(knots[static_cast<std::size_t>(k)] < knots[static_cast<std::size_t>(k + 1)])) {
    --k;
  }
  return k;
}

/// Run the blossom's de Boor recurrence from span `k`, at `degree >= 1` values sorted ascending.
///
/// `d[j]` starts as the control point `P[k - p + j]`; level `l` uses `u_values[l - 1]`. The weight
/// `alpha` and the convex combination are formed in `double`, as the Numba kernel this replaces
/// formed them (its `0.0` literal made the weight `float64`), and the result rounded to the storage
/// type when stored.
///
/// Args:
///     knots (std::span<const T>): Knot vector, `n + degree + 2` entries.
///     degree (int): Degree `p`, at least 1.
///     control_points (mdview<const T, 2>): Control points, extents `(n + 1, rank)`.
///     u_values (std::span<const T>): `degree` values, ascending.
///     k (std::ptrdiff_t): The span the recurrence starts from, in `[degree, n]`.
///
/// Returns:
///     std::vector<T>: The blossom value, `rank` entries.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed): `u_values` has `degree`
///     entries in ascending order, the knots and points agree in size, and `k` is in range.
template <StorageFloat T>
[[nodiscard]] std::vector<T> blossom_from_span(std::span<const T> knots, int degree,
                                               mdview<const T, 2> control_points,
                                               std::span<const T> u_values, std::ptrdiff_t k) {
  const std::size_t rank = control_points.extent(1);
  const auto p = static_cast<std::ptrdiff_t>(degree);
  const auto width = static_cast<std::size_t>(p) + 1;

  // Local copy d[j] = P[k - p + j], j = 0..p.
  std::vector<T> d(width * rank);
  for (std::size_t j = 0; j < width; ++j) {
    const auto idx = static_cast<std::size_t>(k - p + static_cast<std::ptrdiff_t>(j));
    for (std::size_t r = 0; r < rank; ++r) {
      d[j * rank + r] = control_points(idx, r);
    }
  }

  for (std::ptrdiff_t level = 1; level <= p; ++level) {
    const T u = u_values[static_cast<std::size_t>(level - 1)];
    for (std::ptrdiff_t j = p; j >= level; --j) {
      const auto global_j = static_cast<std::size_t>(k - p + j);
      const T denom = knots[global_j + static_cast<std::size_t>(p + 1 - level)] - knots[global_j];
      double alpha = 0.0;
      if (denom > static_cast<T>(0)) {
        alpha = static_cast<double>((u - knots[global_j]) / denom);
      }
      for (std::size_t r = 0; r < rank; ++r) {
        const auto lo = static_cast<double>(d[static_cast<std::size_t>(j - 1) * rank + r]);
        const auto hi = static_cast<double>(d[static_cast<std::size_t>(j) * rank + r]);
        d[static_cast<std::size_t>(j) * rank + r] = static_cast<T>((1.0 - alpha) * lo + alpha * hi);
      }
    }
  }
  return std::vector<T>(d.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(p) * rank),
                        d.end());
}

/// Evaluate the blossom of a 1D B-spline at `degree` parameter values already sorted ascending.
///
/// The recurrence (`blossom_from_span`) starts from the span of the largest value, at least
/// `degree`.
///
/// Args:
///     knots (std::span<const T>): Knot vector, `n + degree + 2` entries.
///     degree (int): Degree `p`.
///     control_points (mdview<const T, 2>): Control points, extents `(n + 1, rank)`.
///     u_values (std::span<const T>): `degree` values, ascending.
///
/// Returns:
///     std::vector<T>: The blossom value, `rank` entries.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed): `u_values` has `degree`
///     entries in ascending order, and the knots and points agree in size. When the largest value
///     is below the domain start the span is that of the value, at least `degree`; with an
///     external knot before the start, that is `degree`, which is empty where `knots[degree + 1]`
///     equals the start `knots[degree]`. When the largest value is within its tolerance below the
///     start, `blossom` starts the recurrence from the first non-empty span instead, so only
///     unvalidated callers reach this rule there.
template <StorageFloat T>
[[nodiscard]] std::vector<T> blossom_core(std::span<const T> knots, int degree,
                                          mdview<const T, 2> control_points,
                                          std::span<const T> u_values) {
  const std::size_t rank = control_points.extent(1);
  const auto n = static_cast<std::ptrdiff_t>(control_points.extent(0)) - 1;
  const auto p = static_cast<std::ptrdiff_t>(degree);

  if (degree == 0) {
    // By convention the last active knot span.
    return std::vector<T>(control_points.data_handle() + static_cast<std::size_t>(n) * rank,
                          control_points.data_handle() + static_cast<std::size_t>(n + 1) * rank);
  }

  // The span of the largest value, at least `degree`: on a non-clamped knot vector a value below
  // the domain start lands on a span left of the first one, whose window would reach before the
  // first control point (the Numba kernel read the last one there, by negative indexing). Span
  // `degree` is the first span of the domain, and the first non-empty one unless the start's knot
  // class reaches past it.
  const std::ptrdiff_t k =
      (std::max)(blossom_span<T>(knots, u_values[static_cast<std::size_t>(p - 1)], n), p);
  return blossom_from_span<T>(knots, degree, control_points, u_values, k);
}

}  // namespace detail

/// Evaluate the blossom of a 1D B-spline at `degree` parameter values.
///
/// Computes the symmetric multi-affine polar form `f[u_0, ..., u_{p-1}]` by the generalized de Boor
/// algorithm. The diagonal property gives `f[t, ..., t] == f(t)`, and the blossom is symmetric in
/// its arguments. When even the largest value is below the domain start (by at most `tol`), the
/// value is the polar form of the first non-empty span of the domain.
///
/// Args:
///     knots (std::span<const T>): Knot vector, `n + degree + 2` entries.
///     degree (int): Degree `p`.
///     control_points (mdview<const T, 2>): Control points, extents `(n + 1, rank)`.
///     u_values (std::span<const T>): Exactly `p` parameter values; need not be sorted, and may
///         coincide.
///     tol (double): Absolute parametric tolerance for the domain-membership test, finite and
///         non-negative.
///
/// Returns:
///     std::vector<T>: The blossom value, `rank` entries.
///
/// Note:
///     The knot vector must be non-decreasing and `tol` finite and non-negative: the span search
///     assumes the first, and with a NaN or infinite `tol` no entry would fail the domain test.
///     Both are refused, at every degree.
///
/// Raises:
///     value_error: `u_values.size() != degree`; `degree < 0`; the control points do not match the
///         knots; fewer than `2 * degree + 2` knots; the knots are not non-decreasing ("knots must
///         be non-decreasing", a NaN knot included); `tol` is NaN, infinite or negative ("tol
///         must be finite and non-negative, got ..."); or an entry lies outside
///         `[knots[degree], knots[size - degree - 1]]` by more than `tol`.
template <StorageFloat T>
[[nodiscard]] std::vector<T> blossom(std::span<const T> knots, int degree,
                                     mdview<const T, 2> control_points, std::span<const T> u_values,
                                     double tol) {
  if (static_cast<long long>(u_values.size()) != degree) {
    throw value_error("u_values must have length degree=" + std::to_string(degree) + ", got " +
                      std::to_string(u_values.size()) + ".");
  }
  detail::check_net_matches("blossom", control_points.extent(0), knots.size(), degree);
  detail::check_knots_and_degree<T>(knots, degree);
  // A NaN `tol` makes every comparison of the domain test false, and an infinite one makes
  // `v > b + tol` false for every `v`: either switches the test off.
  if (!(std::isfinite(tol) && tol >= 0.0)) {
    throw value_error("tol must be finite and non-negative, got " + py_repr(tol));
  }

  if (degree == 0) {
    return detail::blossom_core<T>(knots, degree, control_points, u_values);
  }

  const auto d = static_cast<std::size_t>(degree);
  const auto a = static_cast<double>(knots[d]);
  const auto b = static_cast<double>(knots[knots.size() - d - 1]);
  for (const T u : u_values) {
    const auto v = static_cast<double>(u);
    if (v < a - tol || v > b + tol) {
      throw value_error("u_values entry " + py_repr(v) + " is outside domain [" + py_repr(a) +
                        ", " + py_repr(b) + "] (tol=" + py_repr(tol) + ").");
    }
  }

  // Ascending, a NaN last (NumPy's order): the kernel relies on ascending order to find the span.
  std::vector<T> sorted(u_values.begin(), u_values.end());
  std::sort(sorted.begin(), sorted.end(),
            [](T x, T y) { return std::isnan(y) ? !std::isnan(x) : x < y; });
  // A largest value below the domain start is within `tol` of it (checked above), so it belongs to
  // the first non-empty span of the domain, the span of the start itself. That is the span
  // `blossom_core` takes, `degree`, unless `knots[degree + 1]` equals the start: span `degree` is
  // then empty (with an external knot before a start repeated `degree + 1` times the recurrence
  // there returns the first control point). The knots are non-decreasing (checked above), so the
  // span of `knots[degree]` is at least `degree` and the recurrence's window stays inside the
  // control points.
  if (sorted.back() < knots[d]) {
    const auto n = static_cast<std::ptrdiff_t>(control_points.extent(0)) - 1;
    return detail::blossom_from_span<T>(knots, degree, control_points, sorted,
                                        detail::blossom_span<T>(knots, knots[d], n));
  }
  return detail::blossom_core<T>(knots, degree, control_points, sorted);
}

}  // namespace pantr::bspline
