/// @file bernstein.hpp
/// @brief Bernstein basis polynomials on `[0, 1]`: values and derivatives at points.
#pragma once

#include "pantr/basis/detail/tabulate_1d.hpp"
#include "pantr/config.hpp"
#include "pantr/core/bernstein_kernels.hpp"
#include "pantr/core/checks.hpp"
#include "pantr/core/mdspan.hpp"
#include "pantr/core/ndarray.hpp"
#include "pantr/core/scalar.hpp"

#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace pantr::basis {

/// Largest `double` degree at which the plain forward recurrence's seed `(1 - u)^n` cannot
/// underflow for any representable `u < 1`: the smallest positive `1 - u` is `2^-53`, and
/// `(2^-53)^n` underflows to zero once `53 n > 1074`, at `n = 21`.
inline constexpr int bernstein_max_unmirrored_degree_double = 20;

/// `float` analogue of `bernstein_max_unmirrored_degree_double`: `24 n > 149` first at `n = 7`.
inline constexpr int bernstein_max_unmirrored_degree_float = 6;

namespace detail {

template <StorageFloat T>
constexpr int max_unmirrored_degree() {
  return std::same_as<T, double> ? bernstein_max_unmirrored_degree_double
                                 : bernstein_max_unmirrored_degree_float;
}

/// Bernstein values of degree `n >= 1` at `u` by the O(n) ratio recurrence, run from the
/// endpoint that keeps the seed `>= 0.5^n`: forward from 0 for
/// `u <= 0.5`, else forward on `1 - u` (seed `u^n`) and the row reversed, by the symmetry
/// `B_i(u) = B_{n-i}(1 - u)`. Intermediates in double, each value stored in `T` and read back
/// from it (as the Numba kernel this replaces did). The seed `0.5^n` itself underflows `T` from
/// degree 150 (`float`) and 1075 (`double`) on, where a row near `u = 0.5` comes out zero: the
/// envelope of this recurrence, far past any degree pantr uses.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed).
///     For general use, call `tabulate_bernstein_1d` instead.
template <StorageFloat T>
void bernstein_row_mirrored(int n, T u, T* row) {
  const auto ud = static_cast<double>(u);
  const double one_minus_u = 1.0 - ud;
  const bool mirror = ud > 0.5;
  const double seed_base = mirror ? ud : one_minus_u;
  const double ratio = mirror ? one_minus_u / ud : ud / one_minus_u;
  row[0] = static_cast<T>(pantr::detail::int_power(seed_base, n));
  for (int i = 1; i <= n; ++i) {
    const double const_factor = (n - i + 1.0) / i;
    row[i] = static_cast<T>(static_cast<double>(row[i - 1]) * const_factor * ratio);
  }
  if (mirror) {
    for (int lo = 0, hi = n; lo < hi; ++lo, --hi) {
      std::swap(row[lo], row[hi]);
    }
  }
}

/// Bernstein values of degree `n >= 1` at `u` by the plain forward recurrence from 0, with
/// `u == 1` set directly. Only for `n <= max_unmirrored_degree<T>()`, where the seed provably
/// cannot underflow; the fast path for low degrees.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed), the degree bound included.
///     For general use, call `tabulate_bernstein_1d` instead.
template <StorageFloat T>
void bernstein_row_unmirrored(int n, T u, T* row) {
  if (u == static_cast<T>(1)) {
    for (int i = 0; i < n; ++i) {
      row[i] = static_cast<T>(0);
    }
    row[n] = static_cast<T>(1);
    return;
  }
  const auto ud = static_cast<double>(u);
  const double one_minus_u = 1.0 - ud;
  row[0] = static_cast<T>(pantr::detail::int_power(one_minus_u, n));
  const double ratio = ud / one_minus_u;
  for (int i = 1; i <= n; ++i) {
    const double const_factor = (n - i + 1.0) / i;
    row[i] = static_cast<T>(static_cast<double>(row[i - 1]) * const_factor * ratio);
  }
}

/// Operations one point of the Bernstein tabulation costs: about four per value of the ratio
/// recurrence (two multiplications, a quotient and a store).
inline double bernstein_ops_per_point(int degree) {
  return 4.0 * (static_cast<double>(degree) + 1.0);
}

/// Write the Bernstein values of degree `degree` at every point into `out` (`(n, degree + 1)`).
///
/// Note:
///     Inputs are assumed to be correct (no validation performed).
///     For general use, call `tabulate_bernstein_1d` instead.
template <StorageFloat T>
void tabulate_bernstein_1d_kernel(int degree, std::span<const T> pts, mdview<T, 2> out) {
  T* data = out.data_handle();
  const std::size_t stride = static_cast<std::size_t>(degree) + 1;
  const double ops = bernstein_ops_per_point(degree);
  if (degree == 0) {
    detail::for_each_point(pts.size(), 1.0, sizeof(T),
                           [&](std::size_t j) { data[j] = static_cast<T>(1); });
  } else if (degree <= max_unmirrored_degree<T>()) {
    detail::for_each_point(pts.size(), ops, sizeof(T) * stride, [&](std::size_t j) {
      bernstein_row_unmirrored<T>(degree, pts[j], data + j * stride);
    });
  } else {
    detail::for_each_point(pts.size(), ops, sizeof(T) * stride, [&](std::size_t j) {
      bernstein_row_mirrored<T>(degree, pts[j], data + j * stride);
    });
  }
}

/// Write the Bernstein derivatives at every point into `out` (`(n, n_deriv + 1, degree + 1)`).
///
/// Note:
///     Inputs are assumed to be correct (no validation performed).
///     For general use, call `tabulate_bernstein_derivatives_1d` instead.
template <StorageFloat T>
void tabulate_bernstein_derivatives_1d_kernel(int degree, std::span<const T> pts, int n_deriv,
                                              mdview<T, 3> out) {
  const auto ord = static_cast<std::size_t>(degree) + 1;
  const auto nd1 = static_cast<std::size_t>(n_deriv) + 1;
  const std::size_t block = nd1 * ord;
  T* data = out.data_handle();
  const double ops = pantr::detail::bernstein_derivatives_ops_per_point(degree, n_deriv);
  detail::for_each_chunk(pts.size(), ops, sizeof(T) * block,
                         [&](std::size_t begin, std::size_t end) {
                           std::vector<T> ndu(ord * ord);
                           std::vector<T> a(2 * nd1);
                           for (std::size_t j = begin; j < end; ++j) {
                             pantr::detail::bernstein_derivatives_point<T>(
                                 degree, pts[j], n_deriv, data + j * block, ndu.data(), a.data());
                           }
                         });
}

}  // namespace detail

/// Evaluate the Bernstein basis of degree `degree` at the points `pts` into `out`.
///
/// `out(j, i)` is `B_{i,degree}(pts[j])`. The recurrence is the O(degree) ratio form, run from
/// the endpoint nearer to the point above `bernstein_max_unmirrored_degree_*` so its seed never
/// underflows. Points outside `[0, 1]` are evaluated by the same formula.
///
/// Args:
///     degree (int): Degree, `>= 0`.
///     pts (std::span<const T>): The points.
///     out (mdview<T, 2>): Output, extents `(pts.size(), degree + 1)`.
///
/// Raises:
///     value_error: `degree < 0`, or `out` has other extents.
template <StorageFloat T>
void tabulate_bernstein_1d(int degree, std::span<const T> pts, mdview<T, 2> out) {
  pantr::detail::check_degree(degree);
  pantr::detail::check_out<T, 2>(out, {pts.size(), static_cast<std::size_t>(degree) + 1});
  detail::tabulate_bernstein_1d_kernel<T>(degree, pts, out);
}

/// Evaluate the Bernstein basis of degree `degree` at the points `pts`.
///
/// Args:
///     degree (int): Degree, `>= 0`.
///     pts (std::span<const T>): The points.
///
/// Returns:
///     NdArray<T>: Extents `(pts.size(), degree + 1)`; see the `out` overload.
///
/// Raises:
///     value_error: `degree < 0`.
template <StorageFloat T>
[[nodiscard]] NdArray<T> tabulate_bernstein_1d(int degree, std::span<const T> pts) {
  pantr::detail::check_degree(degree);
  NdArray<T> out({pts.size(), static_cast<std::size_t>(degree) + 1}, for_overwrite);
  detail::tabulate_bernstein_1d_kernel<T>(degree, pts, out.template view<2>());
  return out;
}

/// Evaluate the derivatives of orders `0..n_deriv` of the Bernstein basis at `pts` into `out`.
///
/// `out(j, k, i)` is the `k`-th derivative of `B_{i,degree}` at `pts[j]`; orders above the
/// degree are zero.
///
/// Args:
///     degree (int): Degree, `>= 0`.
///     pts (std::span<const T>): The points.
///     n_deriv (int): Highest derivative order, `>= 0`.
///     out (mdview<T, 3>): Output, extents `(pts.size(), n_deriv + 1, degree + 1)`.
///
/// Raises:
///     value_error: `degree < 0`, `n_deriv < 0`, or `out` has other extents.
template <StorageFloat T>
void tabulate_bernstein_derivatives_1d(int degree, std::span<const T> pts, int n_deriv,
                                       mdview<T, 3> out) {
  pantr::detail::check_degree(degree);
  if (n_deriv < 0) {
    throw value_error("n_deriv must be non-negative");
  }
  pantr::detail::check_out<T, 3>(out, {pts.size(), static_cast<std::size_t>(n_deriv) + 1,
                                       static_cast<std::size_t>(degree) + 1});
  detail::tabulate_bernstein_derivatives_1d_kernel<T>(degree, pts, n_deriv, out);
}

}  // namespace pantr::basis
