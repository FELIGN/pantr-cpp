/// @file bernstein_kernels.hpp
/// @brief The point kernels the Bernstein tabulation (`basis`) and the Bezier evaluation (`bezier`)
///        share: the power that seeds the value recurrence, and the derivative table at one point
///        with its operation count.
///
/// None of these kernels validates anything.
#pragma once

#include "pantr/config.hpp"
#include "pantr/core/scalar.hpp"

#include <cstddef>
#include <cstdint>
#include <utility>

namespace pantr::detail {

/// `x^n` for `n >= 0` by binary powering: at most `2 log2(n)` multiplications, each rounded once,
/// where `std::pow` is a libm call costing several times the rest of a low-degree row. The seed
/// of the recurrences is in `[0, 1]`, so no intermediate overflows. The error is not that of
/// `2 log2(n)` roundings: a relative error `e` in `x^m` is `2 e` in `x^(2m)`, so the result is
/// `x^n (1 + e)` with `|e| <= (n - 1) u + O(u^2)`, `u` the unit roundoff (expanded, the product is
/// a tree of `n` factors with `n - 1` roundings, and a power of two attains the bound).
inline double int_power(double x, int n) {
  double result = 1.0;
  double base = x;
  for (unsigned e = static_cast<unsigned>(n); e != 0; e >>= 1U) {
    if ((e & 1U) != 0) {
      result *= base;
    }
    base *= base;
  }
  return result;
}

/// Operations one point of the Bernstein derivative tabulation costs: the `(n + 1)^2` table and
/// `(n_deriv + 1)` rows of `O(n + 1)` work over `n + 1` functions.
inline double bernstein_derivatives_ops_per_point(int degree, int n_deriv) {
  const double ord = static_cast<double>(degree) + 1.0;
  return ord * ord * (static_cast<double>(n_deriv) + 2.0);
}

/// Bernstein derivatives of orders `0..n_deriv` at one point (Piegl and Tiller's Algorithm A2.3
/// with every knot difference equal to one), in `T`. `out_pt` is `(n_deriv + 1) x (n + 1)`, row
/// major; `ndu` and `a` are scratch of `(n + 1)^2` and `2 (n_deriv + 1)` values. Rows past the
/// degree are zero.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed).
///     For general use, call `tabulate_bernstein_derivatives_1d` instead.
template <StorageFloat T>
void bernstein_derivatives_point(int n, T s, int n_deriv, T* out_pt, T* ndu, T* a) {
  const int order = n + 1;
  const auto nd1 = static_cast<std::size_t>(n_deriv) + 1;
  const auto ord = static_cast<std::size_t>(order);
  const T zero = static_cast<T>(0);
  const T one = static_cast<T>(1);
  auto NDU = [&](int r, int c) -> T& {
    return ndu[static_cast<std::size_t>(r) * ord + static_cast<std::size_t>(c)];
  };
  auto A = [&](int r, int c) -> T& {
    return a[static_cast<std::size_t>(r) * nd1 + static_cast<std::size_t>(c)];
  };
  auto out_at = [&](int k, int j) -> T& {
    return out_pt[static_cast<std::size_t>(k) * ord + static_cast<std::size_t>(j)];
  };
  for (std::size_t i = 0; i < nd1 * ord; ++i) {
    out_pt[i] = zero;
  }
  for (std::size_t i = 0; i < ord * ord; ++i) {
    ndu[i] = zero;
  }
  for (std::size_t i = 0; i < 2 * nd1; ++i) {
    a[i] = zero;
  }
  NDU(0, 0) = one;
  for (int j = 1; j < order; ++j) {
    T saved = zero;
    for (int r = 0; r < j; ++r) {
      NDU(j, r) = one;  // the knot difference, 1 for the Bernstein knots
      const T temp = NDU(r, j - 1);
      NDU(r, j) = saved + (one - s) * temp;
      saved = s * temp;
    }
    NDU(j, j) = saved;
  }
  for (int j = 0; j < order; ++j) {
    out_at(0, j) = NDU(j, n);
  }
  for (int r = 0; r < order; ++r) {
    int s1 = 0;
    int s2 = 1;
    A(0, 0) = one;
    for (int k = 1; k <= n_deriv; ++k) {
      T d = zero;
      const int rk = r - k;
      const int pk = n - k;
      if (r >= k) {
        A(s2, 0) = A(s1, 0);
        d = A(s2, 0) * NDU(rk, pk);
      }
      const int j1 = rk >= -1 ? 1 : -rk;
      const int j2 = (r - 1) <= pk ? k - 1 : n - r;
      for (int jj = j1; jj <= j2; ++jj) {
        A(s2, jj) = A(s1, jj) - A(s1, jj - 1);
        d += A(s2, jj) * NDU(rk + jj, pk);
      }
      if (r <= pk) {
        A(s2, k) = -A(s1, k - 1);
        d += A(s2, k) * NDU(r, pk);
      }
      out_at(k, r) = d;
      std::swap(s1, s2);
    }
  }
  // Row k times n! / (n - k)!, exact in an integer while it fits (as the recurrence it replaces
  // computed it), in double past that; zero from k = n + 1 on.
  std::uint64_t fac = static_cast<std::uint64_t>(n);
  double fac_d = static_cast<double>(n);
  bool exact = true;
  for (int k = 1; k <= n_deriv; ++k) {
    const double f = exact ? static_cast<double>(fac) : fac_d;
    for (int j = 0; j < order; ++j) {
      out_at(k, j) = static_cast<T>(static_cast<double>(out_at(k, j)) * f);
    }
    const int next = n - k;
    if (next <= 0) {
      fac = 0;
      fac_d = 0.0;
      exact = true;
      continue;
    }
    const auto m = static_cast<std::uint64_t>(next);
    if (exact && fac > UINT64_MAX / m) {
      exact = false;
      fac_d = static_cast<double>(fac);
    }
    if (exact) {
      fac *= m;
    } else {
      fac_d *= static_cast<double>(next);
    }
  }
}

}  // namespace pantr::detail
