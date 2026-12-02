/// @file evaluate_derivatives.hpp
/// @brief Evaluation of a Bezier's partial derivatives: a curve's hodograph, the exact zero above
///        the degree, and the generalized quotient rule for a rational Bezier.
///
/// None of these functions validates anything; `evaluate.hpp` checks the arguments first.
#pragma once

#include "pantr/bezier/bezier.hpp"
#include "pantr/bezier/detail/contract.hpp"
#include "pantr/bezier/detail/eval_points.hpp"
#include "pantr/bezier/detail/kernels_1d.hpp"
#include "pantr/config.hpp"
#include "pantr/core/binomial.hpp"
#include "pantr/core/mdspan.hpp"
#include "pantr/core/ndarray.hpp"
#include "pantr/core/scalar.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <vector>

namespace pantr::bezier::detail {

/// Evaluate the derivative of order `order` of a polynomial (non-rational) curve, into `out`
/// (`(pts.size(), cp)`).
///
/// The `k`-th derivative of a degree-`p` Bezier is `p! / (p - k)!` times the degree-`(p - k)`
/// Bezier whose control points are the `k`-th forward differences of the original's (the
/// hodograph taken `k` times), so it is evaluated by the fused value kernel: `O(p)` per point
/// instead of the `O(p^2)` derivative table, which the rational quotient rule still needs (it uses
/// every lower order). The differences and the factor are formed in double and stored in `T` once,
/// as the table's factor was.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed), `order <= degree` included
///     (above the degree the caller writes `zero_derivative_into`'s result instead).
template <StorageFloat T>
void polynomial_derivative_1d_into(const Bezier<T>& b, std::span<const T> pts, std::size_t order,
                                   T* out) {
  const std::size_t p = b.degree(0);
  const std::size_t cp = b.cp_size();
  const std::span<const T> src = b.control_points();
  std::vector<double> diff(src.begin(), src.end());
  for (std::size_t k = 1; k <= order; ++k) {
    for (std::size_t i = 0; i + k <= p; ++i) {
      for (std::size_t c = 0; c < cp; ++c) {
        diff[i * cp + c] = diff[(i + 1) * cp + c] - diff[i * cp + c];
      }
    }
  }
  double fac = 1.0;
  for (std::size_t k = 0; k < order; ++k) {
    fac *= static_cast<double>(p - k);
  }
  const std::size_t rows = p - order + 1;
  std::vector<T> hodo(rows * cp);
  for (std::size_t i = 0; i < hodo.size(); ++i) {
    hodo[i] = static_cast<T>(fac * diff[i]);
  }
  evaluate_1d_kernel<T>(mdview<const T, 2>(hodo.data(), rows, cp), pts,
                        mdview<T, 2>(out, pts.size(), cp));
}

/// Write the derivative of an order above the degree of a polynomial Bezier: zero where it can be
/// evaluated, NaN where it cannot, so that a non-finite input never reads as an exact zero. A
/// component is NaN at a point with a NaN or infinite coordinate, and at every point when its
/// column of control points holds a NaN or an infinity.
///
/// Args:
///     ctrl (std::span<const T>): The control points, `cp` values per row.
///     pts (const EvalPoints<T>&): The points.
///     cp (std::size_t): Values per control point (the rank).
///     out (T*): `(pts.count, cp)` values.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed).
template <StorageFloat T>
void zero_derivative_into(std::span<const T> ctrl, const EvalPoints<T>& pts, std::size_t cp,
                          T* out) {
  using std::isfinite;
  std::vector<bool> column_finite(cp, true);
  for (std::size_t i = 0; i < ctrl.size(); ++i) {
    column_finite[i % cp] = column_finite[i % cp] && isfinite(ctrl[i]);
  }
  const std::size_t dim = pts.dirs.size();
  std::vector<std::vector<bool>> finite(dim);
  for (std::size_t d = 0; d < dim; ++d) {
    finite[d].resize(pts.dirs[d].size());
    for (std::size_t j = 0; j < pts.dirs[d].size(); ++j) {
      finite[d][j] = isfinite(pts.dirs[d][j]);
    }
  }
  std::vector<std::size_t> idx(dim, 0);
  for (std::size_t j = 0; j < pts.count; ++j) {
    bool ok = true;
    for (std::size_t d = 0; d < dim; ++d) {
      ok = ok && finite[d][pts.lattice ? idx[d] : j];
    }
    for (std::size_t c = 0; c < cp; ++c) {
      out[j * cp + c] =
          ok && column_finite[c] ? static_cast<T>(0) : std::numeric_limits<T>::quiet_NaN();
    }
    if (pts.lattice) {
      for (std::size_t d = dim; d-- > 0;) {
        if (++idx[d] < pts.dirs[d].size()) {
          break;
        }
        idx[d] = 0;
      }
    }
  }
}

/// Advance a multi-index in lexicographic order (last component fastest) within `bounds`
/// (exclusive upper limits); return false after the last index, leaving it all zero.
inline bool next_multi_index(std::vector<std::size_t>& idx, std::span<const std::size_t> bounds) {
  for (std::size_t d = idx.size(); d-- > 0;) {
    if (++idx[d] < bounds[d]) {
      return true;
    }
    idx[d] = 0;
  }
  return false;
}

/// Read access to homogeneous derivative values: element `(row, c)` is `data[row * stride + c]`.
template <StorageFloat T>
struct HomRef {
  const T* data;
  std::size_t stride;
};

/// The generalized quotient rule (Algorithm A4.2, extended to several variables) for the
/// partial derivative of highest order of `A / w`, from the homogeneous partial derivatives of
/// `(A, w)`:
///
///     D^k f = (D^k A - sum_{0 < j <= k} C(k, j) D^j w D^(k - j) f) / w,
///
/// with `j <= k` componentwise and `C(k, j)` the product of the componentwise binomials, over all
/// multi-indices `k <= orders` in lexicographic order. Every operation is in `T`, as the NumPy
/// arrays it ports were.
///
/// Args:
///     hom (const std::vector<HomRef<T>>&): The homogeneous derivatives, indexed by the
///         lexicographic position of the multi-index in `0..extents`.
///     extents (std::span<const std::size_t>): `orders[d] + 1` per direction.
///     count (std::size_t): The number of points.
///     rank (std::size_t): The number of coordinates, the weight excluded.
///     out (T*): The derivative of the highest order, `(count, rank)`.
template <StorageFloat T>
void quotient_rule(const std::vector<HomRef<T>>& hom, std::span<const std::size_t> extents,
                   std::size_t count, std::size_t rank, T* out) {
  const std::size_t dim = extents.size();
  std::size_t total = 1;
  std::vector<std::size_t> stride(dim, 1);
  for (std::size_t d = dim; d-- > 0;) {
    stride[d] = total;
    total *= extents[d];
  }
  std::vector<std::vector<T>> results(total);
  std::vector<std::size_t> k_idx(dim, 0);
  std::vector<std::size_t> j_idx(dim, 0);
  std::vector<std::size_t> bound(dim, 0);
  for (std::size_t kf = 0; kf < total; ++kf) {
    results[kf].resize(count * rank);
    T* v = results[kf].data();
    for (std::size_t row = 0; row < count; ++row) {
      for (std::size_t c = 0; c < rank; ++c) {
        v[row * rank + c] = hom[kf].data[row * hom[kf].stride + c];
      }
    }
    for (std::size_t d = 0; d < dim; ++d) {
      bound[d] = k_idx[d] + 1;
      j_idx[d] = 0;
    }
    while (next_multi_index(j_idx, bound)) {
      double binom = 1.0;
      std::size_t jf = 0;
      std::size_t df = 0;
      for (std::size_t d = 0; d < dim; ++d) {
        binom *=
            binomial_double(static_cast<long long>(k_idx[d]), static_cast<long long>(j_idx[d]));
        jf += j_idx[d] * stride[d];
        df += (k_idx[d] - j_idx[d]) * stride[d];
      }
      const T coeff = static_cast<T>(binom);
      for (std::size_t row = 0; row < count; ++row) {
        const T w = hom[jf].data[row * hom[jf].stride + rank];
        const T cw = coeff * w;
        for (std::size_t c = 0; c < rank; ++c) {
          v[row * rank + c] = v[row * rank + c] - cw * results[df][row * rank + c];
        }
      }
    }
    for (std::size_t row = 0; row < count; ++row) {
      const T w = hom[0].data[row * hom[0].stride + rank];
      for (std::size_t c = 0; c < rank; ++c) {
        v[row * rank + c] = v[row * rank + c] / w;
      }
    }
    next_multi_index(k_idx, extents);
  }
  std::copy(results[total - 1].begin(), results[total - 1].end(), out);
}

/// Evaluate the partial derivative of the given orders at arbitrary points or on a lattice, for
/// any `dim`, into `out` (`(count, rank)`).
template <StorageFloat T>
void derivatives_into(const Bezier<T>& b, const EvalPoints<T>& pts,
                      std::span<const long long> orders, T* out) {
  const std::size_t dim = b.dim();
  const std::size_t cp = b.cp_size();
  const std::size_t rank = b.rank();
  const std::size_t count = pts.count;
  if (!b.rational()) {
    for (std::size_t d = 0; d < dim; ++d) {
      if (static_cast<std::size_t>(orders[d]) > b.degree(d)) {
        // Exactly zero, with no table built (an order of a billion would ask for gigabytes).
        zero_derivative_into<T>(b.control_points(), pts, cp, out);
        return;
      }
    }
  }
  if (dim == 1 && !b.rational()) {
    polynomial_derivative_1d_into<T>(b, pts.dirs[0], static_cast<std::size_t>(orders[0]), out);
    return;
  }
  if (dim == 1) {
    const auto nd1 = static_cast<std::size_t>(orders[0]) + 1;
    const mdview<const T, 2> ctrl(b.control_points().data(), b.shape()[0], cp);
    NdArray<T> table({count, nd1, cp}, for_overwrite);
    evaluate_derivatives_1d_kernel<T>(ctrl, pts.dirs[0], static_cast<int>(orders[0]),
                                      table.template view<3>());
    std::vector<HomRef<T>> hom;
    for (std::size_t k = 0; k < nd1; ++k) {
      hom.push_back({table.data() + k * cp, nd1 * cp});
    }
    const std::size_t extents[1] = {nd1};
    quotient_rule<T>(hom, extents, count, rank, out);
    return;
  }
  std::vector<DirBasis<T>> tab;
  tab.reserve(dim);
  std::vector<std::size_t> extents(dim);
  for (std::size_t d = 0; d < dim; ++d) {
    tab.push_back(tabulate_direction<T>(b.degree(d), pts.dirs[d], orders[d]));
    extents[d] = static_cast<std::size_t>(orders[d]) + 1;
  }
  std::vector<BasisRef<T>> refs(dim);
  if (!b.rational()) {
    for (std::size_t d = 0; d < dim; ++d) {
      refs[d] = tab[d].row(static_cast<std::size_t>(orders[d]));
    }
    contract(b, pts, refs, out);
    return;
  }
  std::size_t total = 1;
  for (const std::size_t e : extents) {
    total *= e;
  }
  std::vector<std::vector<T>> store(total);
  std::vector<HomRef<T>> hom;
  std::vector<std::size_t> k_idx(dim, 0);
  for (std::size_t kf = 0; kf < total; ++kf) {
    for (std::size_t d = 0; d < dim; ++d) {
      refs[d] = tab[d].row(k_idx[d]);
    }
    store[kf].resize(count * cp);
    contract(b, pts, refs, store[kf].data());
    hom.push_back({store[kf].data(), cp});
    next_multi_index(k_idx, extents);
  }
  quotient_rule<T>(hom, extents, count, rank, out);
}

}  // namespace pantr::bezier::detail
