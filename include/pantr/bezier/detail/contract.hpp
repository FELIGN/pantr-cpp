/// @file contract.hpp
/// @brief Contraction of a Bezier's control points with one basis matrix per direction, at
///        arbitrary points (point by point) or on a lattice (one mode product per direction).
///
/// None of these kernels validates anything; `evaluate.hpp` checks the arguments first.
#pragma once

#include "pantr/bezier/bezier.hpp"
#include "pantr/bezier/detail/eval_points.hpp"
#include "pantr/config.hpp"
#include "pantr/core/ndarray.hpp"
#include "pantr/core/scalar.hpp"
#include "pantr/parallel/parallel_for.hpp"

#include <algorithm>
#include <cstddef>
#include <span>
#include <vector>

namespace pantr::bezier::detail {

/// Contract the control points with one basis matrix per direction at arbitrary points: for each
/// point, direction 0 first (`einsum("pi,i...->p...")`), then direction 1 on what is left, and so
/// on, each sum ascending in the contracted index and accumulated in `T`.
///
/// Args:
///     ctrl (std::span<const T>): Control points over `shape`.
///     shape (std::span<const std::size_t>): `(n_0, ..., n_{dim-1}, cp)`.
///     bases (const std::vector<BasisRef<T>>&): One basis matrix per direction, `n_pts` rows.
///     n_pts (std::size_t): Number of points.
///     dst (T*): Output `(n_pts, cp)`.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed).
template <StorageFloat T>
void contract_points(std::span<const T> ctrl, std::span<const std::size_t> shape,
                     const std::vector<BasisRef<T>>& bases, std::size_t n_pts, T* dst) {
  const std::size_t dim = shape.size() - 1;
  const std::size_t cp = shape.back();
  // sizes[d] is the number of values left to contract at stage d, prod_{e >= d} n_e * cp.
  std::vector<std::size_t> sizes(dim + 1);
  sizes[dim] = cp;
  for (std::size_t d = dim; d-- > 0;) {
    sizes[d] = sizes[d + 1] * shape[d];
  }
  // Stage d does one multiply-add per value left to contract, sizes[d] of them.
  double ops = 0.0;
  for (std::size_t d = 0; d < dim; ++d) {
    ops += 2.0 * static_cast<double>(sizes[d]);
  }
  const std::size_t buf_size = dim > 1 ? sizes[1] : 0;
  parallel::parallel_for(
      n_pts, parallel::WorkEstimate{(std::max)(ops, 1.0)}, [&](std::size_t begin, std::size_t end) {
        std::vector<T> buf0(buf_size);
        std::vector<T> buf1(buf_size);
        for (std::size_t j = begin; j < end; ++j) {
          const T* src = ctrl.data();
          for (std::size_t d = 0; d < dim; ++d) {
            const std::size_t m = sizes[d + 1];
            T* out = d + 1 == dim ? dst + j * cp : (d % 2 == 0 ? buf0.data() : buf1.data());
            const T* row = bases[d].data + j * bases[d].row_stride;
            for (std::size_t i = 0; i < m; ++i) {
              out[i] = static_cast<T>(0);
            }
            for (std::size_t k = 0; k < shape[d]; ++k) {
              const T coeff = row[k];
              const T* s = src + k * m;
              for (std::size_t i = 0; i < m; ++i) {
                out[i] = out[i] + coeff * s[i];
              }
            }
            src = out;
          }
        }
      });
}

/// `row = sum_k coeff[k] src[k * inner : (k + 1) * inner]`, summed over `k` in ascending order.
///
/// A `noexcept` function of its own so that GCC vectorises it: written inside a body that may
/// throw (a `parallel_for` chunk), GCC 14 with `-ffp-contract=on` treats the contracted `fma` as a
/// statement that can throw and leaves the loop scalar. The arithmetic is the same either way.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed).
template <StorageFloat T>
void combine_rows(T* row, const T* coeff, const T* src, std::size_t n, std::size_t inner) noexcept {
  const T c0 = coeff[0];
  for (std::size_t i = 0; i < inner; ++i) {
    row[i] = c0 * src[i];
  }
  for (std::size_t k = 1; k < n; ++k) {
    const T ck = coeff[k];
    const T* sk = src + k * inner;
    for (std::size_t i = 0; i < inner; ++i) {
      row[i] = row[i] + ck * sk[i];
    }
  }
}

/// One mode product of `contract_lattice`: `out(o, a, :) = sum_k basis(a, k) src(o, k, :)` for
/// `o < outer`, `a < m`, over rows of `inner` contiguous values; each row is one parallel item and
/// each output value the sum over `k` in ascending order.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed).
template <StorageFloat T>
void lattice_stage(const T* src, BasisRef<T> basis, std::size_t outer, std::size_t n, std::size_t m,
                   std::size_t inner, T* out) {
  // One output row costs a multiply-add per contracted index and value.
  const double ops = 2.0 * static_cast<double>(n) * static_cast<double>(inner);
  parallel::parallel_for(outer * m, parallel::WorkEstimate{(std::max)(ops, 1.0)},
                         [&](std::size_t begin, std::size_t end) {
                           std::size_t o = begin / m;
                           std::size_t a = begin - o * m;
                           for (std::size_t r = begin; r < end; ++r) {
                             T* row = out + r * inner;
                             const T* base = src + o * n * inner;
                             const T* coeff = basis.data + a * basis.row_stride;
                             combine_rows<T>(row, coeff, base, n, inner);
                             if (++a == m) {
                               a = 0;
                               ++o;
                             }
                           }
                         });
}

/// Contract the control points with one basis matrix per direction on a lattice.
///
/// One mode product per direction (`lattice_stage`), in the order of directions that writes the
/// fewer intermediate and output values: first to last, where stage `d` turns
/// `(m_0..m_{d-1}, n_d..n_{dim-1}, cp)` into `(m_0..m_d, n_{d+1}.., cp)` (NumPy's `tensordot` order
/// in the previous release), or last to first, where it turns `(n_0..n_d, m_{d+1}.., cp)` into
/// `(n_0..n_{d-1}, m_d.., cp)`. The two orders sum the same products in another order, so they
/// differ only by rounding; the choice depends on the extents alone, never on the thread count.
///
/// Args:
///     ctrl (std::span<const T>): Control points, row-major over `shape`.
///     shape (std::span<const std::size_t>): `(n_0, ..., n_{dim-1}, cp)`.
///     bases (const std::vector<BasisRef<T>>&): One basis matrix per direction, `counts[d]` rows.
///     counts (std::span<const std::size_t>): Points per direction.
///     dst (T*): Output `(counts[0], ..., counts[dim-1], cp)`.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed).
template <StorageFloat T>
void contract_lattice(std::span<const T> ctrl, std::span<const std::size_t> shape,
                      const std::vector<BasisRef<T>>& bases, std::span<const std::size_t> counts,
                      T* dst) {
  const std::size_t dim = shape.size() - 1;
  const std::size_t cp = shape.back();
  // Values written by the stage of direction d, in either order: the directions already
  // contracted carry their point counts, the others their coefficient counts.
  const auto written = [&](std::size_t d, bool forward) {
    std::size_t v = cp;
    for (std::size_t e = 0; e < dim; ++e) {
      const bool done = forward ? e <= d : e >= d;
      v *= done ? counts[e] : shape[e];
    }
    return v;
  };
  double cost_forward = 0.0;
  double cost_backward = 0.0;
  std::size_t scratch = 0;
  for (std::size_t d = 0; d < dim; ++d) {
    cost_forward += static_cast<double>(written(d, true));
    cost_backward += static_cast<double>(written(d, false));
  }
  const bool forward = cost_forward < cost_backward;
  for (std::size_t s = 0; s + 1 < dim; ++s) {
    const std::size_t d = forward ? s : dim - 1 - s;
    scratch = (std::max)(scratch, written(d, forward));
  }
  // Intermediates alternate between two buffers; with two directions only one is needed.
  NdArray<T> buf0({dim > 1 ? scratch : 0}, for_overwrite);
  NdArray<T> buf1({dim > 2 ? scratch : 0}, for_overwrite);
  const T* src = ctrl.data();
  for (std::size_t s = 0; s < dim; ++s) {
    const std::size_t d = forward ? s : dim - 1 - s;
    std::size_t outer = 1;
    std::size_t inner = cp;
    for (std::size_t e = 0; e < d; ++e) {
      outer *= forward ? counts[e] : shape[e];
    }
    for (std::size_t e = d + 1; e < dim; ++e) {
      inner *= forward ? shape[e] : counts[e];
    }
    T* out = s + 1 == dim ? dst : (s % 2 == 0 ? buf0.data() : buf1.data());
    lattice_stage<T>(src, bases[d], outer, shape[d], counts[d], inner, out);
    src = out;
  }
}

/// Contract the control points with the basis matrices at the given points.
///
/// Args:
///     b (const Bezier<T>&): The Bézier.
///     pts (const EvalPoints<T>&): The points.
///     bases (const std::vector<BasisRef<T>>&): One basis table per direction, at `pts`.
///     dst (T*): `(pts.count, cp_size)` values.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed).
template <StorageFloat T>
void contract(const Bezier<T>& b, const EvalPoints<T>& pts, const std::vector<BasisRef<T>>& bases,
              T* dst) {
  if (pts.lattice) {
    std::vector<std::size_t> counts(pts.dirs.size());
    for (std::size_t d = 0; d < counts.size(); ++d) {
      counts[d] = pts.dirs[d].size();
    }
    contract_lattice<T>(b.control_points(), b.shape(), bases, counts, dst);
  } else {
    contract_points<T>(b.control_points(), b.shape(), bases, pts.count, dst);
  }
}

}  // namespace pantr::bezier::detail
