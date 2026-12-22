/// @file quasi_interpolate.hpp
/// @brief The Lee-Lyche-Mørken quasi-interpolant onto a tensor-product B-spline space.
///
/// Each coefficient is a local point-value functional `lambda_j(f) = sum_k a_{j,k} f(x_{j,k})`: per
/// direction, the value at `f` of the coefficient of `B_j` in the spline that interpolates `f` on a
/// run of knot intervals of the function's support. The B-splines non-zero there are linearly
/// independent on it, so the operator reproduces the space (`Q B_j = B_j`).
///
/// The run is the single interval holding the function's Greville abscissa (the one to its right at
/// a break), or the nearest interval of the function's support where that one misses it (see
/// `detail::llm_direction`), sampled at `degree + 1` equispaced points, wherever the rounding of
/// that functional is within what `detail::llm_accuracy` allows it. It grows with the degree, on
/// uniform knots faster than exponentially, so past a moderate degree the run is widened
/// over the support. Where the directions together still exceed the accuracy, every run is widened
/// to the smallest norm found (`detail::llm_tables`), and a space that exceeds it even then is
/// refused. The bound, its derivation and the wider runs are in `detail/llm_functional.hpp`.
///
/// A periodic function's abscissa is wrapped into the domain, and its position in a block whose
/// functions wrap past `num_basis` is taken modulo `num_basis`. Points, local systems, weights and
/// coefficients are `double`; a caller rounds the coefficients to the space's type.
#pragma once

#include "pantr/bspline/bspline.hpp"
#include "pantr/bspline/detail/llm_functional.hpp"
#include "pantr/bspline/knot_factories.hpp"
#include "pantr/bspline/space.hpp"
#include "pantr/bspline/space_1d.hpp"
#include "pantr/config.hpp"
#include "pantr/core/errors.hpp"
#include "pantr/core/mdspan.hpp"
#include "pantr/core/ndarray.hpp"
#include "pantr/core/scalar.hpp"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace pantr::bspline {

namespace detail {

/// The points and weights of every function of one direction.
///
/// Attributes:
///     points (NdArray<double>): `(num_basis, width)`, `width` the most samples a function of the
///         direction takes, `degree + 1` where every function samples one interval. A function with
///         fewer repeats its last point.
///     weights (NdArray<double>): `(num_basis, width)`, 0 at a repeated point.
///     worst (LlmLimits): The largest norm and the largest reproduction defect of the functionals.
struct LlmDirection {
  NdArray<double> points;
  NdArray<double> weights;
  LlmLimits worst;
};

/// Copy a functional into one row of `width` entries, repeating its last point with weight 0.
inline void llm_store(const LlmFunctional& f, std::span<double> points, std::span<double> weights) {
  std::copy(f.points.begin(), f.points.end(), points.begin());
  std::copy(f.weights.begin(), f.weights.end(), weights.begin());
  const auto count = static_cast<std::ptrdiff_t>(f.points.size());
  std::fill(points.begin() + count, points.end(), f.points.back());
  std::fill(weights.begin() + count, weights.end(), 0.0);
}

/// The interval function `j` samples first.
///
/// It is the one holding the function's Greville abscissa (the one to the right at a break; the end
/// interval for an abscissa outside the domain) when that interval lies in the function's support,
/// and otherwise the nearest interval that does, distance counted in intervals (the left one first
/// at equal distance; cyclically, in a periodic space, while a non-periodic space's search does not
/// wrap). The knots past a periodic space's domain are the periodic images of its own (the
/// constructor refuses a vector that is not), so there the abscissa misses the support only at a
/// break of multiplicity at least `degree + 1` bounding it: the function ending there and the one
/// starting there both have the mean of `degree` copies of the break as their abscissa, which lands
/// on the break or rounds to either side of it, and the support of such a function is the single
/// interval on the other side, a neighbour. Membership is read from each interval's block, not from
/// the comparison of the abscissa with the breaks.
///
/// Args:
///     axis (const LlmAxis&): The direction.
///     j (std::int64_t): The function, in `[0, num_basis)`.
///     greville (double): Its Greville abscissa, wrapped into a periodic domain.
///
/// Raises:
///     value_error: The function has no interval of the domain in its support (it lies wholly
///         before or after the domain).
[[nodiscard]] inline std::int64_t llm_start_cell(const LlmAxis& axis, std::int64_t j,
                                                 double greville) {
  // searchsorted(breaks, greville, side="right") - 1, clamped to an interval.
  const std::int64_t n = axis.num_cells();
  const auto it = std::upper_bound(axis.breaks.begin(), axis.breaks.end(), greville);
  const auto above = static_cast<std::int64_t>(it - axis.breaks.begin());
  const std::int64_t cell = above == 0 ? 0 : (std::min)(above - 1, n - 1);
  if (llm_find(axis, cell, j)) {
    return cell;
  }
  for (std::int64_t d = 1; d < n; ++d) {
    const auto left = static_cast<std::int64_t>(axis.interval(cell - d));
    if ((cell >= d || axis.periodic) && llm_find(axis, left, j)) {
      return left;
    }
    const auto right = static_cast<std::int64_t>(axis.interval(cell + d));
    if ((cell + d < n || axis.periodic) && llm_find(axis, right, j)) {
      return right;
    }
  }
  throw value_error("Basis function " + std::to_string(j) +
                    " has no knot interval of the domain in its support, so no "
                    "quasi-interpolation functional can be built for it.");
}

/// The Greville abscissae in the functions' own order, wrapped into a periodic domain:
/// `BsplineSpace1D::greville()` sorts the wrapped ones, so its entry `j` is in general another
/// function's.
template <StorageFloat T>
[[nodiscard]] std::vector<double> llm_greville(std::span<const T> knots, int degree,
                                               std::int64_t num_basis, bool periodic,
                                               std::pair<T, T> domain) {
  const auto [lo, hi] = domain;
  std::vector<T> g =
      greville_abscissae<T>(knots, degree, static_cast<std::size_t>(num_basis), false, lo, hi);
  if (periodic) {
    for (T& x : g) {
      const T shifted = x - lo;
      x = lo + numpy_mod<T>(shifted, hi - lo);
    }
  }
  return std::vector<double>(g.begin(), g.end());
}

/// Build one direction's Lee-Lyche-Mørken data.
///
/// Args:
///     axis (const LlmAxis&): The direction.
///     greville (std::span<const double>): `llm_greville` of it.
///     limits (LlmLimits): What a functional must meet to be taken on the interval it starts from
///         (`llm_start_cell`), and the wider boxes otherwise (`llm_widened`).
///     degrees (std::span<const int>): The degrees of the whole space.
///     whole (const LlmDirection*): For a window cut from an accepted space, that space's data in
///         this direction: a function that would take more samples than any does there has lost
///         part of its support, its coefficient is not the window's to compute, and it stays on
///         one interval. Null for a space of its own: building then stops at a functional that puts
///         it past `llm_accuracy` whatever the others are; `worst` says so, and the tables are
///         empty.
///
/// Raises:
///     value_error: See `llm_start_cell`.
[[nodiscard]] inline LlmDirection llm_direction(const LlmAxis& axis,
                                                std::span<const double> greville,
                                                const LlmLimits& limits,
                                                std::span<const int> degrees,
                                                const LlmDirection* whole = nullptr) {
  std::vector<LlmFunctional> all;
  std::size_t width = 0;
  LlmLimits worst{0.0, 0.0};
  for (std::int64_t j = 0; j < axis.num_basis; ++j) {
    const std::int64_t cell = llm_start_cell(axis, j, greville[static_cast<std::size_t>(j)]);
    const std::int64_t target = llm_target(axis, cell, j);
    const auto c = static_cast<std::size_t>(cell);
    LlmFunctional f = llm_on_cell(axis, cell, target, axis.breaks[c], axis.breaks[c + 1]);
    if (!f.meets(limits)) {
      LlmFunctional wide = llm_widened(axis, cell, target, llm_support(axis, cell, target), limits);
      if (whole == nullptr || wide.points.size() <= whole->points.shape()[1]) {
        f = std::move(wide);
      }
    }
    worst = {(std::max)(worst.norm, f.norm), (std::max)(worst.defect, f.defect)};
    if (whole == nullptr &&
        !(llm_reproduction_bound(std::span<const LlmLimits>(&worst, 1), degrees) <= llm_accuracy)) {
      return {NdArray<double>({0, 0}), NdArray<double>({0, 0}), worst};
    }
    width = (std::max)(width, f.points.size());
    all.push_back(std::move(f));
  }
  LlmDirection out{NdArray<double>({all.size(), width}, for_overwrite),
                   NdArray<double>({all.size(), width}, for_overwrite), worst};
  for (std::size_t j = 0; j < all.size(); ++j) {
    llm_store(all[j], {out.points.data() + j * width, width},
              {out.weights.data() + j * width, width});
  }
  return out;
}

/// Every direction's data, and the limits it was built to.
///
/// Attributes:
///     dirs (std::vector<LlmDirection>): Per direction; cut short at the one by which the bound
///     passes
///         `llm_accuracy`.
///     limits (std::vector<LlmLimits>): Per direction.
///     bound (double): `llm_reproduction_bound` of the directions' worst.
struct LlmTables {
  std::vector<LlmDirection> dirs;
  std::vector<LlmLimits> limits;
  double bound;
};

/// Build a space's data: within the shares of `llm_limits` where they give the accuracy, and
/// otherwise with the smallest norm in every direction, by which one direction can make up for
/// another that exceeds its share.
[[nodiscard]] inline LlmTables llm_tables(std::span<const LlmAxis> axes,
                                          std::span<const std::vector<double>> greville,
                                          std::span<const int> degrees) {
  LlmTables out{{}, llm_limits(degrees), 0.0};
  const auto build = [&] {
    out.dirs.clear();
    std::vector<LlmLimits> worst;
    for (std::size_t d = 0; d < axes.size(); ++d) {
      out.dirs.push_back(llm_direction(axes[d], greville[d], out.limits[d], degrees));
      worst.push_back(out.dirs.back().worst);
      out.bound = llm_reproduction_bound(worst, degrees);
      if (!(out.bound <= llm_accuracy)) {
        return false;
      }
    }
    return true;
  };
  if (!build()) {
    for (LlmLimits& l : out.limits) {
      l.norm = 1.0;
    }
    static_cast<void>(build());
  }
  return out;
}

/// Whether the space on the same breakpoints, each degree lowered to at most `degree`
/// (`llm_lowered_axis`), meets `llm_accuracy`.
[[nodiscard]] inline bool llm_accepts_lowered(std::span<const LlmAxis> axes, int degree) {
  std::vector<LlmAxis> lowered;
  std::vector<std::vector<double>> greville;
  std::vector<int> degrees;
  for (const LlmAxis& axis : axes) {
    const LlmAxis a = llm_lowered_axis(axis, (std::min)(axis.degree, degree));
    degrees.push_back(a.degree);
    greville.push_back(llm_greville<double>(a.knots, a.degree, a.num_basis, a.periodic,
                                            {a.breaks.front(), a.breaks.back()}));
    lowered.push_back(a);
  }
  return llm_tables(lowered, greville, degrees).bound <= llm_accuracy;
}

/// Estimate the work of building a space's functionals, for a caller deciding whether to release a
/// lock around it.
///
/// It counts per function one dense inverse, `2 K^3` operations, on the widest box it can take,
/// `K = 2 degree + 1`: a heuristic between a function that stays on one interval, whose own inverse
/// is about an eighth of that, and one that tries several boxes.
template <StorageFloat T>
[[nodiscard]] double llm_build_ops(const BsplineSpace<T>& space) {
  double ops = 0.0;
  for (const BsplineSpace1D<T>& s : space.spaces()) {
    const double widest = 2.0 * static_cast<double>(s.degree()) + 1.0;
    ops += static_cast<double>(s.num_basis()) * 2.0 * widest * widest * widest;
  }
  return ops;
}

}  // namespace detail

/// The staged Lee-Lyche-Mørken quasi-interpolant onto a tensor-product space: the points to
/// sample, then the coefficients from the samples (design §3.6). Immutable.
///
/// The points are listed function by function (the functions in C order, the last direction
/// fastest), each function's `block()` points as the tensor grid of its per-direction
/// points, again in C order. A direction gives every function as many points as the function that
/// needs most; one that needs fewer lists its last point again, with weight 0.
///
/// Attributes:
///     space_ (BsplineSpace<T>): The target space (holds).
///     degrees_ (std::vector<int>): Its degrees.
///     dirs_ (std::vector<detail::LlmDirection>): Per direction, points and weights.
///     limits_ (std::vector<detail::LlmLimits>): Per direction, what a functional had to meet.
///     bound_ (double): The rounding bound; for a window, that of the space it is cut from.
template <StorageFloat T>
class QuasiInterpolation {
 public:
  /// Build the per-direction functionals.
  ///
  /// Raises:
  ///     value_error: A function has no interval of the domain in its support; or the rounding
  ///         bound of the coefficients (`reproduction_bound`) exceeds `detail::llm_accuracy`, in a
  ///         message that names, approximately, the highest lower degree accepted on the space's
  ///         breakpoints.
  explicit QuasiInterpolation(BsplineSpace<T> space)
      : QuasiInterpolation(std::move(space), nullptr) {}

  /// Build the functionals of a window cut from a larger space, refusing nothing.
  ///
  /// A function whose whole support lies in the window gets the functional it has in the larger
  /// space. One at the window's border has lost part of its support and may have no accurate
  /// functional; its coefficient is another rank's to compute.
  ///
  /// Args:
  ///     window (BsplineSpace<T>): The window.
  ///     whole (const QuasiInterpolation&): The functionals of the space it is cut from.
  ///
  /// Raises:
  ///     value_error: The degrees of `window` are not those of `whole`; or a function has no
  ///         interval of the domain in its support.
  [[nodiscard]] static QuasiInterpolation of_window(BsplineSpace<T> window,
                                                    const QuasiInterpolation& whole) {
    return QuasiInterpolation(std::move(window), &whole);
  }

  /// The target space.
  [[nodiscard]] const BsplineSpace<T>& space() const noexcept { return space_; }

  /// The bound on the error of a coefficient of a spline of the space, relative to the spline's
  /// largest coefficient, when the samples are its values rounded once.
  ///
  /// At most `detail::llm_accuracy`; the derivation is in `detail/llm_functional.hpp`. For a
  /// window, that of the space it is cut from, which holds for the functions whose whole support
  /// lies in the window.
  [[nodiscard]] double reproduction_bound() const noexcept { return bound_; }

  /// The number of points per function: `prod(degree + 1)` where every function samples one
  /// interval, more where some direction samples a wider run.
  [[nodiscard]] std::size_t block() const {
    std::size_t b = 1;
    for (const detail::LlmDirection& d : dirs_) {
      b *= d.points.shape()[1];
    }
    return b;
  }

  /// The number of functions.
  [[nodiscard]] std::size_t num_functions() const {
    std::size_t n = 1;
    for (const detail::LlmDirection& d : dirs_) {
      n *= d.points.shape()[0];
    }
    return n;
  }

  /// Every sample point.
  ///
  /// Returns:
  ///     NdArray<double>: `(num_functions() * block(), dim)`.
  [[nodiscard]] NdArray<double> points() const {
    const std::size_t dim = dirs_.size();
    const std::size_t blk = block();
    const std::size_t nf = num_functions();
    NdArray<double> out({nf * blk, dim}, for_overwrite);
    std::vector<std::size_t> f_idx(dim, 0);
    std::vector<std::size_t> k_idx(dim, 0);
    double* dst = out.data();
    for (std::size_t f = 0; f < nf; ++f) {
      unravel(f, [this](std::size_t d) { return dirs_[d].points.shape()[0]; }, f_idx);
      for (std::size_t k = 0; k < blk; ++k) {
        unravel(k, [this](std::size_t d) { return dirs_[d].points.shape()[1]; }, k_idx);
        for (std::size_t d = 0; d < dim; ++d) {
          const std::size_t order = dirs_[d].points.shape()[1];
          *dst++ = dirs_[d].points.data()[f_idx[d] * order + k_idx[d]];
        }
      }
    }
    return out;
  }

  /// The coefficients from the samples at `points()`.
  ///
  /// Each function's block of values is contracted with its weights one direction at a time, the
  /// first direction first.
  ///
  /// Args:
  ///     values (mdview<const double, 2>): `(num_functions() * block(), rank)`.
  ///
  /// Returns:
  ///     NdArray<double>: `(n_0, ..., n_{d-1}, rank)`.
  ///
  /// Raises:
  ///     value_error: Another number of rows.
  [[nodiscard]] NdArray<double> coefficients(mdview<const double, 2> values) const {
    const std::size_t blk = block();
    const std::size_t nf = num_functions();
    const std::size_t rank = values.extent(1);
    if (values.extent(0) != nf * blk) {
      throw value_error("QuasiInterpolation: expected " + std::to_string(nf * blk) +
                        " rows of values, got " + std::to_string(values.extent(0)) + ".");
    }
    std::vector<std::size_t> shape;
    for (const detail::LlmDirection& d : dirs_) {
      shape.push_back(d.points.shape()[0]);
    }
    shape.push_back(rank);
    NdArray<double> out(std::move(shape), for_overwrite);
    std::vector<std::size_t> f_idx(dirs_.size(), 0);
    std::vector<double> cur(blk * rank);
    std::vector<double> next(blk * rank);
    for (std::size_t f = 0; f < nf; ++f) {
      unravel(f, [this](std::size_t d) { return dirs_[d].points.shape()[0]; }, f_idx);
      std::copy(values.data_handle() + f * blk * rank, values.data_handle() + (f + 1) * blk * rank,
                cur.begin());
      std::size_t rest = blk * rank;
      for (std::size_t d = 0; d < dirs_.size(); ++d) {
        const std::size_t order = dirs_[d].points.shape()[1];
        const double* w = dirs_[d].weights.data() + f_idx[d] * order;
        rest /= order;
        for (std::size_t r = 0; r < rest; ++r) {
          double acc = 0.0;
          for (std::size_t k = 0; k < order; ++k) {
            acc += w[k] * cur[k * rest + r];
          }
          next[r] = acc;
        }
        std::swap(cur, next);
      }
      std::copy(cur.begin(), cur.begin() + static_cast<std::ptrdiff_t>(rank),
                out.data() + f * rank);
    }
    return out;
  }

 private:
  // `whole`: null, or the functionals of the space that `space` is a window of.
  QuasiInterpolation(BsplineSpace<T> space, const QuasiInterpolation* whole)
      : space_(std::move(space)) {
    std::vector<detail::LlmAxis> axes;
    std::vector<std::vector<double>> greville;
    for (const BsplineSpace1D<T>& s : space_.spaces()) {
      degrees_.push_back(s.degree());
      axes.push_back(detail::llm_axis<T>(s));
      greville.push_back(
          detail::llm_greville<T>(s.knots(), s.degree(), s.num_basis(), s.periodic(), s.domain()));
    }
    if (whole != nullptr) {
      if (degrees_ != whole->degrees_) {
        throw value_error("The window and the space it is cut from differ in degrees.");
      }
      limits_ = whole->limits_;
      bound_ = whole->bound_;
      for (std::size_t d = 0; d < axes.size(); ++d) {
        dirs_.push_back(
            detail::llm_direction(axes[d], greville[d], limits_[d], degrees_, &whole->dirs_[d]));
      }
      return;
    }
    detail::LlmTables tables = detail::llm_tables(axes, greville, degrees_);
    if (!(tables.bound <= detail::llm_accuracy)) {
      const int limit =
          detail::llm_degree_limit(*std::max_element(degrees_.begin(), degrees_.end()),
                                   [&](int q) { return detail::llm_accepts_lowered(axes, q); });
      throw detail::llm_refusal(degrees_, tables.bound, limit);
    }
    dirs_ = std::move(tables.dirs);
    limits_ = std::move(tables.limits);
    bound_ = tables.bound;
  }

  /// Unravel `flat` into C-order indices over extents given per direction.
  template <class Extent>
  void unravel(std::size_t flat, Extent extent, std::vector<std::size_t>& idx) const {
    for (std::size_t d = dirs_.size(); d-- > 0;) {
      const std::size_t e = extent(d);
      idx[d] = flat % e;
      flat /= e;
    }
  }

  BsplineSpace<T> space_;
  std::vector<int> degrees_;
  std::vector<detail::LlmDirection> dirs_;
  std::vector<detail::LlmLimits> limits_;
  double bound_ = 0.0;
};

/// Quasi-interpolate a function with functionals already built.
///
/// Args:
///     qi (const QuasiInterpolation<T>&): The functionals.
///     f (F&&): As for the overload taking a space.
///
/// Returns:
///     Bspline<T>: A non-rational B-spline, the coefficients rounded to `T`.
///
/// Raises:
///     value_error: `f` returned another number of values.
template <StorageFloat T, class F>
  requires std::invocable<F&, mdview<const double, 2>>
[[nodiscard]] Bspline<T> quasi_interpolate(const QuasiInterpolation<T>& qi, F&& f) {
  const NdArray<double> pts = qi.points();
  const NdArray<double> values = f(pts.template view<2>());
  const std::size_t m = pts.shape()[0];
  if ((values.rank() != 1 && values.rank() != 2) || values.shape()[0] != m) {
    throw value_error(
        "quasi_interpolate: the function returned another number of values than the " +
        std::to_string(m) + " points.");
  }
  const std::size_t rank = values.rank() == 1 ? 1 : values.shape()[1];
  const NdArray<double> c = qi.coefficients(mdview<const double, 2>(values.data(), m, rank));
  std::vector<std::size_t> shape(c.shape().begin(), c.shape().end());
  NdArray<T> cp(std::move(shape), for_overwrite);
  std::transform(c.data(), c.data() + c.size(), cp.data(),
                 [](double v) { return static_cast<T>(v); });
  return Bspline<T>(qi.space(), std::move(cp), false);
}

/// Quasi-interpolate a function onto a tensor-product space: the convenience form taking a C++
/// callable.
///
/// Args:
///     space (const BsplineSpace<T>&): The target space.
///     f (F&&): Called once as `f(points)` on the `(M, dim)` sample points
///         (`mdview<const double, 2>`); returns an `NdArray<double>` of `M` values or `(M, rank)`.
///
/// Returns:
///     Bspline<T>: A non-rational B-spline, the coefficients rounded to `T`.
///
/// Raises:
///     value_error: See `QuasiInterpolation`; `f` returned another number of values.
template <StorageFloat T, class F>
  requires std::invocable<F&, mdview<const double, 2>>
[[nodiscard]] Bspline<T> quasi_interpolate(const BsplineSpace<T>& space, F&& f) {
  return quasi_interpolate(QuasiInterpolation<T>(space), std::forward<F>(f));
}

}  // namespace pantr::bspline
