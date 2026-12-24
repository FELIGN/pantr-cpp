/// @file knot_removal.hpp
/// @brief Knot removal (Piegl and Tiller A5.8) with a tolerance on the deviation of the control
/// points, and the tolerances that decide what the default removes.
///
/// **What the kernel's tolerance grades.** `detail::remove_knot_kernel` accepts a removal when the
/// Euclidean distance between two reconstructions of the same control point stays within `tol`.
/// That distance is taken over *the columns of the array it is given*, which for a rational spline
/// are the homogeneous coordinates `[w x, w y, w z, w]` and not the projected point. A caller's
/// budget, on the other hand, is a distance in projected space. The two are different quantities,
/// and `homogeneous_deviation_tolerance` is where they are reconciled.
#pragma once

#include "pantr/bspline/bspline.hpp"
#include "pantr/bspline/detail/oslo.hpp"
#include "pantr/bspline/detail/refine_common.hpp"
#include "pantr/bspline/knots.hpp"
#include "pantr/bspline/space.hpp"
#include "pantr/bspline/space_1d.hpp"
#include "pantr/config.hpp"
#include "pantr/core/errors.hpp"
#include "pantr/core/format.hpp"
#include "pantr/core/mdspan.hpp"
#include "pantr/core/ndarray.hpp"
#include "pantr/core/scalar.hpp"
#include "pantr/tolerance.hpp"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace pantr::bspline {

/// Extra factor on the strict tier for the round-off floor of an exact removal.
///
/// With `get_strict` this is `8 eps`, and it is applied per step of the reconstruction chain: the
/// floor for the first copy of a knot is `8 (degree + 1) eps * control-point scale`.
///
/// **Shape.** Removing a knot once runs Algorithm A5.8's two one-sided reconstructions towards each
/// other, at most `degree + 1` control points from each side, and reads off how far apart they
/// land. Each step is one divided difference of the previous result, so an `eps`-sized error enters
/// at every one of the `degree + 1` of them and the largest quantity any of them handles is the
/// control-point scale. The steps are *not* convex combinations (the `1 / alpha` in the recurrence
/// can amplify), so this is an operation count and not a proved bound.
///
/// **The multiplier is a heuristic.** `removal_floor_safety = 2.0` doubles the strict tier, as
/// `knot_merge_safety` does, for an FMA contraction and a differing summation order on top of the
/// count; it is admitted as a heuristic and not derived.
///
/// **Later copies of one knot.** On an exactly removable net, what pass `t` of one removal call
/// measures is the rounding the net already carries (chiefly from the insertion that made it) sent
/// through a linear map, plus the kernel's own rounding: the blending weights depend only on the
/// knots, so the map does too. Its 1-norm `kappa_t` (`detail::removal_discrepancy_norms`) bounds
/// the part due to the net's rounding by `kappa_t` times the largest rounding of one control point,
/// and that bound is sharp. `kappa_t` changes from copy to copy by a factor set by where the knot
/// sits, usually upwards: at degree 5, three copies of a knot a sixteenth from a clamped end with
/// interior knots `1/4` and `3/4`, the second and third copies have about 22 and 42 times the first
/// copy's, and it can also be smaller than the first copy's. The count above has no term for it, so
/// on its own it can leave a late copy that an explicit tolerance removes. Copy `t` is therefore
/// graded against this floor times `kappa_t / kappa_0`, which is 1 for the first copy. That assumes
/// the net carries a rounding of about `floor / kappa_0` per point, which is admitted and not
/// derived: it is the level the first-copy floor already implies. Where the net carries more, an
/// exactly removable later copy can still stay although its ratio is under the cap.
///
/// **The first copy near a clamped end.** `kappa_0` itself grows towards a clamped end (at degree
/// 5 with interior knots `1/4` and `3/4`, about `3.9e5` for a single copy `1/1024` from the end,
/// against about 85 at `1/16`), so there the first copy's deviation exceeds this floor although
/// the removal moves the spline far less. The floor was derived as the rounding level of the
/// deviation, not of that move; since the curve moves by at most the deviation up to rounding, a
/// deviation within the floor already implied a move within it, and `detail::removal_change_bound`
/// tests that move directly. Inserting the knot back into the result
/// reproduces, in real arithmetic, every control row from its own step of the two one-sided
/// reconstructions, except the row where they meet: that row moves by the deviation itself (A5.8's
/// even case) or by the deviation times one of the step's blending weights, which lie in `(0, 1)`
/// (the odd case), and the spline moves by no more than its control net. Near a clamped end that
/// weight is the small `alpha` whose `1 / alpha` amplified the rounding of the estimate the
/// removal discards, which is where the deviation overstates the move. In the odd case the kernel
/// keeps the estimate whose chain divides by the larger product of blending weights, the less
/// amplified one (A5.8 keeps a fixed one, which near the far end of a clamped domain is the
/// amplified one, and a copy came out near the start and stayed near the end), so a net and its
/// mirror image get the same verdict up to rounding. So the first copy is removed when its
/// deviation, or else its change bound, is within this floor: the bound is at most the deviation up
/// to rounding, so the deviation is the cheap test made first, and the bound decides only what it
/// would refuse. The bound is not sharp where the moved basis function peaks below 1: in the even
/// case it equals the deviation, and a copy whose bound exceeds the floor stays though the spline
/// moves by somewhat less. Later copies keep the grading below.
///
/// The ratio is clamped (`detail::removal_floor_growth`) to at least 1, so no copy is graded below
/// the first and a single removal is graded exactly as before; and to at most
/// `removal_floor_growth_cap`, which keeps the floor within the conservative tier,
/// `get_conservative * scale`. The cap reuses that policy tier ("a condition number up to about
/// 1e3"); it is admitted and not derived. Without it, a floor grown by the whole ratio would admit
/// removals that turn the input's rounding into a change of the curve far above round-off (at
/// degree 7 with seven copies of a knot `1/1024` from a clamped end and interior knots `1/4` and
/// `3/4`, `kappa_6 / kappa_0` is about `1.6e9`). With it, a copy whose deviation exceeds the capped
/// floor stays, losslessly, as a copy over the first-copy floor did before the ratio was
/// introduced.
///
/// All of that describes **one** control point, which is what a curve has per index. See
/// `roundoff_deviation_floor` for the `sqrt` that a surface or a volume adds; the ratio is per
/// point and multiplies it.
inline constexpr double removal_floor_safety = 2.0;

namespace detail {

/// The reductions `control_point_scale` takes over the rows of a control net, fed a run of rows at
/// a time.
///
/// Each reduction is a minimum or a maximum that a NaN takes over, so nothing is rounded across
/// rows and the scale is the same, bit for bit, however the rows are grouped into runs and in
/// whatever order the runs are fed. (The order can decide the sign of a zero extreme, which
/// `scale` squares away.) Knot removal feeds the rows around a removal apart from the rest of the
/// net (`detail::change_bound_within`).
///
/// Attributes:
///     lo_ (std::vector<double>): The least value of each coordinate so far, NaN once one was NaN.
///     hi_ (std::vector<double>): The largest value of each coordinate so far, NaN likewise.
///     magnitude_ (double): The largest row norm so far, NaN once one was NaN.
template <StorageFloat T>
class ControlPointExtent {
 public:
  /// Start with no rows.
  ///
  /// Args:
  ///     cols (std::size_t): The coordinates per control point, at least 1.
  explicit ControlPointExtent(std::size_t cols)
      : lo_(cols, std::numeric_limits<double>::infinity()),
        hi_(cols, -std::numeric_limits<double>::infinity()) {}

  /// Take in a run of rows.
  ///
  /// Args:
  ///     ctrl (std::span<const T>): Control points, flat; every `cols` consecutive values are one
  ///         control point.
  void add(std::span<const T> ctrl) {
    const std::size_t cols = lo_.size();
    const std::size_t rows = ctrl.size() / cols;
    for (std::size_t r = 0; r < rows; ++r) {
      double sq = 0.0;
      for (std::size_t c = 0; c < cols; ++c) {
        const auto x = static_cast<double>(ctrl[r * cols + c]);
        widen(c, x, x);
        // A statement of its own, so no multiply-add is contracted: the budget compares against a
        // distance of a few units of round-off, and a fused rung would round it differently from
        // the others.
        const double square = x * x;
        sq += square;
      }
      raise(std::sqrt(sq));
    }
  }

  /// Take in the rows another extent took in.
  ///
  /// Args:
  ///     other (const ControlPointExtent&): An extent of the same coordinates per control point.
  void add(const ControlPointExtent& other) {
    for (std::size_t c = 0; c < lo_.size(); ++c) {
      widen(c, other.lo_[c], other.hi_[c]);
    }
    raise(other.magnitude_);
  }

  /// Get the scale of the rows taken in: see `control_point_scale`.
  ///
  /// Returns:
  ///     double: `max(bounding-box diagonal, largest ||P_i||)`.
  [[nodiscard]] double scale() const {
    double diag_sq = 0.0;
    for (std::size_t c = 0; c < lo_.size(); ++c) {
      const double extent = hi_[c] - lo_[c];
      const double square = extent * extent;
      diag_sq += square;
    }
    const double diagonal = std::sqrt(diag_sq);
    // Python's `max(diagonal, magnitude)`: the second wins only when strictly larger, so a NaN
    // magnitude loses to the diagonal and a NaN diagonal wins.
    return magnitude_ > diagonal ? magnitude_ : diagonal;
  }

 private:
  /// Widen the range of one coordinate, a NaN of either range staying.
  ///
  /// Args:
  ///     c (std::size_t): The coordinate.
  ///     lo (double): The least value to take in, NaN exactly when `hi` is.
  ///     hi (double): The largest one.
  void widen(std::size_t c, double lo, double hi) {
    if (std::isnan(lo) || std::isnan(lo_[c])) {
      lo_[c] = std::numeric_limits<double>::quiet_NaN();
      hi_[c] = std::numeric_limits<double>::quiet_NaN();
    } else {
      lo_[c] = (std::min)(lo_[c], lo);
      hi_[c] = (std::max)(hi_[c], hi);
    }
  }

  /// Raise the largest row norm, a NaN of either staying.
  ///
  /// Args:
  ///     norm (double): The norm to take in.
  void raise(double norm) {
    if (!std::isnan(magnitude_)) {
      magnitude_ = std::isnan(norm) ? norm : (std::max)(magnitude_, norm);
    }
  }

  std::vector<double> lo_;
  std::vector<double> hi_;
  double magnitude_ = 0.0;
};

/// The end of a net a run of its rows starts from.
enum class NetEnd : std::uint8_t {
  /// The run holds the net's first rows.
  first,
  /// The run holds the net's last rows.
  last,
};

/// The extents of runs of rows at one end of a net, kept from one run to the next.
///
/// Mark `k` is the extent of the `(k + 1) stride` rows nearest the end. The extent of a run is the
/// one of the longest marked run inside it plus the fewer than `stride` rows left over. So a run
/// costs `O(stride)` rows, and each row past the marks once, when the marks first reach it; they
/// stay until `keep` drops them because the rows under them changed.
///
/// Attributes:
///     end_ (NetEnd): The end the runs start from.
///     cols_ (std::size_t): The coordinates per control point.
///     stride_ (std::size_t): The rows from one mark to the next.
///     marks_ (std::vector<ControlPointExtent<T>>): The marks, the shortest run first.
template <StorageFloat T>
class EndExtents {
 public:
  /// Start with no marks.
  ///
  /// Args:
  ///     end (NetEnd): The end of the net the runs start from.
  ///     cols (std::size_t): The coordinates per control point, at least 1.
  ///     stride (std::size_t): The rows from one mark to the next, at least 1.
  EndExtents(NetEnd end, std::size_t cols, std::size_t stride)
      : end_(end), cols_(cols), stride_(stride) {}

  /// Take a run of rows into an extent, marking the rows it passes for the runs to come.
  ///
  /// Args:
  ///     run (std::span<const T>): The rows from this end of the net on, flat, in the net's order.
  ///     extent (ControlPointExtent<T>&): The extent that takes them in.
  ///
  /// Note:
  ///     Inputs are assumed to be correct (no validation performed): the rows under the marks are
  ///     those the marks were made of.
  void add_to(std::span<const T> run, ControlPointExtent<T>& extent) {
    const std::size_t step = stride_ * cols_;
    const std::size_t marked = run.size() / step;
    while (marks_.size() < marked) {
      ControlPointExtent<T> next = marks_.empty() ? ControlPointExtent<T>(cols_) : marks_.back();
      next.add(from_end(run, marks_.size() * step, step));
      marks_.push_back(std::move(next));
    }
    if (marked > 0) {
      extent.add(marks_[marked - 1]);
    }
    extent.add(from_end(run, marked * step, run.size() - marked * step));
  }

  /// Keep only the marks of the `rows` rows nearest the end, the others having changed.
  ///
  /// Args:
  ///     rows (std::size_t): The rows from this end on that still stand.
  void keep(std::size_t rows) {
    const std::size_t marked = (std::min)(marks_.size(), rows / stride_);
    marks_.erase(marks_.begin() + static_cast<std::ptrdiff_t>(marked), marks_.end());
  }

 private:
  /// Get the values of a run that follow the ones nearest the end.
  ///
  /// Args:
  ///     run (std::span<const T>): The run.
  ///     skip (std::size_t): The values nearest the end to pass over.
  ///     count (std::size_t): The values to get.
  ///
  /// Returns:
  ///     std::span<const T>: The values, in the net's order.
  [[nodiscard]] std::span<const T> from_end(std::span<const T> run, std::size_t skip,
                                            std::size_t count) const {
    return end_ == NetEnd::first ? run.subspan(skip, count)
                                 : run.subspan(run.size() - skip - count, count);
  }

  NetEnd end_;
  std::size_t cols_;
  std::size_t stride_;
  std::vector<ControlPointExtent<T>> marks_;
};

}  // namespace detail

/// Get the magnitude a control-point distance is relative to.
///
/// `max(bounding-box diagonal, largest ||P_i||)` over the rows of `ctrl`, the same pairing of
/// extent and coordinate magnitude that `knot_scale` makes in parametric space. The extent alone is
/// not enough: a small part sitting at `x = 1e6` has control points whose differences carry an
/// absolute error of `eps * 1e6` however small the part is.
///
/// A third length, what the *parametrization* can resolve, has no counterpart here: knot removal
/// grades a distance between control points, which no parametric coordinate enters.
///
/// Computed on the array as given, so for a rational spline it is the scale of the *homogeneous*
/// control points, which is the space the kernel measures in. Computed in `double`.
///
/// Args:
///     ctrl (std::span<const T>): Control points, flat; every `cols` consecutive values are one
///         control point (any order of the points).
///     cols (std::size_t): The coordinates per control point, at least 1.
///
/// Returns:
///     double: The scale, zero only for a control net that is identically zero; NaN when a
///     coordinate is NaN (as NumPy's `max` propagates it).
template <StorageFloat T>
[[nodiscard]] double control_point_scale(std::span<const T> ctrl, std::size_t cols) {
  detail::ControlPointExtent<T> extent(cols);
  extent.add(ctrl);
  return extent.scale();
}

/// Count the control points the kernel's one distance will span, reducing `axis`.
///
/// The control net is flattened along `axis` to `(num_basis[axis], rest)`, so the kernel sees every
/// control point of every *other* direction at once and its Euclidean distance runs over all of
/// them. That count is the product of the basis counts excluding `axis`: one for a curve.
///
/// Kept as its own function because getting it the wrong way round (taking the reduced axis
/// instead of the others) changes the floor by a factor the removal tests are not built to
/// separate; a direct assertion on this number is what pins it.
///
/// Args:
///     shape (std::span<const std::size_t>): The control-net extents `(*num_basis, cp_size)`.
///     axis (std::size_t): The parametric direction being reduced, `< shape.size() - 1`.
///
/// Returns:
///     std::size_t: The number of stacked control points, at least one for a non-empty net.
[[nodiscard]] inline std::size_t num_stacked_control_points(std::span<const std::size_t> shape,
                                                            std::size_t axis) {
  std::size_t n = 1;
  for (std::size_t d = 0; d + 1 < shape.size(); ++d) {
    if (d != axis) {
      n *= shape[d];
    }
  }
  return n;
}

/// Get the round-off deviation budget for the first copy of a knot.
///
/// `removal_floor_safety * get_strict<T>() * (degree + 1) * sqrt(num_stacked) * scale`:
/// `8 (degree + 1) eps` times `control_point_scale` for one control point (an operation count,
/// see `removal_floor_safety`), times a `sqrt` for how many control points the kernel grades at
/// once.
///
/// This is the default budget of the first copy of a knot (a later copy multiplies it, see
/// `removal_floor_safety`), and it is deliberately *not* a geometric one. A knot that a spline
/// does not actually need is removable exactly, and what stands between it and a bit-for-bit
/// reconstruction is round-off: the net's own, sent through the reconstruction, and the
/// reconstruction's. A budget at that level therefore aims at "remove what is genuinely redundant
/// and nothing else", which for the first copy is the one default that needs no constant beyond the
/// admitted `removal_floor_safety`. Close to the start of a clamped domain the first copy's
/// deviation overstates how far the removal moves the spline, and a copy it would refuse is graded
/// on a bound of that move instead (see `removal_floor_safety`). Anything looser is a statement
/// about how much geometry the caller is willing to lose, which only the caller can make.
///
/// **Why `sqrt(num_stacked)`.** For a curve the kernel compares one control point against one
/// control point. For a surface or a volume it does not: the flattening collapses every *other*
/// direction into the trailing axis first, so the single Euclidean distance A5.8 computes runs over
/// `num_stacked` control points at once. Stacking is exactly what a 2-norm aggregates,
/// `|| (d_1, ..., d_n) || = sqrt(sum ||d_k||^2) <= sqrt(n) max_k ||d_k||`, so a slice whose every
/// point is at its own per-point floor lands at `sqrt(num_stacked)` times that floor. This is a
/// bound, not a statistical estimate: it holds however the per-point errors are correlated. Without
/// it the default is too tight by that factor on anything but a curve, and it *silently* refuses an
/// exactly redundant knot, with no error and no warning, once the stack is large enough.
///
/// What the aggregate cannot see is *which* point moved. A slice could in principle spend the
/// whole budget on one control point, which would then sit `sqrt(num_stacked)` above its own floor.
/// Grading per point instead would need the kernel to return a per-point distance rather than one
/// scalar. In practice the reconstructions share their weights and run on data of one magnitude, so
/// the error is spread across the slice rather than concentrated.
///
/// It is expressed in the units the kernel measures in, so for a rational spline it is a
/// homogeneous distance and does **not** go through `homogeneous_deviation_tolerance`: a floor is a
/// statement about the arithmetic, and the arithmetic happens in homogeneous coordinates.
///
/// Args:
///     ctrl (std::span<const T>): Control points as the kernel will see them, homogeneous for a
///         rational spline; every `cols` consecutive values are one control point.
///     cols (std::size_t): The coordinates per control point.
///     degree (int): Polynomial degree in the direction being reduced.
///     num_stacked (std::size_t): How many control points the kernel's distance spans, i.e. the
///         product of the basis counts of every direction *except* the one being reduced. One for a
///         curve.
///
/// Returns:
///     double: Absolute deviation budget, in the units of `ctrl`.
template <StorageFloat T>
[[nodiscard]] double roundoff_deviation_floor(std::span<const T> ctrl, std::size_t cols, int degree,
                                              std::size_t num_stacked) {
  const double scale = control_point_scale<T>(ctrl, cols);
  const double per_point = removal_floor_safety * static_cast<double>(tolerance::get_strict<T>()) *
                           static_cast<double>(degree + 1) * scale;
  return per_point * std::sqrt(static_cast<double>(num_stacked));
}

/// Get the largest factor the default floor grows by for a later copy of one knot.
///
/// `conservative_eps_factor / (removal_floor_safety * strict_eps_factor * (degree + 1))`, so the
/// first-copy floor of `roundoff_deviation_floor` times this factor is
/// `get_conservative * scale * sqrt(num_stacked)`: the cap keeps the default within the
/// conservative tier (rationale in `removal_floor_safety`). The factors are powers of two, so the
/// quotient is exact up to the division by `degree + 1`.
///
/// Below 1 from degree 512 on, where the first-copy floor already exceeds the conservative tier;
/// `detail::removal_floor_growth` then keeps the first-copy floor.
///
/// Args:
///     degree (int): Polynomial degree in the direction being reduced, at least 0.
///
/// Returns:
///     double: The cap on `kappa_t / kappa_0`.
[[nodiscard]] constexpr double removal_floor_growth_cap(int degree) noexcept {
  return tolerance::conservative_eps_factor /
         (removal_floor_safety * tolerance::strict_eps_factor * static_cast<double>(degree + 1));
}

/// How a removal is graded against its deviation budget.
enum class RemovalBudget : std::uint8_t {
  /// Every copy against the budget as given: an explicit tolerance, or an infinite budget. Where a
  /// copy's deviation exceeds a finite one, the copies are also graded on a bound of the change
  /// each
  /// removal makes (`detail::remove_copies_by_change`), and the grading that removes more is kept.
  fixed,
  /// Copy `t` against the budget times `detail::removal_floor_growth`: the budget is the
  /// first-copy round-off floor of `roundoff_deviation_floor`. A first copy whose deviation
  /// exceeds it is removed when `detail::removal_change_bound` is within it.
  roundoff_floor,
};

/// Pull a projected-space deviation budget back to homogeneous control points.
///
/// `TOL = d w_min / (1 + |P|_max)`, with `|P|_max = max_i ||P_i||_2` in **Euclidean** coordinates
/// and `w_min = min_i w_i`. This is Eq. (5.30) of Piegl and Tiller, *The NURBS Book*, 2nd ed.
/// (Springer, 1997), p. 185, given there for Algorithm A5.8, which `remove_knot_kernel` otherwise
/// implements faithfully.
///
/// Why it is needed: the kernel measures one Euclidean distance `D` over every column of the array
/// it is handed, which for a rational spline are the homogeneous coordinates `[w x, w y, w z, w]`.
/// Moving the homogeneous point by `dP^w` moves the projected point by `(dP^w_xyz - P dP^w_w) / w`,
/// so
///
///     |dP| <= (|dP^w_xyz| + |P| |dP^w_w|) / w <= D (1 + |P|) / w,
///
/// and requiring `D <= d w_min / (1 + |P|_max)` gives `|dP| <= d` for every point, since
/// `w >= w_min` and `|P| <= |P|_max`. Without it, a deviation carried by the **weight** column is
/// graded as though it were a coordinate: with the perturbation in the weight and the coordinates
/// large, the actual projected deviation exceeds the requested tolerance by orders of magnitude. A
/// circle cannot show this, because its weights are structurally tied to its coordinates.
///
/// Two honest caveats.
///
/// `w_min = min_i w_i`, and weights are required strictly positive (see Raises), so it is a minimum
/// and not a minimum of absolute values.
///
/// The bound is **tight for a weight-carried perturbation and conservative for a purely geometric
/// one**, by up to a factor `1 + |P|_max`. Splitting `D` optimally between the two parts gives
/// `sqrt(1 + |P|_max^2)`, which differs from `1 + |P|_max` by at most `sqrt(2)`, so almost none of
/// that conservatism comes from the triangle inequality: it comes from the kernel compressing a
/// length and a weight into a single Euclidean distance, which loses the direction. Removing it
/// would mean the kernel grading the two parts separately.
///
/// That is also why `1 + |P|_max` adds a pure number to a length, and the consequence has to be
/// stated rather than waved past. The inhomogeneity is not an error in the formula: it is inherited
/// from `D` itself, whose squared value adds `(length * weight)^2` to `weight^2`, so `D` is not a
/// quantity of one unit and no pullback out of it can be. The **bound is sound at every scale**
/// (the derivation above uses nothing about the size of `|P|`) but its *tightness* is not scale
/// invariant, and where the crossover sits depends on the unit the model is written in:
///
///   * `|P|_max >> 1`: tight for a weight-carried deviation, loose by `|P|_max` for a purely
///     coordinate-carried one.
///   * `|P|_max << 1`: the reverse. Tight for a coordinate-carried deviation, loose by
///     `1 / |P|_max` for a weight-carried one.
///
/// The verdict is therefore covariant in the safe direction only: a small model refuses removals
/// its budget would allow, and never accepts one it would not.
///
/// Closing that gap is a kernel change, not a better pullback. It needs the kernel to grade
/// `||dP^w_xyz|| / w` and `|P| |dP^w_w| / w` against `d` **separately**, which is dimensionally
/// clean, tight in both regimes and fully covariant. Compressing them into one Euclidean distance
/// is what loses the direction, and once lost it cannot be recovered here.
///
/// Args:
///     ctrl (std::span<const T>): Homogeneous control points, flat; every `cols` consecutive values
///         are one control point, the last the weight.
///     cols (std::size_t): The coordinates per control point, the weight included, at least 2.
///     tol_euclidean (double): The caller's deviation budget, a distance in projected space.
///
/// Returns:
///     double: The equivalent budget on homogeneous control points; NaN, with no error, when a
///     weight or a coordinate is NaN.
///
/// Raises:
///     value_error: Any weight is non-positive. The conversion divides by the weights to recover
///         `|P|_max`, and a zero weight has no projected point to convert to; the same
///         precondition is checked by `locate`, and stating it here is what keeps a degenerate
///         weight from silently producing `TOL = 0` and refusing every removal in the
///         direction.
template <StorageFloat T>
[[nodiscard]] double homogeneous_deviation_tolerance(std::span<const T> ctrl, std::size_t cols,
                                                     double tol_euclidean) {
  const std::size_t rows = ctrl.size() / cols;
  double w_min = std::numeric_limits<double>::infinity();
  for (std::size_t r = 0; r < rows; ++r) {
    const auto w = static_cast<double>(ctrl[r * cols + cols - 1]);
    if (std::isnan(w)) {
      w_min = w;
      break;
    }
    w_min = (std::min)(w_min, w);
  }
  if (w_min <= 0.0) {
    throw value_error(
        "Knot removal with an explicit tolerance needs strictly positive weights to convert the "
        "tolerance into homogeneous coordinates; the smallest is " +
        py_repr(w_min) + ".");
  }
  double p_max = 0.0;
  for (std::size_t r = 0; r < rows; ++r) {
    const auto w = static_cast<double>(ctrl[r * cols + cols - 1]);
    double sq = 0.0;
    for (std::size_t c = 0; c + 1 < cols; ++c) {
      const double x = static_cast<double>(ctrl[r * cols + c]) / w;
      const double square = x * x;  // its own statement: no contraction (see control_point_scale)
      sq += square;
    }
    const double norm = std::sqrt(sq);
    if (std::isnan(p_max)) {
      continue;
    }
    p_max = std::isnan(norm) ? norm : (std::max)(p_max, norm);
  }
  return tol_euclidean * w_min / (1.0 + p_max);
}

/// The result of removing knots from one direction.
///
/// Attributes:
///     knots (std::vector<T>): The knot vector after the removals.
///     ctrl (NdArray<T>): Control points, extents `(rows, cols)`.
///     removals (int): How many knots were removed, `0 <= removals <= num`.
template <StorageFloat T>
struct RemovalResult {
  std::vector<T> knots;
  NdArray<T> ctrl;
  int removals;
};

namespace detail {

/// Convert a tolerance to the storage type for a comparison made in it, as NumPy compares a
/// `float32` array with a Python float: the float is rounded to `float32` first. A tolerance past
/// the range of `float` becomes infinite (the conversion itself would be undefined).
template <StorageFloat T>
[[nodiscard]] T tolerance_in(double tol) noexcept {
  if constexpr (std::same_as<T, float>) {
    constexpr double largest = static_cast<double>((std::numeric_limits<float>::max)());
    if (tol > largest) {
      return std::numeric_limits<float>::infinity();
    }
    if (tol < -largest) {
      return -std::numeric_limits<float>::infinity();
    }
  }
  return static_cast<T>(tol);
}

/// Find the last index and the multiplicity of the knot class a value falls in, reading only the
/// knots near it.
///
/// The answer of `find_knot_index_and_multiplicity`, whose classes are those of `classify_knots`:
/// a class ends where the step to the next knot exceeds `tol`, and is represented by its first
/// knot. The classes are not formed: a binary search finds the first knot `k` with
/// `T(k - value) >= -limit` (`limit` the tolerance in the storage type), and every class before
/// the one holding `k` lies below `value - limit` and matches nothing. The class holding `k`
/// matches when its first knot does; when that knot lies below instead, the next class can, since
/// its first knot is past `k`; and when the next one's lies above, so do the first knots of all
/// later classes. So at most two classes are tested, each found by walking out from `k` while the
/// steps stay within `tol`: `O(log n)` plus the two classes' multiplicities.
///
/// Args:
///     knot (const Knot&): The knot at an index, `0 <= i < size`; the knots are non-decreasing.
///     size (std::size_t): The number of knots.
///     knot_value (double): The knot value to locate.
///     tol (double): Absolute parametric tolerance.
///
/// Returns:
///     std::pair<std::size_t, std::int64_t>: `(r, s)`, the index of the last knot of the class and
///     its multiplicity.
///
/// Raises:
///     value_error: No class within `tol` of `knot_value`.
template <StorageFloat T, std::invocable<std::size_t> Knot>
[[nodiscard]] std::pair<std::size_t, std::int64_t> locate_knot_class(const Knot& knot,
                                                                     std::size_t size,
                                                                     double knot_value,
                                                                     double tol) {
  const T value = static_cast<T>(knot_value);
  const T limit = tolerance_in<T>(tol);
  // The first knot not below `value - limit`.
  std::size_t lo = 0;
  std::size_t hi = size;
  while (lo < hi) {
    const std::size_t mid = lo + (hi - lo) / 2;
    if (static_cast<T>(knot(mid) - value) < -limit) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  // Whether a class ends between knots `i - 1` and `i`: the step formed in `T` and compared in
  // `double`, as `classify_knots` cuts.
  const auto cut = [&knot, tol](std::size_t i) {
    return static_cast<double>(static_cast<T>(knot(i) - knot(i - 1))) > tol;
  };
  if (lo < size) {
    std::size_t first = lo;
    while (first > 0 && !cut(first)) {
      --first;
    }
    for (std::size_t candidate = 0; candidate < 2 && first < size; ++candidate) {
      std::size_t last = first;
      while (last + 1 < size && !cut(last + 1)) {
        ++last;
      }
      if (std::abs(static_cast<T>(knot(first) - value)) <= limit) {
        return {last, static_cast<std::int64_t>(last - first + 1)};
      }
      first = last + 1;
    }
  }
  throw value_error("Knot value " + py_repr(knot_value) +
                    " not found in knot vector (tolerance=" + py_repr(tol) + ").");
}

/// Find the last index and the multiplicity of the knot class a value falls in.
///
/// The class is the first one (of all of them, ghost knots included) whose representative lies
/// within `tol` of `knot_value`. The comparison is absolute: a relative one (NumPy's `isclose` with
/// its default `rtol = 1e-5`) would match a knot up to `1e-5 |knot_value|` away, so a removal
/// request would silently target a different knot (10.0 away at a knot value of `1e6`). It is made
/// in the storage type, as NumPy makes `unique_knots - knot_value` against a Python float. The
/// search reads only the knots near the value (`locate_knot_class`).
///
/// Args:
///     knots (std::span<const T>): The knot vector.
///     degree (int): Degree; unused, kept for the callers that pass it.
///     knot_value (double): The knot value to locate.
///     tol (double): Absolute parametric tolerance.
///
/// Returns:
///     std::pair<std::size_t, std::int64_t>: `(r, s)`, the index of the last knot of the class and
///     its multiplicity.
///
/// Raises:
///     value_error: No class within `tol` of `knot_value`.
template <StorageFloat T>
[[nodiscard]] std::pair<std::size_t, std::int64_t> find_knot_index_and_multiplicity(
    std::span<const T> knots, int /*degree*/, double knot_value, double tol) {
  return locate_knot_class<T>([knots](std::size_t i) { return knots[i]; }, knots.size(), knot_value,
                              tol);
}

/// Get the blending weight `alpha` of one step of `remove_knot_kernel`.
///
/// `(knot_value - lo) / (hi - lo)`, the knot difference of the storage type and the weight of
/// `double`. A zero difference gives a zero weight, as in the source; a valid space cannot produce
/// one here (it needs `degree + 2` equal knots).
///
/// Args:
///     knot_value (double): The knot being removed, as stored.
///     lo (T): The lower knot of the step.
///     hi (T): The upper knot of the step.
///
/// Returns:
///     double: The weight.
template <StorageFloat T>
[[nodiscard]] double removal_alpha(double knot_value, T lo, T hi) noexcept {
  const T denom = static_cast<T>(hi - lo);
  return denom != T{0} ? (knot_value - static_cast<double>(lo)) / static_cast<double>(denom) : 0.0;
}

/// Get `kappa_t`, the 1-norm of the discrepancy map of each pass of `remove_knot_kernel`.
///
/// The discrepancy pass `t` measures is linear in the control points, `D_t(P) = sum_k C_{t,k} P_k`,
/// with coefficients fixed by the knots (all earlier passes accepted), so a rounding `delta_k` of
/// each control point moves it by at most `kappa_t max_k ||delta_k||`, `kappa_t = sum_k |C_{t,k}|`.
/// The coefficients are found by running the kernel's own recurrence, with its own weights, on the
/// identity: one column per control row the passes read, rows `r - degree - num` to
/// `r - multiplicity + num`.
///
/// Args:
///     degree (int): Polynomial degree.
///     knots (std::span<const T>): Knot vector.
///     knot_value (double): The knot being removed, as stored: `knots[knot_index]`.
///     knot_index (std::size_t): The index `r` of the last knot of its class.
///     multiplicity (int): The multiplicity `s` of that class.
///     num (int): The number of passes.
///
/// Returns:
///     std::vector<double>: `kappa_t` for `t = 0, ..., num - 1`, in `double`.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed): the preconditions of
///     `remove_knot_kernel`. For general use, call `remove_knot_1d`.
template <StorageFloat T>
[[nodiscard]] std::vector<double> removal_discrepancy_norms(int degree, std::span<const T> knots,
                                                            double knot_value,
                                                            std::size_t knot_index,
                                                            int multiplicity, int num) {
  using Index = std::ptrdiff_t;
  const Index order = degree + 1;
  const auto r = static_cast<Index>(knot_index);
  const Index s = multiplicity;
  const Index lo = r - degree - num;  // the first control row any pass reads
  const Index width = degree - s + 2 * static_cast<Index>(num) + 1;
  const auto w = static_cast<std::size_t>(width);

  // `net` row `k` holds the coefficients of control row `lo + k`: the identity to start.
  std::vector<double> net(w * w, 0.0);
  for (std::size_t k = 0; k < w; ++k) {
    net[k * w + k] = 1.0;
  }
  std::vector<double> temp(static_cast<std::size_t>(2 * degree + 1) * w);
  const auto row = [w](std::vector<double>& v, Index i) {
    return std::span<double>(v).subspan(static_cast<std::size_t>(i) * w, w);
  };
  const auto knot = [&knots](Index i) { return knots[static_cast<std::size_t>(i)]; };

  std::vector<double> norms;
  norms.reserve(static_cast<std::size_t>(num));
  Index first = r - degree;
  Index last = r - s;
  for (Index t = 0; t < num; ++t) {
    const Index off = first - 1;
    std::ranges::copy(row(net, off - lo), row(temp, 0).begin());
    std::ranges::copy(row(net, last + 1 - lo), row(temp, last + 1 - off).begin());
    Index i = first;
    Index ii = 1;
    Index j = last;
    Index jj = last - off;
    while (j - i > t) {
      const double alpha_i = removal_alpha<T>(knot_value, knot(i), knot(i + order + t));
      const double alpha_j = removal_alpha<T>(knot_value, knot(j - t), knot(j + order));
      for (std::size_t c = 0; c < w; ++c) {
        const double from_left = (1.0 - alpha_i) * row(temp, ii - 1)[c];
        const double from_right = alpha_j * row(temp, jj + 1)[c];
        row(temp, ii)[c] = (row(net, i - lo)[c] - from_left) / alpha_i;
        row(temp, jj)[c] = (row(net, j - lo)[c] - from_right) / (1.0 - alpha_j);
      }
      ++i;
      ++ii;
      --j;
      --jj;
    }
    double norm = 0.0;
    if (j - i < t) {
      for (std::size_t c = 0; c < w; ++c) {
        norm += std::abs(row(temp, ii - 1)[c] - row(temp, jj + 1)[c]);
      }
    } else {
      const double alpha_i = removal_alpha<T>(knot_value, knot(i), knot(i + order + t));
      for (std::size_t c = 0; c < w; ++c) {
        const double from_right = alpha_i * row(temp, ii + t + 1)[c];
        const double from_left = (1.0 - alpha_i) * row(temp, ii - 1)[c];
        const double blended = from_right + from_left;
        norm += std::abs(row(net, i - lo)[c] - blended);
      }
    }
    norms.push_back(norm);
    i = first;
    j = last;
    while (j - i > t) {
      std::ranges::copy(row(temp, i - off), row(net, i - lo).begin());
      std::ranges::copy(row(temp, j - off), row(net, j - lo).begin());
      ++i;
      --j;
    }
    --first;
    ++last;
  }
  return norms;
}

/// Get the factor the round-off floor is multiplied by for each pass of the default removal.
///
/// `max(1, min(kappa_t / kappa_0, removal_floor_growth_cap(degree)))`, `kappa_t` from
/// `removal_discrepancy_norms` (rationale in `removal_floor_safety`). Exactly 1 for the first
/// pass. The lower clamp is applied last, so it wins where the cap is below 1 (degree 512 and up)
/// and the floor is never below the first-copy floor. A NaN ratio gives 1 as well.
///
/// `kappa_0` is not zero in exact arithmetic: pass 0 is A5.8's test of whether the knot can be
/// removed once, and a map that vanished identically would declare every spline of the space
/// removable, while the splines with one copy fewer of the knot are a proper subspace.
///
/// Args:
///     degree (int): Polynomial degree.
///     knots (std::span<const T>): Knot vector.
///     knot_value (double): The knot being removed, as stored: `knots[knot_index]`.
///     knot_index (std::size_t): The index `r` of the last knot of its class.
///     multiplicity (int): The multiplicity `s` of that class.
///     num (int): The number of passes.
///
/// Returns:
///     std::vector<double>: The factor for `t = 0, ..., num - 1`.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed): the preconditions of
///     `remove_knot_kernel`. For general use, call `remove_knot_1d`.
template <StorageFloat T>
[[nodiscard]] std::vector<double> removal_floor_growth(int degree, std::span<const T> knots,
                                                       double knot_value, std::size_t knot_index,
                                                       int multiplicity, int num) {
  std::vector<double> growth =
      removal_discrepancy_norms<T>(degree, knots, knot_value, knot_index, multiplicity, num);
  if (growth.empty()) {  // `num` is 0 at degree 0, where `remove_knot_1d` caps it at the degree
    return growth;
  }
  const double kappa_0 = growth.front();
  const double cap = removal_floor_growth_cap(degree);
  for (double& g : growth) {
    g = (std::max)(1.0, (std::min)(g / kappa_0, cap));
  }
  return growth;
}

/// Get a bound on how far a removal moves the spline: its largest control-point change.
///
/// `max_k ||P_k - P'_k||` over the rows `k` in `[skip_head, rows - skip_tail)`, `P` the control
/// points before the removal and `P'` those of `coarse` re-expressed in the space before it, by
/// inserting the removed knots back (the Oslo refinement of `insert_knots_core`); each distance is
/// the Euclidean one over a row, as the kernel's. The removal moves the spline by `sum_k N_k (P_k -
/// P'_k)`, and the basis is non-negative and sums to one, so at every parameter the move is at most
/// this maximum: a bound on the change of the spline (of its homogeneous form, for a rational one)
/// over the whole domain, exact in real arithmetic. Computed in `double` from `P'`, which carries
/// the rounding of one refinement of the result, as stored, in the storage type.
///
/// Args:
///     degree (int): Polynomial degree.
///     knots (std::span<const T>): The knot vector before the removal.
///     ctrl (mdview<const T, 2>): The control points before the removal, extents `(n + 1, rank)`.
///     coarse (const RemovalResult<T>&): The removal's result, whose knots are `knots` less the
///         removed copies.
///     skip_head (std::size_t): Rows left out at the start. Defaults to 0.
///     skip_tail (std::size_t): Rows left out at the end. Defaults to 0.
///
/// Returns:
///     double: The bound; NaN when a coordinate is NaN.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed). For general use, call
///     `remove_knot_1d`.
template <StorageFloat T>
[[nodiscard]] double removal_change_bound(int degree, std::span<const T> knots,
                                          mdview<const T, 2> ctrl, const RemovalResult<T>& coarse,
                                          std::size_t skip_head = 0, std::size_t skip_tail = 0) {
  const NdArray<T> back = insert_knots_core<T>(degree, std::span<const T>(coarse.knots),
                                               coarse.ctrl.template view<2>(), knots);
  const std::size_t rows = ctrl.extent(0) - skip_tail;
  const std::size_t rank = ctrl.extent(1);
  double worst = 0.0;
  for (std::size_t k = skip_head; k < rows; ++k) {
    double sq = 0.0;
    for (std::size_t d = 0; d < rank; ++d) {
      const double diff = static_cast<double>(ctrl.data_handle()[k * rank + d]) -
                          static_cast<double>(back.data()[k * rank + d]);
      const double square = diff * diff;  // its own statement: no contraction
      sq += square;
    }
    const double dist = std::sqrt(sq);
    if (std::isnan(dist)) {
      return dist;
    }
    worst = (std::max)(worst, dist);
  }
  return worst;
}

/// The control rows of a net on either side of the window a removal runs on.
///
/// Attributes:
///     before (std::span<const T>): The rows before the window, flat, in order.
///     after (std::span<const T>): The rows after it.
///     before_extents (EndExtents<T>*): What gives the extent of `before` without reading all of
///         it, updated when asked; null only when `before` and `after` are both empty.
///     after_extents (EndExtents<T>*): The same for `after`.
template <StorageFloat T>
struct NetOutside {
  std::span<const T> before;
  std::span<const T> after;
  EndExtents<T>* before_extents = nullptr;
  EndExtents<T>* after_extents = nullptr;
};

/// Get whether a first copy's change bound, with the rounding of its re-insertion, is within `tol`.
///
/// `removal_change_bound + get_strict * control_point_scale(coarse net) <= tol`. `P'` is computed
/// by one insertion, each row of it one convex combination of two rows `Q_i` of the coarse net with
/// weights from one ratio, so its rounding is at most `4 u max ||Q_k||`, `u = eps / 2`, that is
/// `2 eps max ||Q_k||`; `get_strict` (4 eps: one convex combination, then a subtract) times the
/// coarse net's scale covers it and is added to the bound. The insertion contracts multiply-adds
/// where the deviation path does not, so at the margin the verdict can differ between
/// instruction-set rungs in the last bits; it moves no verdict soundly accepted.
///
/// On a window of a longer net (`KnotRemovalSweep`) the bound is taken over the window. Outside
/// it, re-inserting into the whole net reproduces every finite row exactly (the Oslo row of a
/// function whose support holds no removed copy is a unit vector, each ratio of its recurrence
/// being `0` or a knot difference over itself), so it adds zero to the maximum; the window reaches
/// far enough that the rows it changes read only its own knots. The window's own `degree + 1`
/// rows next to a side where the net goes on are left out of the bound: they lie outside the rows
/// the removal changes, so the whole net reproduces them exactly, but the window's re-insertion
/// does not, its knots ending there as if the domain did (a repeated knot straddling the cut is
/// clamped onto the window's last span, and the row comes back as zero). The scale is the whole
/// coarse net's, bit for bit (`ControlPointExtent`), the rows outside the window entering through
/// the extents the sweep keeps of them (`EndExtents`). It is at least the window's, each
/// of its reductions being monotone in the rows, so a bound the window's scale refuses is refused
/// without asking for the rest of the net. A NaN row outside the window, which makes the whole
/// net's bound NaN, makes the whole scale NaN, and the copy is refused either way; an infinite one
/// makes the whole scale infinite, refused against a finite `tol`, and an infinite `tol` accepts a
/// finite window's deviation before this test.
///
/// Args:
///     degree (int): Polynomial degree.
///     knots (std::span<const T>): The knot vector of the window before the removal.
///     ctrl (mdview<const T, 2>): Its control points, extents `(rows, rank)`.
///     coarse (const RemovalResult<T>&): The removal's result on the window.
///     outside (const NetOutside<T>&): The rows of the net outside the window.
///     tol (double): The first-copy floor.
///
/// Returns:
///     bool: Whether the copy is removed.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed). For general use, call
///     `remove_knot_1d`.
template <StorageFloat T>
[[nodiscard]] bool change_bound_within(int degree, std::span<const T> knots,
                                       mdview<const T, 2> ctrl, const RemovalResult<T>& coarse,
                                       const NetOutside<T>& outside, double tol) {
  const std::size_t rank = ctrl.extent(1);
  const std::span<const T> window(coarse.ctrl.data(), coarse.ctrl.size());
  const std::size_t edge = static_cast<std::size_t>(degree) + 1;
  const double bound =
      removal_change_bound<T>(degree, knots, ctrl, coarse, outside.before.empty() ? 0 : edge,
                              outside.after.empty() ? 0 : edge);
  const auto within = [bound, tol](const ControlPointExtent<T>& extent) {
    const double insertion_rounding =
        static_cast<double>(tolerance::get_strict<T>()) * extent.scale();
    return bound + insertion_rounding <= tol;
  };
  ControlPointExtent<T> extent(rank);
  extent.add(window);
  const bool window_within = within(extent);
  if (!window_within || (outside.before.empty() && outside.after.empty())) {
    return window_within;
  }
  outside.before_extents->add_to(outside.before, extent);
  outside.after_extents->add_to(outside.after, extent);
  return within(extent);
}

/// One copy of a knot removed by `remove_one_copy`.
///
/// Attributes:
///     rows (std::vector<T>): The control rows `r - degree - 1, ..., r - multiplicity` of the net
///         without the copy, flat. The first is the row of that index before the removal and the
///         last the one after it, both unchanged; every other row of the net is too.
///     change (double): A bound on the largest control-point change, rounding included; NaN when a
///         coordinate is NaN.
template <StorageFloat T>
struct OneCopy {
  std::vector<T> rows;
  double change;
};

/// Remove one copy of a knot by reconstructions that do not amplify rounding, and bound the change.
///
/// With `u` the stored knot removed, `P` the net and `Q` the one without the copy, the removal
/// solves `P_i = alpha_i Q_i + (1 - alpha_i) Q_{i-1}`, `alpha_i = (u - U_i) / (U_{i+degree+1} -
/// U_i)`, for the `degree - multiplicity + 1` rows `i` from `first = r - degree` to `last = r -
/// multiplicity`: one equation more than unknowns. A chain from the left takes `Q_i` from row `i`,
/// one from the right `Q_{i-1}`, and the equation of the row `m` where they meet is left over; the
/// others hold up to rounding. A5.8 meets in the middle whatever the weights. A step from the left
/// multiplies the error it is given by `(1 - alpha_i) / alpha_i` and one from the right by
/// `alpha_i / (1 - alpha_i)`, so where the weights stay on one side of 1/2 up to the middle row,
/// one of its chains amplifies rounding exponentially in the degree (by `3^(degree / 2)` for a knot
/// at 1/4 of a clamped domain with no other interior knot).
///
/// **Where they meet here.** The equations are consistent when a combination of the rows vanishes,
/// whose coefficients satisfy `|c_{i+1} / c_i| = alpha_i / (1 - alpha_{i+1})`, and meeting at `m`
/// misses equation `m` by that combination over `|c_m|`. The weights decrease with `i` (`U_i` and
/// `U_{i+degree+1}` do not decrease), so `|c|` grows while `alpha_i + alpha_{i+1} >= 1` and then
/// falls. `m` is its largest, up to the rounding of the weights: the row where the removal changes
/// the net least, and one with `alpha_i >= 1/2` for every row before it and `alpha_i < 1/2` for
/// every row after it, so no step amplifies.
///
/// **The bound.** `change` is the largest `||P_k - alpha_k Q_k - (1 - alpha_k) Q_{k-1}||` over the
/// rows, `Q` as stored, so it counts the rounding of `Q`. The basis is non-negative and sums to
/// one, so the spline moves by at most that. It is computed in `double`, `v` its unit roundoff:
/// each weight is off by at most `3 v` relative, which with the products and the sum leaves at most
/// `5 v (||Q_k|| + ||Q_{k-1}||)`; `get_strict<double>` (`8 v`) times those norms is added. The
/// norm's own rounding, and the difference's, are relative to the result: `(rank + 1) eps` of it.
/// These hold to first order in `v`. A square that underflows loses less than the smallest normal
/// number `w`, so the sum loses less than `rank w` and the norm less than `sqrt(rank w)`, which is
/// added; one that overflows makes the bound infinite or NaN, which refuses the copy.
///
/// **The floor.** Let `d` be what equation `m` is missed by in exact arithmetic, `M` the largest
/// row norm of the two nets and `eps` the storage type's. A step adds at most `5 eps M`, the chains
/// have at most `degree - 1` steps, none amplifies, and row `m` weighs their two errors by
/// `alpha_m` and `1 - alpha_m`; the residual's own rounding and its allowance add at most `5 eps M`
/// and `8 eps M`. So `change <= (1 + 2 (rank + 2) v') d + (5 degree + 8) eps M + sqrt(rank w)`,
/// `v'` the epsilon of `double`, to first order, barring overflow and underflow, and where the
/// knots of the class are stored equal. Where `sqrt(rank w)` is at most `eps M`, a tolerance of `(1
/// + 2 (rank + 2) v') d` plus the floor of `roundoff_deviation_floor`, `8 (degree + 1) eps M`,
/// removes the copy. For a copy just inserted `d` is the insertion's rounding; that the floor alone
/// removes it is observed, not proved.
///
/// Args:
///     degree (int): Polynomial degree.
///     knots (std::span<const T>): The knot vector before the removal.
///     ctrl (mdview<const T, 2>): The control points before the removal, extents `(n + 1, rank)`.
///     knot_index (std::size_t): The index `r` of the last knot of the class: the knot removed.
///     multiplicity (int): The multiplicity of that class, at most `degree`.
///
/// Returns:
///     OneCopy<T>: The rows that replace those of the net, and the bound.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed): the preconditions of
///     `remove_knot_kernel`. For general use, call `remove_knot_1d`.
template <StorageFloat T>
[[nodiscard]] OneCopy<T> remove_one_copy(int degree, std::span<const T> knots,
                                         mdview<const T, 2> ctrl, std::size_t knot_index,
                                         int multiplicity) {
  const std::size_t rank = ctrl.extent(1);
  const auto p = static_cast<std::size_t>(degree);
  const std::size_t first = knot_index - p;
  const std::size_t last = knot_index - static_cast<std::size_t>(multiplicity);
  // In `double` throughout: formed in the storage type, a knot difference of `float` would put an
  // error of its unit roundoff into the bound.
  // A span that overflows would make every weight zero and the bound with it; NaN refuses the copy.
  const auto weight = [knots, knot_index, p](std::size_t i) {
    const auto lo = static_cast<double>(knots[i]);
    const double span = static_cast<double>(knots[i + p + 1]) - lo;
    return std::isfinite(span) ? (static_cast<double>(knots[knot_index]) - lo) / span
                               : std::numeric_limits<double>::quiet_NaN();
  };

  OneCopy<T> out{.rows = std::vector<T>((last - first + 2) * rank), .change = 0.0};
  const auto fine = [&ctrl, rank](std::size_t i) {
    return std::span<const T>(ctrl.data_handle() + i * rank, rank);
  };
  const auto coarse = [&out, first, rank](std::size_t i) {
    return std::span<T>(out.rows).subspan((i + 1 - first) * rank, rank);
  };
  std::ranges::copy(fine(first - 1), coarse(first - 1).begin());
  std::ranges::copy(fine(last + 1), coarse(last).begin());

  std::size_t meet = first;
  while (meet < last && weight(meet) + weight(meet + 1) >= 1.0) {
    ++meet;
  }
  // Each product is a statement of its own, as in `remove_knot_kernel`: no multiply-add is
  // contracted, so the verdict does not depend on the instruction set.
  for (std::size_t i = first; i < meet; ++i) {
    const double alpha = weight(i);
    for (std::size_t d = 0; d < rank; ++d) {
      const double from_left = (1.0 - alpha) * static_cast<double>(coarse(i - 1)[d]);
      coarse(i)[d] = static_cast<T>((static_cast<double>(fine(i)[d]) - from_left) / alpha);
    }
  }
  for (std::size_t i = last; i > meet; --i) {
    const double alpha = weight(i);
    for (std::size_t d = 0; d < rank; ++d) {
      const double from_right = alpha * static_cast<double>(coarse(i)[d]);
      coarse(i - 1)[d] =
          static_cast<T>((static_cast<double>(fine(i)[d]) - from_right) / (1.0 - alpha));
    }
  }

  // Row `k` of the net without the copy. The rows past `last` move down by one; they are read for
  // the other knots of the class, whose weight is not zero where they differ from the one removed.
  const auto after = [&fine, &out, first, last, rank](std::size_t k) {
    return k <= last ? std::span<const T>(out.rows).subspan((k + 1 - first) * rank, rank)
                     : fine(k + 1);
  };
  const double norm_rounding =
      1.0 + static_cast<double>(rank + 1) * std::numeric_limits<double>::epsilon();
  const double underflow =
      std::sqrt(static_cast<double>(rank) * (std::numeric_limits<double>::min)());
  for (std::size_t k = first; k < knot_index; ++k) {
    const double alpha = weight(k);
    const std::span<const T> right = after(k);
    const std::span<const T> left = after(k - 1);
    double sq = 0.0;
    double sq_right = 0.0;
    double sq_left = 0.0;
    for (std::size_t d = 0; d < rank; ++d) {
      const auto x_right = static_cast<double>(right[d]);
      const auto x_left = static_cast<double>(left[d]);
      const double from_right = alpha * x_right;
      const double from_left = (1.0 - alpha) * x_left;
      const double blended = from_right + from_left;
      const double diff = static_cast<double>(fine(k)[d]) - blended;
      const double square = diff * diff;
      const double square_right = x_right * x_right;
      const double square_left = x_left * x_left;
      sq += square;
      sq_right += square_right;
      sq_left += square_left;
    }
    const double magnitude = std::sqrt(sq_right) + std::sqrt(sq_left);
    const double rounding = tolerance::get_strict<double>() * magnitude;
    const double distance = std::sqrt(sq) * norm_rounding;
    const double change = distance + rounding + underflow;
    if (std::isnan(change)) {
      out.change = change;
      break;
    }
    out.change = (std::max)(out.change, change);
  }
  return out;
}

/// Remove a knot up to `num` times, each copy while the bound on its change is within `tol`.
///
/// Each copy is removed by `remove_one_copy` from the net the one before it left, so each moves the
/// spline by at most `tol`, rounding included. The deviation of A5.8's later passes is no such
/// bound: a later copy it accepts can move the net by more.
///
/// Args:
///     degree (int): Polynomial degree.
///     knots (std::span<const T>): Knot vector, `n + degree + 2` entries.
///     ctrl (mdview<const T, 2>): Control points, extents `(n + 1, rank)`.
///     knot_index (std::size_t): The index `r` of the last knot of the class.
///     multiplicity (int): The multiplicity of that class, at most `degree`.
///     num (int): The most removals to attempt, at most `multiplicity`.
///     tol (double): The largest change of the net that one removal may make.
///
/// Returns:
///     RemovalResult<T>: The knots, the control points and the number of removals.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed): the preconditions of
///     `remove_knot_kernel`. For general use, call `remove_knot_1d`.
template <StorageFloat T>
[[nodiscard]] RemovalResult<T> remove_copies_by_change(int degree, std::span<const T> knots,
                                                       mdview<const T, 2> ctrl,
                                                       std::size_t knot_index, int multiplicity,
                                                       int num, double tol) {
  const std::size_t rank = ctrl.extent(1);
  std::vector<T> kept(knots.begin(), knots.end());
  std::vector<T> rows(ctrl.data_handle(), ctrl.data_handle() + ctrl.extent(0) * rank);
  const auto row = [&rows, rank](std::size_t i) {
    return rows.begin() + static_cast<std::ptrdiff_t>(i * rank);
  };
  int removals = 0;
  while (removals < num) {
    const std::size_t r = knot_index - static_cast<std::size_t>(removals);
    const int s = multiplicity - removals;
    const OneCopy<T> copy =
        remove_one_copy<T>(degree, std::span<const T>(kept),
                           mdview<const T, 2>(rows.data(), rows.size() / rank, rank), r, s);
    if (!(copy.change <= tol)) {  // a NaN bound is refused
      break;
    }
    // The copy's rows end where the row after them moves down.
    std::ranges::copy(copy.rows, row(r - static_cast<std::size_t>(degree) - 1));
    const std::size_t dropped = r - static_cast<std::size_t>(s) + 1;
    rows.erase(row(dropped), row(dropped + 1));
    kept.erase(kept.begin() + static_cast<std::ptrdiff_t>(r));
    ++removals;
  }
  NdArray<T> coarse({rows.size() / rank, rank}, for_overwrite);
  std::ranges::copy(rows, coarse.data());
  return RemovalResult<T>{std::move(kept), std::move(coarse), removals};
}

/// Remove the knot at `knot_index` up to `num` times from a 1D B-spline.
///
/// Implements Algorithm A5.8 from *The NURBS Book* (Piegl and Tiller, 1997). Each removal is
/// accepted only if the resulting geometric deviation does not exceed `tol`. That deviation can be
/// the rounding of the net amplified by a factor exponential in the degree, so where a copy's
/// exceeds a finite `tol` under `RemovalBudget::fixed`, `remove_copies_by_change` removes the
/// copies from the net as given, and its result is the one returned if it removes more. Neither
/// count falls when `tol` grows, so neither does their maximum.
///
/// Arithmetic. The knots are of the storage type and so are the control points; the blending
/// weights `alpha` are formed in `double` from the knots, the removed value being the stored knot
/// `knots[knot_index]`, and every control point written into `temp` is rounded to the storage
/// type, as the kernel this replaces did. That knot is the last of its class, the one
/// `remove_copies_by_change` removes first too (then the last one left); where the copies are
/// stored unequal (a space built without snapping, or a raw vector), taking it rather than another
/// copy is a choice.
///
/// Args:
///     degree (int): Polynomial degree.
///     knots (std::span<const T>): Knot vector, `n + degree + 2` entries.
///     ctrl (mdview<const T, 2>): Control points, extents `(n + 1, rank)`.
///     knot_index (std::size_t): The index `r` of the last knot of the class to remove, with
///         `degree + multiplicity <= r <= n` (a knot strictly inside the domain).
///     multiplicity (int): The multiplicity `s` of that class, `1 <= s <= degree + 1`.
///     num (int): The most removals to attempt. **Load-bearing for memory safety**: see the note.
///     tol (double): The largest Euclidean distance between the two intermediate control-point
///         approximations that still accepts a removal (or the largest change, where
///         `remove_copies_by_change` grades it); under `RemovalBudget::roundoff_floor`, the
///         first-copy floor, which pass `t` multiplies by `removal_floor_growth`, and which the
///         first pass also accepts on `removal_change_bound` (see `removal_floor_safety`).
///     budget (RemovalBudget): How `tol` is applied to each pass. Defaults to
///         `RemovalBudget::fixed`, every pass against `tol` as given.
///     outside (const NetOutside<T>&): The rows of the net before and after `ctrl`, when `knots`
///         and `ctrl` are a window of a longer spline (`KnotRemovalSweep`); none by default.
///
/// Returns:
///     RemovalResult<T>: The knots, the control points and the number of removals.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed). For general use, call
///     `remove_knot_1d`.
///
///     **Preconditions on `multiplicity` and `num`, memory safety and not merely correctness:**
///     `multiplicity <= degree + 1`, `2 * num <= degree + multiplicity` and, under
///     `RemovalBudget::fixed`, `num <= multiplicity` (`remove_copies_by_change` reads outside the
///     net past the last copy). The scratch buffer `temp` is sized `(2 degree + 1, rank)` once,
///     before the removal loop. Pass `t` writes up to row `last + 1 - off` with `off = first - 1`;
///     since `first` decreases and `last` increases by one per pass, that highest row is `degree -
///     s + 2 t + 2`, growing by two each time. Keeping it within `2 degree` gives `t <= (degree + s
///     - 2) / 2` for the final pass `t = num - 1`, which is the bound on `num`. The lowest row it
///     writes is the seed row `degree - s + 2` of the first pass (`t = 0`), which is negative from
///     `s = degree + 3` (a write below `temp`) and zero at `s = degree + 2` (the seed of the left
///     end overwritten): `s <= degree + 1` keeps it at 1 or above. The same passes read control
///     rows `off` and `last + 1`, which the precondition on `knot_index` keeps inside `[0, n]`:
///     `off >= s - num >= 0` and `last + 1 <= r <= n`. `remove_knot_1d` establishes all three by
///     refusing a knot of multiplicity above `degree + 1`, by capping `num` at `min(multiplicity,
///     degree)`, which implies the bound on `num` and is one removal conservative for some pairs
///     (`degree = 4`, `multiplicity = 2` would admit `num = 3`), and by refusing a knot that is not
///     strictly inside the domain.
template <StorageFloat T>
[[nodiscard]] RemovalResult<T> remove_knot_kernel(int degree, std::span<const T> knots,
                                                  mdview<const T, 2> ctrl, std::size_t knot_index,
                                                  int multiplicity, int num, double tol,
                                                  RemovalBudget budget = RemovalBudget::fixed,
                                                  const NetOutside<T>& outside = {}) {
  using Index = std::ptrdiff_t;
  // The value every weight below is formed with: the stored knot, so that all the values a caller
  // can match it by run the same arithmetic.
  const auto knot_value = static_cast<double>(knots[knot_index]);
  // The factor each pass multiplies `tol` by; none under a fixed budget, which compares against
  // `tol` itself.
  const std::vector<double> growth =
      budget == RemovalBudget::roundoff_floor
          ? removal_floor_growth<T>(degree, knots, knot_value, knot_index, multiplicity, num)
          : std::vector<double>();
  const std::size_t rank = ctrl.extent(1);
  const auto n = static_cast<Index>(ctrl.extent(0)) - 1;  // last control point index
  const Index m = n + degree + 1;                         // last knot index
  const Index order = degree + 1;
  const auto r = static_cast<Index>(knot_index);
  const Index s = multiplicity;

  // Work on copies so the originals are not modified.
  std::vector<T> wk(knots.begin(), knots.end());
  std::vector<T> wc(ctrl.data_handle(), ctrl.data_handle() + ctrl.extent(0) * rank);
  // Temporary control point buffer (the maximum size needed: 2 degree + 1 rows).
  std::vector<T> temp(static_cast<std::size_t>(2 * degree + 1) * rank);

  const auto at = [rank](std::vector<T>& v, Index row, std::size_t col) -> T& {
    return v[static_cast<std::size_t>(row) * rank + col];
  };

  const Index fout = (2 * r - s - degree) / 2;  // first output row that changes (non-negative)

  // The result of `count` accepted passes, from the working rows `rows` they were written back
  // into: the knots after the removed copies, and the control rows after the removed ones, shift
  // down to close the gaps. The removed rows are the `count` consecutive ones from `gap_lo` when
  // it has a value, otherwise from the first one A5.8 removes (`j_out` below).
  const auto compacted = [&wk, &at, r, m, n, fout, rank](std::vector<T> rows, int count,
                                                         std::optional<Index> gap_lo) {
    std::vector<T> new_knots = wk;
    for (Index k = r + 1; k <= m; ++k) {
      new_knots[static_cast<std::size_t>(k - count)] = new_knots[static_cast<std::size_t>(k)];
    }
    new_knots.resize(new_knots.size() - static_cast<std::size_t>(count));

    // The gap boundaries after the alternating shift:
    Index j_out = fout;
    Index i_out = j_out;
    for (Index k = 1; k < count; ++k) {
      if (k % 2 == 1) {
        ++i_out;
      } else {
        --j_out;
      }
    }
    if (gap_lo.has_value()) {
      j_out = *gap_lo;
      i_out = j_out + count - 1;
    }
    Index dest = j_out;
    for (Index k = i_out + 1; k <= n; ++k) {
      for (std::size_t d = 0; d < rank; ++d) {
        at(rows, dest, d) = at(rows, k, d);
      }
      ++dest;
    }

    const std::size_t new_rows = static_cast<std::size_t>(n + 1 - count);
    NdArray<T> new_ctrl({new_rows, rank}, for_overwrite);
    std::copy(rows.begin(), rows.begin() + static_cast<std::ptrdiff_t>(new_rows * rank),
              new_ctrl.data());
    return RemovalResult<T>{std::move(new_knots), std::move(new_ctrl), count};
  };

  Index first = r - degree;
  Index last = r - s;

  int removals = 0;
  std::optional<Index> accepted_gap_lo;  // `pass_gap_lo` of the last accepted pass
  for (Index t = 0; t < num; ++t) {
    const Index off = first - 1;
    // Seed the temp buffer.
    for (std::size_t d = 0; d < rank; ++d) {
      at(temp, 0, d) = at(wc, off, d);
      at(temp, last + 1 - off, d) = at(wc, last + 1, d);
    }

    // Compute new control points from both sides.
    Index i = first;
    Index ii = 1;
    Index j = last;
    Index jj = last - off;

    // The products of the divisors of each chain: the left one divides by `alpha_i` at every step,
    // the right one by `1 - alpha_j`. A chain's rounding is amplified by about the reciprocal of
    // its product, which the odd case below uses to keep the better of its two estimates.
    double divisor_left = 1.0;
    double divisor_right = 1.0;

    while (j - i > t) {
      const double alpha_i = removal_alpha<T>(knot_value, wk[static_cast<std::size_t>(i)],
                                              wk[static_cast<std::size_t>(i + order + t)]);
      const double alpha_j = removal_alpha<T>(knot_value, wk[static_cast<std::size_t>(j - t)],
                                              wk[static_cast<std::size_t>(j + order)]);

      for (std::size_t d = 0; d < rank; ++d) {
        // A zero `alpha` here is a division by zero (inf or NaN, not a trap). It needs the removed
        // knot equal to a knot of an earlier class, or of the next one: classes are more than the
        // space's tolerance apart, so it is unreachable for a class found by
        // `find_knot_index_and_multiplicity` in a space.
        //
        // Each product is a statement of its own, so no multiply-add is contracted: whether a
        // removal is accepted compares a distance of a few units of round-off with a budget of
        // that size, and a fused rung would round the recurrence differently from the others (and
        // from the kernel this replaces) and could flip the verdict of an adversarial input.
        const double from_left = (1.0 - alpha_i) * static_cast<double>(at(temp, ii - 1, d));
        const double from_right = alpha_j * static_cast<double>(at(temp, jj + 1, d));
        at(temp, ii, d) = static_cast<T>((static_cast<double>(at(wc, i, d)) - from_left) / alpha_i);
        at(temp, jj, d) =
            static_cast<T>((static_cast<double>(at(wc, j, d)) - from_right) / (1.0 - alpha_j));
      }
      divisor_left *= alpha_i;
      divisor_right *= 1.0 - alpha_j;

      ++i;
      ++ii;
      --j;
      --jj;
    }

    // Check deviation.
    const double tol_t = growth.empty() ? tol : tol * growth[static_cast<std::size_t>(t)];
    bool accepted = false;
    // Where the rows this pass removes begin when they are not where A5.8 puts them; see below.
    std::optional<Index> pass_gap_lo;
    if (j - i < t) {
      // Odd case: the distance between the two meeting points. The differences are of the storage
      // type, their squares too, and the sum of `double`.
      //
      // The two estimates sit in rows `i - 1` (from the left chain) and `j + 1` (from the right
      // one), the first and the last row of a span of `t + 2` rows, of which the removal drops
      // `t + 1`. A5.8 drops all but the last when `t` is even and all but the first when it is
      // odd, whichever chain divided by the larger product, so near one end of a clamped domain it
      // kept the amplified estimate and near the other the accurate one, and the default floor
      // refused at one end a removal it makes at the other (issue #135). Keep the estimate whose
      // chain divides by the larger product. If the products are equal the chains amplify alike
      // and A5.8's choice stands. Only the last accepted pass's choice reaches the result: a later
      // pass does not read the rows an earlier pass's estimates sit in.
      if (divisor_left > divisor_right) {
        pass_gap_lo = i;
      } else if (divisor_right > divisor_left) {
        pass_gap_lo = i - 1;
      }
      double dist = 0.0;
      for (std::size_t d = 0; d < rank; ++d) {
        const T diff = static_cast<T>(at(temp, ii - 1, d) - at(temp, jj + 1, d));
        const double square = static_cast<double>(static_cast<T>(diff * diff));
        dist += square;
      }
      dist = std::sqrt(dist);
      accepted = dist <= tol_t;
    } else {
      // Even case: the blended point against the both-side approximation.
      const double alpha_i = removal_alpha<T>(knot_value, wk[static_cast<std::size_t>(i)],
                                              wk[static_cast<std::size_t>(i + order + t)]);
      double dist = 0.0;
      for (std::size_t d = 0; d < rank; ++d) {
        const double from_right = alpha_i * static_cast<double>(at(temp, ii + t + 1, d));
        const double from_left = (1.0 - alpha_i) * static_cast<double>(at(temp, ii - 1, d));
        const double blended = from_right + from_left;
        const double diff = static_cast<double>(at(wc, i, d)) - blended;
        const double square = diff * diff;
        dist += square;
      }
      dist = std::sqrt(dist);
      accepted = dist <= tol_t;
    }

    // Write pass `t`'s reconstruction from `temp` into the control rows it replaces.
    const auto write_back = [&temp, &at, rank, first, last, t, off](std::vector<T>& rows) {
      Index lo = first;
      Index hi = last;
      while (hi - lo > t) {
        for (std::size_t d = 0; d < rank; ++d) {
          at(rows, lo, d) = at(temp, lo - off, d);
          at(rows, hi, d) = at(temp, hi - off, d);
        }
        ++lo;
        --hi;
      }
    };

    // The first copy under the round-off floor: the deviation can overstate how far the removal
    // moves the spline (near the start of a clamped domain), so a deviation above the floor is
    // settled by the change bound instead (rationale in `removal_floor_safety`). Only the first
    // copy: later copies keep the grading by `removal_floor_growth` (the factor `kappa_t /
    // kappa_0`), and the bound there would change what a test pins, that a copy whose norm ratio is
    // below 1 is graded at the first-copy floor (the default equal there to the explicit floor).
    if (!accepted && t == 0 && budget == RemovalBudget::roundoff_floor) {
      std::vector<T> rows = wc;
      write_back(rows);
      const RemovalResult<T> coarse = compacted(std::move(rows), 1, pass_gap_lo);
      accepted = change_bound_within<T>(degree, knots, ctrl, coarse, outside, tol);
    }

    // Under a tolerance as given the change may remove more copies than the deviation does. At
    // multiplicity `degree + 1` there is no row to reconstruct. An infinite tolerance refuses only
    // a deviation that overflowed, and would accept a change that did.
    if (!accepted && budget == RemovalBudget::fixed && multiplicity <= degree &&
        std::isfinite(tol)) {
      RemovalResult<T> by_change =
          remove_copies_by_change<T>(degree, knots, ctrl, knot_index, multiplicity, num, tol);
      if (by_change.removals > removals) {
        return by_change;
      }
    }

    if (!accepted) {
      break;
    }

    write_back(wc);
    accepted_gap_lo = pass_gap_lo;
    --first;
    ++last;
    ++removals;
  }

  if (removals == 0) {
    NdArray<T> same({ctrl.extent(0), ctrl.extent(1)}, for_overwrite);
    std::copy(ctrl.data_handle(), ctrl.data_handle() + ctrl.extent(0) * ctrl.extent(1),
              same.data());
    return RemovalResult<T>{std::vector<T>(knots.begin(), knots.end()), std::move(same), 0};
  }
  return compacted(std::move(wc), removals, accepted_gap_lo);
}

/// Refuse a removal count below one.
///
/// Args:
///     num (std::optional<long long>): The most removals; no value removes as many as possible.
///
/// Raises:
///     value_error: `num < 1`.
inline void check_removal_num(std::optional<long long> num) {
  if (num.has_value() && *num < 1) {
    throw value_error("num must be a positive integer or None, got " + std::to_string(*num) + ".");
  }
}

/// Where one call of `remove_knot_1d` runs the kernel, and how many removals it attempts.
///
/// Attributes:
///     knot_index (std::size_t): The index `r` of the last knot of the class of the value; the
///         removal is computed with `knots[r]`, not with the value.
///     multiplicity (int): The multiplicity `s` of that class.
///     num (int): The removals to attempt, `min(s, degree)` or fewer.
struct RemovalSite {
  std::size_t knot_index = 0;
  int multiplicity = 0;
  int num = 0;
};

/// Locate the knot a removal targets, refuse one the kernel cannot remove, and cap the count.
///
/// Once the knot is located, the value only names it in the messages.
///
/// Args:
///     knot (const Knot&): The knot at an index, `0 <= i < size`.
///     size (std::size_t): The number of knots, `n + degree + 2`.
///     degree (int): Polynomial degree.
///     knot_value (double): The knot value to remove.
///     num (std::optional<long long>): The most removals, at least 1; no value removes as many as
///         possible.
///     tol_space (double): Absolute parametric tolerance for the knot comparisons.
///
/// Returns:
///     RemovalSite: The kernel's `knot_index`, `multiplicity` and `num`.
///
/// Raises:
///     value_error: As `remove_knot_1d`, but for `num < 1` and a net that does not match.
template <StorageFloat T, std::invocable<std::size_t> Knot>
[[nodiscard]] RemovalSite removal_site(const Knot& knot, std::size_t size, int degree,
                                       double knot_value, std::optional<long long> num,
                                       double tol_space) {
  const auto [r, s] = locate_knot_class<T>(knot, size, knot_value, tol_space);

  // Boundary knots of the domain cannot be removed. The knot compared is the stored one the kernel
  // would remove, not the value, so every value that selects a knot is refused or served alike.
  const auto stored = static_cast<double>(knot(r));
  const auto p = static_cast<std::size_t>(degree);
  const auto domain_lo = static_cast<double>(knot(p));
  const auto domain_hi = static_cast<double>(knot(size - p - 1));
  if (std::abs(stored - domain_lo) <= tol_space) {
    throw value_error("Cannot remove boundary knot " + py_repr(knot_value) + " (domain start).");
  }
  if (std::abs(stored - domain_hi) <= tol_space) {
    throw value_error("Cannot remove boundary knot " + py_repr(knot_value) + " (domain end).");
  }
  // The kernel reads control rows `r - degree - num .. r`: only a class strictly between the class
  // of the first and the one of the last domain knot keeps them inside the net. A value outside the
  // domain (the ghost knots of an unclamped vector) is such a class too, and the source read (and
  // wrote) outside its arrays there.
  if (r < p + static_cast<std::size_t>(s) || r + p + 1 >= size) {
    throw value_error("Cannot remove knot " + py_repr(knot_value) +
                      ": it is not an interior knot of the domain [" + py_repr(domain_lo) + ", " +
                      py_repr(domain_hi) + "].");
  }

  // The kernel seeds its scratch row `degree - s + 2`, which is below the buffer from `s = degree +
  // 3` (and on top of the other seed at `s = degree + 2`): a knot may repeat at most `degree + 1`
  // times there, as `check_clamped_knots` demands of the degree kernels. The Numba kernel this
  // replaces survived such a knot only through a negative index wrapping to the buffer's last row.
  if (s > static_cast<std::int64_t>(degree) + 1) {
    throw value_error("Knot removal cannot remove the knot " + py_repr(knot_value) +
                      ", which the knot vector repeats " + std::to_string(s) + " times at degree " +
                      std::to_string(degree) + ": a knot may repeat at most degree + 1 = " +
                      std::to_string(degree + 1) + " times.");
  }

  // Cap at the actual multiplicity (and at degree per the algorithm). This clamp is load-bearing
  // for memory safety, not just a sanity bound: the kernel sizes its scratch buffer for
  // `2 num <= degree + s` and writes outside it past that. `min(s, degree)` implies that bound, so
  // the clamp has to stay, including when the caller supplied `num` explicitly. It holds only for
  // `s <= degree + 1`, which the refusal above establishes (the seed row is the lower bound; this
  // clamp is the upper one).
  const long long max_removals =
      (std::min)(static_cast<long long>(s), static_cast<long long>(degree));
  const long long capped = num.has_value() ? (std::min)(*num, max_removals) : max_removals;
  return RemovalSite{
      .knot_index = r, .multiplicity = static_cast<int>(s), .num = static_cast<int>(capped)};
}

}  // namespace detail

/// Remove a single knot value from a 1D B-spline.
///
/// Args:
///     knots (std::span<const T>): Knot vector, `n + degree + 2` entries.
///     degree (int): Polynomial degree.
///     ctrl (mdview<const T, 2>): Control points, extents `(n + 1, rank)`.
///     knot_value (double): The knot value to remove. It selects a stored knot within `tol_space`,
///         and the removal is refused or computed with that knot (`detail::remove_knot_kernel`
///         says which copy), so all the values that select one knot give one result.
///     num (std::optional<long long>): The most removals; no value removes as many as possible, up
///         to the multiplicity capped at the degree.
///     tol_space (double): Absolute parametric tolerance for the knot comparisons.
///     tol_deviation (double): The largest control-point deviation an accepted removal may have
///         (or change, where `detail::remove_copies_by_change` grades it), already
///         in the units the kernel measures in (homogeneous for a rational spline; see the
///         file note). Infinity accepts every removal. Under `RemovalBudget::roundoff_floor`, the
///         first-copy floor of `roundoff_deviation_floor`.
///     budget (RemovalBudget): How `tol_deviation` is applied to each copy. Defaults to
///         `RemovalBudget::fixed`, every copy against `tol_deviation` as given.
///
/// Returns:
///     RemovalResult<T>: The new knots, control points and the number of removals.
///
/// Raises:
///     value_error: `num < 1`; `knot_value` is not found in the knot vector; the knot it selects is
///         a boundary knot of the domain, or not strictly inside it (a ghost knot of an unclamped
///         vector); that knot is repeated more than `degree + 1` times (a raw vector, or a space of
///         degree 0, since a space of positive degree refuses it; the kernel's scratch rows do not
///         reach it); or the control points do not match the knots.
template <StorageFloat T>
[[nodiscard]] RemovalResult<T> remove_knot_1d(std::span<const T> knots, int degree,
                                              mdview<const T, 2> ctrl, double knot_value,
                                              std::optional<long long> num, double tol_space,
                                              double tol_deviation,
                                              RemovalBudget budget = RemovalBudget::fixed) {
  detail::check_removal_num(num);
  detail::check_net_matches("remove_knots", ctrl.extent(0), knots.size(), degree);
  const detail::RemovalSite site =
      detail::removal_site<T>([knots](std::size_t i) { return knots[i]; }, knots.size(), degree,
                              knot_value, num, tol_space);
  return detail::remove_knot_kernel<T>(degree, knots, ctrl, site.knot_index, site.multiplicity,
                                       site.num, tol_deviation, budget);
}

namespace detail {

/// Rows of equal width with a movable gap: the rows before the gap, then the gap, then the rest.
///
/// A removal changes the rows of a short window and drops a few; with the gap placed right after
/// the window, the window is contiguous and the dropped rows join the gap, so nothing after it
/// moves. Moving the gap costs the rows it passes, so removals in increasing (or decreasing) order
/// move it once across the whole net.
///
/// Attributes:
///     data_ (std::vector<T>): The rows, `width_` values each, the gap's included.
///     width_ (std::size_t): The values per row, at least 1.
///     gap_begin_ (std::size_t): The first row of the gap.
///     gap_end_ (std::size_t): The first row after it.
template <StorageFloat T>
class GapRows {
 public:
  /// Hold `values` as rows of `width`, the gap empty at the end.
  ///
  /// Args:
  ///     values (std::vector<T>): The rows, flat.
  ///     width (std::size_t): The values per row, at least 1.
  GapRows(std::vector<T> values, std::size_t width)
      : data_(std::move(values)),
        width_(width),
        gap_begin_(data_.size() / width),
        gap_end_(gap_begin_) {}

  /// Get the number of rows outside the gap.
  ///
  /// Returns:
  ///     std::size_t: The rows.
  [[nodiscard]] std::size_t size() const noexcept {
    return data_.size() / width_ - (gap_end_ - gap_begin_);
  }

  /// Get row `i` of the rows outside the gap, in order.
  ///
  /// Args:
  ///     i (std::size_t): The row, `i < size()`.
  ///
  /// Returns:
  ///     const T*: Its first value.
  [[nodiscard]] const T* row(std::size_t i) const noexcept {
    const std::size_t at = i < gap_begin_ ? i : i + (gap_end_ - gap_begin_);
    return data_.data() + at * width_;
  }

  /// Move the gap to just before row `i`, copying the rows it passes.
  ///
  /// Args:
  ///     i (std::size_t): The row, `i <= size()`.
  void move_gap(std::size_t i) {
    const auto w = static_cast<std::ptrdiff_t>(width_);
    const auto offset = [this, w](std::size_t r) {
      return data_.begin() + static_cast<std::ptrdiff_t>(r) * w;
    };
    if (i < gap_begin_) {
      const std::size_t passed = gap_begin_ - i;
      std::copy_backward(offset(i), offset(gap_begin_), offset(gap_end_));
      gap_begin_ = i;
      gap_end_ -= passed;
    } else if (i > gap_begin_) {
      const std::size_t passed = i - gap_begin_;
      std::copy(offset(gap_end_), offset(gap_end_ + passed), offset(gap_begin_));
      gap_begin_ = i;
      gap_end_ += passed;
    }
  }

  /// Get the rows before the gap.
  ///
  /// Returns:
  ///     std::span<T>: Flat.
  [[nodiscard]] std::span<T> before_gap() noexcept {
    return std::span<T>(data_).first(gap_begin_ * width_);
  }

  /// Get the rows after the gap.
  ///
  /// Returns:
  ///     std::span<const T>: Flat.
  [[nodiscard]] std::span<const T> after_gap() const noexcept {
    return std::span<const T>(data_).subspan(gap_end_ * width_);
  }

  /// Replace the rows from row `first` to the gap with `rows`, which are no more of them; the gap
  /// takes the rest.
  ///
  /// Args:
  ///     first (std::size_t): The first row replaced, at most the gap's first row.
  ///     rows (std::span<const T>): The new rows, flat, at most `gap_begin - first` of them.
  void replace_before_gap(std::size_t first, std::span<const T> rows) {
    std::ranges::copy(rows, data_.begin() + static_cast<std::ptrdiff_t>(first * width_));
    gap_begin_ = first + rows.size() / width_;
  }

  /// Take the rows outside the gap, in order.
  ///
  /// Returns:
  ///     std::vector<T>: Flat.
  [[nodiscard]] std::vector<T> take() && {
    move_gap(size());
    data_.resize(gap_begin_ * width_);
    return std::move(data_);
  }

 private:
  std::vector<T> data_;
  std::size_t width_;
  std::size_t gap_begin_;
  std::size_t gap_end_;
};

/// Several removals from one B-spline direction, in order, each reading and writing only the knots
/// and the control rows near it.
///
/// Each call of `remove` is a call of `remove_knot_1d` on the knots and the net the calls before it
/// left: the same refusals, the same kernel run on the same values, so the same result. What it
/// does not do is touch the whole spline each time: the class is found by `locate_knot_class`, the
/// kernel runs on a window of the knots and rows around the knot (`detail::change_bound_within`
/// says why its change bound is the whole net's), and the window's result replaces it in place
/// (`GapRows`). At a fixed degree, removing `k` values from `n` knots of `cols` coordinates costs
/// `O((n + k) cols)` when the values come in increasing or decreasing order; out of order, each
/// value costs the rows between it and the one before. That holds for the copies whose
/// change bound needs the whole net's scale too: the extents of the rows on either side of the
/// window (`EndExtents`) are kept from one removal to the next, a removal dropping only those its
/// window's rows enter. The first such copy reads the whole net; without one, none is kept.
///
/// Attributes:
///     degree_ (int): Polynomial degree.
///     knots_ (GapRows<T>): The knots, one to a row.
///     rows_ (GapRows<T>): The control points, `rank_` to a row.
///     rank_ (std::size_t): The coordinates per control point.
///     before_extents_ (EndExtents<T>): The extents of the rows before a window.
///     after_extents_ (EndExtents<T>): The extents of the rows after a window.
///     removals_ (int): The removals made so far.
template <StorageFloat T>
class KnotRemovalSweep {
 public:
  /// Start from a knot vector and the control points over it.
  ///
  /// Args:
  ///     knots (std::vector<T>): Knot vector, `n + degree + 2` entries.
  ///     ctrl (mdview<const T, 2>): Control points, extents `(n + 1, rank)`; copied.
  ///     degree (int): Polynomial degree.
  ///
  /// Raises:
  ///     value_error: The control points do not match the knots.
  KnotRemovalSweep(std::vector<T> knots, mdview<const T, 2> ctrl, int degree)
      : degree_(degree),
        knots_(std::move(knots), 1),
        rows_(std::vector<T>(ctrl.data_handle(), ctrl.data_handle() + ctrl.size()), ctrl.extent(1)),
        rank_(ctrl.extent(1)),
        before_extents_(NetEnd::first, rank_, mark_stride(degree)),
        after_extents_(NetEnd::last, rank_, mark_stride(degree)) {
    check_net_matches("remove_knots", ctrl.extent(0), knots_.size(), degree);
  }

  /// Remove a knot value up to `num` times, as `remove_knot_1d` removes it.
  ///
  /// Args:
  ///     knot_value (double): The knot value to remove.
  ///     num (std::optional<long long>): The most removals; no value removes as many as possible,
  ///         up to the multiplicity capped at the degree.
  ///     tol_space (double): Absolute parametric tolerance for the knot comparisons.
  ///     tol_deviation (double): As for `remove_knot_1d`.
  ///     budget (RemovalBudget): As for `remove_knot_1d`.
  ///
  /// Returns:
  ///     int: The removals made.
  ///
  /// Raises:
  ///     value_error: As `remove_knot_1d`.
  int remove(double knot_value, std::optional<long long> num, double tol_space,
             double tol_deviation, RemovalBudget budget) {
    check_removal_num(num);
    const auto knot = [this](std::size_t i) { return *knots_.row(i); };
    const std::size_t size = knots_.size();
    const RemovalSite site = removal_site<T>(knot, size, degree_, knot_value, num, tol_space);

    // The window: the kernel reads the knots `r - degree - num .. r + degree + num` and the rows
    // `r - degree - num .. r - s + num`, and the change bound's re-insertion reads `degree` knots
    // past the rows it changes, `r - degree - 1 .. r`; one knot more on each side is a margin.
    // So the window's first and last `degree + 1` rows, which the change bound leaves out where
    // the net goes on (`change_bound_within`), lie outside the rows the removal changes.
    const auto p = static_cast<std::size_t>(degree_);
    const std::size_t reach = 2 * p + static_cast<std::size_t>(site.num) + 2;
    const std::size_t r = site.knot_index;
    const std::size_t lo = r > reach ? r - reach : 0;
    const std::size_t end = (std::min)(size, r + reach + 1);  // one past the last knot
    const std::size_t rows_end = end - p - 1;
    knots_.move_gap(end);
    rows_.move_gap(rows_end);
    const std::span<const T> window_knots = knots_.before_gap().subspan(lo);
    const std::span<const T> all_rows = rows_.before_gap();
    const mdview<const T, 2> window_ctrl(all_rows.data() + lo * rank_, rows_end - lo, rank_);
    const NetOutside<T> outside{.before = all_rows.first(lo * rank_),
                                .after = rows_.after_gap(),
                                .before_extents = &before_extents_,
                                .after_extents = &after_extents_};

    RemovalResult<T> removed =
        remove_knot_kernel<T>(degree_, window_knots, window_ctrl, r - lo, site.multiplicity,
                              site.num, tol_deviation, budget, outside);
    if (removed.removals > 0) {
      knots_.replace_before_gap(lo, std::span<const T>(removed.knots));
      rows_.replace_before_gap(lo, std::span<const T>(removed.ctrl.data(), removed.ctrl.size()));
      before_extents_.keep(lo);
      after_extents_.keep(outside.after.size() / rank_);
      removals_ += removed.removals;
    }
    return removed.removals;
  }

  /// Take the knots and the control points the removals left.
  ///
  /// Returns:
  ///     RemovalResult<T>: The knots, the control points, extents `(rows, rank)`, and the
  ///     removals made in all.
  [[nodiscard]] RemovalResult<T> take() && {
    std::vector<T> flat = std::move(rows_).take();
    NdArray<T> ctrl({flat.size() / rank_, rank_}, for_overwrite);
    std::ranges::copy(flat, ctrl.data());
    return RemovalResult<T>{std::move(knots_).take(), std::move(ctrl), removals_};
  }

 private:
  /// Get the rows between two marks of the kept extents.
  ///
  /// Fewer than a window holds, so the rows read past a mark cost no more than the window's own,
  /// and enough that the marks of a net take memory of the order of the net's.
  ///
  /// Args:
  ///     degree (int): Polynomial degree.
  ///
  /// Returns:
  ///     std::size_t: The rows, at least 2.
  [[nodiscard]] static std::size_t mark_stride(int degree) noexcept {
    return 2 * (static_cast<std::size_t>(degree) + 1);
  }

  int degree_;
  GapRows<T> knots_;
  GapRows<T> rows_;
  std::size_t rank_;
  EndExtents<T> before_extents_;
  EndExtents<T> after_extents_;
  int removals_ = 0;
};

}  // namespace detail

/// Remove knots, direction by direction, from a B-spline.
///
/// For each direction, iterates over the distinct knot values to remove, applying single-knot
/// removal sequentially (each removal changes the knot indices for the next value). The deviation
/// budget is resolved per direction, from the control points as they stand: the degree, the
/// control-point scale and the number of stacked points all differ between directions, and the net
/// is carried forward from the previous one.
///
/// Cost. Each removal reads and writes only the knots and control points near its knot, but for the
/// first one that needs the scale of the whole net (only without a `tol`), which reads all of the
/// net and keeps what the later ones need of it (`detail::KnotRemovalSweep`). So at a fixed degree,
/// removing `k` values from a direction of `n` knots costs `O((n + k) c)`, `c` the values per row
/// of the flattened net, when the values are in increasing or decreasing order; out of order, each
/// value also costs the rows between it and the one before.
///
/// Args:
///     b (const Bspline<T>&): The B-spline: non-periodic in every direction.
///     knot_values (std::span<const std::span<const T>>): For each direction the distinct knot
///         values to remove; an empty span skips the direction.
///     num (std::optional<long long>): The most removals per knot value; no value removes as many
///         as possible.
///     tol (std::optional<double>): The deviation budget, a distance in **projected** space. No
///         value uses the round-off floor of `roundoff_deviation_floor`, grown for each later copy
///         of a knot as `removal_floor_safety` describes: a copy is removed only when its deviation
///         is within that floor (round-off for the first copy, at most the conservative tier for a
///         later one), or, for the first copy, when the bound `detail::removal_change_bound` puts
///         on its change of the spline is within the first-copy floor.
///         A finite value also removes a copy whose deviation exceeds it when a bound on the change
///         of the net is within it (`detail::remove_copies_by_change`).
///
/// Returns:
///     Bspline<T>: The B-spline with the reduced knot vectors.
///
/// Raises:
///     value_error: A direction is periodic; `knot_values.size() != dim`; every direction is
///         skipped; or as `remove_knot_1d` and `homogeneous_deviation_tolerance` for a direction.
template <StorageFloat T>
[[nodiscard]] Bspline<T> remove_knots(const Bspline<T>& b,
                                      std::span<const std::span<const T>> knot_values,
                                      std::optional<long long> num, std::optional<double> tol) {
  const BsplineSpace<T> whole = b.space();
  const std::vector<BsplineSpace1D<T>>& spaces = whole.spaces();
  for (std::size_t d = 0; d < spaces.size(); ++d) {
    if (spaces[d].periodic()) {
      throw value_error("Knot removal is not supported for periodic B-splines (direction " +
                        std::to_string(d) + " is periodic).");
    }
  }
  if (knot_values.size() != b.dim()) {
    throw value_error("knot_values sequence length (" + std::to_string(knot_values.size()) +
                      ") must match dim (" + std::to_string(b.dim()) + ").");
  }
  const bool any = std::any_of(knot_values.begin(), knot_values.end(),
                               [](std::span<const T> k) { return !k.empty(); });
  if (!any) {
    throw value_error(
        "At least one direction must have a non-empty array of knot values to remove.");
  }
  const std::size_t cols = b.cp_size();
  // The control-net extents as the directions are processed in order: the number of stacked
  // points of a direction is read from the net as it stands.
  std::vector<std::size_t> extents(b.shape().begin(), b.shape().end());
  return detail::map_directions<T>(
      b, [&](std::size_t d) { return !knot_values[d].empty(); },
      [&](std::size_t d, const BsplineSpace1D<T>& space,
          mdview<const T, 2> flat) -> std::pair<BsplineSpace1D<T>, NdArray<T>> {
        // The flattened net holds the control points of the net as it stands, `cols` consecutive
        // values to a point; the scale and the weights do not depend on their order.
        const std::span<const T> all(flat.data_handle(), flat.extent(0) * flat.extent(1));
        double tol_deviation = 0.0;
        const RemovalBudget budget =
            tol.has_value() ? RemovalBudget::fixed : RemovalBudget::roundoff_floor;
        if (!tol.has_value()) {
          tol_deviation = roundoff_deviation_floor<T>(all, cols, space.degree(),
                                                      num_stacked_control_points(extents, d));
        } else if (b.rational()) {
          // Not scaled by `num_stacked`: an explicit budget is a promise about each control
          // point, and widening the aggregate would let one point absorb the whole of it. Grading
          // the stacked distance against the per-point budget is conservative, which is the sound
          // direction for a caller's own bound.
          tol_deviation = homogeneous_deviation_tolerance<T>(all, cols, *tol);
        } else {
          tol_deviation = *tol;
        }

        detail::KnotRemovalSweep<T> sweep(
            std::vector<T>(space.knots().begin(), space.knots().end()), flat, space.degree());
        for (const T val : knot_values[d]) {
          static_cast<void>(sweep.remove(static_cast<double>(val), num, space.tolerance(),
                                         tol_deviation, budget));
        }
        RemovalResult<T> removed = std::move(sweep).take();
        extents[d] = removed.ctrl.shape()[0];
        // At the input's tolerance, at which the sweep classed the knots: the one the remaining
        // knots give can be larger and merge two of its classes.
        return {BsplineSpace1D<T>::from_state(std::span<const T>(removed.knots), space.degree(),
                                              false, space.tolerance()),
                std::move(removed.ctrl)};
      });
}

}  // namespace pantr::bspline
