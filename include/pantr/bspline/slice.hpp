/// @file slice.hpp
/// @brief Fixing one parametric direction of a `Bspline` at a value: `slice`, `boundary`.
///
/// The control points of the slice are the de Boor corner-cutting (Piegl and Tiller A5.1) of the
/// `degree + 1` control points that carry the function at the parameter, in the sliced direction,
/// for every row of the other directions at once. A parameter at a knot of multiplicity `s` needs
/// `degree - s` rounds, and at multiplicity `degree` or more the slice is a control point.
#pragma once

#include "pantr/bezier/detail/along_axis.hpp"
#include "pantr/bezier/detail/net_ops.hpp"
#include "pantr/bspline/bspline.hpp"
#include "pantr/bspline/detail/basis_kernels.hpp"
#include "pantr/bspline/detail/refine_common.hpp"
#include "pantr/bspline/space.hpp"
#include "pantr/bspline/space_1d.hpp"
#include "pantr/config.hpp"
#include "pantr/core/errors.hpp"
#include "pantr/core/format.hpp"
#include "pantr/core/ndarray.hpp"
#include "pantr/core/scalar.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace pantr::bspline {

namespace detail {

/// The knot span a parameter value falls in, and the value used for it.
///
/// Attributes:
///     k (std::size_t): The span, `knots[k] <= u < knots[k + 1]` (at the right end, the last span
///         of non-zero length, `knots[k] < u == knots[k + 1]`).
///     u (double): The parameter: the value, or the domain end it was within tolerance of.
///     at_start (bool): Whether `u` is the start of the domain, where `knots[k] == u` exactly and
///         only the knots equal to `u` are copies of it.
///     at_end (bool): Whether `u` is the end of the domain, where no knot at or left of `k`
///         equals `u`. At most one of `at_start` and `at_end` holds: a value within `tol` of both
///         ends is taken as the start.
struct SliceSpan {
  std::size_t k;
  double u;
  bool at_start;
  bool at_end;
};

/// Find the span of a parameter value (Piegl and Tiller convention): a value within `tol` of an end
/// of the domain is taken as that end, any other by binary search over the knot vector. Each end
/// takes its span by an exact rule, as `span_and_first` does: the start the span starting at the
/// last knot equal to it, the end the last span of non-zero length. In a space built without
/// snapping, a knot within `tol` of an end is then a knot of its own, as evaluation takes it
/// outside a Bézier-like space (one Bézier piece: non-periodic, ends open within `tol`,
/// `degree + 1` functions; `has_bezier_like_knots`). Evaluation there takes the Bernstein form,
/// which ignores such an offset, so the slice differs from it by an amount that vanishes with the
/// offset, as it does at interior values.
///
/// Args:
///     knots (std::span<const T>): The knot vector.
///     degree (int): The degree.
///     n_basis (std::size_t): The basis functions of the (unwrapped) direction:
///         `knots.size() - degree - 1`.
///     value (double): The parameter, inside the domain.
///     tol (double): Absolute parametric tolerance.
///
/// Returns:
///     SliceSpan: The span, the parameter, and whether it is the start or the end of the domain.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed).
template <StorageFloat T>
[[nodiscard]] SliceSpan find_slice_span(std::span<const T> knots, int degree, std::size_t n_basis,
                                        double value, double tol) {
  const auto p = static_cast<std::size_t>(degree);
  const double u_left = static_cast<double>(knots[p]);
  const double u_right = static_cast<double>(knots[n_basis]);
  // Each end test compares a distance with `tol`, never the parameter with a shifted end: a
  // shifted end such as `u_left + tol` is rounded, and on a domain only a few ulps wider than
  // `tol` it can round onto the other end, which then reads as the start. A distance between two
  // values within a factor of 2 of each other is exact (Sterbenz).
  if (value - u_left <= tol) {
    // The span starting at the last knot equal to `knots[p]` (past `p` when `knots[p + 1]` equals
    // it too: a non-clamped vector), as evaluation takes it: `knots[k] == u < knots[k + 1]` (in a
    // Bézier-like space evaluation keeps this window and weighs it by the Bernstein form).
    // `span_and_first` neither clamps nor walks here: the space has an interval
    // (`check_space_has_an_interval`), so `knots[p] < knots[n_basis]` and the last knot equal to
    // `knots[p]` is in `[p, n_basis - 1]`.
    // It is chosen without a tolerance, so a knot within `tol` of the start, which a space built
    // without snapping can hold, starts a span of its own rather than joining the start
    // (`at_start`).
    return {span_and_first<T, T>(knots, degree, knots[p]).knot_id, u_left, true, false};
  }
  if (u_right - value <= tol) {
    // The last span of non-zero length, as evaluation takes it. Span `n_basis - 1` is empty when
    // `knots[n_basis - 1] == knots[n_basis]`. The span is chosen without a tolerance, so
    // `knots[k] < u` and the slice takes no multiplicity there (`at_end`).
    return {span_and_first<T, T>(knots, degree, knots[n_basis]).knot_id, u_right, false, true};
  }
  const auto above = std::upper_bound(knots.begin(), knots.end(), value, [](double v, T knot) {
    return v < static_cast<double>(knot);
  });
  return {static_cast<std::size_t>(above - knots.begin()) - 1, value, false, false};
}

/// Count the knots, from the one at `k` leftwards and at most `degree + 1` of them, within `tol`
/// of `u`, stopping at the first that is not. With `tol == 0` it counts the knots equal to `u`.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed).
template <StorageFloat T>
[[nodiscard]] std::size_t count_slice_multiplicity(std::span<const T> knots, std::size_t k,
                                                   int degree, double u, double tol) {
  std::size_t s = 0;
  const std::size_t stop =
      k >= static_cast<std::size_t>(degree) ? k - static_cast<std::size_t>(degree) : 0;
  for (std::size_t i = k + 1; i-- > stop;) {
    if (!(std::abs(static_cast<double>(knots[i]) - u) <= tol)) {
      break;
    }
    ++s;
  }
  return s;
}

/// Whether the knot class of `knots[k]` holds a value other than `knots[k]`: whether the step
/// from its copies to the knot before them, or to `knots[k + 1]`, is one `classify_knots` takes
/// within a class (formed in `T` and compared in double, as it forms it). Snapping writes one
/// value over each class, so only a space built without snapping holds such a class.
///
/// Args:
///     knots (std::span<const T>): The knot vector.
///     k (std::size_t): The span, `knots[k] < knots[k + 1]`.
///     tol (double): Absolute parametric tolerance, the one the space was classified with.
///
/// Returns:
///     bool: Whether the class holds a value other than `knots[k]`.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed): `knots[k] < knots[k + 1]`, a
///     span of non-zero length.
template <StorageFloat T>
[[nodiscard]] bool class_has_other_values(std::span<const T> knots, std::size_t k, double tol) {
  const auto within = [&](std::size_t i) {
    return !(static_cast<double>(static_cast<T>(knots[i + 1] - knots[i])) > tol);
  };
  std::size_t first = k;
  while (first > 0 && knots[first - 1] == knots[k]) {
    --first;
  }
  return within(k) || (first > 0 && within(first - 1));
}

/// One corner-cutting step over `w` contiguous columns: `a[c] = alpha b[c] + beta a[c]`, in `T`.
///
/// A `noexcept` function of its own so that GCC vectorises it (a contracted multiply-add in a body
/// that may throw leaves the loop scalar).
///
/// Note:
///     Inputs are assumed to be correct (no validation performed). `a` and `b` must not overlap.
template <StorageFloat T>
void corner_cut_rows(T* a, const T* b, std::size_t w, T alpha, T beta) noexcept {
  for (std::size_t c = 0; c < w; ++c) {
    a[c] = alpha * b[c] + beta * a[c];
  }
}

/// Compute the control net of the slice of a B-spline at a parameter, in one direction.
///
/// Args:
///     b (const Bspline<T>&): The B-spline.
///     axis (std::size_t): The direction, `< b.dim()`.
///     value (double): The parameter, inside the domain.
///
/// Returns:
///     NdArray<T>: The control points, extents `b.shape()` without `axis`.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed).
template <StorageFloat T>
[[nodiscard]] NdArray<T> slice_net(const Bspline<T>& b, std::size_t axis, double value) {
  const BsplineSpace<T> whole = b.space();
  const BsplineSpace1D<T>& space = whole.spaces()[axis];
  const std::span<const T> knots = space.knots();
  const int degree = space.degree();
  const auto p = static_cast<std::size_t>(degree);
  const double tol = space.tolerance();
  const std::span<const std::size_t> shape = b.shape();
  const std::size_t n_stored = shape[axis];
  // A periodic direction stores its first control points once; the function reads them modulo
  // `n_stored` over `knots.size() - degree - 1` positions.
  const bool periodic = space.periodic();
  const std::size_t n_basis = knots.size() - p - 1;

  const SliceSpan span = find_slice_span<T>(knots, degree, n_basis, value, tol);
  const std::size_t k = span.k;
  // At an end the copies of `u` are counted exactly. At the end `knots[k] < u`, so no knot at or
  // left of `k` is a copy of `u`; at the start `knots[k] == u`, and the copies are the knots equal
  // to it. Counting with `tol` there would take a knot closer to an end than `tol`, which a space
  // built without snapping can hold, for a copy, and skip corner cutting it needs. The weights
  // below stay in [0, 1] and no denominator is zero: `left <= u < knots[k + 1] <= right` at the
  // start and inside, `left <= knots[k] < u <= right` at the end.
  // Inside the domain the copies are counted with `tol`, so a value up to `tol` above a knot (such
  // as a double parameter a rounding away from a float knot) takes the knot, unless the class of
  // `knots[k]` holds other values (`class_has_other_values`). Only a space built without snapping
  // holds such a class; across it, a step of at most `tol` between each pair of its knots, the
  // function moves between control points (by order 1 once it holds `degree + 1` knots), as
  // evaluation reads the knots, so the copies are counted exactly there. Two knots a step formed in
  // `T` above `tol` apart are two classes even where their exact distance is within `tol`, so the
  // `tol` count still applies between them.
  std::size_t s = 0;
  if (span.at_start) {
    s = count_slice_multiplicity<T>(knots, k, degree, span.u, 0.0);
  } else if (!span.at_end) {
    const bool spread = class_has_other_values<T>(knots, k, tol);
    s = count_slice_multiplicity<T>(knots, k, degree, span.u, spread ? 0.0 : tol);
  }

  const bezier::detail::AxisSplit around = bezier::detail::split_around(shape, axis);
  const std::size_t rest = around.outer * around.inner;
  std::vector<std::size_t> out_shape;
  out_shape.reserve(shape.size() - 1);
  for (std::size_t d = 0; d < shape.size(); ++d) {
    if (d != axis) {
      out_shape.push_back(shape[d]);
    }
  }
  NdArray<T> out(std::move(out_shape), for_overwrite);
  const T* src = b.control_points().data();
  // Row `a` of the window of control points that carry the function on the span, as a run of
  // `rest` values (the other directions' rows, in order).
  const auto load_row = [&](std::size_t a, T* dst) {
    const std::size_t index = periodic ? (k - p + a) % n_stored : k - p + a;
    for (std::size_t o = 0; o < around.outer; ++o) {
      std::copy_n(src + (o * n_stored + index) * around.inner, around.inner,
                  dst + o * around.inner);
    }
  };

  // At a knot of multiplicity `degree` or more only one function is nonzero: the slice is its
  // control point.
  if (s >= p) {
    load_row(0, out.data());
    return out;
  }
  const std::size_t r = p - s;
  std::vector<T> work((r + 1) * rest);
  for (std::size_t a = 0; a <= r; ++a) {
    load_row(a, work.data() + a * rest);
  }
  for (std::size_t j = 1; j <= r; ++j) {
    for (std::size_t i = 0; i + j <= r; ++i) {
      const double left_knot = static_cast<double>(knots[k - p + j + i]);
      const double right_knot = static_cast<double>(knots[i + k + 1]);
      // The denominator is positive: the indices run `k - degree + 1 .. k` and `k + 1 ..`, so
      // `left_knot <= knots[k] < knots[k + 1] <= right_knot` (every span `find_slice_span` returns
      // has `knots[k] < knots[k + 1]`), and the difference of two distinct doubles is nonzero under
      // gradual underflow. It may be far smaller than the tolerance in a space built without
      // snapping; a correctly rounded subtraction is monotone, so `alpha` is in [0, 1] all the
      // same.
      const double alpha = (span.u - left_knot) / (right_knot - left_knot);
      // The weights are formed in double and rounded to `T`, as the operands they multiply.
      corner_cut_rows<T>(work.data() + i * rest, work.data() + (i + 1) * rest, rest,
                         static_cast<T>(alpha), static_cast<T>(1.0 - alpha));
    }
  }
  std::copy_n(work.data(), rest, out.data());
  return out;
}

/// Check that a parameter lies in the domain of a direction, up to the space's tolerance.
///
/// A NaN is outside.
///
/// Raises:
///     value_error: `value` is outside the domain widened by the tolerance.
template <StorageFloat T>
void check_slice_value(const BsplineSpace1D<T>& space, std::size_t axis, double value) {
  const auto [a, b] = space.domain();
  const double tol = space.tolerance();
  const bool inside =
      value >= static_cast<double>(a) - tol && value <= static_cast<double>(b) + tol;
  if (!inside) {
    throw value_error("value " + py_repr(value) + " is outside the domain [" + repr_of<T>(a) +
                      ", " + repr_of<T>(b) + "] of direction " + std::to_string(axis) + ".");
  }
}

/// The parameter at one end of a direction's domain.
///
/// Args:
///     space (const BsplineSpace1D<T>&): The direction's space.
///     side (long long): 0 for the start of the domain, anything else for its end (checked by
///         `check_side` before).
///
/// Returns:
///     double: The end, as a double.
template <StorageFloat T>
[[nodiscard]] double domain_end(const BsplineSpace1D<T>& space, long long side) {
  return static_cast<double>(side == 0 ? space.domain().first : space.domain().second);
}

/// Check the side of a boundary.
///
/// Raises:
///     value_error: `side` is neither 0 nor 1.
inline void check_side(long long side) {
  if (side != 0 && side != 1) {
    throw value_error("side must be 0 or 1, got " + std::to_string(side) + ".");
  }
}

/// Project the slice of a curve to its point: the control point, or for a rational curve the
/// weighted coordinates divided by the weight.
template <StorageFloat T>
[[nodiscard]] NdArray<T> project_point(const NdArray<T>& row, bool rational) {
  const std::size_t rank = row.size() - (rational ? 1 : 0);
  NdArray<T> point({rank}, for_overwrite);
  for (std::size_t i = 0; i < rank; ++i) {
    point.data()[i] = rational ? row.data()[i] / row.data()[rank] : row.data()[i];
  }
  return point;
}

}  // namespace detail

/// Fix one parametric direction of a surface or a volume at a parameter value.
///
/// Reduces the parametric dimension by one by de Boor corner cutting on the control points along
/// the direction. At a knot of multiplicity `s` only `degree - s` rounds are needed, and at
/// `s >= degree` the slice is a control point. A rational B-spline stays rational. A periodic
/// direction is read through its wrapped control points. A parameter within the space's
/// tolerance of an end of the domain is taken as that end.
///
/// Args:
///     b (const Bspline<T>&): The B-spline, of dimension two or more (`slice_point` is the
///         curve's).
///     axis (long long): The direction to fix, in `[0, dim)`.
///     value (double): The parameter, in the direction's domain up to the space's tolerance.
///
/// Returns:
///     Bspline<T>: The B-spline of the other directions, rational as `b` is.
///
/// Raises:
///     value_error: `b` is a curve; `axis` is out of range; `value` is outside the domain (NaN
///         included).
template <StorageFloat T>
[[nodiscard]] Bspline<T> slice(const Bspline<T>& b, long long axis, double value) {
  if (b.dim() < 2) {
    throw value_error("slice: a curve has no lower-dimensional B-spline; use slice_point.");
  }
  const std::size_t d = bezier::detail::checked_direction(axis, b.dim(), "axis");
  const BsplineSpace<T> whole = b.space();
  detail::check_slice_value<T>(whole.spaces()[d], d, value);
  NdArray<T> net = detail::slice_net<T>(b, d, value);
  std::vector<BsplineSpace1D<T>> spaces;
  spaces.reserve(b.dim() - 1);
  for (std::size_t i = 0; i < b.dim(); ++i) {
    if (i != d) {
      spaces.push_back(whole.spaces()[i]);
    }
  }
  return Bspline<T>(BsplineSpace<T>(std::move(spaces)), std::move(net), b.rational());
}

/// Evaluate a curve at a parameter by de Boor corner cutting.
///
/// Args:
///     b (const Bspline<T>&): A curve (dimension one).
///     axis (long long): The direction, which must be 0.
///     value (double): The parameter, in the domain up to the space's tolerance.
///
/// Returns:
///     NdArray<T>: The point, extents `(rank,)`; for a rational curve the weighted coordinates
///     divided by the weight (projected).
///
/// Raises:
///     value_error: `b` is not a curve; `axis` is out of range; `value` is outside the domain (NaN
///         included).
template <StorageFloat T>
[[nodiscard]] NdArray<T> slice_point(const Bspline<T>& b, long long axis, double value) {
  if (b.dim() != 1) {
    throw value_error("slice_point: only a curve slices to a point; use slice.");
  }
  const std::size_t d = bezier::detail::checked_direction(axis, b.dim(), "axis");
  detail::check_slice_value<T>(b.space().spaces()[d], d, value);
  const NdArray<T> row = detail::slice_net<T>(b, d, value);
  return detail::project_point<T>(row, b.rational());
}

/// Extract the boundary of a surface or a volume along one direction: its restriction to one end
/// of the domain, `slice` at the domain's start (`side == 0`) or end (`side == 1`).
///
/// Args:
///     b (const Bspline<T>&): The B-spline, of dimension two or more.
///     axis (long long): The direction, in `[0, dim)`.
///     side (long long): 0 for the start of the domain, 1 for the end.
///
/// Returns:
///     Bspline<T>: The boundary B-spline.
///
/// Raises:
///     value_error: `side` is not 0 or 1; `axis` is out of range; `b` is a curve.
template <StorageFloat T>
[[nodiscard]] Bspline<T> boundary(const Bspline<T>& b, long long axis, long long side) {
  detail::check_side(side);
  const std::size_t d = bezier::detail::checked_direction(axis, b.dim(), "axis");
  return slice<T>(b, axis, detail::domain_end<T>(b.space().spaces()[d], side));
}

/// Extract the end point of a curve: `slice_point` at the domain's start or end.
///
/// Args:
///     b (const Bspline<T>&): A curve.
///     axis (long long): The direction, which must be 0.
///     side (long long): 0 for the start of the domain, 1 for the end.
///
/// Returns:
///     NdArray<T>: The point, extents `(rank,)`, projected for a rational curve.
///
/// Raises:
///     value_error: `side` is not 0 or 1; `axis` is out of range; `b` is not a curve.
template <StorageFloat T>
[[nodiscard]] NdArray<T> boundary_point(const Bspline<T>& b, long long axis, long long side) {
  detail::check_side(side);
  const std::size_t d = bezier::detail::checked_direction(axis, b.dim(), "axis");
  return slice_point<T>(b, axis, detail::domain_end<T>(b.space().spaces()[d], side));
}

}  // namespace pantr::bspline
