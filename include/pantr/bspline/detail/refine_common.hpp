/// @file refine_common.hpp
/// @brief What the knot-insertion, periodic-conversion, restriction and splitting operations share:
/// the result of a one-direction operation, the per-direction loop over an N-D control net, and
/// small text and reduction helpers.
#pragma once

#include "pantr/bezier/detail/along_axis.hpp"
#include "pantr/bspline/bspline.hpp"
#include "pantr/bspline/space.hpp"
#include "pantr/bspline/space_1d.hpp"
#include "pantr/config.hpp"
#include "pantr/core/errors.hpp"
#include "pantr/core/format.hpp"
#include "pantr/core/mdspan.hpp"
#include "pantr/core/ndarray.hpp"
#include "pantr/core/scalar.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace pantr::bspline {

/// A knot vector and the control points over it, as a one-direction operation returns them.
///
/// Attributes:
///     knots (std::vector<T>): The knot vector.
///     ctrl (NdArray<T>): Control points, extents `(num_basis, cols)`.
template <StorageFloat T>
struct KnotsAndCtrl {
  std::vector<T> knots;
  NdArray<T> ctrl;
};

namespace detail {

/// The knot copies and basis functions of a knot vector that remain once each class of more than
/// `degree + 1` knots loses its extra copies (`excess_copies`).
///
/// Attributes:
///     keep_knot (std::vector<bool>): One flag per knot, false for a dropped copy.
///     keep_row (std::vector<bool>): One flag per basis function, false for a dropped function.
///     any (bool): Whether anything is dropped.
struct ExcessCopies {
  std::vector<bool> keep_knot;
  std::vector<bool> keep_row;
  bool any = false;
};

/// Mark the copies a knot vector holds past `degree + 1` per class, and the functions over them.
///
/// In a class of `m > degree + 1` knots starting at index `a`, the functions
/// `a .. a + m - degree - 2` have all their `degree + 2` knots in the class, and the copies
/// `a + 1 .. a + m - degree - 1` are marked with them: after the class's first copy and before its
/// last, so the vector's first and last knots stay. Each other function reaches at most
/// `degree + 1` copies of the class, and that many remain. Degree 0 is not limited, as a space
/// does not limit it, and marks nothing.
///
/// Args:
///     multiplicities (std::span<const std::int64_t>): The number of knots in each class, in
///         order; they sum to `n_knots`.
///     degree (int): The degree, `>= 0`.
///     n_knots (std::size_t): The length of the knot vector, `> degree`.
///
/// Returns:
///     ExcessCopies: The flags; every flag true where no class exceeds `degree + 1`.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed).
[[nodiscard]] inline ExcessCopies excess_copies(std::span<const std::int64_t> multiplicities,
                                                int degree, std::size_t n_knots) {
  ExcessCopies out{std::vector<bool>(n_knots, true),
                   std::vector<bool>(n_knots - static_cast<std::size_t>(degree) - 1, true), false};
  if (degree == 0) {
    return out;
  }
  const auto limit = static_cast<std::int64_t>(degree) + 1;
  std::size_t start = 0;
  for (const std::int64_t m : multiplicities) {
    if (m > limit) {
      const auto excess = static_cast<std::size_t>(m - limit);
      for (std::size_t j = 0; j < excess; ++j) {
        out.keep_knot[start + 1 + j] = false;
        out.keep_row[start + j] = false;
      }
      out.any = true;
    }
    start += static_cast<std::size_t>(m);
  }
  return out;
}

/// The knots `keep` flags, in order.
///
/// Args:
///     knots (std::span<const T>): The knot vector.
///     keep (const std::vector<bool>&): One flag per knot.
///
/// Returns:
///     std::vector<T>: The flagged knots.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed).
template <StorageFloat T>
[[nodiscard]] std::vector<T> kept_knots(std::span<const T> knots, const std::vector<bool>& keep) {
  std::vector<T> out;
  for (std::size_t i = 0; i < knots.size(); ++i) {
    if (keep[i]) {
      out.push_back(knots[i]);
    }
  }
  return out;
}

/// The rows of a matrix `keep` flags, in order.
///
/// Args:
///     m (mdview<const T, 2>): The matrix.
///     keep (const std::vector<bool>&): One flag per row.
///
/// Returns:
///     NdArray<T>: The flagged rows, extents `(count, m.extent(1))`.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed).
template <StorageFloat T>
[[nodiscard]] NdArray<T> kept_rows(mdview<const T, 2> m, const std::vector<bool>& keep) {
  const std::size_t cols = m.extent(1);
  const auto count = static_cast<std::size_t>(std::count(keep.begin(), keep.end(), true));
  NdArray<T> out({count, cols}, for_overwrite);
  std::size_t r = 0;
  for (std::size_t i = 0; i < keep.size(); ++i) {
    if (keep[i]) {
      std::copy_n(m.data_handle() + i * cols, cols, out.data() + r * cols);
      ++r;
    }
  }
  return out;
}

/// The first and last index of a run of knots, both inclusive.
///
/// Attributes:
///     first (std::size_t): Index of the run's first knot.
///     last (std::size_t): Index of the run's last knot.
struct KnotRun {
  std::size_t first = 0;
  std::size_t last = 0;
};

/// Find the first knot class whose ends are more than `tol` apart.
///
/// Groups knots exactly as `classify_knots` does (a class ends where the step to the next knot,
/// formed in `T`, exceeds `tol`). Such a class is a chain, each knot within `tol` of the next and
/// its ends not: snapping it onto its first knot, as a space does, moves its last knot by more
/// than `tol` and so changes the space.
///
/// Args:
///     knots (std::span<const T>): Non-decreasing knot vector.
///     tol (double): Absolute parametric tolerance.
///
/// Returns:
///     std::optional<KnotRun>: The class's index range, or no value when no class is wider than
///         `tol`.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed).
template <StorageFloat T>
[[nodiscard]] std::optional<KnotRun> first_class_wider_than(std::span<const T> knots, double tol) {
  std::size_t start = 0;
  for (std::size_t i = 1; i <= knots.size(); ++i) {
    if (i == knots.size() || static_cast<double>(static_cast<T>(knots[i] - knots[i - 1])) > tol) {
      if (static_cast<double>(static_cast<T>(knots[i - 1] - knots[start])) > tol) {
        return KnotRun{start, i - 1};
      }
      start = i;
    }
  }
  return std::nullopt;
}

/// Move each inserted knot onto the existing knot of its class, in place.
///
/// Groups `merged` exactly as `classify_knots` does (a class ends where the step to the next knot,
/// formed in `T`, exceeds `tol`) and writes over each inserted member of a class the member that
/// `knots` held nearest to it, the lower on a tie, or, in a class of inserted knots only, its first
/// member. The members `knots` held are never written, so the result contains `knots` and the Oslo
/// recurrence over it is an exact refinement. A snapped space at `tol` stores each class as one
/// value, so refinement computes its control points for that value: on the knots as merged, an
/// inserted knot the space then moves would leave the spline moved by up to `tol` times its slope.
/// Where `knots` already holds one value per class, as a space built with snapping does, that value
/// is the nearest one and every class of the result holds one value.
///
/// A class of a space built without snapping can hold several values. The nearest is the knot a
/// bound of `restrict` or `split` is taken as too (`snap_to_knot`), and a value equal to a held
/// member stays that member. The result is sorted: a value goes to one of the two held members
/// around it, so it passes neither, and of two values between the same two the greater never goes
/// to the lower while the lesser goes to the upper, since the rounded distances are monotone in the
/// value.
///
/// Args:
///     merged (std::vector<T>&): `knots` with the inserted knots merged in by `std::merge` (an
///         existing knot before an equal inserted one), overwritten.
///     knots (std::span<const T>): The knot vector before insertion, a sub-multiset of `merged`.
///     tol (double): Absolute parametric tolerance.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed).
template <StorageFloat T>
void snap_inserted_knots(std::vector<T>& merged, std::span<const T> knots, double tol) {
  // Mark the members `knots` held: both are sorted, so one walk matches them value by value.
  std::vector<bool> held(merged.size(), false);
  std::size_t j = 0;
  for (std::size_t i = 0; i < merged.size() && j < knots.size(); ++i) {
    if (merged[i] == knots[j]) {
      held[i] = true;
      ++j;
    }
  }
  // A class is written once its end is found, so `merged[i]` is still as merged when read, and
  // `prev` keeps the previous knot as merged.
  std::size_t start = 0;
  T prev = merged[0];
  for (std::size_t i = 1; i <= merged.size(); ++i) {
    bool ends = i == merged.size();
    if (!ends) {
      ends = static_cast<double>(static_cast<T>(merged[i] - prev)) > tol;
      prev = merged[i];
    }
    if (ends) {
      const T first = merged[start];
      std::optional<T> below;     // the last held member before `k`
      std::size_t above = start;  // the first held member after `k`, `i` where there is none
      for (std::size_t k = start; k < i; ++k) {
        if (held[k]) {
          below = merged[k];
          continue;
        }
        while (above < i && (above < k || !held[above])) {
          ++above;
        }
        const T v = merged[k];
        if (above == i) {
          merged[k] = below.value_or(first);  // `first` in a class of inserted knots only
        } else if (!below.has_value() ||
                   static_cast<T>(merged[above] - v) < static_cast<T>(v - *below)) {
          merged[k] = merged[above];
        } else {
          merged[k] = *below;
        }
      }
      start = i;
    }
  }
}

/// Find the largest knot class, the first of them on a tie.
///
/// Groups knots exactly as `classify_knots` does (a class ends where the step to the next knot,
/// formed in `T`, exceeds `tol`), in one pass and without allocating.
///
/// Args:
///     knots (std::span<const T>): Non-decreasing knot vector.
///     tol (double): Absolute parametric tolerance.
///
/// Returns:
///     std::optional<KnotRun>: The class's index range, or no value for an empty vector.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed).
template <StorageFloat T>
[[nodiscard]] std::optional<KnotRun> largest_class(std::span<const T> knots, double tol) {
  std::optional<KnotRun> best;
  std::size_t start = 0;
  for (std::size_t i = 0; i < knots.size(); ++i) {
    if (i > 0 && static_cast<double>(static_cast<T>(knots[i] - knots[i - 1])) > tol) {
      start = i;
    }
    if (!best.has_value() || i - start > best->last - best->first) {
      best = KnotRun{start, i};
    }
  }
  return best;
}

/// Get the largest multiplicity of a knot vector, without building the classes.
///
/// The size of `largest_class`: the same number as the maximum of
/// `unique_knots_and_multiplicity(knots, degree, tol, false).multiplicities`.
///
/// Args:
///     knots (std::span<const T>): Non-decreasing knot vector.
///     tol (double): Absolute parametric tolerance.
///
/// Returns:
///     std::int64_t: The largest group size, 0 for an empty vector.
template <StorageFloat T>
[[nodiscard]] std::int64_t max_multiplicity(std::span<const T> knots, double tol) {
  const std::optional<KnotRun> run = largest_class<T>(knots, tol);
  return run.has_value() ? static_cast<std::int64_t>(run->last - run->first + 1) : 0;
}

/// The largest `|x|` of a range, propagating a NaN as `numpy.max` does.
///
/// Args:
///     values (std::span<const T>): The values, any length.
///
/// Returns:
///     double: Zero for an empty range; NaN when any value is NaN; else the largest magnitude.
template <class T>
[[nodiscard]] double max_abs_propagating(std::span<const T> values) {
  double result = 0.0;
  for (const T v : values) {
    const double a = std::abs(static_cast<double>(v));
    if (std::isnan(a)) {
      return a;
    }
    if (a > result) {
      result = a;
    }
  }
  return result;
}

/// Check that a control net matches a knot vector and degree in one direction.
///
/// Args:
///     what (const char*): The operation, for the message.
///     rows (std::size_t): The control-point rows.
///     num_knots (std::size_t): The knots.
///     degree (int): The degree.
///
/// Raises:
///     value_error: `degree < 0`; or `rows != num_knots - degree - 1` (or fewer than `degree + 2`
///         knots).
inline void check_net_matches(const char* what, std::size_t rows, std::size_t num_knots,
                              int degree) {
  if (degree < 0) {
    throw value_error("degree must be non-negative");
  }
  const auto d = static_cast<std::size_t>(degree);
  if (num_knots < d + 2 || rows != num_knots - d - 1) {
    throw value_error(std::string(what) + ": " + std::to_string(rows) +
                      " control-point rows do not match " + std::to_string(num_knots) +
                      " knots at degree " + std::to_string(degree) + ".");
  }
}

/// Check that a knot vector can hold a domain at a degree, before any index derived from them.
///
/// The domain endpoints sit at `knots[degree]` and `knots[size - degree - 1]`, which are in range
/// (and ordered) exactly when `size >= 2 * degree + 2`.
///
/// Args:
///     num_knots (std::size_t): The knots.
///     degree (int): The degree.
///
/// Raises:
///     value_error: `degree < 0`, or fewer than `2 * degree + 2` knots (the messages
///         `BsplineSpace1D` gives).
inline void check_domain_indexable(std::size_t num_knots, int degree) {
  if (degree < 0) {
    throw value_error("degree must be non-negative");
  }
  if (num_knots / 2 < static_cast<std::size_t>(degree) + 1) {
    throw value_error("knots must have at least 2*degree+2 elements");
  }
}

/// Check the arguments of an Oslo kernel: a degree and two knot vectors that can hold it.
///
/// Args:
///     degree (int): The degree.
///     num_old (std::size_t): The knots of the original vector.
///     num_new (std::size_t): The knots of the refined vector.
///
/// Raises:
///     value_error: `degree < 0`, or a knot vector with fewer than `degree + 2` knots.
inline void check_oslo_sizes(int degree, std::size_t num_old, std::size_t num_new) {
  if (degree < 0) {
    throw value_error("degree must be non-negative");
  }
  const auto min_size = static_cast<std::size_t>(degree) + 2;
  if (num_old < min_size || num_new < min_size) {
    throw value_error("Both knot vectors need at least degree + 2 = " + std::to_string(min_size) +
                      " knots, got " + std::to_string(num_old) + " and " + std::to_string(num_new) +
                      ".");
  }
}

/// An array with no elements, to be assigned over (`NdArray` has no default constructor).
template <StorageFloat T>
[[nodiscard]] NdArray<T> empty_net() {
  return NdArray<T>(std::vector<std::size_t>{0});
}

/// Apply a one-direction operation along each direction of a B-spline's control net, in turn.
///
/// The net is flattened to `(num_basis[d], rest)` along `d` (without a copy when nothing precedes
/// the axis), `op` maps the direction's current space and flattened points to a new space and
/// points, and the points are folded back.
/// `op` is called only for the directions `selected` names; the others keep their space.
///
/// Args:
///     b (const Bspline<T>&): The B-spline.
///     selected (Pred): `bool(std::size_t direction)`.
///     op (Op): `(std::size_t direction, const BsplineSpace1D<T>&, mdview<const T, 2>) ->
///         std::pair<BsplineSpace1D<T>, NdArray<T>>`: the new space and the new flattened points.
///
/// Returns:
///     Bspline<T>: The B-spline over the new spaces and points, rational as `b` is.
template <StorageFloat T, class Pred, class Op>
[[nodiscard]] Bspline<T> map_directions(const Bspline<T>& b, Pred&& selected, Op&& op) {
  std::vector<BsplineSpace1D<T>> spaces = b.space().spaces();
  NdArray<T> owned = empty_net<T>();
  std::span<const T> current = b.control_points();
  std::vector<std::size_t> shape(b.shape().begin(), b.shape().end());
  for (std::size_t d = 0; d < spaces.size(); ++d) {
    if (!selected(d)) {
      continue;
    }
    const bezier::detail::AxisSplit around = bezier::detail::split_around(shape, d);
    std::pair<BsplineSpace1D<T>, NdArray<T>> result{spaces[d], empty_net<T>()};
    NdArray<T> next = empty_net<T>();
    if (around.outer == 1) {
      // Nothing precedes the axis: the net is already the matrix `(num_basis[d], rest)`, row-major,
      // and the result matrix is already the new net, so neither is copied.
      result = op(d, spaces[d], mdview<const T, 2>(current.data(), shape[d], around.inner));
      shape[d] = result.second.shape()[0];
      next = std::move(result.second);
    } else {
      const NdArray<T> flat = bezier::detail::flatten_along_axis<T>(current, shape, d);
      result = op(d, spaces[d], flat.template view<2>());
      next = bezier::detail::unflatten_along_axis<T>(result.second.template view<2>(), shape, d);
      shape[d] = result.second.shape()[0];
    }
    spaces[d] = std::move(result.first);
    owned = std::move(next);
    current = owned.flat();
  }
  return Bspline<T>(BsplineSpace<T>(std::move(spaces)), std::move(owned), b.rational());
}

}  // namespace detail
}  // namespace pantr::bspline
