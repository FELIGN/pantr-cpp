/// @file knot_insertion.hpp
/// @brief Knot insertion by the Oslo algorithm, conversion to open form, and uniform subdivision.
///
/// The validated entry points over the kernels of `detail/oslo.hpp`: a knot vector with more knots
/// and the control points that keep the geometry exactly. A periodic direction is converted to open
/// form, refined and converted back, so that periodicity is preserved.
#pragma once

#include "pantr/bezier/detail/along_axis.hpp"
#include "pantr/bspline/bspline.hpp"
#include "pantr/bspline/detail/oslo.hpp"
#include "pantr/bspline/detail/refine_common.hpp"
#include "pantr/bspline/knots.hpp"
#include "pantr/bspline/periodic.hpp"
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
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace pantr::bspline {

/// Compute the dense Oslo refinement matrix `alpha` with `Q = alpha P`.
///
/// Args:
///     degree (int): Degree of the B-spline, `>= 0`.
///     old_knots (std::span<const T>): Original knot vector, `n + degree + 2` entries.
///     new_knots (std::span<const T>): Refined knot vector, `m + degree + 2` entries. It should be
///         a superset of `old_knots`; that is not checked (callers hand knot vectors that agree
///         only up to a tolerance), and a vector that is not one gives the recurrence's value.
///
/// Returns:
///     NdArray<T>: Extents `(m + 1, n + 1)`.
///
/// Raises:
///     value_error: `degree < 0`, or a knot vector with fewer than `degree + 2` knots.
template <StorageFloat T>
[[nodiscard]] NdArray<T> oslo_matrix(int degree, std::span<const T> old_knots,
                                     std::span<const T> new_knots) {
  detail::check_oslo_sizes(degree, old_knots.size(), new_knots.size());
  return detail::oslo_matrix_dense<T>(degree, old_knots, new_knots);
}

/// Validate new knots and compute the merged (refined) knot vector.
///
/// Args:
///     knots (std::span<const T>): The original knot vector, non-decreasing.
///     degree (int): Degree.
///     new_knots (std::span<const T>): Knot values to insert, of the storage type already.
///     tol (double): Absolute parametric tolerance for the domain, multiplicity and knot-class
///         checks, and for snapping.
///
/// Returns:
///     std::vector<T>: The merged, sorted knot vector, each new knot stored as the nearest knot
///         `knots` holds in its class (consecutive steps within `tol`), the lower on a tie, or as
///         the first of a class of new knots alone. A new knot within `tol` of an existing one is
///         that knot, its multiplicity raised; the knots of `knots` keep their values, so a vector
///         stored with one value per class, as a snapped space stores it, is returned so too.
///
/// Raises:
///     value_error: `degree < 0` or fewer than `2 * degree + 2` knots; `new_knots` is empty; a
///         value lies outside the domain (up to `tol`); a knot's resulting multiplicity would
///         exceed `degree + 1` (the message lists the values inserted at every such knot); or the
///         merged vector has a knot class whose ends are more than `tol` apart (a chain, each knot
///         within `tol` of the next), which a space would snap onto one knot, moving a knot by more
///         than `tol`. The class may be one the new knots make, or one `knots` already holds (only
///         a space built without snapping holds one), which refuses every insertion into it.
template <StorageFloat T>
[[nodiscard]] std::vector<T> compute_inserted_knot_vector(std::span<const T> knots, int degree,
                                                          std::span<const T> new_knots,
                                                          double tol) {
  detail::check_domain_indexable(knots.size(), degree);
  if (new_knots.empty()) {
    throw value_error("new_knots_to_insert must not be empty.");
  }

  std::string bad;
  for (const T v : new_knots) {
    if (!is_in_domain<T, T>(knots, degree, v, tol)) {
      bad += bad.empty() ? "" : " ";
      bad += py_repr_of<T>(v);
    }
  }
  if (!bad.empty()) {
    const auto d = static_cast<std::size_t>(degree);
    throw value_error(
        "new_knots contains values outside the domain [" + py_repr(static_cast<double>(knots[d])) +
        ", " + py_repr(static_cast<double>(knots[knots.size() - d - 1])) + "]: [" + bad + "]");
  }

  // The sorted union: the new knots sorted (a no-op for the usual, sorted request, which is then
  // used in place) and merged with the old ones, which a space keeps non-decreasing.
  std::vector<T> sorted_copy;
  std::span<const T> sorted_new = new_knots;
  if (!std::is_sorted(new_knots.begin(), new_knots.end())) {
    sorted_copy.assign(new_knots.begin(), new_knots.end());
    std::sort(sorted_copy.begin(), sorted_copy.end());
    sorted_new = sorted_copy;
  }
  std::vector<T> merged(knots.size() + new_knots.size());
  std::merge(knots.begin(), knots.end(), sorted_new.begin(), sorted_new.end(), merged.begin());

  // The values to insert within a class of `merged`, for the refusals below.
  const auto inserted_in = [&](const detail::KnotRun& run) {
    const auto end = std::upper_bound(sorted_new.begin(), sorted_new.end(), merged[run.last]);
    std::string values;
    for (auto v = std::lower_bound(sorted_new.begin(), end, merged[run.first]); v != end; ++v) {
      values += values.empty() ? "" : " ";
      values += py_repr_of<T>(*v);
    }
    return values;
  };

  // No value may appear more than degree + 1 times. The refusal names the values inserted at every
  // knot above that; a vector that already holds such a knot may have none inserted there.
  const long long max_allowed = static_cast<long long>(degree) + 1;
  const std::int64_t found = detail::max_multiplicity<T>(merged, tol);
  if (found > max_allowed) {
    std::string values;
    std::size_t start = 0;
    for (const std::int64_t m :
         unique_knots_and_multiplicity<T>(merged, degree, tol, false).multiplicities) {
      const std::size_t next = start + static_cast<std::size_t>(m);
      if (m > max_allowed) {
        const std::string here = inserted_in(detail::KnotRun{.first = start, .last = next - 1});
        values += values.empty() || here.empty() ? "" : " ";
        values += here;
      }
      start = next;
    }
    throw value_error(
        "Inserting these knots would exceed the maximum multiplicity of " +
        std::to_string(max_allowed) + ". Maximum multiplicity found: " + std::to_string(found) +
        "." +
        (values.empty() ? "" : " Inserted at the knots above the maximum: [" + values + "]."));
  }

  // A class wider than `tol` would be snapped onto its first knot by the refined space, moving its
  // last knot by more than `tol` while the control points were computed for the unsnapped knots.
  // One the vector already holds (only a space built without snapping holds one) is named as such;
  // otherwise the new knots made it, and those among it are named.
  const std::string why =
      ": each is within the tolerance " + py_repr(tol) + " of the next, but not of each other.";
  if (const std::optional<detail::KnotRun> held = detail::first_class_wider_than<T>(knots, tol);
      held.has_value()) {
    throw value_error("The knot vector holds the knots from " + py_repr_of<T>(knots[held->first]) +
                      " to " + py_repr_of<T>(knots[held->last]) + " as one knot" + why);
  }
  if (const std::optional<detail::KnotRun> wide = detail::first_class_wider_than<T>(merged, tol);
      wide.has_value()) {
    throw value_error("Inserting [" + inserted_in(*wide) + "] would join the knots from " +
                      py_repr_of<T>(merged[wide->first]) + " to " +
                      py_repr_of<T>(merged[wide->last]) + " into one knot" + why);
  }
  // A snapped space at `tol` stores each class as one value, and the control points are computed
  // for the knots returned, so a new knot is stored as the nearest existing knot of its class; the
  // existing knots are kept, so the result refines `knots`.
  detail::snap_inserted_knots<T>(merged, knots, tol);
  return merged;
}

/// Insert knots into a 1D B-spline and compute the new control points.
///
/// Args:
///     knots (std::span<const T>): The original knot vector.
///     degree (int): Degree.
///     ctrl (mdview<const T, 2>): Control points, extents `(n + 1, cols)`.
///     new_knots (std::span<const T>): Knot values to insert.
///     tol (double): Absolute parametric tolerance.
///
/// Returns:
///     KnotsAndCtrl<T>: The refined knot vector and the new control points, `(m + 1, cols)`.
///
/// Raises:
///     value_error: The control points do not match the knots, or as
///         `compute_inserted_knot_vector`.
template <StorageFloat T>
[[nodiscard]] KnotsAndCtrl<T> insert_knots_1d(std::span<const T> knots, int degree,
                                              mdview<const T, 2> ctrl, std::span<const T> new_knots,
                                              double tol) {
  detail::check_net_matches("insert_knots", ctrl.extent(0), knots.size(), degree);
  std::vector<T> refined = compute_inserted_knot_vector<T>(knots, degree, new_knots, tol);
  NdArray<T> out = detail::insert_knots_core<T>(degree, knots, ctrl, refined);
  return KnotsAndCtrl<T>{std::move(refined), std::move(out)};
}

namespace detail {

/// The index range of the knots bitwise equal to `value`.
///
/// Args:
///     knots (std::span<const T>): A non-decreasing knot vector.
///     value (T): The value searched for.
///
/// Returns:
///     std::pair<std::size_t, std::size_t>: `[first, past)`, empty where no knot equals `value`.
///
/// Raises:
///     value_error: `value` is NaN, which no knot equals and the search cannot order (it would
///         report every knot as equal to it).
template <StorageFloat T>
[[nodiscard]] std::pair<std::size_t, std::size_t> equal_knots(std::span<const T> knots, T value) {
  if (std::isnan(value)) {
    throw value_error("A NaN bound has no knots at it.");
  }
  const auto [lo, hi] = std::equal_range(knots.begin(), knots.end(), value);
  return {static_cast<std::size_t>(lo - knots.begin()),
          static_cast<std::size_t>(hi - knots.begin())};
}

/// Refuse a piece whose end `end` has a distinct knot within `tol` of it inside the piece.
///
/// Only a space built with `snap_knots = false` holds such a knot. The piece's end class under
/// `tol` would have more than `degree + 1` members, which the space built from the piece would
/// refuse; this refuses it first, naming the bound and the knot, at an end that a cut (`restrict`,
/// `split`) or the conversion to open form (`to_open_1d`, at a domain end or the seam of a periodic
/// direction) clamps.
///
/// Args:
///     piece (std::span<const T>): The piece's knots, clamped at `end`.
///     end (T): The value at the end checked, `piece.front()` or `piece.back()`.
///     what (std::string_view): What the end is, for the message: `"bound"`, `"seam"` or
///         `"domain end"`.
///     value (double): The end as requested, for the message.
///     tol (double): Absolute parametric tolerance.
///
/// Raises:
///     value_error: A knot of `piece` other than `end` is within `tol` of it.
///
/// Note:
///     Declared again in `periodic.hpp`, which this header includes and which uses it before this
///     definition: a change to this signature is made there too, or the two declare two overloads.
template <StorageFloat T>
void check_piece_end(std::span<const T> piece, T end, std::string_view what, double value,
                     double tol) {
  for (const T k : piece) {
    if (k != end && static_cast<double>(std::abs(static_cast<T>(k - end))) <= tol) {
      throw value_error("The " + std::string(what) + " " + py_repr(value) +
                        " is within the tolerance " + py_repr(tol) + " of the distinct knot " +
                        py_repr(static_cast<double>(k)) +
                        ", which a piece cut there would hold beside its clamped end; build the "
                        "space with snap_knots=True.");
    }
  }
}

/// The knots to insert into a periodic direction, split at its seam.
///
/// Attributes:
///     m_bdy (std::int64_t): The seam multiplicity of the refined direction: the space's own, plus
///         one for each value at the seam.
///     rest (std::vector<T>): The values not at the seam, in their order.
template <StorageFloat T>
struct SeamPlan {
  std::int64_t m_bdy{};
  std::vector<T> rest;
};

/// Split the values to insert into a periodic space at its seam, refusing a seam above the degree.
///
/// A value is at the seam when it is within the space's tolerance of the domain start `a` or of
/// the domain end `b`, as the multiplicity count of `compute_inserted_knot_vector` reads it: the
/// two ends are one knot of a periodic space, and each value there is one more copy of it. The
/// open form, through which a periodic direction is refined, already holds `degree + 1` copies of
/// each end and takes no more, so the seam values are not inserted there: they raise the seam
/// multiplicity of the periodic result, which the open form does not change. Both `insert_knots`
/// and `insert_knots_space` start a periodic direction here, so the two refuse alike.
///
/// Args:
///     space (const BsplineSpace1D<T>&): The periodic space.
///     new_knots (std::span<const T>): The values to insert.
///
/// Returns:
///     SeamPlan<T>: The refined seam multiplicity, and the values to insert into the open form.
///
/// Raises:
///     value_error: At positive degree, the seam values raise the seam multiplicity above the
///         degree (`refuse_seam_above_degree`). Degree 0 has no seam rule
///         (`check_periodic_seam`): `check_boundary_multiplicity` refuses it when the direction is
///         closed again, with its own message.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed): `space` is periodic.
template <StorageFloat T>
[[nodiscard]] SeamPlan<T> seam_plan(const BsplineSpace1D<T>& space, std::span<const T> new_knots) {
  const auto [a, b] = space.domain();
  const double tol = space.tolerance();
  SeamPlan<T> out;
  std::int64_t seam = 0;
  for (const T v : new_knots) {
    const bool at_a = static_cast<double>(std::abs(static_cast<T>(v - a))) <= tol;
    const bool at_b = static_cast<double>(std::abs(static_cast<T>(v - b))) <= tol;
    if (at_a || at_b) {
      ++seam;
    } else {
      out.rest.push_back(v);
    }
  }
  out.m_bdy = space.unique_knots_and_multiplicity(true).second[0] + seam;
  const int p = space.degree();
  if (p > 0 && out.m_bdy > p) {
    refuse_seam_above_degree<T>(a, out.m_bdy, p, "insert_knots: with the inserted seam knots, ");
  }
  return out;
}

/// Where the copies of a direction's domain ends lie, as `to_open_1d` counts them.
///
/// Attributes:
///     first_a (std::size_t): The index of the first copy of the domain start `a`.
///     past_b (std::size_t): One past the index of the last copy of the domain end `b`.
///     m_left (std::size_t): How many copies of `a` the vector holds.
///     m_right (std::size_t): How many copies of `b` the vector holds.
struct OpenEnds {
  std::size_t first_a{};
  std::size_t past_b{};
  std::size_t m_left{};
  std::size_t m_right{};
};

/// Count the copies of a direction's domain ends, and refuse a vector `to_open_1d` cannot open.
///
/// Args:
///     knots (std::span<const T>): The knot vector (ghost knots included if `periodic`), with at
///         least `2 * degree + 2` knots.
///     degree (int): Degree, `>= 0`.
///     periodic (bool): Whether the direction is periodic.
///     tol (double): Absolute parametric tolerance.
///
/// Returns:
///     OpenEnds: The copies of each end.
///
/// Raises:
///     value_error: The knot vector already has multiplicity `degree + 1` at both ends and is not
///         periodic; a domain end has more than `degree + 1` copies; or a knot distinct from a
///         domain end (the seam, for a periodic direction) is within `tol` of it inside the domain.
///
/// Note:
///     The degree and the knot count are assumed to be checked (`check_domain_indexable`).
template <StorageFloat T>
[[nodiscard]] OpenEnds open_ends(std::span<const T> knots, int degree, bool periodic, double tol) {
  const auto p = static_cast<std::size_t>(degree);
  // Every copy of a domain end, wherever it lies; the knots before the first copy of `a` and after
  // the last copy of `b` are the ones trimmed.
  const T a = knots[p];
  const T b = knots[knots.size() - p - 1];
  const auto [first_a, past_a] = equal_knots<T>(knots, a);
  const auto [first_b, past_b] = equal_knots<T>(knots, b);
  if (first_a == 0 && past_b == knots.size() && !periodic) {
    throw value_error(
        "B-spline is already open (both boundary knots have multiplicity degree + 1).");
  }
  // A raw knot vector can hold more copies of an end than its degree allows (a space refuses them
  // at positive degree), and `degree + 1 - m` below would wrap.
  const std::size_t m_left = past_a - first_a;
  const std::size_t m_right = past_b - first_b;
  for (const auto& [m, value] : {std::pair{m_left, a}, std::pair{m_right, b}}) {
    if (m > p + 1) {
      throw value_error("to_open: the domain end " + py_repr(static_cast<double>(value)) + " has " +
                        std::to_string(m) +
                        " copies, more than degree + 1 = " + std::to_string(p + 1) + ".");
    }
  }
  const std::span<const T> kept = knots.subspan(first_a, past_b - first_a);
  const std::string_view what = periodic ? "seam" : "domain end";
  check_piece_end<T>(kept, a, what, static_cast<double>(a), tol);
  check_piece_end<T>(kept, b, what, static_cast<double>(b), tol);
  return OpenEnds{.first_a = first_a, .past_b = past_b, .m_left = m_left, .m_right = m_right};
}

/// The open knot vector `to_open_1d` returns, built from the knots alone.
///
/// The knots from the first copy of the domain start to the last copy of the domain end, with
/// copies of each end added up to `degree + 1`: the knots `to_open_1d` gets by inserting those
/// copies and trimming the ghost (or external) knots, which the insertion leaves where they were.
///
/// Args:
///     knots (std::span<const T>): The knot vector.
///     degree (int): Degree.
///     ends (const OpenEnds&): The copies of each end, from `open_ends`.
///
/// Returns:
///     std::vector<T>: The open knot vector.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed).
///     For general use, call `to_open_1d` instead.
template <StorageFloat T>
[[nodiscard]] std::vector<T> open_knot_vector(std::span<const T> knots, int degree,
                                              const OpenEnds& ends) {
  const auto p = static_cast<std::size_t>(degree);
  const std::span<const T> kept = knots.subspan(ends.first_a, ends.past_b - ends.first_a);
  std::vector<T> out;
  out.reserve(kept.size() + 2 * (p + 1) - ends.m_left - ends.m_right);
  out.insert(out.end(), p + 1 - ends.m_left, kept.front());
  out.insert(out.end(), kept.begin(), kept.end());
  out.insert(out.end(), p + 1 - ends.m_right, kept.back());
  return out;
}

}  // namespace detail

/// Convert a single parametric direction to an open (clamped) knot vector.
///
/// Counts the copies of the domain start `a = knots[degree]` and end `b = knots[size - degree - 1]`
/// wherever they lie, a knot being a copy when it is bitwise equal to the end (the rule of
/// `restrict.hpp`): a periodic vector whose seam knot is repeated and whose domain starts at its
/// first copy holds copies of `a` past index `degree`, and a non-periodic one can hold copies of an
/// end inside the domain beyond an external knot. Inserts `degree + 1 - m` copies of each end, `m`
/// its count, then trims the ghost (or external) knots, those before the first copy of `a` and
/// after the last copy of `b`. For a periodic direction the `n_full = size - degree - 1` control
/// points are first rebuilt by wrapping the stored ones (`full[i] = stored[i mod n_stored]`).
///
/// `tol` decides one thing: a knot of the result distinct from an end but within `tol` of it,
/// which only a space built with `snap_knots = false` holds, is refused (`check_piece_end`), as
/// `restrict` refuses it at a cut end.
///
/// Args:
///     knots (std::span<const T>): The knot vector (ghost knots included if `periodic`).
///     degree (int): Degree.
///     ctrl (mdview<const T, 2>): Control points, extents `(n_stored, cols)`; `n_stored` is
///         `size - degree - 1` for a non-periodic direction.
///     periodic (bool): Whether the direction is periodic.
///     tol (double): Absolute parametric tolerance.
///
/// Returns:
///     KnotsAndCtrl<T>: The clamped knot vector and the corresponding control points.
///
/// Raises:
///     value_error: `degree < 0` or fewer than `2 * degree + 2` knots; the control points do not
///         match the knots (a periodic direction with no control points cannot be wrapped); the
///         knot vector already has multiplicity `degree + 1` at both ends and is not periodic; a
///         domain end has more than `degree + 1` copies; or a knot distinct from a domain end
///         (the seam, for a periodic direction) is within `tol` of it inside the domain.
///
/// Note:
///     Declared again in `periodic.hpp`, which this header includes and which uses it before this
///     definition: a change to this signature is made there too, or the two declare two overloads.
template <StorageFloat T>
[[nodiscard]] KnotsAndCtrl<T> to_open_1d(std::span<const T> knots, int degree,
                                         mdview<const T, 2> ctrl, bool periodic, double tol) {
  // Before any index: a negative degree is an index of `SIZE_MAX` below, and too few knots read
  // past the vector at the domain ends.
  detail::check_domain_indexable(knots.size(), degree);
  const auto p = static_cast<std::size_t>(degree);
  const std::size_t n_stored = ctrl.extent(0);
  const std::size_t cols = ctrl.extent(1);
  if (periodic) {
    if (n_stored == 0) {
      throw value_error(
          "to_open: " + std::to_string(n_stored) + " control-point rows cannot be wrapped over " +
          std::to_string(knots.size()) + " knots at degree " + std::to_string(degree) + ".");
    }
  } else {
    detail::check_net_matches("to_open", n_stored, knots.size(), degree);
  }

  const T a = knots[p];
  const T b = knots[knots.size() - p - 1];
  const detail::OpenEnds ends = detail::open_ends<T>(knots, degree, periodic, tol);
  const std::size_t first_a = ends.first_a;
  const std::size_t past_b = ends.past_b;
  const std::size_t m_left = ends.m_left;
  const std::size_t m_right = ends.m_right;

  // The full control points of the non-periodic form.
  NdArray<T> wrapped = detail::empty_net<T>();
  mdview<const T, 2> full = ctrl;
  if (periodic) {
    const std::size_t n_full = knots.size() - p - 1;
    wrapped = NdArray<T>({n_full, cols}, for_overwrite);
    for (std::size_t i = 0; i < n_full; ++i) {
      const T* src = ctrl.data_handle() + (i % n_stored) * cols;
      std::copy(src, src + cols, wrapped.data() + i * cols);
    }
    full = wrapped.template view<2>();
  }

  // Insert boundary knots to reach multiplicity degree + 1.
  std::vector<T> to_insert;
  to_insert.insert(to_insert.end(), p + 1 - m_left, a);
  to_insert.insert(to_insert.end(), p + 1 - m_right, b);

  std::vector<T> new_knots;
  NdArray<T> new_ctrl = detail::empty_net<T>();
  if (!to_insert.empty()) {
    // A zero tolerance, as in `restrict_1d`: copies of a value, not classes under `tol` that a
    // knot outside the result, within `tol` of an end, would join.
    KnotsAndCtrl<T> inserted = insert_knots_1d<T>(knots, degree, full, to_insert, 0.0);
    new_knots = std::move(inserted.knots);
    new_ctrl = std::move(inserted.ctrl);
  } else {
    new_knots.assign(knots.begin(), knots.end());
    new_ctrl = NdArray<T>({full.extent(0), cols}, for_overwrite);
    std::copy(full.data_handle(), full.data_handle() + full.extent(0) * cols, new_ctrl.data());
  }

  // Trim the external / ghost knots. The insertion adds only copies of `a` and `b`, so the knots
  // before the first copy of `a` and after the last copy of `b` are where they were.
  const std::size_t n_trim_left = first_a;
  const std::size_t n_trim_right = knots.size() - past_b;
  const std::size_t end = new_knots.size() - n_trim_right;
  std::vector<T> open_knots(new_knots.begin() + static_cast<std::ptrdiff_t>(n_trim_left),
                            new_knots.begin() + static_cast<std::ptrdiff_t>(end));
  const std::size_t n_open = open_knots.size() - p - 1;
  NdArray<T> open_ctrl({n_open, cols}, for_overwrite);
  std::copy(new_ctrl.data() + n_trim_left * cols, new_ctrl.data() + (n_trim_left + n_open) * cols,
            open_ctrl.data());
  return KnotsAndCtrl<T>{std::move(open_knots), std::move(open_ctrl)};
}

/// Compute the new knots that subdivide every knot span uniformly.
///
/// For each non-zero span `[u_i, u_{i+1})` of the in-domain unique knots, `n_subdivisions - 1`
/// uniformly spaced values, each repeated `degree - regularity` times to give the requested
/// continuity. The values are `lo + i * step`, `step = (hi - lo) / n_subdivisions`, formed in
/// `double` as `numpy.linspace` forms them, then cast to the storage type.
///
/// Args:
///     knots (std::span<const T>): The knot vector.
///     degree (int): Degree.
///     tol (double): Absolute parametric tolerance for the knot classes.
///     n_subdivisions (long long): Equal sub-spans per interval, `>= 2`.
///     regularity (std::optional<long long>): Continuity order at the inserted knots, in
///         `[-1, degree - 1]`; no value means `degree - 1`.
///
/// Returns:
///     std::vector<T>: The knot values to insert, ascending.
///
/// Raises:
///     value_error: `degree < 0` or fewer than `2 * degree + 2` knots (the classes of an empty
///         vector have no first knot); `n_subdivisions < 2`; or the regularity is outside
///         `[-1, degree - 1]`.
template <StorageFloat T>
[[nodiscard]] std::vector<T> compute_uniform_subdivision_knots(
    std::span<const T> knots, int degree, double tol, long long n_subdivisions,
    std::optional<long long> regularity = std::nullopt) {
  detail::check_domain_indexable(knots.size(), degree);
  if (n_subdivisions < 2) {
    throw value_error("n_subdivisions must be >= 2, got " + std::to_string(n_subdivisions));
  }
  const long long eff = regularity.has_value() ? *regularity : static_cast<long long>(degree) - 1;
  if (eff < -1 || eff > static_cast<long long>(degree) - 1) {
    throw value_error("regularity must be in [-1, degree - 1] = [-1, " +
                      std::to_string(degree - 1) + "], got " + std::to_string(eff));
  }
  const auto repeat = static_cast<std::size_t>(static_cast<long long>(degree) - eff);

  const KnotClasses<T> classes = unique_knots_and_multiplicity<T>(knots, degree, tol, true);
  const auto count = static_cast<std::size_t>(n_subdivisions);
  const auto steps = static_cast<double>(n_subdivisions);
  // The number of knots, refused when it does not fit an array (NumPy's own bound on a size).
  constexpr auto max_bytes = static_cast<std::size_t>((std::numeric_limits<std::ptrdiff_t>::max)());
  const std::size_t max_knots = max_bytes / sizeof(T);
  const std::size_t per_span = (count - 1) * repeat;
  if (count - 1 > max_knots / repeat ||
      classes.knots.size() - 1 > max_knots / (std::max)(per_span, std::size_t{1})) {
    throw capacity_error("n_subdivisions = " + std::to_string(n_subdivisions) +
                         " would insert more knots than an array can hold.");
  }
  std::vector<T> out;
  out.reserve((classes.knots.size() - 1) * per_span);
  for (std::size_t k = 0; k + 1 < classes.knots.size(); ++k) {
    const auto lo = static_cast<double>(classes.knots[k]);
    const auto hi = static_cast<double>(classes.knots[k + 1]);
    const double step = (hi - lo) / steps;
    for (std::size_t i = 1; i < count; ++i) {
      // Two statements: a fused multiply-add would differ from NumPy's separate product and sum.
      const double scaled = static_cast<double>(i) * step;
      const double value = scaled + lo;
      out.insert(out.end(), repeat, static_cast<T>(value));
    }
  }
  return out;
}

/// Insert knots into a 1D space, with no control points.
///
/// Returns the space `insert_knots` gives a B-spline over `space` in place of its own, for any
/// control points, without building them. A non-periodic space takes the merged knot vector
/// (`compute_inserted_knot_vector`). A periodic one stays periodic: its knots are opened at the
/// seam, the values not at the seam are inserted into the open vector and it is closed again, so a
/// value among the first `degree + 1 - m` knots past either seam end (`m` the refined seam
/// multiplicity, the ghost knots) also gets its copy across the seam; values at the seam raise the
/// seam multiplicity. The steps are those of `insert_knots` on the knots alone (`seam_plan`,
/// `open_ends`, `open_knot_vector`, `periodic_knots_from_open`), so the two give the same knots.
/// `insert_knots` can still refuse a B-spline over the space where this succeeds, by a refusal
/// that reads the control points (a seam the refined net does not close).
///
/// Args:
///     space (const BsplineSpace1D<T>&): The space.
///     new_knots (std::span<const T>): The values to insert, not empty; repeated values insert the
///         same knot repeatedly.
///
/// Returns:
///     BsplineSpace1D<T>: The refined space, at the input's tolerance, as `insert_knots` keeps
///         it. Refining a periodic space stores each knot class of the domain as its first knot, so
///         the result does not hold the other distinct knots of a class, which a space stored
///         without snapping can have.
///
/// Raises:
///     value_error: As `insert_knots` refuses the direction, the refusals that read the control
///         points aside (a seam that does not close): as `compute_inserted_knot_vector`; for a
///         periodic space of positive degree, seam values that raise the seam multiplicity above
///         the degree (`refuse_seam_above_degree`); as `to_open_1d` refuses to open a periodic
///         vector; and, for a periodic space of degree 0, any value to insert
///         (`check_boundary_multiplicity`).
template <StorageFloat T>
[[nodiscard]] BsplineSpace1D<T> insert_knots_space(const BsplineSpace1D<T>& space,
                                                   std::span<const T> new_knots) {
  const int p = space.degree();
  const double tol = space.tolerance();
  if (!space.periodic()) {
    std::vector<T> refined = compute_inserted_knot_vector<T>(space.knots(), p, new_knots, tol);
    // At the input's tolerance, at which the refined knots were grouped and snapped: the one they
    // give can be larger and merge two knots the space keeps apart.
    return BsplineSpace1D<T>::from_state(std::span<const T>(refined), p, false, tol);
  }
  if (new_knots.empty()) {
    // The message `compute_inserted_knot_vector` gives, which the seam values may not reach.
    throw value_error("new_knots_to_insert must not be empty.");
  }
  const detail::SeamPlan<T> plan = detail::seam_plan<T>(space, new_knots);
  const std::span<const T> knots = space.knots();
  std::vector<T> open =
      detail::open_knot_vector<T>(knots, p, detail::open_ends<T>(knots, p, true, tol));
  if (!plan.rest.empty()) {
    open = compute_inserted_knot_vector<T>(std::span<const T>(open), p, plan.rest, tol);
  }
  check_boundary_multiplicity(plan.m_bdy, p);
  const std::vector<T> per =
      detail::periodic_knots_from_open<T>(std::span<const T>(open), p, plan.m_bdy, tol);
  return detail::periodic_result_space<T>(std::span<const T>(per), p, tol);
}

/// Insert knots in the directions of a B-spline.
///
/// The control points are updated so that the new B-spline represents the same geometry. A
/// periodic direction is converted to open form, refined and converted back; values at its seam
/// are not inserted in the open form, which holds the seam already, and raise the seam
/// multiplicity of the periodic result.
///
/// Args:
///     b (const Bspline<T>&): The B-spline.
///     new_knots (std::span<const std::span<const T>>): For each direction the knot values to
///         insert; an empty span skips the direction. Repeated values insert the same knot
///         repeatedly.
///
/// Returns:
///     Bspline<T>: The B-spline with the same geometry and refined knot vectors. A value within
///         the direction's tolerance of an existing knot is that knot (as
///         `compute_inserted_knot_vector`), and every direction keeps its tolerance. A periodic
///         direction is closed by `to_periodic_1d`, which stores each knot class of the domain as
///         its first knot. Where a class holds distinct knots, as one of a space stored without
///         snapping can (built so, or by `reverse`), the others move to it, wherever the values
///         are inserted, and the spline is not preserved in general. Its values at the knots of
///         such a class can change by much more than rounding.
///
/// Raises:
///     value_error: `new_knots.size() != dim` ("new_knots sequence length ..."); every direction is
///         skipped; as `compute_inserted_knot_vector` for a direction; a periodic direction of
///         positive degree gets values at its seam that raise its seam multiplicity above the
///         degree (each value within `tol` of either domain end is one more copy of the seam, and
///         a seam of more than `degree` copies is discontinuous, which no periodic space holds;
///         the refusal is the seam rule's, `refuse_seam_above_degree`); a periodic direction with
///         knots to insert, which is opened first, is refused as `to_open_1d` refuses; a periodic
///         direction of degree 0 has knots to insert, which cannot be closed again because a
///         periodic knot vector has no ghost knots (`to_periodic_1d` refuses it by
///         `check_boundary_multiplicity`; insert into the open form instead); or `to_periodic_1d`
///         refuses to close the refined net of a periodic direction again, as that function's
///         `Raises` lists: a valid spline meets this over distinct knots within the tolerance of
///         each other, as a space stored without snapping can hold, over a ghost knot that rounds
///         into the class of a domain end, and with knots or control points so small or so large
///         that they, or a product of the two, leave the range of normal numbers.
template <StorageFloat T>
[[nodiscard]] Bspline<T> insert_knots(const Bspline<T>& b,
                                      std::span<const std::span<const T>> new_knots) {
  if (new_knots.size() != b.dim()) {
    throw value_error("new_knots sequence length (" + std::to_string(new_knots.size()) +
                      ") must match dim (" + std::to_string(b.dim()) + ").");
  }
  const bool any = std::any_of(new_knots.begin(), new_knots.end(),
                               [](std::span<const T> k) { return !k.empty(); });
  if (!any) {
    throw value_error("At least one direction must have a non-empty array of knots to insert.");
  }
  // A non-periodic direction is refined along its axis, in place of the axis (no transposed copy
  // of the net); a periodic one round-trips through open form on the net moved to the front.
  std::vector<BsplineSpace1D<T>> spaces = b.space().spaces();
  std::vector<std::size_t> shape(b.shape().begin(), b.shape().end());
  NdArray<T> owned = detail::empty_net<T>();
  std::span<const T> current = b.control_points();
  for (std::size_t d = 0; d < spaces.size(); ++d) {
    if (new_knots[d].empty()) {
      continue;
    }
    const BsplineSpace1D<T>& space = spaces[d];
    const int p = space.degree();
    const double tol = space.tolerance();
    const bezier::detail::AxisSplit around = bezier::detail::split_around(shape, d);
    NdArray<T> next = detail::empty_net<T>();
    BsplineSpace1D<T> refined_space = space;
    if (space.periodic()) {
      const NdArray<T> flat = bezier::detail::flatten_along_axis<T>(current, shape, d);
      const detail::SeamPlan<T> plan = detail::seam_plan<T>(space, new_knots[d]);
      KnotsAndCtrl<T> open = to_open_1d<T>(space.knots(), p, flat.template view<2>(), true, tol);
      KnotsAndCtrl<T> refined =
          plan.rest.empty()
              ? std::move(open)
              : insert_knots_1d<T>(open.knots, p, open.ctrl.template view<2>(), plan.rest, tol);
      // The stored knots are periodic to rounding, so the open form's seam is open by as much
      // (`periodic_knot_allowance`).
      const double allowance = periodic_knot_allowance<T>(space, flat.flat());
      KnotsAndCtrl<T> per = to_periodic_1d<T>(refined.knots, p, refined.ctrl.template view<2>(),
                                              plan.m_bdy, tol, std::nullopt, allowance);
      // At the input's tolerance, at which the knots were classed (`periodic_result_space`).
      refined_space = detail::periodic_result_space<T>(std::span<const T>(per.knots), p, tol);
      next = bezier::detail::unflatten_along_axis<T>(per.ctrl.template view<2>(), shape, d);
      shape[d] = per.ctrl.shape()[0];
    } else {
      detail::check_net_matches("insert_knots", shape[d], space.knots().size(), p);
      std::vector<T> refined = compute_inserted_knot_vector<T>(space.knots(), p, new_knots[d], tol);
      std::vector<std::size_t> next_shape = shape;
      next_shape[d] = refined.size() - static_cast<std::size_t>(p) - 1;
      next = NdArray<T>(next_shape, for_overwrite);
      detail::refine_along_axis<T>(p, space.knots(), std::span<const T>(refined), current.data(),
                                   around.outer, shape[d], around.inner, next.data());
      // At the input's tolerance, as `insert_knots_space` builds it.
      refined_space = BsplineSpace1D<T>::from_state(std::span<const T>(refined), p, false, tol);
      shape = std::move(next_shape);
    }
    spaces[d] = std::move(refined_space);
    owned = std::move(next);
    current = owned.flat();
  }
  return Bspline<T>(BsplineSpace<T>(std::move(spaces)), std::move(owned), b.rational());
}

/// Convert every direction of a B-spline to open (clamped) non-periodic form.
///
/// Each direction that is periodic or has unclamped boundary knots gets knots inserted at the
/// domain boundaries up to multiplicity `degree + 1`, and its ghost knots stripped; directions
/// already open are left as they are.
///
/// Args:
///     b (const Bspline<T>&): The B-spline, periodic, unclamped or multi-dimensional.
///
/// Returns:
///     Bspline<T>: The B-spline with open knot vectors in all directions.
///
/// Raises:
///     value_error: Every direction is already open and non-periodic; or as `to_open_1d` for a
///         converted direction.
template <StorageFloat T>
[[nodiscard]] Bspline<T> to_open_bspline(const Bspline<T>& b) {
  const BsplineSpace<T> whole = b.space();
  const std::vector<BsplineSpace1D<T>>& spaces = whole.spaces();
  const auto is_open = [&](std::size_t d) {
    return spaces[d].has_open_knots() && !spaces[d].periodic();
  };
  bool any = false;
  for (std::size_t d = 0; d < spaces.size(); ++d) {
    any = any || !is_open(d);
  }
  if (!any) {
    throw value_error("B-spline is already open in every direction.");
  }
  return detail::map_directions<T>(
      b, [&](std::size_t d) { return !is_open(d); },
      [&](std::size_t /*d*/, const BsplineSpace1D<T>& space,
          mdview<const T, 2> flat) -> std::pair<BsplineSpace1D<T>, NdArray<T>> {
        KnotsAndCtrl<T> open =
            to_open_1d<T>(space.knots(), space.degree(), flat, space.periodic(), space.tolerance());
        return {BsplineSpace1D<T>(std::span<const T>(open.knots), space.degree(), false),
                std::move(open.ctrl)};
      });
}

/// Subdivide every knot span of the active directions uniformly.
///
/// Inserts `n_subdivisions - 1` equally spaced values in each non-zero span, each repeated
/// `degree - regularity` times, so the B-spline has `C^regularity` continuity at every inserted
/// knot. The geometry is unchanged.
///
/// Args:
///     b (const Bspline<T>&): The B-spline.
///     counts (std::span<const long long>): Equal sub-spans per interval for each direction, `dim`
///         entries; `1` leaves the direction as it is. At least one must be `>= 2`.
///     regularity (std::optional<long long>): Continuity at every inserted knot, applied to every
///         active direction, in `[-1, degree - 1]` for each; no value means `degree - 1`.
///
/// Returns:
///     Bspline<T>: The refined B-spline.
///
/// Raises:
///     value_error: `counts.size() != dim`; a count `< 1`; no count `>= 2`; or the regularity is
///         outside the range of an active direction.
template <StorageFloat T>
[[nodiscard]] Bspline<T> subdivide(const Bspline<T>& b, std::span<const long long> counts,
                                   std::optional<long long> regularity = std::nullopt) {
  const std::size_t dim = b.dim();
  if (counts.size() != dim) {
    throw value_error("n_subdivisions sequence length (" + std::to_string(counts.size()) +
                      ") must match dim (" + std::to_string(dim) + ").");
  }
  for (const long long c : counts) {
    if (c < 1) {
      throw value_error("n_subdivisions must be >= 1, got " + std::to_string(c));
    }
  }
  if (std::all_of(counts.begin(), counts.end(), [](long long c) { return c == 1; })) {
    throw value_error("At least one direction must have n_subdivisions >= 2.");
  }
  const BsplineSpace<T> whole = b.space();
  const std::vector<BsplineSpace1D<T>>& spaces = whole.spaces();
  std::vector<std::vector<T>> new_knots(dim);
  for (std::size_t d = 0; d < dim; ++d) {
    if (counts[d] == 1) {
      continue;
    }
    const long long deg = spaces[d].degree();
    const long long eff = regularity.has_value() ? *regularity : deg - 1;
    if (eff < -1 || eff > deg - 1) {
      throw value_error("regularity must be in [-1, degree - 1] = [-1, " + std::to_string(deg - 1) +
                        "] for direction " + std::to_string(d) + ", got " + std::to_string(eff));
    }
    new_knots[d] = compute_uniform_subdivision_knots<T>(spaces[d].knots(), spaces[d].degree(),
                                                        spaces[d].tolerance(), counts[d], eff);
  }
  std::vector<std::span<const T>> views;
  views.reserve(dim);
  for (const auto& k : new_knots) {
    views.emplace_back(k);
  }
  return insert_knots<T>(b, views);
}

}  // namespace pantr::bspline
