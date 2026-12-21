/// @file derivative.hpp
/// @brief The first partial derivative (hodograph) of a non-rational B-spline, and the common
/// refinement of two B-splines in one direction.
///
/// The derivative of a non-rational B-spline of degree `p` in a direction is a B-spline of degree
/// `p - 1` there, over the knot vector without its first and last knots and without the copies a
/// knot holds past what degree `p - 1` allows (`detail::drop_excess_copies`). A rational B-spline's
/// derivative runs through the quotient rule, which multiplies B-splines and is not part of this
/// header: `refine_to_common_space_1d` and `derivative_keep_degree_nonrational` are the pieces it
/// calls.
#pragma once

#include "pantr/bspline/bspline.hpp"
#include "pantr/bspline/degree.hpp"
#include "pantr/bspline/detail/refine_common.hpp"
#include "pantr/bspline/knot_insertion.hpp"
#include "pantr/bspline/knots.hpp"
#include "pantr/bspline/space.hpp"
#include "pantr/bspline/space_1d.hpp"
#include "pantr/config.hpp"
#include "pantr/core/binomial.hpp"
#include "pantr/core/errors.hpp"
#include "pantr/core/mdspan.hpp"
#include "pantr/core/ndarray.hpp"
#include "pantr/core/scalar.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace pantr::bspline {

/// Compute the derivative control points for a 1D non-rational B-spline.
///
/// The standard B-spline derivative formula, `Q[i] = p (P[i+1] - P[i]) / (T[i+p+1] - T[i+1])`, in
/// the storage type. A multiplicity-`(degree + 1)` interior knot makes the denominator zero (a
/// `C^-1` spline): the derivative control point there is zero, as the previous release's masked
/// division gave it.
///
/// Args:
///     knots (std::span<const T>): The knot vector of the original B-spline, `n + p + 1` entries.
///     degree (int): Degree of the original B-spline, `p >= 1`.
///     ctrl (mdview<const T, 2>): Control points, extents `(n, cols)`.
///
/// Returns:
///     NdArray<T>: Derivative control points, extents `(n - 1, cols)`.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed): `n >= 1`, `p >= 1` and
///     `knots.size() == n + p + 1`.
template <StorageFloat T>
[[nodiscard]] NdArray<T> derivative_ctrl_1d(std::span<const T> knots, int degree,
                                            mdview<const T, 2> ctrl) {
  const std::size_t n = ctrl.extent(0);
  const std::size_t cols = ctrl.extent(1);
  const auto p = static_cast<std::size_t>(degree);
  const auto scale = static_cast<T>(degree);
  NdArray<T> out({n - 1, cols}, for_overwrite);
  for (std::size_t i = 0; i + 1 < n; ++i) {
    const T denom = static_cast<T>(knots[p + 1 + i] - knots[1 + i]);
    for (std::size_t c = 0; c < cols; ++c) {
      const T diff = static_cast<T>(ctrl(i + 1, c) - ctrl(i, c));
      out.data()[i * cols + c] =
          denom != T{0} ? static_cast<T>(static_cast<T>(scale * diff) / denom) : T{0};
    }
  }
  return out;
}

namespace detail {

/// Check the direction and the degree of a derivative, and that the B-spline is non-rational.
///
/// Raises:
///     value_error: The direction is out of range; the degree there is 0; or the B-spline is
///         rational.
template <StorageFloat T>
void check_derivative_request(const Bspline<T>& b, long long direction, const char* what) {
  if (b.rational()) {
    throw value_error(std::string(what) + " is for non-rational B-splines.");
  }
  if (direction < 0 || direction >= static_cast<long long>(b.dim())) {
    throw value_error("direction must be in [0, " + std::to_string(b.dim()) + "), got " +
                      std::to_string(direction) + ".");
  }
  if (b.space().spaces()[static_cast<std::size_t>(direction)].degree() < 1) {
    throw value_error("Derivative of a degree-0 B-spline is not defined.");
  }
}

/// Refuse the derivative of a periodic direction whose seam the derivative cannot hold.
///
/// The derivative of degree `p >= 2` has degree `p - 1` and keeps the seam multiplicity, which a
/// periodic space holds at most `degree` times (`check_periodic_seam`): a seam of `p` copies (a
/// `C^0` seam) would become discontinuous, so it is refused here, by name, before the result's
/// space is built and refuses it with a message about a space the caller never made. At `p = 1` the
/// derivative has degree 0, which does not limit a seam. A non-periodic direction is not concerned.
/// Either seam class counts, as the space's own check reads both. The seam is read at the space's
/// tolerance, as the refusals at its construction are, so a seam pair stored apart within the
/// tolerance (a space built without snapping) is one knot repeated here too.
///
/// Args:
///     space (const BsplineSpace1D<T>&): The space of the direction differentiated.
///     direction (std::size_t): That direction, for the message.
///
/// Raises:
///     value_error: The direction is periodic, of degree 2 or more, with a seam of `degree`
///         copies; the message names the direction, the seam multiplicity and the degree, and
///         points to the open form.
template <StorageFloat T>
void check_periodic_derivative_seam(const BsplineSpace1D<T>& space, std::size_t direction) {
  const int p = space.degree();
  if (!space.periodic() || p < 2) {
    return;
  }
  const std::vector<std::int64_t> mults =
      unique_knots_and_multiplicity<T>(space.knots(), p, space.tolerance(), true).multiplicities;
  const std::int64_t m = (std::max)(mults.front(), mults.back());
  if (m < p) {
    return;
  }
  throw value_error("Cannot differentiate a periodic B-spline in direction " +
                    std::to_string(direction) + " whose seam is not C^1 (seam multiplicity " +
                    std::to_string(m) + " >= degree " + std::to_string(p) +
                    "): its derivative is discontinuous at the seam and has no periodic "
                    "representation. Differentiate the open form instead: to_open_bspline, then "
                    "derivative.");
}

/// A hodograph's knots and control points with every knot copy past `degree + 1` dropped, each with
/// its basis function.
///
/// The hodograph of a run of `p + 1` equal knots (a `C^-1` knot of the original, or an end class
/// beside an external knot) is a run of `p + 1` at degree `p - 1`, more than a space accepts at
/// `p >= 2` (`check_no_class_exceeds_degree_plus_one`; degree 0 is not limited). In a class of
/// `m > degree + 1` knots starting at index `a`, the functions `a .. a + m - degree - 2` have all
/// their `degree + 2` knots in the class, so they are identically zero once the class is snapped
/// onto one value, which a space built from a snapped input's result does; each other function
/// keeps its knots, since it reaches at most `degree + 1` copies of the class and that many remain.
/// Dropping those functions and as many copies therefore leaves the spline unchanged, whatever
/// their control points: those are the masked zeros of `derivative_ctrl_1d` where the original's
/// knots of the class are equal (a snapped space), and can be large where they are not
/// (`snap_knots = false`).
///
/// One case is not met: in a space built with `snap_knots = false`, a class whose knots chain
/// over more than the tolerance can split into two classes once a middle copy is dropped, and the
/// result then has an interval of a few tolerances inside it that the class did not have.
///
/// The copies are marked by `excess_copies`, after a class's first one and before its last, so the
/// vector's first and last knots, and with them its tolerance (`knot_tolerance`), stay what the
/// space built from it computes. The classes are grouped at `tol`, the tolerance the result space
/// is built at, so they are the classes it groups: the vector's own for an open result, the
/// input's for a periodic one. Degree 0 is not limited, as the space does not limit it.
///
/// Args:
///     knots (std::span<const T>): The hodograph's knot vector.
///     degree (int): The hodograph's degree, `>= 0`.
///     ctrl (NdArray<T>): Its control points, extents `(knots.size() - degree - 1, cols)`.
///     tol (double): The tolerance the result space is built at.
///
/// Returns:
///     KnotsAndCtrl<T>: The knots and control points, unchanged where no class exceeds
///     `degree + 1`.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed).
template <StorageFloat T>
[[nodiscard]] KnotsAndCtrl<T> drop_excess_copies(std::span<const T> knots, int degree,
                                                 NdArray<T> ctrl, double tol) {
  const KnotClasses<T> classes = classify_knots<T>(knots, degree, tol).classes;
  const ExcessCopies drop = excess_copies(classes.multiplicities, degree, knots.size());
  if (!drop.any) {
    return {std::vector<T>(knots.begin(), knots.end()), std::move(ctrl)};
  }
  return {kept_knots<T>(knots, drop.keep_knot),
          kept_rows<T>(mdview<const T, 2>(ctrl.data(), ctrl.shape()[0], ctrl.shape()[1]),
                       drop.keep_row)};
}

}  // namespace detail

/// Compute the partial derivative of a non-rational B-spline.
///
/// Handles open and periodic directions. For a periodic one, the control points are first expanded
/// to the full representation (`full[i] = stored[i mod n_stored]`), the derivative formula is
/// applied, and the result is trimmed back to the periodic count. The other directions are
/// unchanged.
///
/// The knot vector of `direction` loses its first and last knots, and then, where a knot repeated
/// `p + 1` times leaves more copies than degree `p - 1` allows, the extra copies with their
/// identically zero functions (`detail::drop_excess_copies`).
///
/// Args:
///     b (const Bspline<T>&): A non-rational B-spline.
///     direction (long long): The parametric direction, in `[0, dim)`, of degree at least 1.
///
/// Returns:
///     Bspline<T>: The derivative: degree `p - 1` in `direction`, the other degrees unchanged.
///
/// Raises:
///     value_error: `direction` is out of range; the degree there is 0; `b` is rational; or the
///         direction is periodic, of degree 2 or more, with a seam of `degree` copies (a `C^0`
///         seam), whose derivative would be discontinuous there and has no periodic form.
template <StorageFloat T>
[[nodiscard]] Bspline<T> derivative_nonrational(const Bspline<T>& b, long long direction) {
  detail::check_derivative_request(b, direction, "derivative_nonrational");
  const auto dir = static_cast<std::size_t>(direction);
  detail::check_periodic_derivative_seam<T>(b.space().spaces()[dir], dir);
  return detail::map_directions<T>(
      b, [&](std::size_t d) { return d == dir; },
      [&](std::size_t /*d*/, const BsplineSpace1D<T>& space,
          mdview<const T, 2> flat) -> std::pair<BsplineSpace1D<T>, NdArray<T>> {
        const std::span<const T> knots = space.knots();
        const int p = space.degree();
        const bool periodic = space.periodic();
        const std::span<const T> new_knots = knots.subspan(1, knots.size() - 2);
        const int new_degree = p - 1;

        NdArray<T> deriv = detail::empty_net<T>();
        if (periodic) {
          // Expand the stored control points to the full representation.
          const std::size_t n_stored = flat.extent(0);
          const std::size_t cols = flat.extent(1);
          const std::size_t n_full = knots.size() - static_cast<std::size_t>(p) - 1;
          NdArray<T> full({n_full, cols}, for_overwrite);
          for (std::size_t i = 0; i < n_full; ++i) {
            const T* src = flat.data_handle() + (i % n_stored) * cols;
            std::copy(src, src + cols, full.data() + i * cols);
          }
          deriv = derivative_ctrl_1d<T>(knots, p, full.template view<2>());
        } else {
          deriv = derivative_ctrl_1d<T>(knots, p, flat);
        }
        KnotsAndCtrl<T> kept = detail::drop_excess_copies<T>(
            new_knots, new_degree, std::move(deriv),
            periodic ? space.tolerance() : knot_tolerance<T>(new_knots));
        const std::vector<T>& kept_knots = kept.knots;
        deriv = std::move(kept.ctrl);
        if (periodic) {
          // Trim to the periodic control point count of the derivative's knot vector.
          const auto n_new = static_cast<std::size_t>(
              num_basis<T>(std::span<const T>(kept_knots), new_degree, true, space.tolerance()));
          const std::size_t cols = deriv.shape()[1];
          NdArray<T> trimmed({n_new, cols}, for_overwrite);
          std::copy(deriv.data(), deriv.data() + n_new * cols, trimmed.data());
          deriv = std::move(trimmed);
        }
        // A periodic derivative keeps the input's tolerance, at which its functions were counted
        // above: the derivative's vector, its ghost knots spread differently, has another.
        return {periodic ? BsplineSpace1D<T>::from_state(std::span<const T>(kept_knots), new_degree,
                                                         true, space.tolerance())
                         : BsplineSpace1D<T>(std::span<const T>(kept_knots), new_degree),
                std::move(deriv)};
      });
}

/// Compute the partial derivative of a non-rational B-spline, keeping its degree.
///
/// The derivative (degree `p - 1`) is degree-elevated by 1 to restore the degree `p`, working on
/// the arrays of the one direction (no intermediate B-spline). A periodic direction comes back in
/// open representation (degree elevation does not support periodic); every other direction keeps
/// the representation it had.
///
/// Degree elevation requires an open knot vector. Only `direction` is converted: opening every
/// direction would change the representation of the axes the operation never touches.
///
/// Args:
///     b (const Bspline<T>&): A non-rational B-spline.
///     direction (long long): The parametric direction, in `[0, dim)`, of degree at least 1.
///
/// Returns:
///     Bspline<T>: The derivative, of the degree of `b`.
///
/// Raises:
///     value_error: `direction` is out of range; the degree there is 0; `b` is rational; the
///         degree exceeds the degree limit of elevation (`elevation_max_degree`); or the
///         hodograph's own knot vector, `knots[1:-1]` at degree `p - 1`, is not clamped or repeats
///         a knot more than `p` times, since re-elevating it needs a clamped vector and cannot
///         raise such a run above its new degree. A direction clamped at both ends yields a clamped
///         hodograph, and so does **any** direction of degree 1, whose hodograph is degree 0 and
///         has no end runs to lack; every other unclamped direction is refused. Clamped is not
///         enough, though: an interior knot of multiplicity `p + 1` (a `C^-1` knot) becomes a run
///         of `p + 1` in a hodograph of degree `p - 1`, one more than a knot may repeat, and the
///         direction is refused, degree 1 included. A periodic direction is first opened, and
///         is refused as `to_open_1d` refuses it (a knot distinct from the seam within `tol` of
///         it).
template <StorageFloat T>
[[nodiscard]] Bspline<T> derivative_keep_degree_nonrational(const Bspline<T>& b,
                                                            long long direction) {
  detail::check_derivative_request(b, direction, "derivative_keep_degree_nonrational");
  const auto dir = static_cast<std::size_t>(direction);
  // The degree limit of elevation (`elevation_max_degree`, a policy limit), applied to the
  // re-elevation from `p - 1` back to `p`. This is the only degree-elevating path a caller can
  // reach without asking for elevation: every derivative of a *rational* B-spline routes here,
  // `keep_degree` or not.
  const int p0 = b.space().spaces()[dir].degree();
  detail::check_elevation_degree_limit(
      p0, "Degree-preserving derivative of a degree-" + std::to_string(p0) + " B-spline");
  return detail::map_directions<T>(
      b, [&](std::size_t d) { return d == dir; },
      [&](std::size_t d, const BsplineSpace1D<T>& space,
          mdview<const T, 2> flat) -> std::pair<BsplineSpace1D<T>, NdArray<T>> {
        const int p = space.degree();
        KnotsAndCtrl<T> open{std::vector<T>(space.knots().begin(), space.knots().end()),
                             detail::empty_net<T>()};
        mdview<const T, 2> pts = flat;
        if (space.periodic()) {
          open = to_open_1d<T>(space.knots(), p, flat, true, space.tolerance());
          pts = open.ctrl.template view<2>();
        }
        const std::span<const T> knots =
            space.periodic() ? std::span<const T>(open.knots) : space.knots();
        // Derivative (degree p to p - 1) and degree elevation (p - 1 to p), on arrays.
        const NdArray<T> deriv = derivative_ctrl_1d<T>(knots, p, pts);
        const std::span<const T> deriv_knots = knots.subspan(1, knots.size() - 2);
        // The elevation's precondition, checked on the vector that actually reaches it rather than
        // on the space: an original clamped at both ends implies `knots[1:-1]` is too, and the
        // converse does not hold, so testing the original would refuse a direction this path serves
        // correctly. `p == 1` is that case and it is not a loophole: the hodograph is degree 0,
        // whose domain is its whole knot vector, so elevation asks nothing of its ends and
        // re-elevating it is right whatever the original's ends were. The difference quotient
        // above assumes nothing about the ends either, which is why the plain derivative stays
        // available on an unclamped non-rational direction.
        check_clamped_knots<T>(deriv_knots, p - 1,
                               "Degree-preserving derivative in direction " + std::to_string(d) +
                                   " (its degree-" + std::to_string(p - 1) + " hodograph)");
        KnotsAndCtrl<T> elevated =
            detail::degree_elevate_kernel<T>(p - 1, deriv.template view<2>(), deriv_knots, 1);
        return {BsplineSpace1D<T>(std::span<const T>(elevated.knots), p), std::move(elevated.ctrl)};
      });
}

/// Compute the knots present in one knot vector but missing, or of lower multiplicity, in another.
///
/// For each unique knot of `unique_other`, how many more insertions `unique_self` needs to match
/// its multiplicity there.
///
/// Args:
///     unique_self (std::span<const T>): Unique knots of the first, increasing.
///     mults_self (std::span<const std::int64_t>): Their multiplicities.
///     unique_other (std::span<const T>): Unique knots of the other, increasing.
///     mults_other (std::span<const std::int64_t>): Their multiplicities.
///     tol (double): Absolute parametric tolerance for the coincidence tests.
///
/// Returns:
///     std::vector<T>: The knots to insert into the first, sorted, repeated as needed.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed).
template <StorageFloat T>
[[nodiscard]] std::vector<T> compute_missing_knots(std::span<const T> unique_self,
                                                   std::span<const std::int64_t> mults_self,
                                                   std::span<const T> unique_other,
                                                   std::span<const std::int64_t> mults_other,
                                                   double tol) {
  std::vector<T> out;
  std::size_t j = 0;
  for (std::size_t i = 0; i < unique_other.size(); ++i) {
    const auto xi = static_cast<double>(unique_other[i]);
    const std::int64_t m_other = mults_other[i];
    std::int64_t m_self = 0;
    // Find the matching knot in the first.
    while (j < unique_self.size() && static_cast<double>(unique_self[j]) < xi - tol) {
      ++j;
    }
    if (j < unique_self.size() && std::abs(static_cast<double>(unique_self[j]) - xi) <= tol) {
      m_self = mults_self[j];
    }
    if (m_other - m_self > 0) {
      out.insert(out.end(), static_cast<std::size_t>(m_other - m_self), unique_other[i]);
    }
  }
  return out;
}

/// Refine two B-splines to share a knot vector in one direction.
///
/// Computes the knots missing from each in `direction` (up to the larger of the two directions'
/// tolerances) and inserts them, so both have the same knots there. Each knot vector is grouped
/// into classes at its own space's tolerance, as its construction checks it, so a pair stored apart
/// within it (a space built without snapping) counts as one knot twice against the other's.
///
/// Args:
///     a (const Bspline<T>&): The first B-spline.
///     b (const Bspline<T>&): The second B-spline, with the same dimension as `a`.
///     direction (std::size_t): The parametric direction, in `[0, dim)`.
///
/// Returns:
///     std::pair<Bspline<T>, Bspline<T>>: Both refined (a value that needed no insertion is
///     returned as it is, sharing its representation).
///
/// Raises:
///     value_error: `a` and `b` differ in dimension, or `direction` is not below it (checked in
///         that order, before any space is read).
template <StorageFloat T>
[[nodiscard]] std::pair<Bspline<T>, Bspline<T>> refine_to_common_space_1d(const Bspline<T>& a,
                                                                          const Bspline<T>& b,
                                                                          std::size_t direction) {
  if (a.dim() != b.dim()) {
    throw value_error("Operands must have the same dimension. Got " + std::to_string(a.dim()) +
                      " and " + std::to_string(b.dim()) + ".");
  }
  if (direction >= a.dim()) {
    throw value_error("direction must be in [0, " + std::to_string(a.dim()) + "), got " +
                      std::to_string(direction) + ".");
  }
  const BsplineSpace1D<T> space_a = a.space().spaces()[direction];
  const BsplineSpace1D<T> space_b = b.space().spaces()[direction];
  const double tol = (std::max)(space_a.tolerance(), space_b.tolerance());

  const KnotClasses<T> classes_a = unique_knots_and_multiplicity<T>(
      space_a.knots(), space_a.degree(), space_a.tolerance(), true);
  const KnotClasses<T> classes_b = unique_knots_and_multiplicity<T>(
      space_b.knots(), space_b.degree(), space_b.tolerance(), true);
  const std::span<const T> unique_a(classes_a.knots);
  const std::span<const std::int64_t> mults_a(classes_a.multiplicities);
  const std::span<const T> unique_b(classes_b.knots);
  const std::span<const std::int64_t> mults_b(classes_b.multiplicities);

  // Knots to insert into `a` (present in `b` but missing or of lower multiplicity in `a`), and into
  // `b`, the other way.
  const std::vector<T> missing_a =
      compute_missing_knots<T>(unique_a, mults_a, unique_b, mults_b, tol);
  const std::vector<T> missing_b =
      compute_missing_knots<T>(unique_b, mults_b, unique_a, mults_a, tol);

  const auto refine = [&](const Bspline<T>& s, const std::vector<T>& missing) {
    if (missing.empty()) {
      return s;
    }
    std::vector<std::span<const T>> per_dim(s.dim());
    per_dim[direction] = missing;
    return insert_knots<T>(s, per_dim);
  };
  Bspline<T> ra = refine(a, missing_a);
  Bspline<T> rb = refine(b, missing_b);
  return {std::move(ra), std::move(rb)};
}

}  // namespace pantr::bspline
