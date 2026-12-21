/// @file derivative_rational.hpp
/// @brief The partial derivative of a rational B-spline, by the quotient rule over `multiply`.
///
/// For `f = A / w`, `f' = (A' w - A w') / w^2`. `A'` and `w'` are taken with the degree kept
/// (`derivative_keep_degree_nonrational`), so `A' w`, `A w'` and `w^2` all have degree `2p` in the
/// direction and the numerator needs no elevation of its own. The numerator and `w^2` are then
/// refined to a common knot vector in the direction (`refine_to_common_space_1d`).
///
/// A periodic direction is differentiated in open form and closed again: the seam multiplicity the
/// products need does not fit a periodic knot vector. Continuity is what is carried across the
/// seam, not multiplicity, because the degree changes: a seam of multiplicity `m` at degree `p` is
/// `C^(p - m)`; the numerator carries one differentiation (`C^(p - m - 1)`) and `w^2` none, so at
/// degree `2p` the common seam has multiplicity `2p - (p - m - 1) = p + m + 1`, at most `2p`
/// because a seam that is not `C^1` (`m >= p`) is refused first: the derivative is discontinuous
/// there.
#pragma once

#include "pantr/bspline/bspline.hpp"
#include "pantr/bspline/derivative.hpp"
#include "pantr/bspline/detail/refine_common.hpp"
#include "pantr/bspline/knot_insertion.hpp"
#include "pantr/bspline/knots.hpp"
#include "pantr/bspline/periodic.hpp"
#include "pantr/bspline/product.hpp"
#include "pantr/bspline/space.hpp"
#include "pantr/bspline/space_1d.hpp"
#include "pantr/config.hpp"
#include "pantr/core/errors.hpp"
#include "pantr/core/mdspan.hpp"
#include "pantr/core/ndarray.hpp"
#include "pantr/core/scalar.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace pantr::bspline {

namespace detail {

/// Repeat the single column of a scalar B-spline `cols` times.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed).
template <StorageFloat T>
[[nodiscard]] Bspline<T> tile_columns(const Bspline<T>& w, std::size_t cols) {
  const std::span<const T> src = w.control_points();
  std::vector<std::size_t> shape(w.shape().begin(), w.shape().end() - 1);
  shape.push_back(cols);
  NdArray<T> out(shape, for_overwrite);
  for (std::size_t i = 0; i < src.size(); ++i) {
    std::fill_n(out.data() + i * cols, cols, src[i]);
  }
  return Bspline<T>(w.space(), std::move(out), false);
}

/// Convert one non-periodic direction of a B-spline to open (clamped) form; itself if already open.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed): `direction` is in range and
///     not periodic.
template <StorageFloat T>
[[nodiscard]] Bspline<T> open_in_direction(const Bspline<T>& b, std::size_t direction) {
  if (b.space().spaces()[direction].has_open_knots()) {
    return b;
  }
  return map_directions<T>(
      b, [direction](std::size_t d) { return d == direction; },
      [](std::size_t /*d*/, const BsplineSpace1D<T>& space,
         mdview<const T, 2> flat) -> std::pair<BsplineSpace1D<T>, NdArray<T>> {
        KnotsAndCtrl<T> o =
            to_open_1d<T>(space.knots(), space.degree(), flat, false, space.tolerance());
        return {BsplineSpace1D<T>(std::span<const T>(o.knots), space.degree()), std::move(o.ctrl)};
      });
}

/// The quotient rule on a rational B-spline whose `direction` is not periodic.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed).
template <StorageFloat T>
[[nodiscard]] Bspline<T> derivative_rational_open(const Bspline<T>& b, long long direction) {
  const std::size_t rank = b.cp_size() - 1;
  const Bspline<T> a = select_columns<T>(b, 0, rank);
  const Bspline<T> w = select_columns<T>(b, rank, 1);
  const Bspline<T> a_prime = derivative_keep_degree_nonrational<T>(a, direction);
  const Bspline<T> w_prime = derivative_keep_degree_nonrational<T>(w, direction);

  const Bspline<T> num1 = multiply<T>(a_prime, tile_columns<T>(w, rank));
  const Bspline<T> num2 = multiply<T>(a, tile_columns<T>(w_prime, rank));
  // The two products have the same space: the operands' spaces agree pairwise.
  const std::span<const T> c1 = num1.control_points();
  const std::span<const T> c2 = num2.control_points();
  NdArray<T> diff(std::vector<std::size_t>(num1.shape().begin(), num1.shape().end()),
                  for_overwrite);
  for (std::size_t i = 0; i < c1.size(); ++i) {
    diff.data()[i] = c1[i] - c2[i];
  }
  const Bspline<T> numerator(num1.space(), std::move(diff), false);
  // `A'` and `w'` are re-elevated hodographs, clamped in `direction` whatever `b`'s ends are (a
  // degree-1 direction is accepted unclamped), so `multiply` makes both numerator products open
  // there. `w^2` has to be open there too, or the join below pairs control points over two
  // different bases.
  const Bspline<T> w_open = open_in_direction<T>(w, static_cast<std::size_t>(direction));
  const Bspline<T> denominator = multiply<T>(w_open, w_open);
  auto [n, d] =
      refine_to_common_space_1d<T>(numerator, denominator, static_cast<std::size_t>(direction));
  return join_columns<T>(n, d, true);
}

}  // namespace detail

/// Compute the partial derivative of a rational B-spline.
///
/// Args:
///     b (const Bspline<T>&): A rational B-spline.
///     direction (long long): The parametric direction, in `[0, dim)`, of degree at least 1.
///
/// Returns:
///     Bspline<T>: The rational derivative, of degree `2p` in `direction` (the other degrees
///     doubled as well, `multiply` adding the operands' degrees in every direction), periodic in
///     `direction` exactly when `b` is and open there otherwise (a degree-1 direction not clamped
///     at both ends included).
///
/// Raises:
///     value_error: `b` is not rational; the direction is out of range or has degree 0; the
///         direction is periodic with a `C^0` seam (seam multiplicity equal to the degree; a
///         periodic space holds no more, `check_periodic_seam`); or as
///         `derivative_keep_degree_nonrational` (a direction of degree 2 or more not clamped at
///         both ends, a `C^-1` interior knot); or the
///         direction is opened (periodic, or not clamped) and `to_open_1d` refuses it (a knot
///         distinct from an end within `tol` of it).
///     std::overflow_error: As `multiply`, whose binomial coefficients of the product degree
///         leave the `double` range past a product degree of 1029: a degree above 514 in any
///         direction, since the quotient rule multiplies operands of `b`'s degrees.
template <StorageFloat T>
[[nodiscard]] Bspline<T> derivative_rational(const Bspline<T>& b, long long direction) {
  if (!b.rational()) {
    throw value_error("derivative_rational is for rational B-splines.");
  }
  if (direction < 0 || direction >= static_cast<long long>(b.dim())) {
    throw value_error("direction must be in [0, " + std::to_string(b.dim()) + "), got " +
                      std::to_string(direction) + ".");
  }
  const auto dir = static_cast<std::size_t>(direction);
  const BsplineSpace<T> whole = b.space();
  const BsplineSpace1D<T>& s = whole.spaces()[dir];
  const int p = s.degree();
  if (p < 1) {
    throw value_error("Derivative of a degree-0 B-spline is not defined.");
  }
  if (!s.periodic()) {
    return detail::derivative_rational_open<T>(b, direction);
  }

  const double tol = s.tolerance();
  const std::int64_t m_bdy =
      unique_knots_and_multiplicity<T>(s.knots(), p, tol, true).multiplicities[0];
  // A periodic space of positive degree holds at most `p` copies of its seam
  // (`check_periodic_seam`, at the construction that classifies at this same tolerance), so the
  // comparison is met with equality only; `>=` is the rule's own statement, and the message names
  // it.
  if (m_bdy >= p) {
    throw value_error(
        "Cannot differentiate a periodic rational B-spline whose seam is not C^1 "
        "(seam multiplicity " +
        std::to_string(m_bdy) + " >= degree " + std::to_string(p) +
        "): its derivative is discontinuous at the seam and has no periodic representation.");
  }
  const Bspline<T> open = detail::map_directions<T>(
      b, [dir](std::size_t d) { return d == dir; },
      [&](std::size_t /*d*/, const BsplineSpace1D<T>& space,
          mdview<const T, 2> flat) -> std::pair<BsplineSpace1D<T>, NdArray<T>> {
        KnotsAndCtrl<T> o = to_open_1d<T>(space.knots(), p, flat, true, tol);
        return {BsplineSpace1D<T>(std::span<const T>(o.knots), p), std::move(o.ctrl)};
      });
  const Bspline<T> result = detail::derivative_rational_open<T>(open, direction);
  const long long m_bdy_new = static_cast<long long>(p) + m_bdy + 1;
  return detail::map_directions<T>(
      result, [dir](std::size_t d) { return d == dir; },
      [&](std::size_t /*d*/, const BsplineSpace1D<T>& space,
          mdview<const T, 2> flat) -> std::pair<BsplineSpace1D<T>, NdArray<T>> {
        // The stored knots of `b` are periodic only to rounding, so the end values of the result
        // differ by the derivative of that gap (`periodic_knot_allowance`, from the periodic
        // space `s` and the result's own degree and control points).
        const double allowance = periodic_knot_allowance<T>(
            s, std::span<const T>(flat.data_handle(), flat.extent(0) * flat.extent(1)),
            space.degree());
        KnotsAndCtrl<T> per = to_periodic_1d<T>(space.knots(), space.degree(), flat, m_bdy_new,
                                                space.tolerance(), std::nullopt, allowance);
        // Built at the tolerance its knots were classed at, as `to_periodic` builds: the periodic
        // vector's own, which its ghost knots can widen past it, merges knots kept apart here.
        return {BsplineSpace1D<T>::from_state(std::span<const T>(per.knots), space.degree(), true,
                                              space.tolerance()),
                std::move(per.ctrl)};
      });
}

}  // namespace pantr::bspline
