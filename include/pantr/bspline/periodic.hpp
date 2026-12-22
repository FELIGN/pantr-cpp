/// @file periodic.hpp
/// @brief Conversion of an open (or non-periodic) B-spline to periodic form: an exact change of
/// basis, solved by a QR factorization.
///
/// The open form is clamped first. The Oslo matrix maps the periodic (ghost-extended, wrapped)
/// basis to the clamped one; the periodic control points are the least-squares solution of
/// `M x = c_open`, `M = oslo W`, with `W` the wrapping matrix, `W[i, i mod n_per] = 1`. `M` is the
/// identity but for one dense block of `2 g` rows and `g <= degree` columns
/// (`detail/periodic_projection.hpp`): the rows of the identity are copied, and the block is
/// solved by a Householder QR in `double`, whatever the storage type, and the result is cast back.
/// A residual check refuses an input that is not periodic to the requested regularity.
#pragma once

#include "pantr/bspline/bspline.hpp"
#include "pantr/bspline/detail/periodic_projection.hpp"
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

/// The continuity value that means "maximum regularity, `degree - 1`" in `to_periodic`.
inline constexpr long long convert_default_continuity = -1;

/// Refuse a target boundary multiplicity outside `[1, degree]`.
///
/// The precondition of `to_periodic_1d`, enforced rather than assumed because
/// `build_periodic_knot_vector` cannot survive its violation: with `m_bdy = 0` the per-period tile
/// it replicates has total multiplicity 0 at the seam, so its right-hand loop appends nothing and
/// increments its shift forever.
///
/// `to_periodic` computes `degree - continuity` with a validated continuity, and knot insertion
/// carries the multiplicity of an existing periodic space, which construction holds to
/// `[1, degree]` at positive degree. Three callers reach outside the range, all from or to degree
/// 0: knot insertion into a degree-0 space and degree reduction to degree 0 (the range is empty),
/// and degree elevation of a degree-0 space by `inc` (its target `1 + inc` is a discontinuous seam
/// at degree `inc`).
///
/// Args:
///     m_bdy (long long): Target boundary multiplicity of the periodic knot vector.
///     degree (int): Degree of the periodic space.
///
/// Raises:
///     value_error: `m_bdy` is outside `[1, degree]`; the message explains degree 0 only at
///         degree 0, and a multiplicity above a positive degree as a discontinuous seam.
inline void check_boundary_multiplicity(long long m_bdy, int degree) {
  if (1 <= m_bdy && m_bdy <= degree) {
    return;
  }
  std::string message =
      "A periodic knot vector needs a boundary multiplicity in [1, degree] = [1, " +
      std::to_string(degree) + "], got " + std::to_string(m_bdy) + ".";
  if (degree == 0) {
    message +=
        " At degree 0 that range is empty: with no ghost knots there is nothing to wrap, and the "
        "periodic form of a piecewise constant is its open form. Work in the open representation "
        "instead.";
  } else if (m_bdy > degree) {
    message +=
        " A boundary multiplicity above the degree makes the seam discontinuous (C^-1), which a "
        "periodic space cannot represent. Use the open form instead: a non-periodic space, as "
        "to_open_bspline returns.";
  }
  throw value_error(message);
}

/// Build a periodic knot vector from an open knot vector's breakpoints.
///
/// Constructs the in-domain part `[a^{m_bdy}, interior, b^{m_bdy}]` and extends it periodically
/// with ghost knots on each side. Ghost knots are computed by shifting individual breakpoint
/// values (`bp + k * period`) rather than whole arrays, to minimise floating-point drift, in the
/// storage type.
///
/// Both ghost loops terminate for the same reason, and only for that reason: the multiplicities of
/// the tile sum to at least `m_bdy`, which `check_boundary_multiplicity` has put at 1 or more. Each
/// pass then appends at least one entry (the right loop from `shift = 2` on, since its `shift == 1`
/// pass skips the seam entry), so `n_ghost` is reached in at most `n_ghost + 1` passes. At
/// `m_bdy = 0` with no interior breakpoint the tile is empty and both would spin forever: that is
/// why the caller checks rather than assumes.
///
/// When the tile holds fewer than `n_ghost` entries (a periodic space of fewer than `degree + 1`
/// intervals, which no space can have) the left loop takes several passes and keeps the last
/// `n_ghost` entries, which are then not in increasing order: the vector is returned as main
/// builds it, and the space built from it refuses it.
///
/// Args:
///     open_knots (std::span<const T>): Open knot vector.
///     degree (int): Degree.
///     interior_bp (std::span<const T>): Unique interior breakpoints (strictly between `a` and
///         `b`).
///     interior_mults (std::span<const std::int64_t>): Multiplicity of each interior breakpoint,
///         the same length as `interior_bp`.
///     m_bdy (long long): Target boundary multiplicity, in `[1, degree]`.
///
/// Returns:
///     std::vector<T>: The periodic knot vector with ghost knots.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed).
template <StorageFloat T>
[[nodiscard]] std::vector<T> build_periodic_knot_vector(
    std::span<const T> open_knots, int degree, std::span<const T> interior_bp,
    std::span<const std::int64_t> interior_mults, long long m_bdy) {
  const auto p = static_cast<std::size_t>(degree);
  const T a = open_knots[p];
  const T b = open_knots[open_knots.size() - p - 1];
  const T period = static_cast<T>(b - a);
  const auto n_ghost = static_cast<std::size_t>(static_cast<long long>(degree) + 1 - m_bdy);

  // The tile: [a, xi_1, ..., xi_{N-1}], each with its multiplicity.
  std::vector<T> bp_vals;
  std::vector<std::int64_t> bp_mults;
  bp_vals.push_back(a);
  bp_mults.push_back(m_bdy);
  bp_vals.insert(bp_vals.end(), interior_bp.begin(), interior_bp.end());
  bp_mults.insert(bp_mults.end(), interior_mults.begin(), interior_mults.end());

  // In-domain part: the tile, then b^{m_bdy}.
  std::vector<T> in_domain;
  for (std::size_t i = 0; i < bp_vals.size(); ++i) {
    in_domain.insert(in_domain.end(), static_cast<std::size_t>(bp_mults[i]), bp_vals[i]);
  }
  in_domain.insert(in_domain.end(), static_cast<std::size_t>(m_bdy), b);
  if (n_ghost == 0) {
    return in_domain;
  }

  // Right ghosts: the interior breakpoints shifted by one period, then the whole tile shifted by
  // two, and so on; the leading `a` of the first pass is the seam, already in the domain.
  std::vector<T> right;
  T shift = static_cast<T>(1);
  while (right.size() < n_ghost) {
    for (std::size_t i = 0; i < bp_vals.size() && right.size() < n_ghost; ++i) {
      if (shift == static_cast<T>(1) && bp_vals[i] == a) {
        continue;
      }
      for (std::int64_t k = 0; k < bp_mults[i]; ++k) {
        const T shifted = static_cast<T>(shift * period);
        right.push_back(static_cast<T>(bp_vals[i] + shifted));
        if (right.size() == n_ghost) {
          break;
        }
      }
    }
    shift += static_cast<T>(1);
  }

  // Left ghosts: the whole tile shifted by -1, -2, ..., keeping the last n_ghost entries.
  std::vector<T> left;
  shift = static_cast<T>(-1);
  while (left.size() < n_ghost) {
    for (std::size_t i = 0; i < bp_vals.size(); ++i) {
      for (std::int64_t k = 0; k < bp_mults[i]; ++k) {
        const T shifted = static_cast<T>(shift * period);
        left.push_back(static_cast<T>(bp_vals[i] + shifted));
      }
    }
    shift -= static_cast<T>(1);
  }

  std::vector<T> out;
  out.reserve(n_ghost + in_domain.size() + n_ghost);
  out.insert(out.end(), left.end() - static_cast<std::ptrdiff_t>(n_ghost), left.end());
  out.insert(out.end(), in_domain.begin(), in_domain.end());
  out.insert(out.end(), right.begin(), right.end());
  return out;
}

/// Get the magnitude the periodic admissibility tests are relative to: `max |c|` over every entry.
///
/// An inf-norm on purpose: both quantities graded below are inf-norms, so the scale has to be one
/// too. A row 2-norm would be right for the knot-removal kernel, which aggregates a Euclidean
/// distance over its stacked directions; here the array has been flattened to `(n, rank *
/// n_other)`, so a row 2-norm would sum over every other parametric direction and inflate the
/// budget by `sqrt(rank * n_other)`, which grows with the size of the net while the graded quantity
/// does not.
///
/// What it is relative to is the **whole net**, not the neighbourhood of the seam. A small feature
/// beside a large one is therefore graded against the large one, which is loose for the small
/// feature; the tighter statement would use the `2 (p + 1)` control points in the boundary
/// supports. That is a real limitation, stated rather than fixed, because narrowing it changes
/// which splines convert.
///
/// Computed on the array as given, so for a rational spline it is the scale of the *homogeneous*
/// control points, the space these tests measure in.
///
/// Args:
///     ctrl (std::span<const T>): Control points, any shape, flat.
///
/// Returns:
///     double: The magnitude: zero for an identically zero or empty net, NaN when any entry is NaN
///     (as `numpy.max` propagates it).
template <class T>
[[nodiscard]] double control_point_magnitude(std::span<const T> ctrl) {
  return detail::max_abs_propagating<T>(ctrl);
}

/// Get how far the two end control points may sit apart and still close the seam:
/// `get_conservative<T>() * control_point_magnitude(ctrl)`.
///
/// The magnitude is a control-point one because the quantity graded is a distance between two
/// control points. It is emphatically *not* the parametric knot tolerance the caller also holds:
/// that is an absolute parametric length and is not the factor to scale a physical coordinate or a
/// spline coefficient by. Grading a value-space deviation against it makes the verdict track the
/// knot vector's magnitude rather than the function's: the same endpoint mismatch, refused at unit
/// knot scale, would be accepted once the knot vector is scaled up far enough.
///
/// The conservative tier, the same as `closure_deviation_budget`, and the argument is consistency
/// rather than a count of operations. The two grade the *same* defect (a least-squares closure
/// splits a seam mismatch across the two boundary rows), so the seam deviation is of the same order
/// as the residual that follows it. A budget tighter than the one grading the same quantity
/// downstream can only produce refusals the downstream test would not have made, such as refusing
/// the derivative of a genuinely periodic NURBS of high degree over many elements as "not
/// periodic". The control points reach this test through a short chain on the plain conversion,
/// but not on the rational derivative's path: the quotient rule runs at degree `2p` through the
/// product and a refinement to a common space first. A budget for this site has to cover its
/// longest caller.
///
/// Args:
///     ctrl (std::span<const T>): Control points, flat.
///
/// Returns:
///     double: The budget, in the units of a control-point distance.
template <StorageFloat T>
[[nodiscard]] double seam_deviation_budget(std::span<const T> ctrl);

namespace detail {

/// Get `seam_deviation_budget` in units of `unit`, from the control-point magnitude `size`:
/// `get_conservative<T>() * (size / unit)`, the quotient first so that it does not underflow where
/// `unit` is of the net's own magnitude.
///
/// Args:
///     size (double): The control-point magnitude (`control_point_magnitude`).
///     unit (double): The unit of the result, a positive power of two.
///
/// Returns:
///     double: The budget, in units of `unit`.
template <StorageFloat T>
[[nodiscard]] double seam_budget_in(double size, double unit) {
  return static_cast<double>(tolerance::get_conservative<T>()) * (size / unit);
}

/// Get `closure_deviation_budget` in units of `unit`, from the larger magnitude `size` of the two
/// nets: `max(get_conservative<T>() * (size / unit), tol_deviation / unit)`.
///
/// Dividing `size` by `unit` before the product keeps a budget for a net near the smallest
/// subnormal from underflowing to zero where `unit` is of the net's own magnitude.
///
/// Args:
///     size (double): The larger of the two magnitudes, NaN propagating as Python's `max` does.
///     tol_deviation (std::optional<double>): The caller's budget in control-point units, if any.
///     unit (double): The unit of the result, a positive power of two.
///
/// Returns:
///     double: The budget, in units of `unit`.
template <StorageFloat T>
[[nodiscard]] double closure_budget_in(double size, std::optional<double> tol_deviation,
                                       double unit) {
  const double floor = static_cast<double>(tolerance::get_conservative<T>()) * (size / unit);
  if (!tol_deviation.has_value()) {
    return floor;
  }
  const double caller = *tol_deviation / unit;
  return (floor > caller) ? floor : caller;
}

/// The power of two each coordinate of a net is solved and graded in, and whether it is finite.
///
/// Attributes:
///     unit (std::vector<double>): Per coordinate, `2^e` with `e = ilogb` of its largest magnitude,
///         so that the coordinate divided by it is below 2 in magnitude, exactly; 1 for a
///         coordinate that is zero or holds a NaN or an infinity.
///     finite (std::vector<bool>): Per coordinate, whether every entry is finite.
struct CoordinateUnits {
  std::vector<double> unit;
  std::vector<bool> finite;
};

/// Compute the `CoordinateUnits` of a net.
///
/// Args:
///     net (mdview<const T, 2>): Control points, extents `(n, cols)`.
///
/// Returns:
///     CoordinateUnits: One unit and one flag per coordinate.
template <StorageFloat T>
[[nodiscard]] CoordinateUnits coordinate_units(mdview<const T, 2> net) {
  const std::size_t cols = net.extent(1);
  CoordinateUnits out{.unit = std::vector<double>(cols, 0.0),
                      .finite = std::vector<bool>(cols, true)};
  for (std::size_t i = 0; i < net.extent(0); ++i) {
    for (std::size_t j = 0; j < cols; ++j) {
      const double v = std::abs(static_cast<double>(net(i, j)));
      if (!std::isfinite(v)) {
        out.finite[j] = false;
      } else if (v > out.unit[j]) {
        out.unit[j] = v;
      }
    }
  }
  for (std::size_t j = 0; j < cols; ++j) {
    out.unit[j] =
        (out.finite[j] && out.unit[j] > 0.0) ? std::ldexp(1.0, std::ilogb(out.unit[j])) : 1.0;
  }
  return out;
}

}  // namespace detail

template <StorageFloat T>
[[nodiscard]] double seam_deviation_budget(std::span<const T> ctrl) {
  return detail::seam_budget_in<T>(control_point_magnitude<T>(ctrl), 1.0);
}

/// Get how far the open form may sit from the periodic subspace and still convert:
/// `get_conservative<T>() * max(magnitude(ctrl), magnitude(ctrl_per))`, raised to `tol_deviation`
/// when the caller supplies one.
///
/// **Why both vectors.** The graded quantity is the residual of a least-squares solve,
/// `max|M x - b|`. The computed `x` is the exact least-squares solution for a matrix and a
/// right-hand side whose columns are off by at most `gamma` times their own 2-norms, `gamma =
/// gamma~_{m n}` for a Householder QR of `m` rows and `n` columns and its triangular solve (Higham,
/// Accuracy and Stability of Numerical Algorithms, 2nd ed., Theorem 20.3; `gamma~_k = c k u / (1 -
/// c k u)`, `c` a small integer constant the theorem leaves open). Where `b = M y` for some
/// periodic `y`, that solution fits the perturbed problem no worse than `y` does, so
///
///     ||M x - b||_2 <= gamma (sum_j ||m_j||_2 (|x_j| + |y_j|) + 2 ||b||_2),
///
/// `m_j` the columns of `M`: free of `cond(M)`, which enters only through the distance of `x` to
/// `y`, small beside `|x|` while `cond(M) gamma` is small beside 1. But the bound is against the
/// periodic control points, not against `b` alone. Normalising by `b` alone would re-import the
/// conditioning through `||x|| / ||b||`. Taking the larger of the two removes conditioning from the
/// argument instead of budgeting for it.
///
/// **The shape constant.** `M` is the identity but for a dense block of `2 g` rows and `g <=
/// degree` columns (`detail/periodic_projection.hpp`), and the solve copies the rows of the
/// identity: the bound holds for the block by itself, with `m = 2 g` and `n = g` above, whatever
/// the number of control points. The block is entrywise non-negative with unit row sums, so `sum_j
/// ||m_j||_2 <= sum_ij M_ij = 2 g`, and the residual is at most `gamma~_{2 g^2} (4 g + 2 sqrt(2
/// g))` times that larger magnitude, `|y_j|` being `|x_j|` to first order. With `c` left open, this
/// does not show that the conservative tier's 4096 epsilons cover it: that is observed, not proved,
/// at the degrees the test of the residual against the number of control points samples, up to 61;
/// between them and above 61 it is not observed. Nor does it cover the rounding the open
/// control points carry before the solve: from the clamping of a vector that is not clamped, from
/// an elevation or an insertion chain, or from the rational derivative's quotient rule, whose
/// rounding follows the products `A' w` and `A w'` and not their difference, so the derivative of a
/// curve far from the origin can be refused.
///
/// Both budgets read `eps` from the control points' own storage type (the expression they replace
/// read it from `double` unconditionally, which for a `float` spline demanded of the data a
/// precision it does not carry).
///
/// A caller whose input is only approximately periodic *by design* passes its own budget, in the
/// same control-point units, which is why the `max` here is legitimate where the one it replaces
/// was not: both operands are control-point distances rather than one of each kind. For a rational
/// spline those units are **homogeneous**.
///
/// Args:
///     ctrl (std::span<const T>): Open-form control points, the right-hand side of the solve.
///     ctrl_per (std::span<const double>): Periodic control points, its solution.
///     tol_deviation (std::optional<double>): The caller's budget in control-point units, or no
///         value for the round-off floor alone.
///
/// Returns:
///     double: The budget, in the units of a control-point distance.
template <StorageFloat T>
[[nodiscard]] double closure_deviation_budget(std::span<const T> ctrl,
                                              std::span<const double> ctrl_per,
                                              std::optional<double> tol_deviation) {
  // Python's max(a, b): a unless b > a (so a NaN first operand stays).
  const double mag_a = control_point_magnitude<T>(ctrl);
  const double mag_b = control_point_magnitude<double>(ctrl_per);
  return detail::closure_budget_in<T>((mag_b > mag_a) ? mag_b : mag_a, tol_deviation, 1.0);
}

namespace detail {

/// The exact difference of two doubles: `value + error`, `value` the rounded difference.
///
/// Attributes:
///     value (double): `a - b`, rounded to nearest.
///     error (double): `(a - b) - value`, which a double holds.
struct ExactDifference {
  double value{};
  double error{};
};

/// Get the exact difference of two doubles, by Knuth's two-sum of `a` and `-b` (Shewchuk, Discrete
/// Comput. Geom. 18, 1997, Theorem 7, doi:10.1007/PL00009321).
///
/// Args:
///     a (double): The minuend.
///     b (double): The subtrahend.
///
/// Returns:
///     ExactDifference: The rounded difference and its rounding error.
///
/// Note:
///     No validation is performed. The theorem assumes rounding to nearest and no overflow. Under
///     gradual underflow a sum of doubles is exact in the subnormal range, so small operands need
///     no hypothesis. There is no product here, so contraction leaves it alone, but a compiler
///     allowed to reassociate would delete the error.
[[nodiscard]] inline ExactDifference exact_difference(double a, double b) {
  const double value = a - b;
  const double b_virtual = a - value;
  const double a_virtual = value + b_virtual;
  const double b_error = b_virtual - b;
  const double a_error = a - a_virtual;
  return {.value = value, .error = a_error + b_error};
}

/// Get an upper bound on `|a - b|`, `a` and `b` two exact differences, to within `1 - 4 u`, `u` the
/// unit roundoff: `|(a.value - b.value) + r| + eps |r|`, `r` the rounded `a.error - b.error`.
///
/// - Where the two values are within a factor two of each other their difference is exact
///   (Sterbenz's lemma), the rounding of `r`, at most `u |r|` to first order, is what `eps |r|`
///   covers, and the sums round relative to their results.
/// - Elsewhere the values differ by at least half the larger, so `|r|` is at most about `3 u` times
///   that difference, and every rounding is relative to `|a - b|`.
///
/// It is zero exactly where `a` and `b` are the same number. Equal numbers have equal values and
/// equal errors, so both terms vanish. Conversely, let the result be zero. The second term is zero
/// only where `|r| <= 2^-1023`, and a sum that small is exact, so `r` is the difference of the
/// errors. The first is zero only where the rounded difference of the values is `-r`, hence exact
/// for the same reason, and then `a - b = -r + r = 0`.
///
/// Args:
///     a (const ExactDifference&): A nonnegative difference, from `exact_difference`.
///     b (const ExactDifference&): Another.
///
/// Returns:
///     double: The bound.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed).
[[nodiscard]] inline double distance_bound(const ExactDifference& a, const ExactDifference& b) {
  const double r = a.error - b.error;
  return std::abs((a.value - b.value) + r) + std::numeric_limits<double>::epsilon() * std::abs(r);
}

}  // namespace detail

/// Get how far the two end values of a periodic spline may sit apart because its stored knots are
/// periodic only to rounding: `32 degree E M / h`, in control-point units.
///
/// A periodic space stores `knots[i + n] = knots[i] + L` (`n = num_basis`, `L` the domain length)
/// only to the space's tolerance, since a knot far from the origin carries the rounding of its
/// absolute coordinate, about one unit in the last place of the offset. The spline over such knots
/// has `f(a) != f(b)` however its control points are wrapped, and the conversion back to periodic
/// form (`to_periodic_1d`, after the refinement or the elevation of the open form) sees that as an
/// open seam: its end control points are `f(a)` and `f(b)`, and the budget of
/// `seam_deviation_budget`, a round-off floor in the control points alone, does not know the
/// knots. The deviation is inherent to the stored knots, not arithmetic of the conversion: the open
/// form's end control points equal the exact end values over the stored knots to round-off.
///
/// **Bound.** Let `E = max_i |knots[i + n] - knots[i] - L|`, `h` the smallest gap between distinct
/// knots (those further apart than the space's tolerance) and `M` the control-point magnitude. Take
/// the exactly periodic knots that agree with the stored ones around `a`; the value at `a` over
/// them is the stored one, and the value at `b` over them equals it. The stored knots around `b`
/// differ from the periodic ones by at most `E`, so each de Boor ratio
/// `(x - u_i) / (u_j - u_i)` (`x`, `u_i`, `u_j` all knots there) changes by at most `8 E / h`:
/// numerator and denominator each move by `2 E`, the ratio is at most 1, and the denominator is
/// at least `h - 2 E`, which is at least `h / 2` where `E <= h / 4`; where `E > h / 4` the bound
/// below exceeds `8 degree M` and holds trivially, a spline of control points of magnitude `M`
/// being at most `M` in modulus. One de Boor level is a convex combination, so a change `d` of its
/// ratio moves it by at most `d * 2 M`, and the `degree` levels add. `f(b)` moves by at most
/// `degree * 8 E / h * 2 M`. The reference could as well agree with the stored knots around `b`,
/// so `f(a)` is as likely to be the one that moves; the allowance takes twice that move, a margin
/// admitted as one, and is `32 degree E M / h`. It is a loose upper bound, not a fit, for a space
/// `to_open_1d` opens, which every caller here has done first, and while neither `32 degree E M`
/// nor its quotient by `h` leaves the range of normal `double`s: a value rounded to zero there
/// allows nothing, and an infinite one checks nothing.
/// The measurement belongs to the test that exercises it, which shows a seam open by `1e-6 M` still
/// refused beside it.
///
/// Intervals within the space's tolerance are left out of `h`. Over `double` knots no ratio above
/// that depends on the knots around the ends divides by one alone: its denominator spans a knot
/// interval of the domain next to the seam, and `to_open_1d` refuses a space where that interval
/// is within the tolerance. Over `float` knots `to_open_1d` subtracts in `float` and this function
/// in `double`, so an interval at the tolerance itself can be accepted there and left out here; no
/// such space was seen to break the bound, which is observed, not proved.
///
/// **The defect.** The stored knots can be off the period by less than the spacing of doubles near
/// `L`. A difference of rounded doubles can read such a defect as zero, while a narrow interval at
/// the seam still opens the spline by `E / h`. So `L` and each `knots[i + n] - knots[i]` are taken
/// with their rounding errors (`detail::exact_difference`), and `E` is the largest
/// `detail::distance_bound` of the two: at least `1 - 4 u` times the exact defect, `u` the unit
/// roundoff, and zero exactly where the knots are exactly periodic. The margin of two above covers
/// that factor and the few roundings of the expression. No length overflows, since a space refuses
/// knots whose domain length does; with knots near the largest `double` an intermediate of
/// `detail::exact_difference` can, and a defect that comes out NaN for it is passed over.
///
/// Norm and error: the sup norm of the control points, and the **forward** error of the spline's
/// value at the two ends, which for a conversion that moves the ends not at all (the first and
/// last rows of the reduction are unit vectors) is the gap of the two end control points.
///
/// **A result computed from the spline.** A caller whose open form is not the spline itself but
/// one computed from it, the derivative of a rational spline, passes that result's degree and
/// control points with the periodic space the spline had: `E` and `h` are the stored knots', `M`
/// and the degree the result's, so that `M` carries the factor `1 / h` of the differentiation. The
/// derivation above does not cover this use, because the result's net depends on the knots through
/// the quotient rule as well; there the expression is an admitted heuristic, checked against the
/// exact quotient rule over the stored knots by the test that exercises it, not a bound.
///
/// Args:
///     space (const BsplineSpace1D<T>&): A periodic space.
///     ctrl (std::span<const T>): The control points whose end values are compared, flat.
///     degree (int): The degree of the spline those control points define.
///
/// Returns:
///     double: The allowance, in control-point units; zero where the knots are exactly periodic.
///     Not negative; NaN where the control points hold NaN, as `control_point_magnitude`.
template <StorageFloat T>
[[nodiscard]] double periodic_knot_allowance(const BsplineSpace1D<T>& space,
                                             std::span<const T> ctrl, int degree) {
  const std::span<const T> knots = space.knots();
  const auto period = static_cast<std::size_t>(space.num_basis());
  const auto [lo, hi] = space.domain();
  const detail::ExactDifference length =
      detail::exact_difference(static_cast<double>(hi), static_cast<double>(lo));
  double defect = 0.0;
  for (std::size_t i = 0; i + period < knots.size(); ++i) {
    const detail::ExactDifference shift = detail::exact_difference(
        static_cast<double>(knots[i + period]), static_cast<double>(knots[i]));
    defect = (std::max)(defect, detail::distance_bound(shift, length));
  }
  const double tol = space.tolerance();
  double h_min = std::numeric_limits<double>::infinity();
  for (std::size_t i = 0; i + 1 < knots.size(); ++i) {
    const double gap = static_cast<double>(knots[i + 1]) - static_cast<double>(knots[i]);
    if (gap > tol) {
      h_min = (std::min)(h_min, gap);
    }
  }
  // A space has two distinct knots at least, so `h_min` is finite; infinity would give zero.
  return 32.0 * static_cast<double>(degree) * defect * control_point_magnitude<T>(ctrl) / h_min;
}

/// Get `periodic_knot_allowance` of a spline over `space` with the control points `ctrl`, of the
/// space's own degree.
///
/// Args:
///     space (const BsplineSpace1D<T>&): A periodic space.
///     ctrl (std::span<const T>): Its stored control points, flat.
///
/// Returns:
///     double: The allowance, as above.
template <StorageFloat T>
[[nodiscard]] double periodic_knot_allowance(const BsplineSpace1D<T>& space,
                                             std::span<const T> ctrl) {
  return periodic_knot_allowance<T>(space, ctrl, space.degree());
}

// Defined in `knot_insertion.hpp`, which includes this header; it is included at the end of this
// one, so that either order of inclusion declares these before `to_periodic_1d` and defines them
// before anything instantiates it.
template <StorageFloat T>
[[nodiscard]] KnotsAndCtrl<T> to_open_1d(std::span<const T> knots, int degree,
                                         mdview<const T, 2> ctrl, bool periodic, double tol);
namespace detail {
template <StorageFloat T>
void check_piece_end(std::span<const T> piece, T end, std::string_view what, double value,
                     double tol);
}  // namespace detail

namespace detail {

/// Whether a knot vector is clamped: its first and last `degree + 1` knots each equal, bitwise, as
/// `to_open_1d` counts the copies of a domain end.
///
/// Args:
///     knots (std::span<const T>): A sorted knot vector of at least `2 * degree + 2` knots.
///     degree (int): Degree, `>= 0`.
///
/// Returns:
///     bool: Whether `knots[0] == knots[degree]` and `knots[size - degree - 1] == knots[size - 1]`.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed).
template <StorageFloat T>
[[nodiscard]] bool is_clamped(std::span<const T> knots, int degree) {
  const auto p = static_cast<std::size_t>(degree);
  return knots.front() == knots[p] && knots[knots.size() - p - 1] == knots.back();
}

/// Refuse a clamped knot vector whose ends `to_periodic_1d` cannot close: an end with more than
/// `degree + 1` copies, or a distinct knot within `tol` of an end.
///
/// What `to_open_1d` refuses in an open vector that is not clamped, refused alike in one that is,
/// so that the verdict does not depend on which form the caller passes. Either would take a
/// function out of the periodic space: the class of an end under `tol` would hold more than
/// `degree + 1` knots, while the periodic vector repeats the seam at most `degree` times. Only a
/// direct call reaches either, since a space refuses both (`snap_knots = true` merges the second).
///
/// Args:
///     knots (std::span<const T>): A clamped knot vector (`is_clamped`).
///     degree (int): Degree, `>= 0`.
///     tol (double): Absolute parametric tolerance.
///
/// Raises:
///     value_error: An end has more than `degree + 1` copies, or a distinct knot within `tol` of
///     it.
template <StorageFloat T>
void check_clamped_ends(std::span<const T> knots, int degree, double tol) {
  const auto p = static_cast<std::size_t>(degree);
  for (const T end : {knots.front(), knots.back()}) {
    const auto [lo, hi] = std::equal_range(knots.begin(), knots.end(), end);
    const auto copies = static_cast<std::size_t>(hi - lo);
    if (copies > p + 1) {
      throw value_error("to_periodic: the domain end " + py_repr(static_cast<double>(end)) +
                        " has " + std::to_string(copies) +
                        " copies, more than degree + 1 = " + std::to_string(p + 1) + ".");
    }
    check_piece_end<T>(knots, end, "domain end", static_cast<double>(end), tol);
  }
}

/// Refuse an interior knot class of more than `degree + 1` knots, as a space refuses it.
///
/// Such a class adds a function of no support, whose column of the change of basis is zero, and
/// the periodic vector would hold it too, which no space does. The classes holding a domain end are
/// left to `check_clamped_ends` and `to_open_1d`, whose words name the end; outside the domain
/// fewer than `degree + 1` knots lie. Only a direct call reaches it, since a space refuses the
/// class.
///
/// Args:
///     knots (std::span<const T>): A sorted knot vector of at least `2 * degree + 2` knots.
///     degree (int): Degree, `>= 0`.
///     tol (double): Absolute parametric tolerance for the knot classes.
///
/// Raises:
///     value_error: An interior class holds more than `degree + 1` knots, in the words of
///         `check_no_class_exceeds_degree_plus_one`.
template <StorageFloat T>
void check_interior_classes(std::span<const T> knots, int degree, double tol) {
  const KnotClassification<T> all = classify_knots<T>(knots, degree, tol);
  if (all.hi_class <= all.lo_class + 1) {
    return;
  }
  const auto first = static_cast<std::ptrdiff_t>(all.lo_class + 1);
  const auto last = static_cast<std::ptrdiff_t>(all.hi_class);
  check_no_class_exceeds_degree_plus_one<T>(
      KnotClasses<T>{
          .knots =
              std::vector<T>(all.classes.knots.begin() + first, all.classes.knots.begin() + last),
          .multiplicities = std::vector<std::int64_t>(all.classes.multiplicities.begin() + first,
                                                      all.classes.multiplicities.begin() + last)},
      degree);
}

/// The periodic knot vector, ghost knots included, that closes an open knot vector.
///
/// The knots half of `to_periodic_1d`, which needs no control points: the open vector's interior
/// breakpoints with their multiplicities, the seam repeated `m_bdy` times and the ghost knots
/// copied across the seam (`build_periodic_knot_vector`).
///
/// Args:
///     open_knots (std::span<const T>): The open (clamped) knot vector.
///     degree (int): Degree, `>= 0`, with at least `2 * degree + 2` knots.
///     m_bdy (long long): Boundary multiplicity of the result, in `[1, degree]`.
///     tol (double): Absolute parametric tolerance for the knot classes.
///
/// Returns:
///     std::vector<T>: The periodic knot vector.
///
/// Raises:
///     value_error: A knot class holding a domain knot is wider than `tol` (a chain, each knot
///         within `tol` of the next, which no periodic knot vector holds as one knot without moving
///         a knot by more than `tol`).
///
/// Note:
///     The degree, the knot count, their order and `m_bdy` are assumed to be checked
///     (`check_knots_and_degree`, `check_boundary_multiplicity`), as `to_periodic_1d` checks them.
template <StorageFloat T>
[[nodiscard]] std::vector<T> periodic_knots_from_open(std::span<const T> open_knots, int degree,
                                                      long long m_bdy, double tol) {
  // One classification gives the interior breakpoints (each class's first knot) and their
  // multiplicities. A class holding a domain knot whose ends are more than `tol` apart (a chain,
  // each knot within `tol` of the next) has no breakpoint the periodic vector could repeat without
  // moving a knot by more than `tol`, so it is refused; the knots outside the domain are not
  // carried over.
  const KnotClassification<T> classes = classify_knots<T>(open_knots, degree, tol);
  std::size_t class_start = 0;
  for (std::size_t c = 0; c <= classes.hi_class; ++c) {
    const auto mult = static_cast<std::size_t>(classes.classes.multiplicities[c]);
    const T first = open_knots[class_start];
    const T last = open_knots[class_start + mult - 1];
    if (c >= classes.lo_class && static_cast<double>(static_cast<T>(last - first)) > tol) {
      throw value_error("The knots from " + py_repr_of<T>(first) + " to " + py_repr_of<T>(last) +
                        " are each within the tolerance " + py_repr(tol) +
                        " of the next but not of each other, so no periodic knot vector holds "
                        "them as one knot.");
    }
    class_start += mult;
  }
  // `hi_class == lo_class` only for a domain inside one class (no wider than `tol`, a wider class
  // being refused above), which a space refuses and only a direct call can pass; it then has no
  // interior breakpoint, as main had it.
  const std::size_t n_interior =
      classes.hi_class > classes.lo_class ? classes.hi_class - classes.lo_class - 1 : 0;
  const std::span<const T> interior_bp =
      std::span<const T>(classes.classes.knots).subspan(classes.lo_class + 1, n_interior);
  const std::span<const std::int64_t> interior_mults =
      std::span<const std::int64_t>(classes.classes.multiplicities)
          .subspan(classes.lo_class + 1, n_interior);
  return build_periodic_knot_vector<T>(open_knots, degree, interior_bp, interior_mults, m_bdy);
}

/// Build the periodic space an operation returns, at the tolerance its knots were grouped at.
///
/// Every operation returning a periodic direction groups, snaps or counts the result's knots at
/// some tolerance `tol` (the input space's, or, for a product, the open product's), and the result
/// is built here at that same `tol`, so its basis count and its refusals (a class of more than
/// `degree + 1` knots) read the classes the operation computed. A caller that needs the periodic
/// basis count reads it from the returned space. The constructor would read its tolerance off the
/// periodic knot vector instead (`knot_tolerance`, `8 eps` times the vector's scale), and the ghost
/// knots past the domain widen that scale: the tolerance it reads can exceed `tol` and merge knots
/// kept apart at `tol`, such as a breakpoint near the seam with the seam, so the space refuses a
/// class of more than `degree + 1` knots or counts a basis the control points do not match (#152,
/// #193, #194). The knots are stored as given, without the constructor's snapping, since the
/// control points were computed for them.
///
/// Args:
///     knots (std::span<const T>): The periodic knot vector, ghost knots included.
///     degree (int): Degree.
///     tol (double): The tolerance the knots were grouped at.
///
/// Returns:
///     BsplineSpace1D<T>: The periodic space at `tol`.
///
/// Raises:
///     value_error: As `BsplineSpace1D::from_state` refuses the knots at `tol`.
template <StorageFloat T>
[[nodiscard]] BsplineSpace1D<T> periodic_result_space(std::span<const T> knots, int degree,
                                                      double tol) {
  return BsplineSpace1D<T>::from_state(knots, degree, true, tol);
}

/// Count the knots among the last `degree + 1` of a knot vector within `tol` of the first of them,
/// `knots[size - degree - 1]`: the copies of the domain end, read as `num_basis` reads those of the
/// domain start.
///
/// Args:
///     knots (std::span<const T>): A knot vector of at least `degree + 1` knots.
///     degree (int): Degree, `>= 0`.
///     tol (double): Absolute parametric tolerance.
///
/// Returns:
///     std::size_t: The count, at least one.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed).
template <StorageFloat T>
[[nodiscard]] std::size_t copies_of_domain_end(std::span<const T> knots, int degree, double tol) {
  const T end = knots[knots.size() - static_cast<std::size_t>(degree) - 1];
  std::size_t count = 0;
  for (std::size_t i = knots.size() - static_cast<std::size_t>(degree) - 1; i < knots.size(); ++i) {
    if (static_cast<double>(std::abs(static_cast<T>(knots[i] - end))) <= tol) {
      ++count;
    }
  }
  return count;
}

/// The words of the refusal of a ghost knot that rounds into the class of a domain end.
///
/// Args:
///     end (std::string_view): Which end, `"start"` or `"end"`.
///     value (const std::string&): The end's value, as `py_repr_of` spells it.
///     tol (double): Absolute parametric tolerance.
///     copies (long long): The knots the end's class holds.
///     m_bdy (long long): The boundary multiplicity it should hold.
///
/// Returns:
///     std::string: The message, with the remedy.
[[nodiscard]] inline std::string ghost_in_end_class_message(std::string_view end,
                                                            const std::string& value, double tol,
                                                            long long copies, long long m_bdy) {
  return "to_periodic: a ghost knot of the periodic knot vector lies within the tolerance " +
         py_repr(tol) + " of the domain " + std::string(end) + " " + value +
         ", whose class then holds " + std::to_string(copies) +
         " knots where the boundary multiplicity is " + std::to_string(m_bdy) +
         "; no periodic space holds that vector. Moving the breakpoint next to the seam farther "
         "than the tolerance plus the rounding of the period away from it, or using double "
         "precision, avoids it.";
}

}  // namespace detail

/// Convert an open (clamped) 1D B-spline to periodic form.
///
/// Performs an exact change of basis from the open representation to a periodic one with boundary
/// multiplicity `m_bdy`. The Oslo matrix defines the linear map from the periodic (ghost-extended,
/// wrapped) basis to the open basis; inverting this map by QR recovers the periodic control points.
/// For `n` control points of `cols` coordinates it takes `O(n degree (degree + cols))` operations
/// and `O(n (degree + cols))` memory, counted from the loops: the Oslo rows `O(n degree^2)` and
/// `O(n degree)` memory; the copy, the residual and the result `O(n cols)` each, a row of the
/// identity holding one nonzero; the block's QR and its solve `O(degree^3 + degree^2 cols)`; and
/// the clamping of a vector that is not clamped, a banded knot insertion of at most `2 degree`
/// knots, `O(n degree (degree + cols))`.
///
/// Args:
///     open_knots (std::span<const T>): Open knot vector. One that is not clamped (without
///         `degree + 1` equal knots at an end) is clamped first (`to_open_1d`), which leaves its
///         spline on the domain unchanged; the result is that of the clamped form.
///     degree (int): Degree.
///     ctrl (mdview<const T, 2>): Control points, extents `(n_open, cols)`.
///     m_bdy (long long): Target boundary multiplicity of the periodic knot vector, in
///         `[1, degree]`.
///     tol (double): Absolute parametric tolerance, used only for knot comparisons; the two
///         admissibility tests measure control-point distances and take `tol_deviation` instead.
///     tol_deviation (std::optional<double>): How far the open form may sit from the periodic
///         subspace, in control-point units (homogeneous ones for a rational spline), or no value
///         for the round-off floor alone. Pass infinity from a caller whose input is only
///         approximately periodic by design. It raises the **closure** budget only: the C0 seam
///         test keeps its derived floor, because an approximate caller does not thereby move the
///         two end control points (the reduction operator's first and last rows are exact unit
///         vectors, so the boundary points arrive bit for bit unchanged). Defaults to no value.
///     knot_allowance (double): Added to both budgets, in control-point units, not negative:
///         `periodic_knot_allowance` of the periodic space the open form came from, for a caller
///         that refined or elevated a periodic spline whose stored knots are periodic only to
///         rounding. The open form of such a spline is not exactly periodic, by that much. Zero for
///         an open form given as such, which keeps its seam test as it was. Defaults to zero.
///
/// Returns:
///     KnotsAndCtrl<T>: The periodic knot vector (ghost knots included) and the periodic control
///     points, extents `(n_per, cols)`. A coordinate with a NaN or an infinity among its open
///     control points is NaN throughout; the other coordinates are not affected, but neither
///     admissibility test refuses any of them then. Each coordinate is solved and compared in units
///     of a power of two near its own largest magnitude, against budgets from the magnitude of the
///     whole net, so the solve and its tests do not overflow or underflow at any scale where the
///     periodic points are finite in `T`. An open form computed below the smallest normal number
///     carries an absolute rounding there, relative to it much more than the budget, which covers
///     none of the rounding the open form brings: it can be refused, its message's figures in
///     `T`'s units then underflowing.
///
/// Raises:
///     value_error: `degree < 0`, fewer than `2 * degree + 2` knots, or decreasing (or NaN)
///         knots, in the words of a space; `m_bdy` is outside `[1, degree]`; the control points
///         do not match the knots; a domain end has more than `degree + 1` copies, or a distinct
///         knot within `tol` of it (`to_open_1d`, `detail::check_clamped_ends`); an interior knot
///         class holds more than `degree + 1` knots (`detail::check_interior_classes`); the end
///         values differ by more than the seam budget; a knot class holding a domain knot is wider
///         than `tol` (a chain, each knot within `tol` of the next, which no periodic knot vector
///         holds as one knot without moving a knot by more than `tol`); the periodic knot vector
///         holds fewer than `degree + 1` functions, in the words of the space that would refuse it;
///         a ghost knot lies within `tol` of the domain start, or within `tol` of the domain end
///         where that class then holds more than `degree` knots, which no periodic space holds; a
///         coordinate of finite open control points has periodic ones beyond the largest finite
///         value of `T`; or the residual exceeds the closure budget, in main's words.
template <StorageFloat T>
[[nodiscard]] KnotsAndCtrl<T> to_periodic_1d(std::span<const T> open_knots, int degree,
                                             mdview<const T, 2> ctrl, long long m_bdy, double tol,
                                             std::optional<double> tol_deviation = std::nullopt,
                                             double knot_allowance = 0.0) {
  const int p = degree;
  const auto pu = static_cast<std::size_t>(p);

  // Before anything sized from the degree: with fewer than `2 * degree + 2` knots the domain ends
  // read below are out of order or out of range, and the Oslo matrix shapes derived from them are
  // those of no space. Before anything that counts copies: the end checks and the knot classes
  // read a sorted vector.
  detail::check_knots_and_degree<T>(open_knots, p);
  check_boundary_multiplicity(m_bdy, p);
  detail::check_net_matches("to_periodic", ctrl.extent(0), open_knots.size(), p);

  // Clamp first: the matrix below is that of a vector with `degree + 1` equal knots at each end,
  // and the seam test reads the end values off the end control points. Any other open vector
  // defines its spline on the domain all the same, and its clamped form is that spline exactly.
  std::optional<KnotsAndCtrl<T>> clamped_form;
  std::span<const T> knots = open_knots;
  mdview<const T, 2> net = ctrl;
  const bool clamped_input = detail::is_clamped<T>(open_knots, p);
  if (clamped_input) {
    detail::check_clamped_ends<T>(open_knots, p, tol);
  }
  detail::check_interior_classes<T>(open_knots, p, tol);
  if (!clamped_input) {
    clamped_form.emplace(to_open_1d<T>(open_knots, p, ctrl, false, tol));
    knots = clamped_form->knots;
    net = clamped_form->ctrl.template view<2>();
  }

  const std::size_t n_open = net.extent(0);
  const std::size_t cols = net.extent(1);
  const std::span<const T> ctrl_flat(net.data_handle(), n_open * cols);
  const auto a = static_cast<double>(knots[pu]);
  const auto b = static_cast<double>(knots[knots.size() - pu - 1]);

  // Each coordinate is solved and graded in units of a power of two near its largest magnitude,
  // which divides it exactly: the solve's sums cannot overflow where the data do not, and a budget
  // of a few thousand epsilons of a net near the smallest subnormal does not underflow to zero.
  const detail::CoordinateUnits units = detail::coordinate_units<T>(net);
  std::vector<double> scaled(n_open * cols);
  for (std::size_t i = 0; i < n_open; ++i) {
    for (std::size_t j = 0; j < cols; ++j) {
      scaled[i * cols + j] = static_cast<double>(net(i, j)) / units.unit[j];
    }
  }
  const mdview<const double, 2> rhs(scaled.data(), n_open, cols);

  // The C^0 test: the end control points are the end values, `P_0 = f(a)` and `P_{n-1} = f(b)`.
  // A NaN or an infinity makes the budget of every coordinate NaN or infinite, and none refuses.
  {
    const double magnitude = control_point_magnitude<T>(ctrl_flat);
    bool open_seam = false;
    double c0_dev = 0.0;
    for (std::size_t j = 0; j < cols; ++j) {
      const double unit = units.unit[j];
      const double dev = std::abs(rhs(0, j) - rhs(n_open - 1, j));
      open_seam =
          open_seam || dev > detail::seam_budget_in<T>(magnitude, unit) + knot_allowance / unit;
      c0_dev = (std::max)(c0_dev, dev * unit);
    }
    if (open_seam) {
      const double c0_tol = seam_deviation_budget<T>(ctrl_flat) + knot_allowance;
      throw value_error("Function values do not match at the domain endpoints (max deviation " +
                        py_format_exp(c0_dev, 2) + ", tolerance " + py_format_exp(c0_tol, 2) +
                        "). The B-spline is not periodic.");
    }
  }

  std::vector<T> t_per = detail::periodic_knots_from_open<T>(knots, p, m_bdy, tol);
  // A periodic vector of fewer than `degree + 1` functions is out of order or too short
  // (`build_periodic_knot_vector`), and its block would overlap the identity below. Refused as
  // the space built from the result refuses it, in its words. The count comes first, from the
  // length alone: `build_periodic_knot_vector` lays `degree + 1 - m_bdy` ghost knots at each end
  // around the tile and the `m_bdy` copies of the domain end, so the tile, `size - degree - 1`
  // less the ghosts, is the number of functions the vector is built for. A tile shorter than the
  // ghosts leaves the vector unsorted, which the order check would refuse in other words first.
  // The count `num_basis` reads under `tol` below is never smaller: the `m_bdy` copies of the
  // domain start are one class, and a ghost rounded into it only adds to it.
  const auto ghosts = static_cast<std::ptrdiff_t>(static_cast<long long>(p) + 1 - m_bdy);
  const std::size_t n_full = t_per.size() - pu - 1;
  if (n_full - static_cast<std::size_t>(ghosts) < pu + 1) {
    throw value_error("Not enough knots for the specified degree");
  }
  detail::check_knots_and_degree<T>(t_per, p);
  const auto n_per = static_cast<std::size_t>(num_basis<T>(t_per, p, true, tol));

  // The block is cut by `g = degree + 1 - m_bdy` ghost knots at each end (`periodic_rows` takes
  // `g` as the functions past `n_per`), while `n_per` counts the copies of the domain start under
  // `tol`. A ghost knot rounded into that class (the period `b - a` rounds) makes them disagree,
  // and the vector then defines no periodic space. One rounded into the class of the domain end
  // leaves the start's count intact; a space holds that vector unless the class then holds more
  // than `degree` knots (`check_periodic_seam`), and only then is it refused.
  if (n_full != n_per + static_cast<std::size_t>(ghosts)) {
    throw value_error(detail::ghost_in_end_class_message(
        "start", py_repr_of<T>(knots[pu]), tol,
        static_cast<long long>(p) + 1 - static_cast<long long>(n_full - n_per), m_bdy));
  }
  const std::size_t end_copies = detail::copies_of_domain_end<T>(t_per, p, tol);
  if (end_copies > static_cast<std::size_t>(p)) {
    throw value_error(
        detail::ghost_in_end_class_message("end", py_repr_of<T>(knots[knots.size() - pu - 1]), tol,
                                           static_cast<long long>(end_copies), m_bdy));
  }

  // The clamped form of the periodic vector: the knots of the open one, each class of them under
  // `tol` taken at its first knot, as the periodic vector takes it.
  std::vector<T> clamped(t_per);
  std::fill_n(clamped.begin(), ghosts, static_cast<T>(a));
  std::fill_n(clamped.end() - ghosts, ghosts, static_cast<T>(b));

  // M C_per = C_open, the identity but for a block of `2 g` rows, solved by a dense QR of the
  // block.
  const detail::PeriodicRows m = detail::periodic_rows<T>(p, t_per, clamped, n_per);
  std::vector<double> per_flat = detail::periodic_solve<double>(m, rhs);
  const std::vector<double> residuals = detail::periodic_residual<double>(m, per_flat, rhs);

  // A NaN or an infinity leaves its coordinate without a solution, and the check below does not
  // run then. The solve spreads it over part of the coordinate only, so the whole of it is set to
  // NaN. A finite coordinate whose periodic points pass the largest finite value of `T` has been
  // amplified past it by the change of basis (or its block was singular, a NaN): refused, since
  // NaN would read as the policy above. Compared before the cast, which is undefined out of range.
  const bool all_finite =
      std::find(units.finite.begin(), units.finite.end(), false) == units.finite.end();
  const auto largest = static_cast<double>((std::numeric_limits<T>::max)());
  NdArray<T> out({n_per, cols}, for_overwrite);
  for (std::size_t i = 0; i < per_flat.size(); ++i) {
    const std::size_t j = i % cols;
    per_flat[i] =
        units.finite[j] ? per_flat[i] * units.unit[j] : std::numeric_limits<double>::quiet_NaN();
    if (units.finite[j] && !(std::abs(per_flat[i]) <= largest)) {
      throw value_error(
          "The periodic control points of a coordinate whose open control points are finite are "
          "not: the change of basis amplifies them past the largest finite value. Scale the "
          "control points down.");
    }
    out.data()[i] = static_cast<T>(per_flat[i]);
  }

  // Residual check, per coordinate in its units.
  const double magnitude_open = control_point_magnitude<T>(ctrl_flat);
  const double magnitude_per = control_point_magnitude<double>(per_flat);
  const double size = (magnitude_per > magnitude_open) ? magnitude_per : magnitude_open;
  bool exceeds = false;
  double residual = 0.0;
  for (std::size_t j = 0; j < cols; ++j) {
    const double unit = units.unit[j];
    double worst = 0.0;
    for (std::size_t r = 0; r < n_open; ++r) {
      worst = (std::max)(worst, std::abs(residuals[r * cols + j]));
    }
    exceeds = exceeds || worst > detail::closure_budget_in<T>(size, tol_deviation, unit) +
                                     knot_allowance / unit;
    residual = (std::max)(residual, worst * unit);
  }
  if (all_finite && exceeds) {
    const double residual_tol =
        closure_deviation_budget<T>(ctrl_flat, per_flat, tol_deviation) + knot_allowance;
    throw value_error("Residual " + py_format_exp(residual, 2) + " exceeds tolerance " +
                      py_format_exp(residual_tol, 2) +
                      ". The B-spline does not have sufficient smoothness at the seam for the "
                      "requested periodic regularity.");
  }
  return KnotsAndCtrl<T>{std::move(t_per), std::move(out)};
}

/// Convert the non-periodic directions of a B-spline to periodic form.
///
/// For each direction that is not already periodic and not skipped, the exact change of basis from
/// the open (or non-open) representation to a periodic one with the requested continuity at the
/// seam (`to_periodic_1d`). Directions are converted in order.
///
/// This assumes the B-spline represents an inherently periodic function: values and derivatives
/// match at the domain boundaries up to the requested continuity. Gross violations raise (through
/// the residual check); small deviations may pass silently.
///
/// Args:
///     b (const Bspline<T>&): The B-spline.
///     continuity (std::span<const std::optional<long long>>): The target continuity at the seam
///         for each direction, `dim` entries: no value skips the direction, `-1`
///         (`convert_default_continuity`) means the maximum, `degree - 1`; otherwise it must be in
///         `[0, degree - 1]`.
///
/// Returns:
///     Bspline<T>: The B-spline with the requested directions made periodic.
///
/// Raises:
///     value_error: `continuity.size() != dim` ("continuity tuple length ... != dimension ...");
///         no direction would be converted; a continuity outside `[0, degree - 1]`; or the
///         conversion of a direction refuses (see `to_periodic_1d`).
template <StorageFloat T>
[[nodiscard]] Bspline<T> to_periodic(const Bspline<T>& b,
                                     std::span<const std::optional<long long>> continuity) {
  const std::size_t dim = b.dim();
  if (continuity.size() != dim) {
    throw value_error("continuity tuple length " + std::to_string(continuity.size()) +
                      " != dimension " + std::to_string(dim) + ".");
  }
  const BsplineSpace<T> whole = b.space();
  const std::vector<BsplineSpace1D<T>>& spaces = whole.spaces();
  const auto will_convert = [&](std::size_t d) {
    return !spaces[d].periodic() && continuity[d].has_value();
  };
  bool any = false;
  for (std::size_t d = 0; d < dim; ++d) {
    any = any || will_convert(d);
  }
  if (!any) {
    throw value_error(
        "No direction to convert: all directions are either already periodic or explicitly "
        "skipped.");
  }
  return detail::map_directions<T>(
      b, will_convert,
      [&](std::size_t d, const BsplineSpace1D<T>& space,
          mdview<const T, 2> flat) -> std::pair<BsplineSpace1D<T>, NdArray<T>> {
        const int p = space.degree();
        long long c = *continuity[d];
        if (c == convert_default_continuity) {
          c = static_cast<long long>(p) - 1;
        }
        if (!(0 <= c && c <= static_cast<long long>(p) - 1)) {
          throw value_error("continuity must be in [0, degree-1]=[0, " + std::to_string(p - 1) +
                            "] for direction " + std::to_string(d) + ", got " + std::to_string(c) +
                            ".");
        }
        const long long m_bdy = static_cast<long long>(p) - c;
        const double tol = space.tolerance();
        KnotsAndCtrl<T> r = to_periodic_1d<T>(space.knots(), p, flat, m_bdy, tol);
        // At the tolerance its knots were classed at (`periodic_result_space`).
        return {detail::periodic_result_space<T>(std::span<const T>(r.knots), p, tol),
                std::move(r.ctrl)};
      });
}

}  // namespace pantr::bspline

// The definitions of `to_open_1d` and `detail::check_piece_end` (see their declarations above).
#include "pantr/bspline/knot_insertion.hpp"  // IWYU pragma: keep
