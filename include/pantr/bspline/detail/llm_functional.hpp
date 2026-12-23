/// @file llm_functional.hpp
/// @brief The local functionals of the Lee-Lyche-Mørken quasi-interpolant of one direction, the
/// bound on their rounding, and the refusal of a space that exceeds the accuracy.
///
/// The functional of `B_j` interpolates on a run of consecutive knot intervals of the function's
/// support, its box, and reads the coefficient of `B_j`. The splines on a box have
/// `K = degree + 1 + (knots strictly inside, with multiplicity)` coefficients, so `K` points give
/// a square system `B c = f`, and the weights `w` solve `B^T w = e_j`. For a spline `s` of the
/// space with coefficients `c`, `w . s(points) = c_j` exactly, whatever the box.
///
/// **Rounding.** Let `u` be the unit roundoff of `double`, `gamma_n = n u / (1 - n u)`, `L =
/// sum_k |w_k|` for the computed weights and `rho = sum_i |(w^T B)_i - delta_ij|` their defect,
/// computed too. With `C = max |c|`, to first order in `u`:
///   - Cox-de Boor returns each entry of `B`, all non-negative, to a relative `gamma_{6 p}`: one
///     step of the recurrence multiplies an earlier entry by a quotient of knot differences, six
///     roundings (the difference, the denominator's two, the quotient, the product, the sum);
///     forming the defect rounds `K + 1` times more. A row of `B` sums to 1, so the functional
///     returns `c_j` to within `(rho + gamma_{6 p + K + 2} L) C`, its reproduction defect
///     `rho'`.
///   - The samples are values of `s`, at most `C` in magnitude and taken as rounded once; the
///     contraction adds `K` roundings per direction.
/// Over the directions `d` of a tensor product, the coefficient is off by at most
/// `prod_d (1 + rho'_d) - 1 + gamma_{1 + sum_d K_d} prod_d L_d` times `C`
/// (`llm_reproduction_bound`). An underflow is not counted, nor is any error of the samples beyond
/// that one rounding: an error `e` in each sample adds up to `prod_d L_d e`.
///
/// **Why the box.** `L` is at least the coefficient of `B_j` in any spline bounded by 1 on the box.
/// On one interval that coefficient is an extrapolation, to knots up to `degree / 2` intervals
/// away. On uniform knots, for an even degree `p` and the interval in the middle of the support
/// (`[-1, 1]`, say, the knots at the odd integers), take the Chebyshev polynomial `T_p`: its
/// coefficient is the polar form at the `p` inner knots `+-1, +-3, ..., +-(p - 1)`, to which each
/// monomial of `T_p` contributes with the same sign, so it is at least the leading one's,
/// `2^{p - 1} (1 * 3 * ... * (p - 1))^2`. That grows faster than exponentially whatever the points
/// on the interval. Over more of the support `L` is far smaller (observed, not proved here).
///
/// Note:
///     Everything here assumes valid inputs (no validation performed), but for the positions
///     `llm_target` checks. For general use, call `QuasiInterpolation` instead.
#pragma once

#include "pantr/bspline/detail/basis_kernels.hpp"
#include "pantr/bspline/space_1d.hpp"
#include "pantr/config.hpp"
#include "pantr/core/errors.hpp"
#include "pantr/core/format.hpp"
#include "pantr/core/ndarray.hpp"
#include "pantr/core/scalar.hpp"
#include "pantr/linalg/dense.hpp"
#include "pantr/tolerance.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace pantr::bspline::detail {

/// The accuracy the quasi-interpolants state, relative to a spline's largest coefficient: a space
/// whose rounding bound exceeds it is refused.
///
/// A policy, not a derived value: the project's default tolerance in single precision, so that an
/// accepted `double` result is still one a `float` comparison takes as equal.
inline constexpr double llm_accuracy = static_cast<double>(tolerance::get_default<float>());

/// `gamma_n = n u / (1 - n u)`, the relative error of `n` accumulated roundings in `double`.
[[nodiscard]] inline double llm_gamma(double n) noexcept {
  constexpr double u = 0.5 * std::numeric_limits<double>::epsilon();
  return n * u / (1.0 - n * u);
}

/// One direction of a space, in `double`: what the functionals read.
///
/// A cell index past either end of a periodic direction stands for the image of a cell a whole
/// number of periods away.
///
/// Attributes:
///     knots (std::vector<double>): The stored knots.
///     degree (int): Degree.
///     num_basis (std::int64_t): Number of functions.
///     periodic (bool): Whether the direction is periodic.
///     breaks (std::vector<double>): The distinct knots of the domain.
///     first (std::vector<std::int64_t>): Per interval, the first function non-zero there.
struct LlmAxis {
  std::vector<double> knots;
  int degree;
  std::int64_t num_basis;
  bool periodic;
  std::vector<double> breaks;
  std::vector<std::int64_t> first;

  /// The number of intervals.
  [[nodiscard]] std::int64_t num_cells() const noexcept {
    return static_cast<std::int64_t>(first.size());
  }
  /// The interval of the domain that cell `c` is an image of.
  [[nodiscard]] std::size_t interval(std::int64_t c) const noexcept {
    const std::int64_t n = num_cells();
    return static_cast<std::size_t>(((c % n) + n) % n);
  }
  /// The number of periods between cell `c` and its interval.
  [[nodiscard]] std::int64_t turns(std::int64_t c) const noexcept {
    return (c - static_cast<std::int64_t>(interval(c))) / num_cells();
  }
  /// The first function of cell `c`, numbered on past `num_basis` (or below 0) across the seam.
  [[nodiscard]] std::int64_t first_of(std::int64_t c) const noexcept {
    return first[interval(c)] + turns(c) * num_basis;
  }
  /// The displacement of cell `c` from its interval.
  [[nodiscard]] double offset(std::int64_t c) const noexcept {
    return static_cast<double>(turns(c)) * (breaks.back() - breaks.front());
  }
};

/// Build an axis from a knot vector, reading its intervals from the stored knots exactly.
///
/// Args:
///     knots (std::vector<double>): Non-decreasing, at least `2 degree + 2` of them.
///     degree (int): Degree.
///     num_basis (std::int64_t): Number of functions.
///     periodic (bool): Whether the direction is periodic.
[[nodiscard]] inline LlmAxis llm_axis(std::vector<double> knots, int degree, std::int64_t num_basis,
                                      bool periodic) {
  LlmAxis out{std::move(knots), degree, num_basis, periodic, {}, {}};
  const auto p = static_cast<std::size_t>(degree);
  const std::size_t last = out.knots.size() - p - 1;
  for (std::size_t k = p; k < last; ++k) {
    if (out.knots[k] < out.knots[k + 1]) {
      out.breaks.push_back(out.knots[k]);
      out.first.push_back(static_cast<std::int64_t>(k - p));
    }
  }
  out.breaks.push_back(out.knots[last]);
  return out;
}

/// The axis of a 1D space, its knots widened to `double`.
template <StorageFloat T>
[[nodiscard]] LlmAxis llm_axis(const BsplineSpace1D<T>& space) {
  const std::span<const T> k = space.knots();
  return llm_axis(std::vector<double>(k.begin(), k.end()), space.degree(), space.num_basis(),
                  space.periodic());
}

/// The knots of the same breakpoints at a lower degree.
///
/// Each interior knot keeps its multiplicity up to `max(degree, 1)`; past each end of the domain
/// the `degree` knots nearest it stay. A periodic vector is rebuilt from one period, the seam's
/// multiplicity capped alike.
///
/// Args:
///     axis (const LlmAxis&): The axis.
///     degree (int): The degree, in `[0, axis.degree]`.
[[nodiscard]] inline std::vector<double> llm_lowered_knots(const LlmAxis& axis, int degree) {
  const double lo = axis.breaks.front();
  const double hi = axis.breaks.back();
  const std::int64_t cap = (std::max)(degree, 1);
  std::vector<double> inner;
  std::int64_t inside = 0;  // interior knots of the axis itself
  std::int64_t run = 0;
  for (std::size_t k = 1; k < axis.knots.size(); ++k) {
    const double t = axis.knots[k];
    if (!(lo < t && t < hi)) {
      continue;
    }
    run = axis.knots[k - 1] == t ? run + 1 : 1;
    ++inside;
    if (run <= cap) {
      inner.push_back(t);
    }
  }
  if (!axis.periodic) {
    const auto first = axis.knots.begin() + axis.degree;
    const auto last = axis.knots.end() - axis.degree - 1;
    std::vector<double> out(first - degree, first + 1);
    out.insert(out.end(), inner.begin(), inner.end());
    out.insert(out.end(), last, last + degree + 1);
    return out;
  }
  const std::int64_t seam = (std::min)(axis.num_basis - inside, cap);
  std::vector<double> period{lo};
  period.insert(period.end(), inner.begin(), inner.end());
  period.insert(period.end(), static_cast<std::size_t>(seam - 1), hi);
  const auto n = static_cast<std::int64_t>(period.size());
  std::vector<double> out;
  for (std::int64_t i = -degree; i <= n + degree; ++i) {
    const std::int64_t at = ((i % n) + n) % n;
    out.push_back(period[static_cast<std::size_t>(at)] +
                  static_cast<double>((i - at) / n) * (hi - lo));
  }
  return out;
}

/// The axis on the same breakpoints at a lower degree (`llm_lowered_knots`).
[[nodiscard]] inline LlmAxis llm_lowered_axis(const LlmAxis& axis, int degree) {
  std::vector<double> knots = llm_lowered_knots(axis, degree);
  const auto size = static_cast<std::int64_t>(knots.size());
  const std::int64_t n = axis.periodic ? size - 2 * degree - 1 : size - degree - 1;
  return llm_axis(std::move(knots), degree, n, axis.periodic);
}

/// Whether function `j` is non-zero on interval `cell` of the domain, and its number in the
/// interval's own block, `axis.first[cell] + position`, which a periodic block near the domain's
/// end counts on past `num_basis`.
///
/// Returns:
///     std::optional<std::int64_t>: The number; no value when `j` is not in the block.
[[nodiscard]] inline std::optional<std::int64_t> llm_find(const LlmAxis& axis, std::int64_t cell,
                                                          std::int64_t j) noexcept {
  std::int64_t position = j - axis.first_of(cell);
  if (axis.periodic) {
    position = ((position % axis.num_basis) + axis.num_basis) % axis.num_basis;
  }
  if (position < 0 || position > axis.degree) {
    return std::nullopt;
  }
  return axis.first_of(cell) + position;
}

/// As `llm_find`, for a function that must be in the block.
///
/// Raises:
///     index_error: `j` is not among the functions of the block.
[[nodiscard]] inline std::int64_t llm_target(const LlmAxis& axis, std::int64_t cell,
                                             std::int64_t j) {
  const std::optional<std::int64_t> target = llm_find(axis, cell, j);
  if (!target) {
    throw index_error("basis function " + std::to_string(j) +
                      " is not among the functions of the block starting at " +
                      std::to_string(axis.first_of(cell)) + ".");
  }
  return *target;
}

/// A run of consecutive cells, both ends included.
struct LlmBox {
  std::int64_t lo;
  std::int64_t hi;
  bool operator==(const LlmBox&) const = default;
};

/// The cells of the domain (their images too, in a periodic direction) on which function `target`
/// is non-zero, given that `cell` is one of them.
///
/// `first_of` increases strictly with the cell, by the multiplicity of the knot crossed, so at
/// most `degree + 1` cells qualify.
[[nodiscard]] inline LlmBox llm_support(const LlmAxis& axis, std::int64_t cell,
                                        std::int64_t target) noexcept {
  LlmBox box{cell, cell};
  while ((axis.periodic || box.lo > 0) && target - axis.first_of(box.lo - 1) <= axis.degree) {
    --box.lo;
  }
  while ((axis.periodic || box.hi + 1 < axis.num_cells()) && axis.first_of(box.hi + 1) <= target) {
    ++box.hi;
  }
  return box;
}

/// What a direction's functionals must meet for the tensor product to meet `llm_accuracy`.
///
/// Attributes:
///     norm (double): The largest `L`.
///     defect (double): The largest reproduction defect `rho'`.
struct LlmLimits {
  double norm;
  double defect;
};

/// The roundings of one sampled value and its contraction: 1, plus at most `2 p_d + 1` points per
/// direction (a support holds at most `p_d` knots strictly inside).
[[nodiscard]] inline double llm_contraction_count(std::span<const int> degrees) noexcept {
  double n = 1.0;
  for (const int p : degrees) {
    n += 2.0 * p + 1.0;
  }
  return n;
}

/// The bound on a coefficient's error, relative to the spline's largest coefficient (see the file
/// comment).
///
/// Args:
///     worst (std::span<const LlmLimits>): Per direction, the norm and the reproduction defect of
///         the functional, or the largest over the functions.
///     degrees (std::span<const int>): Per direction.
///
/// Returns:
///     double: The bound; infinite or NaN where a functional is.
[[nodiscard]] inline double llm_reproduction_bound(std::span<const LlmLimits> worst,
                                                   std::span<const int> degrees) noexcept {
  double norm = 1.0;
  double log_factor = 0.0;
  for (const LlmLimits& w : worst) {
    norm *= w.norm;
    log_factor += std::log1p(w.defect);
  }
  return std::expm1(log_factor) + llm_gamma(llm_contraction_count(degrees)) * norm;
}

/// Share `llm_accuracy` among the directions.
///
/// Functionals within these limits meet it: with `rho'_d <= a / (4 D)` the bound's first term is at
/// most `exp(a / 4) - 1 <= a / 2`, and the norms' limits multiply to `a / (2 gamma)`. Each
/// direction takes the power `(p_d + 1) / sum_e (p_e + 1)` of that product, since the logarithm of
/// a norm grows at least in proportion to the degree; the powers are a heuristic that only steers
/// which box is taken, and any that sum to 1 are valid. The limits depend on the degrees alone; a
/// space that they do not suffice for replaces them (`llm_tables`).
[[nodiscard]] inline std::vector<LlmLimits> llm_limits(std::span<const int> degrees) {
  double orders = 0.0;
  for (const int p : degrees) {
    orders += static_cast<double>(p) + 1.0;
  }
  const double product = llm_accuracy / (2.0 * llm_gamma(llm_contraction_count(degrees)));
  std::vector<LlmLimits> out;
  for (const int p : degrees) {
    out.push_back({std::pow(product, (static_cast<double>(p) + 1.0) / orders),
                   llm_accuracy / (4.0 * static_cast<double>(degrees.size()))});
  }
  return out;
}

/// The functional of one function of one direction.
///
/// Attributes:
///     points (std::vector<double>): Its sample points, in the domain.
///     weights (std::vector<double>): Their weights.
///     norm (double): `L`; infinite when the local system is singular.
///     defect (double): The reproduction defect `rho'`; infinite likewise.
struct LlmFunctional {
  std::vector<double> points;
  std::vector<double> weights;
  double norm;
  double defect;

  /// Whether the functional is within the limits. A NaN is not.
  [[nodiscard]] bool meets(const LlmLimits& limits) const noexcept {
    return norm <= limits.norm && defect <= limits.defect;
  }
};

/// Solve for the weights of function `target` on the cells of `box`.
///
/// Args:
///     axis (const LlmAxis&): The direction.
///     box (LlmBox): Cells of the support of `target`.
///     target (std::int64_t): The function, numbered as `llm_target` does.
///     points (std::vector<double>): `K` increasing points, on the box's own cells: a cell past the
///         seam counts at its displaced position.
///
/// Returns:
///     LlmFunctional: The functional, its points brought into the domain. A point that rounding
///     put on its cell's upper end goes to the nearest number inside, so that the sampled value
///     and the row of the system belong to the same polynomial piece.
[[nodiscard]] inline LlmFunctional llm_solve(const LlmAxis& axis, const LlmBox& box,
                                             std::int64_t target, std::vector<double> points) {
  const std::size_t count = points.size();
  const std::size_t order = static_cast<std::size_t>(axis.degree) + 1;
  const std::int64_t first = axis.first_of(box.lo);
  // The transposed system: its inverse's column `target` is `w`, and the computed inverse makes
  // the residual of `B^T w = e` small, not that of `w^T` against another right-hand side.
  NdArray<double> system({count, count});
  std::vector<double> row(order);
  std::vector<double> left(order);
  std::vector<double> right(order);
  std::int64_t cell = box.lo;
  for (std::size_t i = 0; i < count; ++i) {
    while (cell < box.hi && points[i] >= axis.breaks[axis.interval(cell) + 1] + axis.offset(cell)) {
      ++cell;
    }
    const std::size_t c = axis.interval(cell);
    const double inside = std::nextafter(axis.breaks[c + 1], axis.breaks[c]);
    points[i] = (std::clamp)(points[i] - axis.offset(cell), axis.breaks[c], inside);
    basis_funcs_point<double, double>(
        axis.knots.data(), axis.degree,
        static_cast<std::size_t>(axis.first[c]) + static_cast<std::size_t>(axis.degree), points[i],
        row.data(), left.data(), right.data());
    const auto at = static_cast<std::size_t>(axis.first_of(cell) - first);
    for (std::size_t r = 0; r < order; ++r) {
      system.data()[(at + r) * count + i] = row[r];
    }
  }
  constexpr double infinity = std::numeric_limits<double>::infinity();
  LlmFunctional out{std::move(points), std::vector<double>(count, 0.0), infinity, infinity};
  const std::optional<NdArray<double>> inverse = linalg::try_inverse<double>(system);
  if (!inverse) {
    return out;
  }
  const auto unit = static_cast<std::size_t>(target - first);
  double norm = 0.0;
  for (std::size_t i = 0; i < count; ++i) {
    out.weights[i] = inverse->data()[i * count + unit];
    norm += std::abs(out.weights[i]);
  }
  double defect = 0.0;
  for (std::size_t f = 0; f < count; ++f) {
    double sum = f == unit ? -1.0 : 0.0;
    for (std::size_t i = 0; i < count; ++i) {
      sum += out.weights[i] * system.data()[f * count + i];
    }
    defect += std::abs(sum);
  }
  if (std::isfinite(norm)) {
    out.norm = norm;
    out.defect = defect + llm_gamma(6.0 * axis.degree + static_cast<double>(count) + 2.0) * norm;
  }
  return out;
}

/// The `K` interpolation points of a box: a blend of two sets of averages of the knots.
///
/// Take the box's knots with both ends repeated `degree + 1` times, and let point `k` be the mean
/// of the `degree + 2` knots of its `k`-th B-spline. In exact arithmetic it lies strictly inside
/// that function's support, so the system is non-singular (Schoenberg and Whitney), and strictly
/// inside the box. The means are taken of the knots themselves and of their angles `t` in `x = lo +
/// (hi - lo) sin^2(t / 2)`, which gives the roots of the Chebyshev polynomial of the second kind
/// `U_{degree + 1}` where the box has no knot inside; both sets, and any blend, keep the property.
///
/// Args:
///     axis (const LlmAxis&): The direction.
///     box (LlmBox): The cells.
///     chebyshev (double): The share of the angles' means, in `[0, 1]`.
[[nodiscard]] inline std::vector<double> llm_box_points(const LlmAxis& axis, const LlmBox& box,
                                                        double chebyshev) {
  const std::size_t order = static_cast<std::size_t>(axis.degree) + 1;
  const double lo = axis.breaks[axis.interval(box.lo)] + axis.offset(box.lo);
  const double hi = axis.breaks[axis.interval(box.hi) + 1] + axis.offset(box.hi);
  const double length = hi - lo;
  std::vector<double> x(order, 0.0);  // the knots, as fractions of the box
  for (std::int64_t c = box.lo + 1; c <= box.hi; ++c) {
    const double t = (axis.breaks[axis.interval(c)] + axis.offset(c) - lo) / length;
    x.insert(x.end(), static_cast<std::size_t>(axis.first_of(c) - axis.first_of(c - 1)), t);
  }
  const std::size_t count = x.size();
  x.insert(x.end(), order, 1.0);
  std::vector<double> points(count);
  for (std::size_t k = 0; k < count; ++k) {
    double knots = 0.0;
    double angles = 0.0;
    for (std::size_t i = k; i <= k + order; ++i) {
      knots += x[i];
      angles += 2.0 * std::asin(std::sqrt((std::min)(x[i], 1.0)));
    }
    const auto terms = static_cast<double>(order + 1);
    const double half_sine = std::sin(0.5 * angles / terms);
    const double at = chebyshev * half_sine * half_sine + (1.0 - chebyshev) * (knots / terms);
    points[k] = lo + length * at;
  }
  return points;
}

/// The `order` equispaced interior points of `[lo, hi]`, `lo + (hi - lo) k / (order + 1)` for
/// `k = 1, ..., order`.
///
/// Interior placement keeps the points off the knots, where a local collocation block can become
/// singular. The product and the sum are separate statements, so that no fused multiply-add changes
/// the points.
///
/// Args:
///     lo (double): The interval's lower end.
///     hi (double): The interval's upper end.
///     out (std::span<double>): `order` entries, written in full.
inline void llm_interval_points(double lo, double hi, std::span<double> out) noexcept {
  const std::size_t order = out.size();
  for (std::size_t k = 0; k < order; ++k) {
    const double frac = static_cast<double>(k + 1) / static_cast<double>(order + 1);
    const double step = (hi - lo) * frac;
    out[k] = lo + step;
  }
}

/// The functional on `degree + 1` equispaced points of one cell, `[lo, hi]`.
[[nodiscard]] inline LlmFunctional llm_on_cell(const LlmAxis& axis, std::int64_t cell,
                                               std::int64_t target, double lo, double hi) {
  std::vector<double> points(static_cast<std::size_t>(axis.degree) + 1);
  llm_interval_points(lo, hi, points);
  return llm_solve(axis, {cell, cell}, target, std::move(points));
}

/// The functional on the smallest box around `cell`, of those tried, that meets the limits.
///
/// The box takes 0, 1, 2, 4, ... cells on each side of `cell`, as far as `range` goes, and in each
/// box three blends of `llm_box_points`: the angles' means serve a box of few cells, the knots'
/// means one of many. The doubling and the blends are heuristics; the bound decides.
///
/// Args:
///     axis (const LlmAxis&): The direction.
///     cell (std::int64_t): A cell of `range`.
///     target (std::int64_t): The function.
///     range (LlmBox): The cells allowed, all in the function's support.
///     limits (LlmLimits): The limits. A norm of 1, which every functional has at least, asks for
///         the smallest norm of all.
///
/// Returns:
///     LlmFunctional: The first within the limits; when none is, the one least above them.
[[nodiscard]] inline LlmFunctional llm_widened(const LlmAxis& axis, std::int64_t cell,
                                               std::int64_t target, const LlmBox& range,
                                               const LlmLimits& limits) {
  const auto excess = [&](const LlmFunctional& f) {
    return (std::max)(f.norm / limits.norm, f.defect / limits.defect);
  };
  std::optional<LlmFunctional> best;
  LlmBox box{cell, cell};
  for (std::int64_t radius = 0; !best || !(box == range);
       radius = (std::max)(2 * radius, std::int64_t{1})) {
    box = {(std::max)(range.lo, cell - radius), (std::min)(range.hi, cell + radius)};
    for (const double chebyshev : {1.0, 0.5, 0.0}) {
      LlmFunctional f = llm_solve(axis, box, target, llm_box_points(axis, box, chebyshev));
      if (f.meets(limits)) {
        return f;
      }
      if (!best || excess(f) < excess(*best)) {
        best = std::move(f);
      }
    }
  }
  return *std::move(best);
}

/// The highest degree a refused space is accepted at when each of its degrees is lowered to at most
/// that.
///
/// It goes down one degree at a time rather than by bisection: the bound need not grow with the
/// degree, since the functionals tried differ from one to the next.
///
/// Args:
///     degree (int): The refused degree, the largest of the space's.
///     accepts (Accepts&&): Called with a degree `q`, `0 < q < degree`; whether the lowered space
///         meets `llm_accuracy`.
///
/// Returns:
///     int: The degree; `accepts` refused every one between it and `degree`. 0, at which a
///     functional is one sample, needs no test.
template <class Accepts>
[[nodiscard]] int llm_degree_limit(int degree, Accepts&& accepts) {
  int q = degree - 1;
  while (q > 0 && !accepts(q)) {
    --q;
  }
  return (std::max)(q, 0);
}

/// The refusal of a space.
///
/// Args:
///     degrees (std::span<const int>): The space's degrees.
///     bound (double): Its rounding bound.
///     limit (int): The highest lower degree found accepted (`llm_degree_limit`). The message calls
///         it approximate: near the accuracy the verdict turns on the rounding of the knots and of
///         the build, so the caller's own knots at a degree next to it can be judged otherwise, and
///         a degree above the refused one can be accepted.
[[nodiscard]] inline value_error llm_refusal(std::span<const int> degrees, double bound,
                                             int limit) {
  std::string what = degrees.size() == 1 ? "degree " : "degrees (";
  for (std::size_t d = 0; d < degrees.size(); ++d) {
    what += (d == 0 ? "" : ", ") + std::to_string(degrees[d]);
  }
  what += degrees.size() == 1 ? "" : ")";
  return value_error("The quasi-interpolant cannot reproduce the splines of a space of " + what +
                     ": the rounding bound of a coefficient, " + py_repr(bound) +
                     " times the largest, exceeds its accuracy, " + py_repr(llm_accuracy) +
                     "; on these breakpoints that happens past degree " + std::to_string(limit) +
                     ", approximately: near that degree the verdict depends on rounding.");
}

}  // namespace pantr::bspline::detail
