/// @file knots.hpp
/// @brief Knot vectors: the parametric tolerance, knot classes, domain tests and the checks.
///
/// Every `tol` here is an **absolute** parametric length, in the units of the knot vector.
/// `knot_tolerance` turns the dimensionless strict preset of `pantr/tolerance.hpp` into one by
/// multiplying by the knot vector's own magnitude; `BsplineSpace1D` derives it once at construction
/// and hands it to everything below.
#pragma once

#include "pantr/config.hpp"
#include "pantr/core/errors.hpp"
#include "pantr/core/format.hpp"
#include "pantr/core/scalar.hpp"
#include "pantr/tolerance.hpp"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace pantr::bspline {

/// Extra factor on the strict tier for deciding that two knots are the same knot.
///
/// Two knots a caller means to be equal, obtained by different routes (a uniform
/// `a + i * (b - a) / n` against a barycentric `(a * (n - i) + b * i) / n`, a refinement, a
/// split), are each four non-amplifying operations from the exact value, so each is within
/// `4u * scale = 2 eps scale` of it (`u = eps / 2`) and the two differ by at most
/// `4 eps scale`. Twice that, `8 eps scale`, covers what the count does not see: an FMA
/// contraction, another vector width, one further rounding upstream. The strict preset is
/// `4 eps`, so the factor is 2. An admitted margin over a derived bound, not a tight one.
inline constexpr double knot_merge_safety = 2.0;

/// The tolerance a `BsplineSpace1D` groups its stored knots into classes with: none, so two knots
/// are one knot only where they are equal.
///
/// A space reads its knots as stored for everything that turns them into values or pieces
/// (evaluation, slicing, its intervals, extraction, its open ends), and with its own tolerance for
/// the rest: snapping, the domain test, the refusals at construction and equal interval lengths.
/// A snapped space stores one value per tolerance class, so there both groupings coincide.
inline constexpr double stored_knots_class_tol = 0.0;

/// The name NumPy gives a storage type's dtype, as error messages spell it.
template <StorageFloat T>
[[nodiscard]] constexpr const char* dtype_name() noexcept {
  return std::same_as<T, float> ? "float32" : "float64";
}

/// Get the magnitude a parametric comparison on a knot vector is relative to.
///
/// The span alone is not enough: on a knot vector based at `1e6` a knot difference is formed from
/// two coordinates of that size, so it carries an absolute error of `eps * 1e6` however short the
/// span. The coordinate magnitudes are taken alongside it and the largest wins (no floor, which
/// would break scale covariance on a domain smaller than one unit).
///
/// Args:
///     knots (std::span<const T>): Non-decreasing knot vector, non-empty.
///
/// Returns:
///     double: `max(span, |knots[0]|, |knots[-1]|)` in double, taken left to right as Python's
///     `max` takes it; zero only for an identically zero vector.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed).
template <StorageFloat T>
[[nodiscard]] double knot_scale(std::span<const T> knots) {
  const auto lo = static_cast<double>(knots.front());
  const auto hi = static_cast<double>(knots.back());
  double result = hi - lo;
  for (const double v : {std::abs(lo), std::abs(hi)}) {
    if (v > result) {
      result = v;
    }
  }
  return result;
}

/// Get the absolute tolerance for comparing parametric coordinates of a knot vector:
/// `knot_merge_safety * get_strict<T>() * knot_scale(knots)`, i.e. `8 eps scale`.
///
/// Args:
///     knots (std::span<const T>): Non-decreasing knot vector, non-empty.
///
/// Returns:
///     double: Absolute parametric tolerance, in the units of `knots`.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed).
template <StorageFloat T>
[[nodiscard]] double knot_tolerance(std::span<const T> knots) {
  return knot_merge_safety * static_cast<double>(tolerance::get_strict<T>()) * knot_scale<T>(knots);
}

/// Distinct knots (each class's first knot) and their multiplicities.
///
/// Attributes:
///     knots (std::vector<T>): The representatives, increasing.
///     multiplicities (std::vector<std::int64_t>): How many knots each class holds.
template <StorageFloat T>
struct KnotClasses {
  std::vector<T> knots;
  std::vector<std::int64_t> multiplicities;
};

/// Every knot class of a knot vector, with the classes holding the first and the last domain knot.
///
/// Attributes:
///     classes (KnotClasses<T>): All the classes (multiplicities summing to the knot count).
///     lo_class (std::size_t): The class holding `knots[degree]`.
///     hi_class (std::size_t): The class holding `knots[size - degree - 1]`.
template <StorageFloat T>
struct KnotClassification {
  KnotClasses<T> classes;
  std::size_t lo_class = 0;
  std::size_t hi_class = 0;
};

/// Group a knot vector into classes (see `unique_knots_and_multiplicity`), all of them, in one
/// pass, recording which classes hold the domain's ends.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed).
template <StorageFloat T>
[[nodiscard]] KnotClassification<T> classify_knots(std::span<const T> knots, int degree,
                                                   double tol) {
  const std::size_t n = knots.size();
  const auto lo_index = static_cast<std::size_t>(degree);
  const std::size_t hi_index = n - lo_index - 1;
  KnotClassification<T> out;
  std::vector<T>& reps = out.classes.knots;
  std::vector<std::int64_t>& mult = out.classes.multiplicities;
  reps.reserve(n);
  mult.reserve(n);
  reps.push_back(knots[0]);
  mult.push_back(1);
  for (std::size_t i = 1; i < n; ++i) {
    // The step is formed in T and compared in double, as the Numba kernel did.
    if (static_cast<double>(static_cast<T>(knots[i] - knots[i - 1])) > tol) {
      reps.push_back(knots[i]);
      mult.push_back(0);
    }
    ++mult.back();
    if (i == lo_index) {
      out.lo_class = reps.size() - 1;
    }
    if (i == hi_index) {
      out.hi_class = reps.size() - 1;
    }
  }
  return out;
}

/// Group a knot vector into classes of knots that are the same knot.
///
/// A class ends where the step to the next knot exceeds `tol`, so one pass over the
/// non-decreasing vector suffices; each class is represented by its **first** knot, chosen rather
/// than averaged, so the representatives are knots the vector contains and the grouping is
/// idempotent. Grouping by gap rather than by a rounding grid makes the answer independent of an
/// origin; its cost is chaining (knots each within `tol` of the next collapse into one class),
/// accepted because a class-width cap would break idempotence.
///
/// Args:
///     knots (std::span<const T>): Non-decreasing knot vector, non-empty.
///     degree (int): Degree, which fixes the domain `[knots[degree], knots[size - degree - 1]]`.
///     tol (double): Absolute parametric tolerance.
///     in_domain (bool): Report only the classes from the one holding the first domain knot to the
///         one holding the last (whole classes, clamped copies outside the domain included).
///
/// Returns:
///     KnotClasses<T>: With `in_domain == false` the multiplicities sum to `knots.size()`.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed).
template <StorageFloat T>
[[nodiscard]] KnotClasses<T> unique_knots_and_multiplicity(std::span<const T> knots, int degree,
                                                           double tol, bool in_domain) {
  KnotClassification<T> all = classify_knots<T>(knots, degree, tol);
  if (!in_domain) {
    return std::move(all.classes);
  }
  const auto lo = static_cast<std::ptrdiff_t>(all.lo_class);
  const auto hi = static_cast<std::ptrdiff_t>(all.hi_class) + 1;
  KnotClasses<T> out;
  out.knots.assign(all.classes.knots.begin() + lo, all.classes.knots.begin() + hi);
  out.multiplicities.assign(all.classes.multiplicities.begin() + lo,
                            all.classes.multiplicities.begin() + hi);
  return out;
}

/// Count the knots among `knots[0..degree]` within `tol` of the first domain knot `knots[degree]`.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed).
template <StorageFloat T>
[[nodiscard]] int multiplicity_of_first_knot_in_domain(std::span<const T> knots, int degree,
                                                       double tol) {
  const T first = knots[static_cast<std::size_t>(degree)];
  int count = 0;
  for (int i = 0; i <= degree; ++i) {
    if (static_cast<double>(std::abs(static_cast<T>(knots[static_cast<std::size_t>(i)] - first))) <=
        tol) {
      ++count;
    }
  }
  return count;
}

/// The index of the last knot in the class of the first domain knot `knots[degree]`: the knot the
/// first in-domain interval starts at.
///
/// It is `degree` when `knots[degree + 1]` starts another class, and larger when the class holding
/// `knots[degree]` continues past it (a non-clamped vector with
/// `knots[degree] == knots[degree + 1]`). The first interval's functions are then
/// `index - degree .. index`, as `BsplineSpace1D::first_basis_per_interval` says. Classes are cut
/// as `classify_knots` cuts them.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed).
template <StorageFloat T>
[[nodiscard]] std::size_t last_index_of_first_domain_class(std::span<const T> knots, int degree,
                                                           double tol) {
  auto i = static_cast<std::size_t>(degree);
  while (i + 1 < knots.size() &&
         !(static_cast<double>(static_cast<T>(knots[i + 1] - knots[i])) > tol)) {
    ++i;
  }
  return i;
}

/// Number of basis functions: `size - degree - 1`, less `regularity + 1` for a periodic space,
/// where the regularity at the domain start is `degree` minus the first domain knot's multiplicity.
///
/// For a periodic space this is the number of knots from the first copy of the domain start to the
/// domain end, which is the period `S` in knots only where the domain ends on the first copy of
/// its end knot (`check_periodic_structure` refuses a vector that does not).
///
/// Note:
///     Inputs are assumed to be correct (no validation performed).
template <StorageFloat T>
[[nodiscard]] long long num_basis(std::span<const T> knots, int degree, bool periodic, double tol) {
  long long n = static_cast<long long>(knots.size()) - degree - 1;
  if (periodic) {
    const int regularity = degree - multiplicity_of_first_knot_in_domain<T>(knots, degree, tol);
    n -= regularity + 1;
  }
  return n;
}

/// Whether `pt` lies in `[knots[degree], knots[size - degree - 1]]` up to `tol` at each end.
///
/// The difference is formed first and only then compared with `tol` (shifting the bound instead,
/// `pt <= end + tol`, rounds the bound and widens the band to an ulp of `end` once `tol` is
/// smaller); near a boundary the subtraction is exact (Sterbenz). A NaN point is outside.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed).
template <StorageFloat K, StorageFloat P>
[[nodiscard]] bool is_in_domain(std::span<const K> knots, int degree, P pt, double tol) {
  using W = std::common_type_t<K, P>;
  const auto begin = static_cast<W>(knots[static_cast<std::size_t>(degree)]);
  const auto end = static_cast<W>(knots[knots.size() - static_cast<std::size_t>(degree) - 1]);
  const auto p = static_cast<W>(pt);
  const bool above = (begin < p) || (static_cast<double>(std::abs(begin - p)) <= tol);
  const bool below = (p < end) || (static_cast<double>(std::abs(p - end)) <= tol);
  return above && below;
}

/// Flag the cardinal intervals: neither bounding knot repeated, and the `2 * degree - 1` knot
/// spans of the window `u[k-degree+1] .. u[k+degree]` all of the interval's own length within
/// `tol`. At degree 0 the length condition is vacuous and only the multiplicity gate applies.
///
/// Args:
///     knots (std::span<const T>): Knot vector.
///     degree (int): Degree.
///     class_tol (double): Absolute parametric tolerance the knots are grouped into classes with
///         (the intervals and the repeated knots are those of these classes).
///     tol (double): Absolute parametric tolerance two lengths are equal within.
///     out (std::span<bool>): One flag per in-domain interval.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed), `out`'s size included.
template <StorageFloat T>
void cardinal_intervals(std::span<const T> knots, int degree, double class_tol, double tol,
                        std::span<bool> out) {
  const KnotClasses<T> cls = unique_knots_and_multiplicity<T>(knots, degree, class_tol, true);
  const std::vector<std::int64_t>& mult = cls.multiplicities;
  std::fill(out.begin(), out.end(), false);
  if (std::all_of(mult.begin(), mult.end(), [](std::int64_t m) { return m > 1; })) {
    return;
  }
  const std::size_t num_intervals = mult.size() - 1;
  std::size_t knot_id = last_index_of_first_domain_class<T>(knots, degree, class_tol);
  for (std::size_t e = 0; e < num_intervals; ++e) {
    if (mult[e] == 1 && mult[e + 1] == 1) {
      if (degree == 0) {
        out[e] = true;
      } else {
        const std::size_t first = knot_id - static_cast<std::size_t>(degree) + 1;
        const T ref = static_cast<T>(knots[knot_id + 1] - knots[knot_id]);
        bool equal = true;
        for (std::size_t i = first; i < knot_id + static_cast<std::size_t>(degree); ++i) {
          const T len = static_cast<T>(knots[i + 1] - knots[i]);
          if (!(static_cast<double>(std::abs(static_cast<T>(len - ref))) <= tol)) {
            equal = false;
            break;
          }
        }
        out[e] = equal;
      }
    }
    knot_id += static_cast<std::size_t>(mult[e + 1]);
  }
}

/// Flag the cardinal intervals, the knots grouped and the lengths compared with one tolerance
/// (see the overload taking both).
///
/// Note:
///     Inputs are assumed to be correct (no validation performed), `out`'s size included.
template <StorageFloat T>
void cardinal_intervals(std::span<const T> knots, int degree, double tol, std::span<bool> out) {
  cardinal_intervals<T>(knots, degree, tol, tol, out);
}

/// Refuse a knot vector that snapping collapsed onto a single point.
///
/// Only that cause: the knots were distinct and none was distinguishable at its own magnitude. A
/// vector supplied flat passes and is refused next by `check_space_has_an_interval`, which owns the
/// consequence both share. Reachable without any defect: a mesh of `n` intervals over a span `s`
/// at offset `x` survives only while `s / n > 8 eps max(s, |x|)`.
///
/// Args:
///     raw (std::span<const T>): The knot vector as supplied, non-decreasing.
///     snapped (std::span<const T>): The same vector after snapping.
///     tol (double): The tolerance snapping used.
///
/// Raises:
///     value_error: `raw` held more than one distinct knot and `snapped` holds one.
template <StorageFloat T>
void check_snapping_kept_an_interval(std::span<const T> raw, std::span<const T> snapped,
                                     double tol) {
  if (raw.front() == raw.back() || snapped.front() != snapped.back()) {
    return;
  }
  const double scale = knot_scale<T>(raw);
  const auto scale_t = static_cast<T>(scale);
  const double ulp =
      static_cast<double>(std::nextafter(scale_t, std::numeric_limits<T>::infinity()) - scale_t);
  double closest = std::numeric_limits<double>::infinity();
  for (std::size_t i = 1; i < raw.size(); ++i) {
    const double gap = static_cast<double>(raw[i]) - static_cast<double>(raw[i - 1]);
    if (gap > 0.0 && gap < closest) {
      closest = gap;
    }
  }
  const std::string name = dtype_name<T>();
  const std::string remedy =
      std::same_as<T, float>
          ? "Use float64, move the domain nearer the origin, or coarsen the mesh."
          : "Move the domain nearer the origin, or coarsen the mesh.";
  throw value_error(
      "knot snapping collapsed every knot onto " + py_repr(static_cast<double>(snapped.front())) +
      ": in " + name + " at |coordinate| ~ " + py_format(scale, 3, false) +
      " two knots are the same knot unless they differ by more than " + py_format(tol, 3, false) +
      " (" + py_format(tol / ulp, 0, true) + " ulp there), and the closest pair in [" +
      py_repr(static_cast<double>(raw.front())) + ", " + py_repr(static_cast<double>(raw.back())) +
      "] is " + py_format(closest, 3, false) + " apart. This mesh is finer than " + name +
      " resolves at that magnitude. " + remedy);
}

/// Refuse a knot vector whose domain is a single point (no interval, so no cell).
///
/// The predicate is the interval count, decided by the same knot grouping the space uses, which
/// also catches an interior knot of multiplicity high enough to swallow the domain. The grouping
/// chains, so the message reports what holds of every case it fires on: each consecutive step
/// across the domain is at most `tol`.
///
/// Raises:
///     value_error: `num_intervals == 0`.
template <StorageFloat T>
void check_space_has_an_interval(std::span<const T> knots, int degree, long long num_intervals,
                                 double tol) {
  if (num_intervals > 0) {
    return;
  }
  const std::size_t last = knots.size() - static_cast<std::size_t>(degree) - 1;
  const std::string d = std::to_string(degree);
  const std::string t = py_format(tol, 3, false);
  throw value_error(
      "knot vector spans no interval: at degree " + d + " the domain runs from knots[" + d +
      "] = " + py_repr(static_cast<double>(knots[static_cast<std::size_t>(degree)])) +
      " to knots[" + std::to_string(last) + "] = " + py_repr(static_cast<double>(knots[last])) +
      ", and every step between them is at most this vector's tolerance of " + t +
      ", so its in-domain knots are all one knot, the space has no cell, and nothing can be "
      "evaluated, tabulated or located on it. The domain needs two consecutive knots more than " +
      t + " apart.");
}

/// Refuse a knot class of more than `degree + 1` knots, wherever it lies: before, inside or after
/// the domain.
///
/// At the last knot such a class leaves a basis that does not sum to one at the right end;
/// anywhere else it adds an identically zero basis function, which counts in the basis and needs a
/// control point, and which most operations on the space refuse. Degree 0 is not limited: its
/// recurrence has no denominator, and the zero functions a repeat adds there are accepted.
///
/// Args:
///     classes (const KnotClasses<T>&): The vector's knot classes, all of them.
///     degree (int): The degree, `>= 0`.
///
/// Raises:
///     value_error: `degree > 0` and a class holds more than `degree + 1` knots; the message names
///         the class's first knot and its count.
template <StorageFloat T>
void check_no_class_exceeds_degree_plus_one(const KnotClasses<T>& classes, int degree) {
  if (degree == 0) {
    return;
  }
  for (std::size_t c = 0; c < classes.knots.size(); ++c) {
    const std::int64_t m = classes.multiplicities[c];
    if (m <= degree + 1LL) {
      continue;
    }
    const std::string knot = std::same_as<T, float>
                                 ? py_repr_f32(static_cast<float>(classes.knots[c]))
                                 : py_repr(static_cast<double>(classes.knots[c]));
    throw value_error("the knot " + knot + " repeats " + std::to_string(m) + " times at degree " +
                      std::to_string(degree) + ": a knot may repeat at most degree + 1 = " +
                      std::to_string(degree + 1) + " times.");
  }
}

/// Refuse a periodic knot vector that has no period, or whose domain does not end on the first
/// copy of its end knot.
///
/// The period in knots `S` is the number of knots in `[a, b)`, `a` and `b` the domain ends: the
/// multiplicities of the classes from the one holding `a` up to, not including, the one holding
/// `b`. A periodic vector satisfies `knots[i + S] = knots[i] + (b - a)` for every `i` with `i + S`
/// in the vector, ghost knots included, and its `num_basis` is `S` only where the domain end
/// `knots[size - degree - 1]` is the first copy of `b`, since `num_basis` counts the knots from the
/// first copy of `a` to the domain end. A later copy counts the copies before it as well, one basis
/// function too many per copy, and the wrapped spline jumps at the seam.
///
/// The shift is compared under `tol`, the tolerance that classes and snapping use (`8 eps scale`).
/// That vectors built by the library's routes pass is observed, not derived. A knot built by the
/// usual routes is within `2 eps scale` of its exact value (`knot_merge_safety`), so each of the
/// differences `knots[i + S] - knots[i]` and `b - a` is within `4 eps scale` of the exact length,
/// and the two differ by at most `8 eps scale`, which is all of `tol`; the comparison's own
/// rounding (the differences are formed in double: up to about `eps scale` for `double` knots,
/// far below the tolerance for `float` ones) comes on top, so the bound does not close. The check
/// spends the margin `knot_merge_safety` admits over its derived bound for a pair of knots, on a
/// combination of four. What backs it is observation: the layouts of `uniform_periodic_knots` over
/// the degrees, continuities, interval counts and domains of `TestUniformPeriodicLayouts`
/// (`tests/test_bspline_periodic_structure.py`) and of the widening cases of
/// `cpp/tests/test_multipatch.cpp` are all accepted. An exact comparison refuses those layouts,
/// whose knots carry that rounding.
///
/// Args:
///     knots (std::span<const T>): The knot vector as the space stores it, non-decreasing.
///     degree (int): The degree, `>= 0`.
///     classes (const KnotClasses<T>&): The vector's knot classes, all of them.
///     domain_classes (std::pair<std::size_t, std::size_t>): The indices of the classes of the
///         first and of the last domain knot, the first below the second (the domain has an
///         interval).
///     tol (double): The space's absolute parametric tolerance.
///
/// Raises:
///     value_error: `knots[i + S] - knots[i]` is not the domain length within `tol` for some `i`,
///         naming the first such pair; or the domain end is a later copy of its knot than the
///         first, naming the copy, the count the space would have and the knots to keep.
template <StorageFloat T>
void check_periodic_structure(std::span<const T> knots, int degree, const KnotClasses<T>& classes,
                              std::pair<std::size_t, std::size_t> domain_classes, double tol) {
  const auto spell = [](double x) {
    return std::same_as<T, float> ? py_repr_f32(static_cast<float>(x)) : py_repr(x);
  };
  std::size_t before = 0;
  for (std::size_t c = 0; c < domain_classes.first; ++c) {
    before += static_cast<std::size_t>(classes.multiplicities[c]);
  }
  std::size_t period = 0;
  for (std::size_t c = domain_classes.first; c < domain_classes.second; ++c) {
    period += static_cast<std::size_t>(classes.multiplicities[c]);
  }
  const std::size_t domain_end = knots.size() - static_cast<std::size_t>(degree) - 1;
  const double length = static_cast<double>(knots[domain_end]) -
                        static_cast<double>(knots[static_cast<std::size_t>(degree)]);
  for (std::size_t i = 0; i + period < knots.size(); ++i) {
    const double gap =
        static_cast<double>(knots[i + period]) - static_cast<double>(knots[i]) - length;
    if (std::abs(gap) <= tol) {
      continue;
    }
    throw value_error(
        "a periodic space needs knots[i + " + std::to_string(period) + "] = knots[i] + " +
        spell(length) + " (the period in knots and the domain length) up to the tolerance " +
        py_format(tol, 3, false) + ", but knots[" + std::to_string(i + period) +
        "] = " + spell(static_cast<double>(knots[i + period])) + " and knots[" + std::to_string(i) +
        "] + " + spell(length) + " = " + spell(static_cast<double>(knots[i]) + length) +
        " differ by " + py_format(std::abs(gap), 3, false) + ".");
  }
  const std::size_t first_copy = before + period;
  if (domain_end == first_copy) {
    return;
  }
  const std::size_t earlier = domain_end - first_copy;
  throw value_error(
      "the domain of a periodic space must end on the first copy of its end knot, which closes "
      "the period, but the domain end knots[" +
      std::to_string(domain_end) + "] = " + spell(static_cast<double>(knots[domain_end])) +
      " is copy " + std::to_string(earlier + 1) + " of it (the first is knots[" +
      std::to_string(first_copy) + "]), so the space would count " +
      std::to_string(period + earlier) + " basis functions for a period of " +
      std::to_string(period) + " knots. Keep only knots[0] to knots[" +
      std::to_string(first_copy + static_cast<std::size_t>(degree)) + "].");
}

}  // namespace pantr::bspline
