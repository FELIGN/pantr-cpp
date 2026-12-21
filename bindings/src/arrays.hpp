// Arrays across the binding: handing a C++ result to NumPy without a copy, exposing a read-only
// view of a shared immutable representation, and releasing the GIL: around a call that reaches the
// pool, whenever it does (`ReleaseIfParallel`), and around one that does not, only when it is long
// enough for the release to pay (`ReleaseIfLong`).
#pragma once

#include "pantr/core/errors.hpp"
#include "pantr/core/ndarray.hpp"
#include "pantr/parallel/work_model.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace pantr::bindings {

namespace nb = nanobind;

/// A NumPy array of 64-bit integers, retyped as `numpy.int64` on its way to Python.
///
/// nanobind hands an array to NumPy through the buffer protocol, whose format for a 64-bit integer
/// is `'q'` (`long long`); NumPy reads that as `numpy.longlong`, which on Linux is a type distinct
/// from `numpy.int64` (`numpy.long`): the dtypes compare equal, but `dtype.type is numpy.int64`,
/// `isinstance(a[0], numpy.int64)` and `numpy.issubdtype(a.dtype, numpy.int64)` are false. This
/// type's caster (below) exports the array as nanobind does and returns `a.view(numpy.int64)`, a
/// view of the same memory with the same writability. Every int64 `NumpyArray` and `NumpyView` is
/// this type, so every binding gets the retyping without a call site of its own.
template <class T>
struct Int64Numpy : nb::ndarray<nb::numpy, T> {
  using nb::ndarray<nb::numpy, T>::ndarray;
};

/// Whether `T` (const or not) is a 64-bit signed integer.
template <class T>
inline constexpr bool is_int64_v = std::is_same_v<std::remove_const_t<T>, std::int64_t>;

/// A NumPy array of `T` with any rank (a fresh, writable, owned result).
template <class T>
using NumpyArray = std::conditional_t<is_int64_v<T>, Int64Numpy<T>, nb::ndarray<nb::numpy, T>>;

/// A read-only NumPy array of `T` with any rank (a view of an immutable C++ value).
template <class T>
using NumpyView =
    std::conditional_t<is_int64_v<T>, Int64Numpy<const T>, nb::ndarray<nb::numpy, const T>>;

/// Hand an `NdArray` to NumPy without copying: the array's buffer moves into a capsule that the
/// NumPy array owns.
///
/// Args:
///     a (NdArray<T>&&): The result; consumed.
///
/// Returns:
///     NumpyArray<T>: A writable C-contiguous array of the same shape.
template <class T>
NumpyArray<T> to_numpy(NdArray<T>&& a) {
  std::vector<std::size_t> shape(a.shape().begin(), a.shape().end());
  auto* buffer = new std::shared_ptr<T[]>(std::move(a).into_buffer());
  nb::capsule owner(buffer, [](void* p) noexcept { delete static_cast<std::shared_ptr<T[]>*>(p); });
  return NumpyArray<T>(buffer->get(), shape.size(), shape.data(), owner);
}

/// Hand a vector to NumPy without copying: the vector moves into a capsule that the NumPy array
/// owns.
///
/// Args:
///     v (std::vector<T>&&): The result; consumed.
///
/// Returns:
///     NumpyArray<T>: A writable one-dimensional array over the vector's elements.
template <class T>
NumpyArray<T> vector_to_numpy(std::vector<T>&& v) {
  if (v.empty()) {
    // An empty vector's data may be null, which NumPy would not take as an owned buffer.
    return to_numpy(NdArray<T>(std::vector<std::size_t>{std::size_t{0}}, for_overwrite));
  }
  auto* holder = new std::vector<T>(std::move(v));
  nb::capsule owner(holder, [](void* p) noexcept { delete static_cast<std::vector<T>*>(p); });
  const std::size_t shape[1] = {holder->size()};
  return NumpyArray<T>(holder->data(), 1, shape, owner);
}

/// Expose `n` elements of shape `shape` at `data`, read-only, owned by a copy of `keep` (the
/// shared representation the data lives in), so the view outlives every C++ handle on it.
///
/// Args:
///     data (const T*): The first element (row-major).
///     shape (std::span<const std::size_t>): The extents.
///     keep (std::shared_ptr<const R>): The owner of the data.
///
/// Returns:
///     NumpyView<T>: A read-only array.
template <class T, class R>
NumpyView<T> view_of(const T* data, std::span<const std::size_t> shape,
                     std::shared_ptr<const R> keep) {
  // An empty vector's data may be null, and NumPy answers a null buffer with a fresh writable
  // array where the view must be read-only; any valid address will do for zero elements.
  static const T unused{};
  if (data == nullptr) {
    data = &unused;
  }
  auto* holder = new std::shared_ptr<const R>(std::move(keep));
  nb::capsule owner(holder,
                    [](void* p) noexcept { delete static_cast<std::shared_ptr<const R>*>(p); });
  return NumpyView<T>(data, shape.size(), shape.data(), owner);
}

/// Narrow a degree from the binding's 64-bit integer to the C++ API's `int`.
///
/// A negative degree outside `int` becomes `INT_MIN`, which every C++ entry point refuses as
/// negative with its own message; a positive one is refused here. Saturating it instead would let
/// a tabulation succeed at the wrong degree.
///
/// Args:
///     degree (long long): The degree as given.
///
/// Returns:
///     int: `degree`, or `INT_MIN` for a negative degree outside `int`.
///
/// Raises:
///     capacity_error: `degree` exceeds `INT_MAX`.
inline int saturate_degree(long long degree) {
  constexpr long long lo = (std::numeric_limits<int>::min)();
  constexpr long long hi = (std::numeric_limits<int>::max)();
  if (degree > hi) {
    throw capacity_error("degree " + std::to_string(degree) +
                         " exceeds the largest supported degree " + std::to_string(hi));
  }
  return static_cast<int>(degree < lo ? lo : degree);
}

/// Narrow a list of degrees as `saturate_degree` does.
inline std::vector<int> saturate_degrees(const std::vector<long long>& degrees) {
  std::vector<int> out(degrees.size());
  for (std::size_t i = 0; i < degrees.size(); ++i) {
    out[i] = saturate_degree(degrees[i]);
  }
  return out;
}

/// Operations below which a call that does not reach the pool keeps the GIL (`ReleaseIfLong`). An
/// admitted heuristic, not a measurement.
///
/// Releasing the GIL while another Python thread is CPU-bound costs the caller about one switch
/// interval `S` (`sys.getswitchinterval()`, 5 ms by default) before it gets the GIL back: the
/// other thread keeps it until its interval expires. Holding it for a call of length `T` delays the
/// other threads by `T`, and CPython already lets any thread run for `S` before it must yield, so a
/// call shorter than `S` delays them no more than ordinary bytecode does. Releasing pays only when
/// `T` is about `S` or longer. At `work_model.hpp`'s convention of one operation per cycle, about
/// one per nanosecond, the default `S` is about 5 * 10^6 operations; 2^22 is that order, rounded
/// down because every call site's estimate is a lower bound on its work. It follows the default
/// `S` only: a program that changes `sys.setswitchinterval` moves the break-even, and this
/// constant does not follow it. It is not `parallel::parallel_min_ops`, which models a pool's
/// wake-and-join, a cost more than an order of magnitude smaller. Never tuned on a particular
/// machine.
inline constexpr double gil_release_min_ops = 4194304.0;

/// Release the GIL for the lifetime of the guard around a call that never reaches the pool, when
/// its work is at least `gil_release_min_ops` (and only then: see that constant). The estimate need
/// only bound the work from below: an underestimate keeps the GIL over a call that could have
/// released it, which is safe, since no pantr call touches a Python object while it computes, and
/// only costs the other Python threads a wait.
class ReleaseIfLong {
 public:
  /// Release when `total_ops`, the call's estimated operations, reaches `gil_release_min_ops`.
  explicit ReleaseIfLong(double total_ops) {
    if (total_ops >= gil_release_min_ops) {
      release_.emplace();
    }
  }

  /// Release when `n` items of `ops` operations each reach `gil_release_min_ops`.
  ReleaseIfLong(std::size_t n, double ops) : ReleaseIfLong(static_cast<double>(n) * ops) {}

 private:
  std::optional<nb::gil_scoped_release> release_;
};

/// Release the GIL for the lifetime of the guard when `release` holds: for a call site that decides
/// with `parallel::worth_parallel` (pool) or against `gil_release_min_ops` (no pool) itself.
class ReleaseGil {
 public:
  explicit ReleaseGil(bool release) {
    if (release) {
      guard_.emplace();
    }
  }

 private:
  std::optional<nb::gil_scoped_release> guard_;
};

/// Release the GIL for the lifetime of the guard when `n` items of `ops` work each will run on the
/// pool (`parallel::worth_parallel`), and only then. A call that reaches the pool releases from
/// `parallel_min_ops` rather than `gil_release_min_ops`: Python threads that each run pantr calls
/// then scale (the guide's pattern of a thread pool of pantr callers), at the price of a wait of
/// up to a switch interval for a mid-size call when another Python thread is CPU-bound.
class ReleaseIfParallel {
 public:
  ReleaseIfParallel(std::size_t n, double ops) {
    if (parallel::worth_parallel(n, parallel::WorkEstimate{ops})) {
      release_.emplace();
    }
  }

 private:
  std::optional<nb::gil_scoped_release> release_;
};

// Lower bounds on the work of rebuilding a B-spline along one direction, for the GIL decisions of
// the refinement, modification and CAD bindings (`ReleaseIfLong`). `B` is a `bspline::Bspline<T>`;
// the templates name no B-spline header, so that this file stays free of the library's types.

/// Work of inserting `inserted` knots into direction `d` of `b`, for the GIL decision only: the
/// refined direction has `shape[d] + inserted` rows, each a multiply-add of the old rows in its
/// Oslo band (`bspline::detail::combine_oslo_row`), for each of the `b.size() / shape[d]` values
/// the other extents and the coordinates hold. Row `i` takes the band of the old span `mu` that
/// holds its knot, the old rows `mu - degree` to `mu`, of which only those from 0 exist, so only a
/// row whose knot lies below the domain start (an unclamped start) misses any, `degree - mu` of
/// them. The rows of the `degree` old knots below the start miss at most `degree - j` for the
/// `j`-th, `degree (degree + 1) / 2` in all; a new knot below the start lies within the tolerance
/// of it, so above every old knot outside the start's class, of `s` knots, and its row misses at
/// most `s`, for at most `degree + 1 - s` such knots. Together at most `degree (degree + 1) / 2 +
/// (degree + 1)^2 / 4 <= degree (degree + 1)`, hence the `degree (degree + 1)` subtracted. A lower
/// bound for the first direction refined and for each later one, since insertion never shrinks an
/// extent; a periodic direction is refined through its open form, which is clamped and has at
/// least the stored rows.
template <class B>
double refinement_ops(const B& b, std::size_t d, double inserted) {
  const std::size_t n = b.shape()[d];
  const auto rest = static_cast<double>(b.size() / n);
  const auto p = static_cast<double>(b.space().spaces()[d].degree());
  return rest * ((static_cast<double>(n) + inserted) * (p + 1.0) - p * (p + 1.0));
}

/// The rows the elevation kernel writes to raise a clamped knot vector of degree `degree` by
/// `increment`, summed over the steps, from the multiplicities `interior` of its distinct values
/// strictly inside the domain, in order (each end run is `degree + 1` knots).
///
/// Step `k`, at degree `q = degree + k`, writes one row per new control point
/// (`bspline::detail::elevate_once`), copied or averaged: `L - q - 2` of them for the raised
/// vector `e` of `L = 2 (q + 2) + S + J (1 + k)` knots, `S` the sum of `interior` and `J` its
/// size. The sum over the `t = increment` steps is `t (degree + 2 + S + J) + (J + 1) t (t - 1) /
/// 2`, and it is also the number of positions the walk of `elevation_walk` visits.
inline double elevation_rows(const std::vector<std::size_t>& interior, std::size_t degree,
                             std::size_t increment) {
  double knots = 0.0;
  for (const std::size_t multiplicity : interior) {
    knots += static_cast<double>(multiplicity);
  }
  const auto runs = static_cast<double>(interior.size());
  const auto steps = static_cast<double>(increment);
  return steps * (static_cast<double>(degree) + 2.0 + knots + runs) +
         (runs + 1.0) * steps * (steps - 1.0) / 2.0;
}

/// The work of the elevation kernel's averaged control points that `elevation_walk` counts, each
/// field a count of the kernel's own (`bspline::detail::ElevationCounts`).
///
/// Attributes:
///     blends (double): The Boehm combinations (`bspline::detail::PieceWindow`) formed.
///     window_rows (double): The control points copied into windows, `q + 1` per window at the
///         step of degree `q`.
struct ElevationWalk {
  double blends{};
  double window_rows{};
};

/// The blends of the shared refinements of one new control point
/// (`bspline::detail::SharedRefinements`) that serve the left-out indices `[first, past)`.
///
/// A node `[a, b)` of the recursion splits at `mid = a + (b - a) / 2` and inserts each of its
/// values once: `[mid, b)` into the copy, each with the `mid - a` values of `[a, mid)` still
/// missing below it, then `[a, mid)` into itself, with none missing below. The insertion of inner
/// value `j` blends one control point per window knot above it, `B_j` plus the values below it
/// still missing (`elevation_walk`), so the node costs `sum_{a <= j < b} B_j + (b - mid) (mid -
/// a)`.
///
/// Args:
///     prefix (std::span<const double>): `prefix[j] = B_0 + ... + B_{j - 1}`.
///     first (std::size_t): The first index served.
///     past (std::size_t): One past the last, above `first`.
///
/// Returns:
///     double: The blends.
inline double shared_refinement_blends(std::span<const double> prefix, std::size_t first,
                                       std::size_t past) {
  if (past - first < 2) {
    return 0.0;
  }
  const std::size_t mid = first + (past - first) / 2;
  return prefix[past] - prefix[first] + static_cast<double>((past - mid) * (mid - first)) +
         shared_refinement_blends(prefix, first, mid) + shared_refinement_blends(prefix, mid, past);
}

/// The blends and the window rows the elevation kernel spends on its averaged control points to
/// raise a clamped knot vector of degree `degree` by `increment`, from the multiplicities
/// `interior` as `elevation_rows` takes them: the kernel's own counts, walked one new control point
/// at a time.
///
/// A step at degree `q` raises every multiplicity by one, the ends to `q + 2`, and forms new
/// control point `i` from the knots `R = e[i + 1 .. i + q + 1]` of the raised vector `e`
/// (`bspline::detail::elevate_once`). Let `lo` and `hi` be the smallest and the largest value of
/// `R`, with `c_lo` and `c_hi` copies in it, and `v_0 < ... < v_{D - 1}` the values strictly
/// between, each with `m_j` copies in the knot vector and `m_j + 1` in `R`, so that
/// `q + 1 = c_lo + c_hi + sum_j (m_j + 1)`. Where `lo == hi` the point is copied and costs
/// nothing here. Otherwise the kernel resets the window of the piece left of `lo`'s last copy,
/// whose upper half holds the `q` knots above `lo`, and an insertion of `x` blends one control
/// point per window knot above `x` (`PieceWindow::insert_above`):
///
///  - the missing copy of `lo`, where `c_lo` is the whole run of `lo` in `e`: `q` blends;
///  - the copies of `hi` the upper half lacks, `mu = c_hi - h` with `h = min(m_hi, q - sum_j m_j)`
///    present: the `k`-th blends `A - k`, `A = q - sum_j m_j - h` the window knots above `hi`;
///  - the inner values, each missing once, through the shared refinements: the insertion of `v_j`
///    finds above it the upper half's `q` knots less those in `(lo, v_j]`, which leaves
///    `B_j = c_lo + c_hi + sum_{k > j} (m_k + 1)` plus one for each inner value below `v_j` not yet
///    inserted (`shared_refinement_blends`); and the last insertion, of `v_{D - 1}` into the
///    window holding all the others, `B_{D - 1}` blends.
///
/// The window rows are `q + 1` for the reset and as many for each of the `D - 1` copies the shared
/// refinements make.
///
/// The walk visits `elevation_rows` positions, plus `O(D)` per averaged point, `D` being below
/// the point's blends; a caller that must keep it short bounds `elevation_rows` first, as
/// `elevation_ops` does.
///
/// Saturated: the walk stops as soon as either count reaches `gil_release_min_ops` and returns
/// both, partial sums of the counts above and so still lower bounds on them; below the threshold
/// they are the whole counts. Every caller adds them into an estimate `ReleaseIfLong` compares with
/// that threshold, weighted by at least 1, so a count at the threshold settles the comparison.
inline ElevationWalk elevation_walk(const std::vector<std::size_t>& interior, std::size_t degree,
                                    std::size_t increment) {
  ElevationWalk walk;
  std::vector<std::size_t> runs(interior.size() + 2);
  std::vector<double> prefix;
  for (std::size_t q = degree; q < degree + increment; ++q) {
    runs.front() = q + 2;
    runs.back() = q + 2;
    std::size_t length = 2 * (q + 2);
    for (std::size_t j = 0; j < interior.size(); ++j) {
      runs[j + 1] = interior[j] + 1 + (q - degree);
      length += runs[j + 1];
    }
    // The run holding knot `first` of `R`, and the run holding its last, `first + q`, each with
    // the position just past it.
    std::size_t run_first = 0;
    std::size_t past_first = runs[0];
    std::size_t run_last = 0;
    std::size_t past_last = runs[0];
    for (std::size_t first = 1; first + q < length - 1; ++first) {
      while (first >= past_first) {
        ++run_first;
        past_first += runs[run_first];
      }
      while (first + q >= past_last) {
        ++run_last;
        past_last += runs[run_last];
      }
      if (run_last == run_first) {
        continue;
      }
      const std::size_t inner = run_last - run_first - 1;
      const std::size_t c_lo = past_first - first;
      const std::size_t c_hi = first + q + 1 - (past_last - runs[run_last]);
      std::size_t inner_knots = 0;
      for (std::size_t j = run_first + 1; j < run_last; ++j) {
        inner_knots += runs[j] - 1;
      }
      walk.window_rows += static_cast<double>((q + 1) * (inner > 1 ? inner : 1));
      if (c_lo == runs[run_first]) {
        walk.blends += static_cast<double>(q);
      }
      const std::size_t present = (std::min)(runs[run_last] - 1, q - inner_knots);
      if (c_hi > present) {
        const auto mu = static_cast<double>(c_hi - present);
        const auto above = static_cast<double>(q - inner_knots - present);
        walk.blends += mu * above - mu * (mu - 1.0) / 2.0;
      }
      if (inner > 0) {
        // `B_j` into `prefix[j + 1]`, from the last inner value down, then summed in place.
        prefix.assign(inner + 1, 0.0);
        double above_j = static_cast<double>(c_lo + c_hi);
        for (std::size_t j = inner; j-- > 0;) {
          prefix[j + 1] = above_j;
          above_j += static_cast<double>(runs[run_first + 1 + j]);
        }
        for (std::size_t j = 1; j <= inner; ++j) {
          prefix[j] += prefix[j - 1];
        }
        walk.blends += shared_refinement_blends(std::span<const double>(prefix), 0, inner) +
                       static_cast<double>(c_lo + c_hi);
      }
      if (walk.blends >= gil_release_min_ops || walk.window_rows >= gil_release_min_ops) {
        return walk;
      }
    }
  }
  return walk;
}

/// The multiplicities of the distinct values of direction `d` of `b` strictly inside its domain,
/// told apart by bits as the elevation kernel tells them. They are the interior runs of the knots
/// the kernel receives for an open direction and for the open form of a periodic one
/// (`bspline::to_open_1d` keeps the stored knots inside the domain).
template <class B>
std::vector<std::size_t> interior_runs(const B& b, std::size_t d) {
  const auto whole = b.space();
  const auto& space = whole.spaces()[d];
  const auto knots = space.knots();
  const auto p = static_cast<std::size_t>(space.degree());
  std::vector<std::size_t> runs;
  if (knots.size() < 2 * p + 2) {
    return runs;
  }
  const auto start = knots[p];
  const auto end = knots[knots.size() - p - 1];
  for (std::size_t i = p + 1; i + p + 1 < knots.size(); ++i) {
    if (knots[i] == start || knots[i] == end) {
      continue;
    }
    if (!runs.empty() && knots[i] == knots[i - 1]) {
      ++runs.back();
    } else {
      runs.push_back(1);
    }
  }
  return runs;
}

/// The new control points `bspline::detail::elevate_once` forms by averaging blossom values rather
/// than copying one, summed over the `increment` steps, from the multiplicities `interior` as
/// `elevation_rows` takes them. Step `k`, at degree `q = degree + k`, makes `L - q - 2` new
/// control points from the raised vector `e` of `L = 2 (q + 2) + sum_j (interior[j] + 1 + k)`
/// knots, one for each `R` (as in `elevation_walk`). One whose `R` holds a single value is
/// copied. Those `R` lie inside one run of `e`: `n - q` of them in a run of `n >= q + 1` knots, so
/// `max(0, interior[j] + 1 - degree)` in an interior run, and one in each end run, of `q + 2`
/// knots, since the first and last knot of `e` belong to no `R`. The others, `q + sum_j interior[j]
/// + J (1 + k) - sum_j max(0, interior[j] + 1 - degree)` of them, `J` the number of interior runs,
/// are averaged, and their sum over the steps is returned.
inline double elevation_averaged_rows(const std::vector<std::size_t>& interior, std::size_t degree,
                                      std::size_t increment) {
  double knots = 0.0;
  double copied = 0.0;
  for (const std::size_t multiplicity : interior) {
    knots += static_cast<double>(multiplicity);
    if (multiplicity + 1 > degree) {
      copied += static_cast<double>(multiplicity + 1 - degree);
    }
  }
  const auto runs = static_cast<double>(interior.size());
  const auto steps = static_cast<double>(increment);
  return steps * (static_cast<double>(degree) + knots + runs - copied) +
         (runs + 1.0) * steps * (steps - 1.0) / 2.0;
}

/// Work of elevating direction `d` of `b` by `increment`, for the GIL decision only, a lower bound
/// on the kernel's for the `rest = b.size() / shape[d]` values the other extents and the
/// coordinates hold:
///
///  - each step writes one row of `rest` values per new control point, copied or averaged
///    (`elevation_rows`, for the knots the kernel receives: the direction's, or the open form's of
///    a periodic one, which keeps the knots inside the domain and has at least the stored rows);
///  - each new control point that is averaged (`elevation_averaged_rows`) is a weighted sum, per
///    value, of the blossom values of `elevate_once`, at least two: two operations, one per term,
///    with the weights' products and the division left out;
///  - each blend (`elevation_walk`) is two divisions and a multiply-add per value, `rest + 2`
///    operations;
///  - each window row copied (`elevation_walk`) is `rest` values, the window's knots left out.
///
/// The rows, the averaging and the window resets, `degree + 1` rows at least for each averaged
/// point, come first: where they alone reach `gil_release_min_ops`, that sum is returned without
/// the walk, which it bounds (the walk visits `elevation_rows` positions, under `2^22` once
/// `rest * rows` is under the threshold, and `O(D)` more per averaged point, `D` below the point's
/// blends, which saturate at the threshold). So the estimate is cheap, and a lower bound that
/// settles the comparison either way.
template <class B>
double elevation_ops(const B& b, std::size_t d, double increment) {
  const std::size_t n = b.shape()[d];
  const auto rest = static_cast<double>(b.size() / n);
  const auto whole = b.space();
  const auto& space = whole.spaces()[d];
  const std::vector<std::size_t> interior = interior_runs(b, d);
  const auto degree = static_cast<std::size_t>(space.degree());
  const auto steps = static_cast<std::size_t>(increment);
  const double rows = elevation_rows(interior, degree, steps);
  const double averaged = elevation_averaged_rows(interior, degree, steps);
  const double written = rest * (rows + 2.0 * averaged);
  const double resets = rest * static_cast<double>(degree + 1) * averaged;
  if (written + resets >= gil_release_min_ops) {
    return written + resets;
  }
  const ElevationWalk walk = elevation_walk(interior, degree, steps);
  return written + (rest + 2.0) * walk.blends + rest * walk.window_rows;
}

}  // namespace pantr::bindings

namespace nanobind::detail {

/// Export an `Int64Numpy` as nanobind exports its base, then retype it as `numpy.int64` (see
/// `Int64Numpy`). Return-only: no binding takes one as an argument.
template <class T>
struct type_caster<pantr::bindings::Int64Numpy<T>> {
  using Base = type_caster<ndarray<numpy, T>>;
  NB_TYPE_CASTER(pantr::bindings::Int64Numpy<T>, Base::Name)

  bool from_python(handle /*src*/, uint32_t /*flags*/, cleanup_list* /*cleanup*/) noexcept {
    return false;
  }

  static handle from_cpp(const pantr::bindings::Int64Numpy<T>& value, rv_policy policy,
                         cleanup_list* cleanup) noexcept {
    handle exported = Base::from_cpp(value, policy, cleanup);
    if (!exported.is_valid()) {
      return exported;
    }
    PyObject* dtype = int64_dtype();
    if (dtype == nullptr) {
      exported.dec_ref();
      return {};
    }
    // Interned once and kept for the process, as the dtype is.
    static PyObject* const view_name = PyUnicode_InternFromString("view");
    if (view_name == nullptr) {
      exported.dec_ref();
      return {};
    }
    // `args[0]` is the receiver. Without PY_VECTORCALL_ARGUMENTS_OFFSET, since no slot precedes
    // `args` for the callee to borrow.
    PyObject* args[2] = {exported.ptr(), dtype};
    PyObject* retyped = PyObject_VectorcallMethod(view_name, args, 2, nullptr);
    exported.dec_ref();
    return retyped;
  }

 private:
  /// `numpy.dtype(numpy.int64)`, created on first use and kept for the process (never released:
  /// a release at exit could run after the interpreter it belongs to). Null, with the Python error
  /// set, when it cannot be created.
  static PyObject* int64_dtype() noexcept {
    // Built under the GIL, which every caller holds; the import may release it, so two threads
    // can both build it and one reference is then leaked, which is harmless. A failed attempt
    // leaves it null with the error set, and the next call tries again.
    static PyObject* dtype = nullptr;
    if (dtype == nullptr) {
      PyObject* np = PyImport_ImportModule("numpy");
      if (np == nullptr) {
        return nullptr;
      }
      PyObject* type = PyObject_GetAttrString(np, "int64");
      dtype = type == nullptr ? nullptr : PyObject_CallMethod(np, "dtype", "O", type);
      Py_XDECREF(type);
      Py_DECREF(np);
    }
    return dtype;
  }
};

}  // namespace nanobind::detail
