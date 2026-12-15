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

/// Blends (Boehm combinations, `bspline::detail::PieceWindow`) the elevation kernel forms to raise
/// a clamped knot vector of degree `degree` by `increment`, a lower bound, from the multiplicities
/// `interior` of its distinct values strictly inside the domain, in order (each end run is
/// `degree + 1` knots).
///
/// A step at degree `q` raises every multiplicity by one, the ends to `q + 2`, and forms new
/// control point `i` from the knots `R = e[i + 1 .. i + q + 1]` of the raised vector `e`
/// (`bspline::detail::elevate_once`). Let `lo` be the smallest value of `R`, `v_1 < ... < v_r` the
/// others, with `c_j` copies in `R`. Each `v_j`, `j < r`, has all its `m_j + 1` copies in `R` and
/// `m_j` in the piece's window, so the refinement without a value left out inserts it once, and
/// that insertion blends `q` control points less the window's knots in `(lo, v_j]`, which leaves at
/// least the copies in `R` of `lo` and of `v_{j+1} .. v_r`: at least `1 + r - j`. That refinement
/// takes at least `sum_{j < r} (1 + r - j) = (r - 1) (r + 2) / 2` blends, and each of the `r - 1`
/// refinements leaving out a copy of one `v_k`, `k < r`, at least as many less `1 + r - k`, the
/// insertion it skips (the others blend no fewer). So a new control point takes at least
/// `(r - 1)^2 (r + 2) / 2` blends, none where `r <= 1`; the insertions of `v_r` and of `lo` are
/// left out. `r` is the run index of `R`'s last knot less that of its first, walked once per step.
///
/// Nothing is counted, at any step, where `min(interior) + 2 > degree`, and the count returns zero
/// without walking. An `R` of `q + 1` knots with `r >= 2` spans three runs of `e`, so it holds the
/// whole run between the outer two, of at most `q - 1` knots; and a run of at most `q - 1` knots
/// has, with one knot of each neighbour, at most `q + 1` of them, which some `R` takes (the end
/// runs have `q + 2` knots and one neighbour at most, so neither is such a run). At the step
/// `q = degree + k` an interior run of `e` has `interior[j] + 1 + k` knots, so it has at most
/// `q - 1` where `interior[j] + 2 <= degree`, whatever `k`: the multiplicities and the degree both
/// grow by one per step, and the input alone settles whether any step counts a blend.
///
/// Where some run qualifies the walk visits `W = t (degree + 2 + S + J) + (J + 1) t (t - 1) / 2`
/// positions, one per new control point of each step (`elevation_averaged_rows`), for `t` the
/// increment, `S` the sum of `interior` and `J` its size, and costs `O(W + J t)`. It stops early
/// only through the saturation below: a shape with few qualifying runs among many that do not
/// counts blends too slowly to saturate, and walks in full, so a caller that must keep the walk
/// short bounds `W` first, as `elevation_ops` does.
///
/// Saturated: the walk stops as soon as the running total reaches `gil_release_min_ops` and returns
/// it, a partial sum of the count above and so still a lower bound on it; below the threshold it is
/// the whole count. Every caller adds the value into an estimate `ReleaseIfLong` compares with
/// that threshold, weighted by at least `rest + 2 >= 3`, so a total at the threshold settles the
/// comparison.
inline double elevation_blends(const std::vector<std::size_t>& interior, std::size_t degree,
                               std::size_t increment) {
  if (interior.empty() || *std::min_element(interior.begin(), interior.end()) + 2 > degree) {
    return 0.0;
  }
  double blends = 0.0;
  std::vector<std::size_t> runs(interior.size() + 2);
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
      const auto r = static_cast<double>(run_last - run_first);
      if (r > 1.0) {
        blends += (r - 1.0) * (r - 1.0) * (r + 2.0) / 2.0;
        if (blends >= gil_release_min_ops) {
          return blends;
        }
      }
    }
  }
  return blends;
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
/// `elevation_blends` takes them. Step `k`, at degree `q = degree + k`, makes `L - q - 2` new
/// control points from the raised vector `e` of `L = 2 (q + 2) + sum_j (interior[j] + 1 + k)`
/// knots, one for each `R` (as in `elevation_blends`). One whose `R` holds a single value is
/// copied. Those `R` lie inside one run of `e`: `n - q` of them in a run of `n >= q + 1` knots, so
/// `max(0, interior[j] + 1 - degree)` in an interior run, and one in each end run, of `q + 2`
/// knots, since the first and last knot of `e` belong to no `R`. The others, `q + sum_j interior[j]
/// + J (1 + k) - sum_j max(0, interior[j] + 1 - degree)` of them, `J` the number of interior runs,
/// are averaged, and their sum over the steps is returned.
///
/// The walk of `elevation_blends` visits one position per new control point, `n_k` at step `k`, and
/// it runs only at `degree >= 3`. With `c = sum_j max(0, interior[j] + 1 - degree)` and
/// `averaged_k` the step's term of the sum above, `n_k = averaged_k + c + 2`. A run of
/// `m <= degree + 2` knots (a space's are at most `degree + 1`; the hodograph of
/// `derivative_keep_degree_ops`, of degree `p - 1`, has them up to `p + 1`) that has a copied
/// point, `m + 1 - degree` of them, has at most half of its `m + 1 + k` knots of step `k`. So
/// `2 c <= S + J (1 + k)`, `averaged_k >= q + c` and `n_k <= 2 averaged_k - q + 2`: the walk visits
/// at most twice the value returned, `S` and `J` as in `elevation_blends`.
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
///  - the elevated direction stores `shape[d] + increment * S` rows of `rest` values, `S` the
///    distinct knot values less one (`bspline::detail::degree_elevate_kernel` adds `increment`
///    copies of each), at least the space's `num_intervals`, since the kernel tells knot values
///    apart by bits and the space groups them into classes;
///  - each blend (`elevation_blends`) is two divisions and a multiply-add per value, `rest + 2`
///    operations;
///  - each new control point that is averaged (`elevation_averaged_rows`) is a weighted sum, per
///    value, of the `upper.size() + 1` blossom values of `elevate_once`, at least two, since
///    `upper` holds a value above the smallest of `R` where `R` is not a single value: two
///    operations, one per term, with the weights' products and the division left out.
///
/// The first and third terms come first: where they alone reach `gil_release_min_ops`, that sum is
/// returned without the walk of the blends, which it bounds (`elevation_averaged_rows`: the walk
/// visits at most `2 * averaged` positions, under `2^22` once `2 * rest * averaged` is under the
/// threshold). So the estimate is cheap, and a lower bound that settles the comparison either way.
template <class B>
double elevation_ops(const B& b, std::size_t d, double increment) {
  const std::size_t n = b.shape()[d];
  const auto rest = static_cast<double>(b.size() / n);
  const auto whole = b.space();
  const auto& space = whole.spaces()[d];
  const auto intervals = static_cast<double>(space.num_intervals());
  const std::vector<std::size_t> interior = interior_runs(b, d);
  const auto degree = static_cast<std::size_t>(space.degree());
  const auto steps = static_cast<std::size_t>(increment);
  const double averaged = elevation_averaged_rows(interior, degree, steps);
  const double stored_and_averaged =
      rest * (static_cast<double>(n) + increment * intervals) + 2.0 * rest * averaged;
  if (stored_and_averaged >= gil_release_min_ops) {
    return stored_and_averaged;
  }
  return stored_and_averaged + (rest + 2.0) * elevation_blends(interior, degree, steps);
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
