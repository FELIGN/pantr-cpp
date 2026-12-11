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

/// Work of elevating direction `d` of `b` by `increment`, for the GIL decision only: the elevated
/// direction has `shape[d] + increment * S` rows, `S` the distinct knot values less one
/// (`bspline::detail::degree_elevate_kernel` adds `increment` copies of each), and each row stores
/// its `b.size() / shape[d]` values. `S` is at least the space's `num_intervals`, since the kernel
/// tells knot values apart by bits and the space groups them into classes. A lower bound: it leaves
/// out the knot insertions that form each row, none where every row is a copy (every interior knot
/// of multiplicity at least the degree).
template <class B>
double elevation_ops(const B& b, std::size_t d, double increment) {
  const std::size_t n = b.shape()[d];
  const auto rest = static_cast<double>(b.size() / n);
  const auto intervals = static_cast<double>(b.space().spaces()[d].num_intervals());
  return rest * (static_cast<double>(n) + increment * intervals);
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
