/// @file for_each_chunk.hpp
/// @brief The point loop the tabulations of `basis` and `bspline` share: chunked over the pool when
///        the work pays for it, else run once on the calling thread.
#pragma once

#include "pantr/config.hpp"
#include "pantr/parallel/parallel_for.hpp"

#include <cstddef>

namespace pantr::detail {

/// Run `chunk(begin, end)` over the chunks of `[0, n)`, in parallel when the work warrants it.
///
/// When `parallel::worth_parallel` says the operations pay for it, the chunks hold
/// `parallel::grain_for(ops, bytes)` items (a function of the problem only) and run on the pool;
/// else `chunk(0, n)` is called once, on the calling thread.
///
/// Args:
///     n (std::size_t): Number of items.
///     ops_per_item (double): Floating-point operations one item costs, derived from the kernel
///         (at least 1).
///     bytes_per_item (std::size_t): Bytes of output one item writes.
///     chunk (F&&): Callable as `chunk(std::size_t begin, std::size_t end)`; writes only the
///         output of its items.
template <class F>
void for_each_chunk(std::size_t n, double ops_per_item, std::size_t bytes_per_item, F&& chunk) {
  const parallel::WorkEstimate work{ops_per_item};
  const std::size_t grain = parallel::grain_for(work, bytes_per_item);
  if (parallel::worth_parallel(n, work)) {
    parallel::parallel_for(n, grain, chunk);
  } else {
    chunk(std::size_t{0}, n);
  }
}

/// Run `row(i)` for every point `i` in `[0, n_pts)`, chunked as `for_each_chunk`.
///
/// Args:
///     n_pts (std::size_t): Number of points.
///     ops_per_point (double): Floating-point operations one point costs (at least 1).
///     bytes_per_point (std::size_t): Bytes of output one point writes.
///     row (F&&): Callable as `row(std::size_t i)`; writes only point `i`'s output.
template <class F>
void for_each_point(std::size_t n_pts, double ops_per_point, std::size_t bytes_per_point, F&& row) {
  for_each_chunk(n_pts, ops_per_point, bytes_per_point, [&row](std::size_t begin, std::size_t end) {
    for (std::size_t i = begin; i < end; ++i) {
      row(i);
    }
  });
}

}  // namespace pantr::detail
