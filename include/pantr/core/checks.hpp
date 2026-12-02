/// @file checks.hpp
/// @brief The argument checks entry points of several modules share: a non-negative degree and the
///        extents of an output view, each with the message the Python suite matches.
#pragma once

#include "pantr/config.hpp"
#include "pantr/core/errors.hpp"
#include "pantr/core/format.hpp"
#include "pantr/core/mdspan.hpp"

#include <array>
#include <cstddef>
#include <span>
#include <string>

namespace pantr::detail {

/// Refuse a negative degree.
///
/// Raises:
///     value_error: `degree < 0`, with the message the Python suite matches.
inline void check_degree(long long degree) {
  if (degree < 0) {
    throw value_error("degree must be non-negative");
  }
}

/// Refuse an output view whose extents differ from the expected ones.
///
/// Raises:
///     value_error: The extents differ; the message spells both shapes as Python tuples.
template <class T, std::size_t Rank>
void check_out(const mdview<T, Rank>& out, const std::array<std::size_t, Rank>& expected) {
  std::array<std::size_t, Rank> got{};
  for (std::size_t r = 0; r < Rank; ++r) {
    got[r] = out.extent(r);
  }
  if (got != expected) {
    throw value_error("Output array has shape " + py_repr(std::span<const std::size_t>(got)) +
                      ", but expected shape " + py_repr(std::span<const std::size_t>(expected)));
  }
}

}  // namespace pantr::detail
