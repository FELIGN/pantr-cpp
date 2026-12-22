// The helpers and the shared cases of the degree elevation and reduction tests
// (test_bspline_degree.cpp, test_bspline_degree_reduction.cpp,
// test_bspline_degree_random.cpp).
#pragma once

#include "bspline_test_support.hpp"

#include <pantr/bspline/bspline.hpp>
#include <pantr/bspline/degree.hpp>

#include <map>
#include <span>
#include <vector>

namespace bspline_degree_test {

namespace bs = pantr::bspline;
using bspline_test::clamped;
using bspline_test::Dir;

/// The multiplicity of each distinct knot value (the knots of a space are snapped, so equal
/// within the tolerance means equal).
template <class T>
std::map<double, long long> multiplicities(const std::vector<T>& knots) {
  std::map<double, long long> m;
  for (const T k : knots) {
    ++m[static_cast<double>(k)];
  }
  return m;
}

template <class T>
bs::Bspline<T> elevate(const bs::Bspline<T>& b, const std::vector<long long>& inc) {
  return bs::elevate_degree<T>(b, std::span<const long long>(inc));
}

template <class T>
bs::Bspline<T> reduce(const bs::Bspline<T>& b, const std::vector<long long>& dec) {
  return bs::reduce_degree<T>(b, std::span<const long long>(dec));
}

struct Case1D {
  Dir dir;
  long long increment;
};

// Clamped vectors of several degrees; interior knots of every multiplicity from 1 to the degree
// + 1 (a C^-1 jump); a degree-0 step function; and a single Bezier piece.
const std::vector<Case1D> kCases = {
    {{clamped(2, {0.25, 0.75}), 2}, 1},
    {{clamped(3, {0.25, 0.5, 0.75}), 3}, 2},
    {{clamped(1, {0.5}), 1}, 3},
    {{clamped(4, {0.5, 0.5}), 4}, 1},
    {{clamped(3, {0.25, 0.25, 0.25, 0.75}), 3}, 1},
    {{clamped(2, {0.5, 0.5, 0.5}), 2}, 2},
    {{clamped(0, {0.5}), 0}, 1},
    {{clamped(3, {0.125, 0.5, 0.5625}), 3}, 1},
    {{clamped(3, {}), 3}, 2},
};

}  // namespace bspline_degree_test
