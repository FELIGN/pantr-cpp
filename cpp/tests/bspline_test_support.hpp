// What the B-spline operation tests share: deterministic dyadic data, spline builders, and the
// exact-rational comparison of two splines (bspline_exact_eval.hpp), whose only rounding is the
// stored control points'.
#pragma once

#include "bspline_exact_eval.hpp"

#include <doctest/doctest.h>

#include <pantr/bspline/bspline.hpp>
#include <pantr/bspline/knot_insertion.hpp>
#include <pantr/bspline/knot_removal.hpp>
#include <pantr/tolerance.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace bspline_test {

namespace bs = pantr::bspline;
namespace oracle = bspline_oracle;
using oracle::Rational;

/// The knots, degree and periodicity of one direction.
struct Dir {
  std::vector<double> knots;
  int degree;
  bool periodic = false;
};

template <class T>
std::vector<T> cast_all(const std::vector<double>& v) {
  std::vector<T> out;
  out.reserve(v.size());
  for (const double x : v) {
    out.push_back(static_cast<T>(x));
  }
  return out;
}

template <class T>
std::span<const T> sp(const std::vector<T>& v) {
  return std::span<const T>(v);
}

/// Deterministic values in [-1, 1], multiples of 1/64 (exact in float).
inline std::vector<double> values(std::size_t count, unsigned seed) {
  std::vector<double> v(count);
  std::uint32_t s = 2463534242U + seed;
  for (double& x : v) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    x = static_cast<double>(static_cast<int>(s % 129U) - 64) / 64.0;
  }
  return v;
}

/// A knot vector with `degree + 1` copies of 0 and of 1 and the given interior knots.
inline std::vector<double> clamped(int degree, const std::vector<double>& interior) {
  std::vector<double> k(static_cast<std::size_t>(degree) + 1, 0.0);
  k.insert(k.end(), interior.begin(), interior.end());
  k.insert(k.end(), static_cast<std::size_t>(degree) + 1, 1.0);
  return k;
}

/// An interior breakpoint of a clamped knot vector: its value and how many times it repeats.
struct KnotRun {
  double value;
  int multiplicity;
};

/// A knot vector with `degree + 1` copies of 0 and of 1 and, between them, each run of `runs`
/// (ascending in value) written out as many times as it repeats.
inline std::vector<double> clamped_runs(int degree, const std::vector<KnotRun>& runs) {
  std::vector<double> interior;
  for (const KnotRun& run : runs) {
    interior.insert(interior.end(), static_cast<std::size_t>(run.multiplicity), run.value);
  }
  return clamped(degree, interior);
}

/// A uniform periodic knot vector of `n` intervals on [0, 1] with the ghost knots, at maximum
/// regularity (dyadic when `n` is a power of two).
inline std::vector<double> periodic_knots(int n, int degree) {
  std::vector<double> k;
  for (int i = -degree; i <= n + degree; ++i) {
    k.push_back(static_cast<double>(i) / static_cast<double>(n));
  }
  return k;
}

template <class T>
bs::BsplineSpace<T> space_of(const std::vector<Dir>& dirs) {
  std::vector<bs::BsplineSpace1D<T>> spaces;
  for (const Dir& d : dirs) {
    const std::vector<T> k = cast_all<T>(d.knots);
    spaces.emplace_back(sp(k), d.degree, d.periodic);
  }
  return bs::BsplineSpace<T>(std::move(spaces));
}

/// A B-spline over the given directions: `rank` coordinates, and for a rational one a weight in
/// [1, 2] (a multiple of 1/128) as the last.
template <class T>
bs::Bspline<T> make_spline(const std::vector<Dir>& dirs, std::size_t rank, bool rational,
                           unsigned seed) {
  bs::BsplineSpace<T> space = space_of<T>(dirs);
  std::size_t total = 1;
  for (const auto& s : space.spaces()) {
    total *= static_cast<std::size_t>(s.num_basis());
  }
  const std::size_t cols = rank + (rational ? 1 : 0);
  std::vector<double> flat = values(total * cols, seed);
  if (rational) {
    for (std::size_t i = 0; i < total; ++i) {
      flat[i * cols + rank] = 1.5 + flat[i * cols + rank] / 2.0;
    }
  }
  const std::vector<T> cp = cast_all<T>(flat);
  return bs::Bspline<T>(std::move(space), sp(cp), rational);
}

/// The spline of `b`'s space whose stored control points are `factor` times those of `b` plus
/// `offset`, each rounded to the storage type (a rational spline's weights included).
template <class T>
bs::Bspline<T> affine(const bs::Bspline<T>& b, double factor, double offset) {
  std::vector<T> cp;
  cp.reserve(b.control_points().size());
  for (const T v : b.control_points()) {
    cp.push_back(static_cast<T>(factor * static_cast<double>(v) + offset));
  }
  return bs::Bspline<T>(b.space(), sp(cp), b.rational());
}

/// `b` with its net times `factor`.
///
/// The nets of `make_spline` are multiples of 1/64, which a dyadic knot vector keeps exact through
/// many a knot insertion; a factor such as 1/3 takes the net off that grid, so that the weights of
/// an insertion round.
template <class T>
bs::Bspline<T> scaled(const bs::Bspline<T>& b, double factor) {
  return affine<T>(b, factor, 0.0);
}

/// `b` with a net of the values of `make_spline` (in [-1, 1]) moved into `[1, 1 + 1/64]`, on the
/// grid of 2^-13, which every storage type holds exactly; the weights of a rational spline, in
/// [1, 2], land just above, in `[1 + 1/64, 1 + 3/128]`.
///
/// For a storage type of `p` digits the bound of an elevation is about `M 2^-p`, which is half an
/// ulp of a value just above a power of two: a net sitting at the bottom of its binade makes the
/// bound as tight as it gets, so that a result rounded one step further than the kernel rounds it
/// (a blend held in `float`) lies outside it, where on a net of mixed signs and magnitudes the
/// same error hides below the bound of the largest control point.
template <class T>
bs::Bspline<T> near_one(const bs::Bspline<T>& b) {
  return affine<T>(b, 0x1p-7, 1.0 + 0x1p-7);
}

/// Insert the given knot values in one direction.
template <class T>
bs::Bspline<T> insert_in(const bs::Bspline<T>& b, std::size_t direction,
                         const std::vector<double>& add) {
  const std::vector<T> vals = cast_all<T>(add);
  std::vector<std::span<const T>> per(b.dim());
  per[direction] = sp(vals);
  return bs::insert_knots<T>(b, per);
}

/// Remove the given knot values in one direction.
template <class T>
bs::Bspline<T> remove_in(const bs::Bspline<T>& b, std::size_t direction,
                         const std::vector<double>& drop, std::optional<long long> num,
                         std::optional<double> tol) {
  const std::vector<T> vals = cast_all<T>(drop);
  std::vector<std::span<const T>> per(b.dim());
  per[direction] = sp(vals);
  return bs::remove_knots<T>(b, per, num, tol);
}

template <class T>
std::vector<T> knots_of(const bs::Bspline<T>& b, std::size_t direction) {
  const auto k = b.space().spaces()[direction].knots();
  return std::vector<T>(k.begin(), k.end());
}

/// The largest |a - b| over two equally long arrays.
template <class T>
double max_difference(std::span<const T> a, std::span<const T> b) {
  REQUIRE(a.size() == b.size());
  double worst = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    worst = (std::max)(worst, std::abs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
  }
  return worst;
}

/// The conservative tier of `pantr::tolerance` times the control-point scale (at least 1): a long
/// accumulation, or a condition number up to about 1e3.
template <class T>
double tier_tolerance(const bs::Bspline<T>& b) {
  return static_cast<double>(pantr::tolerance::get_conservative<T>()) *
         (std::max)(1.0, oracle::max_abs_control_point<T>(b));
}

/// One elevated direction: the degree it starts from and the increment it is raised by.
struct ElevationStep {
  int degree;
  long long increment;
};

/// `gamma_k = k u / (1 - k u)` for the unit roundoff `u`.
inline double rounding_gamma(double k, double u) { return k * u / (1.0 - k * u); }

/// `K = 6 p t + 3 t^2 - t`, the roundings counted for an open direction raised from `p` by `t`.
inline double elevation_roundings(double p, double t) { return 6.0 * p * t + 3.0 * t * t - t; }

/// The derived bound on how far each stored control point of an elevated spline lies from the
/// exact elevation of the stored control points of the original, and with it, since the elevated
/// basis is a partition of unity, on the exact difference of the two curves (`exact_difference`).
///
/// Derived (`design/degree_elevation_error_bound.md` carries the argument in full; Higham,
/// Accuracy and Stability of Numerical Algorithms, 2nd ed., Lemmas 3.1 and 3.3), with
/// `u = 2^-53`, `gamma_k = k u / (1 - k u)`, the kernel working in `double` for every storage
/// type. A direction of degree `p` raised by `t` is `t` passes, the one from degree `q` costing
/// `6 q + 2` roundings per coordinate and each pass's exact map being nonnegative with unit row
/// sums, so earlier errors pass through unamplified and the counts add up to
/// `K = 6 p t + 3 t^2 - t`: every coordinate of every new control point is within `gamma_K M` of
/// the exact elevation, `M` the largest magnitude among the control points handed in.
///
/// A narrower storage type (`float`, `u_s = 2^-24`) rounds that result once more, to the stored
/// value `w` plus the error: within `gamma_K M (1 + u_s) + u_s |w| + h` of `w`, `|w| <= M` and
/// `h = denorm_min / 2` the absolute rounding error of a subnormal result. Directions compose:
/// with `a = gamma_K` (or `gamma_K (1 + u_s) + u_s`), the error after a direction is
/// `E' = E + a (M + E)` (`+ h`), since the control points it starts from are within `M + E` in
/// magnitude. The operations that make up the bound are evaluated in `double`, whose own rounding
/// is far below the slack of the inequalities that lead to it.
///
/// Args:
///     steps (std::span<const ElevationStep>): The directions elevated, in the order they are
///         elevated (the bound does not depend on it); a direction with no increment may be left
///         out or given with 0.
///     magnitude (double): `M`, the largest magnitude of a stored control point (of the homogeneous
///         ones for a rational spline), of every direction's net: a global maximum is valid.
///
/// Returns:
///     double: The bound on the error of every stored coordinate, in the units of the coordinate.
template <class T>
double elevation_error_bound(std::span<const ElevationStep> steps, double magnitude) {
  constexpr double u = 0.5 * std::numeric_limits<double>::epsilon();
  constexpr bool rounds_again =
      std::numeric_limits<T>::digits < std::numeric_limits<double>::digits;
  const double u_storage = 0.5 * static_cast<double>(std::numeric_limits<T>::epsilon());
  const double subnormal_error = 0.5 * static_cast<double>(std::numeric_limits<T>::denorm_min());
  double error = 0.0;
  for (const ElevationStep& s : steps) {
    if (s.increment == 0) {
      continue;
    }
    const auto p = static_cast<double>(s.degree);
    const auto t = static_cast<double>(s.increment);
    const double gamma = rounding_gamma(elevation_roundings(p, t), u);
    if constexpr (rounds_again) {
      error += (gamma * (1.0 + u_storage) + u_storage) * (magnitude + error) + subnormal_error;
    } else {
      error += gamma * (magnitude + error);
    }
  }
  return error;
}

/// The bound of `elevation_error_bound` for one direction.
template <class T>
double elevation_error_bound(int degree, long long increment, double magnitude) {
  const std::vector<ElevationStep> one = {{.degree = degree, .increment = increment}};
  return elevation_error_bound<T>(std::span<const ElevationStep>(one), magnitude);
}

/// The bound of `elevation_error_bound` for elevating `b` by `increments` (one per direction, as
/// `elevate_degree` takes them), with `M` the largest magnitude of its stored control points.
template <class T>
double elevation_error_bound(const bs::Bspline<T>& b, std::span<const long long> increments) {
  const auto spaces = b.space().spaces();
  std::vector<ElevationStep> steps;
  for (std::size_t d = 0; d < spaces.size(); ++d) {
    steps.push_back({.degree = spaces[d].degree(), .increment = increments[d]});
  }
  return elevation_error_bound<T>(std::span<const ElevationStep>(steps),
                                  oracle::max_abs_control_point<T>(b));
}

/// The derived bound `B M` on how far each stored control point of the elevation of a periodic
/// direction, taken through its open form, lies from the exact elevation of the stored periodic
/// spline, and with it on the exact difference of the two curves.
///
/// The Statement of "Periodic directions" in `design/degree_elevation_error_bound.md`, evaluated in
/// `double`, `a` as `a1 + a2 + a1 a2`, which does not cancel. The caller must meet its hypotheses,
/// which nothing here checks: among them, the stored knots of the space and of the result repeat
/// exactly, and the breakpoints are uniform, every one of the given multiplicity.
///
/// Args:
///     degree (int): The original degree `p`, at least 1.
///     multiplicity (int): The multiplicity `m` of every breakpoint, in `[1, p]`.
///     increment (long long): The increment `t`, at least 1.
///     magnitude (double): `M`, the largest magnitude of a stored control point of the original.
///
/// Returns:
///     double: The bound on the error of every stored coordinate, in the units of the coordinate.
///
/// Note:
///     The test case fails where `g = p + 1 - m` is not 1, 2 or 3, or `t < p - 2 m`: the
///     document's table of the seam block is stated for the others only.
template <class T>
double periodic_elevation_error_bound(int degree, int multiplicity, long long increment,
                                      double magnitude) {
  const int ghosts = degree + 1 - multiplicity;
  REQUIRE(ghosts >= 1);
  REQUIRE(ghosts <= 3);
  REQUIRE(increment >= degree - 2LL * multiplicity);
  // `S^2` of the seam block for `g = 1, 2, 3`.
  constexpr std::array<double, 3> seam_s_squared = {0.5, 0.75, 1.5};
  const double s = std::sqrt(seam_s_squared[static_cast<std::size_t>(ghosts - 1)]);

  constexpr double u = 0.5 * std::numeric_limits<double>::epsilon();
  constexpr bool rounds_again =
      std::numeric_limits<T>::digits < std::numeric_limits<double>::digits;
  const double u_storage = 0.5 * static_cast<double>(std::numeric_limits<T>::epsilon());
  // The rounding of a `double` result to a narrower storage type, absent in `double`.
  const double u_again = rounds_again ? u_storage : 0.0;
  const double f = rounds_again ? 1.0 : 0.0;

  const auto p = static_cast<double>(degree);
  const auto t = static_cast<double>(increment);
  const auto g = static_cast<double>(ghosts);
  const double a1 = rounding_gamma(6.0 * p + 1.0 + f, u_storage);
  const double a2 = rounding_gamma(elevation_roundings(p, t), u) * (1.0 + u_again) + u_again;
  const double a = a1 + a2 + a1 * a2;
  const double alpha = rounding_gamma(5.0 * (p + t) + f, u_storage);
  const double q = g * (15.0 * g + 55.0) / 2.0;
  const double solve = rounding_gamma(q + g + 1.0, u) * (1.0 + alpha);
  const double s_row = s * std::sqrt(2.0) * g;
  const double s_col = s * std::sqrt(2.0 * g);
  const double d = s_row * (alpha + solve);
  const double b0 =
      (s_col * (a + alpha + rounding_gamma(q, u) * (1.0 + a)) + s_row * solve) / (1.0 - d);
  return (b0 * (1.0 + u_again) + u_again) * magnitude;
}

/// Eight sample points of one direction, `lo + (hi - lo) n / 800` for the `n` below.
///
/// They span the whole domain: the first and the last lie within 1% of its ends, so the first and
/// the last control point of a clamped direction (each supported on the end span alone) weigh in
/// the comparison, and a corrupted last control point cannot pass unseen. None is a knot of a
/// dyadic mesh, or of a decimal one on tenths: `n / 800` is dyadic only for `n` a multiple of 25,
/// and a multiple of a tenth only for `n` a multiple of 80, and no `n` below is either.
///
/// Args:
///     lo (const Rational&): The start of the direction's domain.
///     hi (const Rational&): The end of the direction's domain.
///
/// Returns:
///     std::vector<Rational>: The points, ascending.
inline std::vector<Rational> sample_points(const Rational& lo, const Rational& hi) {
  std::vector<Rational> points;
  for (const int n : {7, 117, 227, 337, 447, 557, 667, 797}) {
    points.push_back(lo + (hi - lo) * Rational(n, 800));
  }
  return points;
}

/// The largest exact difference of any stored coordinate between two splines, over the tensor
/// grid of `sample_points` in each direction of the first spline's domain.
template <class T>
double exact_difference(const bs::Bspline<T>& a, const bs::Bspline<T>& b) {
  const std::size_t dim = a.dim();
  REQUIRE(b.dim() == dim);
  std::vector<std::vector<Rational>> axes(dim);
  for (std::size_t d = 0; d < dim; ++d) {
    const auto dom = a.space().spaces()[d].domain();
    axes[d] = sample_points(oracle::exact(static_cast<double>(dom.first)),
                            oracle::exact(static_cast<double>(dom.second)));
  }
  double worst = 0.0;
  std::vector<std::size_t> idx(dim, 0);
  for (;;) {
    std::vector<Rational> x;
    for (std::size_t d = 0; d < dim; ++d) {
      x.push_back(axes[d][idx[d]]);
    }
    const auto va = oracle::exact_value<T>(a, x);
    const auto vb = oracle::exact_value<T>(b, x);
    for (std::size_t c = 0; c < va.size(); ++c) {
      Rational diff = va[c] - vb[c];
      if (diff < 0) {
        diff = -diff;
      }
      worst = (std::max)(worst, static_cast<double>(diff));
    }
    std::size_t d = dim;
    bool done = true;
    while (d-- > 0) {
      if (++idx[d] < axes[d].size()) {
        done = false;
        break;
      }
      idx[d] = 0;
    }
    if (done) {
      return worst;
    }
  }
}

/// Whether two 1D spaces share one representation (an operation left the direction alone).
template <class Space>
bool same_space(const Space& a, const Space& b) {
  return a.rep() == b.rep();
}

/// The message of the exception a call throws, or a marker when it throws none.
inline std::string message_of(const std::function<void()>& call) {
  try {
    call();
  } catch (const std::exception& e) {
    return e.what();
  }
  return "<no exception>";
}

}  // namespace bspline_test
