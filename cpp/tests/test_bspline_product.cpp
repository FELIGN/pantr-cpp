// The pointwise product of two B-splines (`multiply`), the quotient-rule derivative of a rational
// B-spline (`derivative_rational`), and the minimum-norm least-squares solves they rest on
// (`linalg::lstsq_min_norm`, `linalg::lstsq_min_norm_banded` with its QR `try_lstsq_banded`, and
// `linalg::lstsq_known_rank_banded` with its QR `try_lstsq_banded_known_rank`).
//
// Oracles; each test case names its own again.
//  * Exact-rational evaluation. `bspline_exact_eval.hpp` evaluates a spline in exact rational
//    arithmetic from the recursive definition of the basis (no formula of the library) at exact
//    rational parameters. A product is compared with the product of the operands' exact values,
//    homogeneous coordinate by homogeneous coordinate: a rational spline stores `(w P, w)`, the
//    product of two splines is `(w_f w_g) (P_f P_g)` coordinate-wise, and a non-rational operand
//    takes the weight 1. The derivative of a rational spline is compared with the quotient rule
//    `(A' w - A w') / w^2`, assembled from the exact value and the exact first derivative of the
//    numerator `A` and the weight `w`.
//  * Closed forms. Polynomial identities in the Bernstein basis, and the stereographic circle
//    `x = (1 - t^2) / (1 + t^2)`, `y = 2 t / (1 + t^2)`, whose Bernstein form on `[0, 1]` has
//    integer homogeneous control points and whose products and derivatives are known functions.
//  * Tabulated knot structure. The interior multiplicity of a product at a breakpoint is
//    `max(m_f + q, m_g + p)` over the operands that carry it (Curry-Schoenberg, as the header of
//    product.hpp states); the multiplicities below are worked by hand, one comment each, not
//    computed by that formula.
//  * Constructed solutions. Both solvers are checked on systems whose answer is fixed by
//    construction or known in closed form (the normal equations, the pseudoinverse of a rank-one
//    matrix, a diagonal matrix whose singular values are its entries).
//
// Tolerance of a product value (`product_units`, `product_bound`). Write `u` for the unit
// roundoff of `T` and `S = S_f S_g`, `S_f = max(1, M_f)`, `M` the largest stored coordinate of an
// operand (a rational operand's weight included; a non-rational operand in a rational product has
// the weight 1). At a point the computed `h` differs from `f g` by at most `K u S`, to first order
// in `u`, plus the move of knots of stage 4 where a case names one (`KnotMoves`), where `K`
// accumulates the rounding of the stages 1 to 3 of `multiply`:
//  1. The operands to Bezier form, by the Oslo algorithm. A Bezier control point is a convex
//     combination of the operand's (the refinement rows are nonnegative and sum to 1), so its
//     modulus is at most `M`. A row entry is built over `p` levels of a difference, a quotient, a
//     product and a sum, five roundings a level, and the `p + 1` entries are then summed with
//     products: at most `6 p + 1` roundings relative to `M`. The directions refine one after the
//     other, so each operand carries `e_ref = sum_d (6 p_d + 1)`.
//  2. The Bernstein product formula. A term is `C(p, i) C(q, j) / C(p + q, i + j) f_i g_j`: in one
//     direction the inverse binomial is rounded once and met by four products, five roundings;
//     in `D` directions the same count is `3 D + 2` (outer products of the weights, the
//     weighting, the product, the inverse binomials). The coefficients of the terms falling on one
//     control point sum to 1 exactly (Vandermonde's identity), so the sum of their moduli is at
//     most `M_f M_g`, and up to `n_t = prod_d (min(p_d, q_d) + 1)` terms are added:
//     `e_bern = 3 D + 2 + n_t`. A control point of the Bezier-form product is therefore within
//     `e = e_ref(f) + e_ref(g) + e_bern` units of `u S` of exact; the Bezier basis is a partition
//     of unity, so the value of the spline is no further.
//  3. A change of representation by least squares in double: onto the minimal knots when a
//     product multiplicity is below its Bezier value, and to a periodic or an unclamped direction.
//     The matrix `A` is the refinement matrix of the target knots, rounded to `T` (`6 r + 1`
//     roundings an entry, `r` the product degree). The minimiser leaves a residual no larger than
//     the incoming error, so the value of the result is that of the incoming control points
//     within twice that error, plus the rounding of `A` times the size of the solution, plus the
//     rounding of the solution to `T`. The size of the solution is that of the same function in
//     the target basis, `S` times the condition number of that basis. That number has no closed
//     form for general knots and none was derived: it is admitted as 2, a heuristic, for the
//     meshes used here (the knot spacings of every case below differ by factors of at most 4,
//     and the product degrees are at most 6). One pass is `K -> 2 K + c` with
//     `c = 2 (6 r + 1) + 1`. A multi-direction product passes each direction that needs it, at
//     most every direction, a converted direction passes once more, and the conversion of the
//     operands to open form repeats stage 1.
//  4. The move of a knot (`KnotMoves`, `move_bound`), where a case names one. Two operand knots
//     within the merge tolerance become one breakpoint at their midpoint (`merge_breakpoints`),
//     and a knot within it of a domain end joins that end's class (`Breakpoints::first_live`).
//     The product reads each operand as the spline `f~` of the same control points on the knot
//     vector that has the moved knots at their breakpoint, so up to the rounding of 1 to 3
//     `h = f~ g~` and `h - f g = (f~ - f) g~ + f (g~ - g)`, with `|g~| <= M_g` (a convex
//     combination of the control points). The change of `f` is bounded for a degree `p >= 1`, a
//     moved knot of multiplicity at most `p` (one of `p + 1` is a jump, and the move shifts the
//     jump) and a point `s` off the interval the knot moved over. de Boor's algorithm gives
//     `f(s)`, with `s` in the element `mu`, in `p` levels `d_i = (1 - a) d_{i-1} + a d_i`, with
//     `a = (s - t_i) / (t_j - t_i)` in `[0, 1]` and `t_j` the knot `p + 1 - level` places above
//     `t_i`. Each `d` is the polar form `F` of the element's polynomial at `p` arguments (knots
//     and `s`), so the two inputs of a level differ by `(t_j - t_i)` times the slope of `F` in the
//     argument they differ in, `G / p`, with `G` the polar form of the derivative at the other
//     arguments. Knots moved by at most `delta` change `a` by `-((1 - a) delta_i + a delta_j) /
//     (t_j - t_i)`, at most `delta / (t_j - t_i)` in modulus, so `t_j - t_i` cancels: the level
//     adds at most `delta |G| / p` to the change of `f(s)`, and the later levels pass it on by
//     convex weights. `G` at the arguments of a level is an intermediate value of de Boor's
//     algorithm for the derivative, whose control points are the textbook
//     `c'_k = p (c_{k+1} - c_k) / (t_{k+p+1} - t_{k+1})`, so `|G| <= max |c'_k|` over the `p`
//     control points `k = mu - p, ..., mu - 1` of the element. The `p` levels add up to, to first
//     order in `delta`, in the sup norm over the coordinates (a rational operand's weight
//     included),
//         |f~(s) - f(s)| <= delta_f D_f(s),   D_f(s) = max_{k = mu - p, ..., mu - 1} max_c |c'_k|,
//     and `f~ g~ - f g` differs by at most `delta_f D_f(s) S_g + S_f delta_g D_g(s)`, which
//     `move_bound` adds to `K u S`. The terms beyond first order in `delta` are not bounded here
//     (observed, not proved: the bound stood on random knots and control points in exact
//     arithmetic, at moves far above these cases'). `delta` is the largest distance a knot of the
//     operand moved:
//     `(n + 1) ulp / 2` for a merged pair `n` ulps of its lower knot apart (`n / 2` to the
//     midpoint, and a half ulp more for the rounding of the sum when `n` is odd), and the
//     distance to the end for a knot absorbed into the start class.
// The derived `K` is under the conservative tier of `pantr::tolerance` (`4096 eps(T) = 8192 u`)
// for every case below. `derivative_bounds` adds the tier itself for the degree-keeping
// derivatives, the bound the derivative tests assert for that quantity.
#include <doctest/doctest.h>

#include "bspline_test_support.hpp"

#include <pantr/bspline/bspline.hpp>
#include <pantr/bspline/derivative.hpp>
#include <pantr/bspline/derivative_rational.hpp>
#include <pantr/bspline/product.hpp>
#include <pantr/core/errors.hpp>
#include <pantr/core/ndarray.hpp>
#include <pantr/linalg/banded_lstsq.hpp>
#include <pantr/linalg/dense.hpp>
#include <pantr/tolerance.hpp>

#include <Eigen/Core>
#include <Eigen/SVD>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace bs = pantr::bspline;
namespace la = pantr::linalg;
namespace oracle = bspline_oracle;
using bspline_test::cast_all;
using bspline_test::clamped;
using bspline_test::Dir;
using bspline_test::insert_in;
using bspline_test::knots_of;
using bspline_test::make_spline;
using bspline_test::message_of;
using bspline_test::periodic_knots;
using bspline_test::sp;
using oracle::Rational;

namespace {

template <class T>
double unit_roundoff() {
  return 0.5 * static_cast<double>(std::numeric_limits<T>::epsilon());
}

Rational abs_of(Rational v) {
  if (v < 0) {
    v = -v;
  }
  return v;
}

/// A periodic knot vector on `[0, 1]` with the given seam multiplicity and interior breakpoints
/// (repeated for multiplicity), with the `degree + 1 - seam` ghost knots on each side that continue
/// the pattern by the period 1.
std::vector<double> periodic_seam_knots(int degree, int seam, const std::vector<double>& interior) {
  std::vector<double> tile(static_cast<std::size_t>(seam), 0.0);
  tile.insert(tile.end(), interior.begin(), interior.end());
  std::vector<double> seq;
  for (int shift = -4; shift <= 4; ++shift) {
    for (const double k : tile) {
      seq.push_back(k + static_cast<double>(shift));
    }
  }
  const auto first = std::find(seq.begin(), seq.end(), 0.0) - seq.begin();
  const auto last = std::find(seq.begin(), seq.end(), 1.0) - seq.begin();
  const std::ptrdiff_t ghost = degree + 1 - seam;
  return std::vector<double>(seq.begin() + (first - ghost), seq.begin() + (last + seam + ghost));
}

/// `count + 1` equally spaced knots `lo, lo + h, ...`, an unclamped vector.
std::vector<double> equispaced(double lo, double h, int count) {
  std::vector<double> k;
  for (int i = 0; i <= count; ++i) {
    k.push_back(lo + h * static_cast<double>(i));
  }
  return k;
}

/// A B-spline of the given control points, flat and row-major, over one direction.
template <class T>
bs::Bspline<T> curve(const Dir& dir, const std::vector<double>& cps, bool rational) {
  const std::vector<T> flat = cast_all<T>(cps);
  return bs::Bspline<T>(bspline_test::space_of<T>({dir}), sp(flat), rational);
}

/// An interior breakpoint of a direction with its multiplicity.
struct Break {
  double knot;
  std::int64_t mult;
};

template <class T>
std::vector<Break> interior_structure(const bs::BsplineSpace1D<T>& s) {
  const auto [knots, mults] = s.unique_knots_and_multiplicity(true);
  std::vector<Break> out;
  for (std::size_t i = 1; i + 1 < knots.size(); ++i) {
    out.push_back({static_cast<double>(knots[i]), mults[i]});
  }
  return out;
}

/// The multiplicities of the first and of the last domain end of a direction.
template <class T>
std::pair<std::int64_t, std::int64_t> end_multiplicities(const bs::BsplineSpace1D<T>& s) {
  const auto mults = s.unique_knots_and_multiplicity(true).second;
  return {mults.front(), mults.back()};
}

void expect_structure(const std::vector<Break>& got, const std::vector<Break>& want,
                      double knot_tol) {
  REQUIRE(got.size() == want.size());
  for (std::size_t i = 0; i < got.size(); ++i) {
    CAPTURE(i);
    CHECK(std::abs(got[i].knot - want[i].knot) <= knot_tol);
    CHECK(got[i].mult == want[i].mult);
  }
}

using Domain = std::pair<double, double>;

/// The space of one direction, by value (a handle on a shared representation).
template <class T>
bs::BsplineSpace1D<T> dir_space(const bs::Bspline<T>& b, std::size_t d) {
  return b.space().spaces()[d];
}

template <class T>
std::vector<Domain> domains_of(const bs::Bspline<T>& b) {
  std::vector<Domain> out;
  for (std::size_t d = 0; d < b.dim(); ++d) {
    const auto dom = dir_space<T>(b, d).domain();
    out.emplace_back(static_cast<double>(dom.first), static_cast<double>(dom.second));
  }
  return out;
}

/// The tensor grid of every `step`-th of the eight sample points (`bspline_test::sample_points`:
/// none is a knot of the dyadic meshes used here) of each direction's domain.
std::vector<std::vector<Rational>> grid_of(const std::vector<Domain>& doms, std::size_t step) {
  std::vector<std::vector<Rational>> points(1);
  for (const Domain& dom : doms) {
    const std::vector<Rational> all =
        bspline_test::sample_points(oracle::exact(dom.first), oracle::exact(dom.second));
    std::vector<std::vector<Rational>> next;
    for (const auto& prefix : points) {
      for (std::size_t i = 0; i < all.size(); i += step) {
        std::vector<Rational> x = prefix;
        x.push_back(all[i]);
        next.push_back(std::move(x));
      }
    }
    points = std::move(next);
  }
  return points;
}

/// The homogeneous coordinates of the product of two splines at a point, from their exact values:
/// the coordinates multiply pairwise and the weights multiply, an absent weight being 1.
std::vector<Rational> product_of(const std::vector<Rational>& fv, bool f_rational,
                                 const std::vector<Rational>& gv, bool g_rational) {
  const bool rational = f_rational || g_rational;
  const std::size_t rank = fv.size() - (f_rational ? 1 : 0);
  std::vector<Rational> out;
  for (std::size_t c = 0; c < rank; ++c) {
    out.push_back(fv[c] * gv[c]);
  }
  if (rational) {
    out.push_back((f_rational ? fv[rank] : Rational(1)) * (g_rational ? gv[rank] : Rational(1)));
  }
  return out;
}

/// The largest difference, over the grid and the homogeneous coordinates, between the exact value
/// of `h` and the product of the exact values of `f` and `g`.
template <class T>
double product_error(const bs::Bspline<T>& f, const bs::Bspline<T>& g, const bs::Bspline<T>& h,
                     std::size_t step) {
  REQUIRE(h.dim() == f.dim());
  double worst = 0.0;
  for (const std::vector<Rational>& x : grid_of(domains_of(h), step)) {
    const std::vector<Rational> want = product_of(oracle::exact_value<T>(f, x), f.rational(),
                                                  oracle::exact_value<T>(g, x), g.rational());
    const std::vector<Rational> got = oracle::exact_value<T>(h, x);
    REQUIRE(got.size() == want.size());
    for (std::size_t c = 0; c < got.size(); ++c) {
      worst = (std::max)(worst, static_cast<double>(abs_of(got[c] - want[c])));
    }
  }
  return worst;
}

/// How the product's control points are reached from the Bezier form (stage 3 of the header).
enum class Route : std::uint8_t {
  bezier,     ///< No change of representation: every multiplicity is its Bezier value.
  projected,  ///< A least-squares change of representation onto the minimal knots.
  converted,  ///< Also a periodic or unclamped direction.
};

/// `K` of the file header for operands of the given degrees, in units of `u S`: the count `e` of
/// stages 1 and 2, then one pass of stage 3 per least-squares change of representation,
/// `K -> 2 K + c` with `c = 12 r + 3` (`(6 r + 1)` roundings of a refinement-matrix entry times the
/// admitted basis-condition constant 2, plus the final rounding to `T`; `r` the largest product
/// degree). A multi-direction product projects each direction that needs it (at most `dim` passes);
/// a converted direction costs one more, and its operands' conversion to open form doubles the
/// refinement count of stage 1.
double product_units(const std::vector<std::size_t>& p, const std::vector<std::size_t>& q,
                     Route route, std::size_t converted_dirs) {
  const std::size_t dim = p.size();
  double refine = 0.0;
  double terms = 1.0;
  std::size_t top = 0;
  for (std::size_t d = 0; d < dim; ++d) {
    refine += (6.0 * static_cast<double>(p[d]) + 1.0) + (6.0 * static_cast<double>(q[d]) + 1.0);
    terms *= static_cast<double>((std::min)(p[d], q[d]) + 1);
    top = (std::max)(top, p[d] + q[d]);
  }
  if (route == Route::converted) {
    refine *= 2.0;
  }
  const double c = 12.0 * static_cast<double>(top) + 3.0;
  std::size_t passes = 0;
  if (route != Route::bezier) {
    passes = dim + (route == Route::converted ? converted_dirs : 0);
  }
  double units = refine + 3.0 * static_cast<double>(dim) + 2.0 + terms;
  for (std::size_t i = 0; i < passes; ++i) {
    units = 2.0 * units + c;
  }
  return units;
}

/// The number of directions of a spline that are not open (periodic or unclamped).
template <class T>
std::size_t nonopen_directions(const bs::Bspline<T>& b) {
  std::size_t count = 0;
  for (std::size_t d = 0; d < b.dim(); ++d) {
    if (!dir_space<T>(b, d).has_open_knots()) {
      ++count;
    }
  }
  return count;
}

/// `S_f = max(1, M_f)` of the file header: the largest stored coordinate of `b`, at least 1.
template <class T>
double operand_scale(const bs::Bspline<T>& b) {
  return (std::max)(1.0, oracle::max_abs_control_point<T>(b));
}

/// How far the merge moved the knots of each operand of a one-direction product (stage 4 of the
/// file header): the largest distance, in the parameter, that a knot of `f` and one of `g` moved
/// to reach its breakpoint. Zero for an operand none of whose knots moved.
struct KnotMoves {
  double f = 0.0;
  double g = 0.0;
};

/// `D(s)` of the file header: the largest modulus, over the coordinates, of the control points
/// `p (c_{k+1} - c_k) / (t_{k+p+1} - t_{k+1})`, `k = mu - p, ..., mu - 1`, of the derivative of the
/// one-direction spline `b` that act on the element `mu` of `x`. The knots and control points are
/// read exactly, and the span by the oracle's rule, so the bound rests on nothing of the library.
template <class T>
double derivative_control_bound(const bs::Bspline<T>& b, const Rational& x) {
  REQUIRE(b.dim() == 1);
  const bs::BsplineSpace1D<T> space = dir_space<T>(b, 0);
  REQUIRE(space.degree() >= 1);  // a degree-0 move is a jump, which stage 4 does not bound
  const auto p = static_cast<std::size_t>(space.degree());
  const std::vector<Rational> t = oracle::exact_knots<T>(space.knots());
  const std::size_t mu = oracle::span_of(t, space.degree(), x);
  const std::size_t cols = b.cp_size();
  const std::span<const T> c = b.control_points();
  Rational worst = 0;
  for (std::size_t k = mu - p; k < mu; ++k) {
    const Rational width = t[k + p + 1] - t[k + 1];
    REQUIRE(width > 0);
    for (std::size_t col = 0; col < cols; ++col) {
      const Rational rise = oracle::exact(static_cast<double>(c[(k + 1) * cols + col])) -
                            oracle::exact(static_cast<double>(c[k * cols + col]));
      worst = (std::max)(worst, abs_of(Rational(static_cast<long long>(p)) * rise / width));
    }
  }
  return static_cast<double>(worst);
}

/// The stage 4 term of the file header: the largest over the grid of `product_error` (`step`) of
/// `delta_f D_f(s) S_g + S_f delta_g D_g(s)`. Zero, with nothing read, where no knot moved.
template <class T>
double move_bound(const bs::Bspline<T>& f, const bs::Bspline<T>& g, const bs::Bspline<T>& h,
                  const KnotMoves& moves, std::size_t step) {
  if (moves.f == 0.0 && moves.g == 0.0) {
    return 0.0;
  }
  REQUIRE(f.dim() == 1);
  REQUIRE(g.dim() == 1);
  double worst = 0.0;
  for (const std::vector<Rational>& x : grid_of(domains_of(h), step)) {
    const double from_f = moves.f == 0.0 ? 0.0 : moves.f * derivative_control_bound<T>(f, x[0]);
    const double from_g = moves.g == 0.0 ? 0.0 : moves.g * derivative_control_bound<T>(g, x[0]);
    worst = (std::max)(worst, from_f * operand_scale<T>(g) + operand_scale<T>(f) * from_g);
  }
  return worst;
}

/// The bound `K u S` of the file header on the value error of `h = multiply(f, g)`, plus its
/// stage 4 term for the knots the case says were moved (none by default, as in a case with no two
/// knots closer than the merge tolerance and no knot absorbed into an end).
template <class T>
double product_bound(const bs::Bspline<T>& f, const bs::Bspline<T>& g, const bs::Bspline<T>& h,
                     Route route, std::size_t step = 1, const KnotMoves& moves = {}) {
  const double rounding = product_units(f.degrees(), g.degrees(), route, nonopen_directions<T>(h)) *
                          unit_roundoff<T>() * operand_scale<T>(f) * operand_scale<T>(g);
  return rounding + move_bound<T>(f, g, h, moves, step);
}

template <class T>
void expect_product_values(const bs::Bspline<T>& f, const bs::Bspline<T>& g,
                           const bs::Bspline<T>& h, Route route, std::size_t step = 1,
                           const KnotMoves& moves = {}) {
  const double err = product_error<T>(f, g, h, step);
  const double bound = product_bound<T>(f, g, h, route, step, moves);
  CAPTURE(err);
  CAPTURE(bound);
  CAPTURE(moves.f);
  CAPTURE(moves.g);
  CHECK(err <= bound);
}

struct Kind {
  bool f_rational;
  bool g_rational;
};

const std::array<Kind, 4> kKinds = {Kind{false, false}, Kind{true, true}, Kind{true, false},
                                    Kind{false, true}};

/// A 1D case: two directions and the interior structure of their product, worked by hand with
/// `m_h = max(m_f + q, m_g + p)` over the operands carrying the breakpoint (`r = p + q`).
struct Case1 {
  const char* name;
  Dir f;
  Dir g;
  std::vector<Break> want;
  Route route;
};

const std::vector<Case1>& open_cases() {
  static const std::vector<Case1> cases = {
      // r = 4. 0.25 only in f: 1 + 2; 0.5 in both: max(1 + 2, 1 + 2); 0.75 only in g: 1 + 2.
      {"two meshes, one shared knot",
       {clamped(2, {0.25, 0.5}), 2},
       {clamped(2, {0.5, 0.75}), 2},
       {{0.25, 3}, {0.5, 3}, {0.75, 3}},
       Route::projected},
      // r = 4, p = 3, q = 1. 0.5 only in f: m_f + q = 2. 0.75 only in g: m_g + p = 4.
      {"cubic by linear, a knot each",
       {clamped(3, {0.5}), 3},
       {clamped(1, {0.75}), 1},
       {{0.5, 2}, {0.75, 4}},
       Route::projected},
      // r = 4. 0.5 in both: max(2 + 2, 1 + 2) = 4, a C^0 product of C^0 and C^1.
      {"C0 by C1 at one knot",
       {clamped(2, {0.5, 0.5}), 2},
       {clamped(2, {0.5}), 2},
       {{0.5, 4}},
       Route::bezier},
      // r = 4. 0.5 only in f, with m_f = 3 = p + 1 (C^-1): 3 + 2 = 5 = r + 1, a C^-1 product.
      {"C-1 by smooth",
       {clamped(2, {0.5, 0.5, 0.5}), 2},
       {clamped(2, {}), 2},
       {{0.5, 5}},
       Route::bezier},
      // r = 4, p = 1, q = 3. 0.5 only in f: 1 + 3 = 4 = r, a C^0 product.
      {"linear kink by cubic",
       {clamped(1, {0.5}), 1},
       {clamped(3, {}), 3},
       {{0.5, 4}},
       Route::bezier},
      // r = 2, p = 0, q = 2. 0.5 only in f with m_f = 1 = p + 1: 1 + 2 = 3 = r + 1 (C^-1).
      // 0.25 only in g: m_g + p = 1 + 0 = 1, a C^1 breakpoint of a quadratic.
      {"degree 0 by quadratic",
       {clamped(0, {0.5}), 0},
       {clamped(2, {0.25}), 2},
       {{0.25, 1}, {0.5, 3}},
       Route::projected},
      // r = 4, one Bezier element each.
      {"no interior knot", {clamped(2, {}), 2}, {clamped(2, {}), 2}, {}, Route::bezier},
      // r = 5. 0.25: max(2 + 2, 1 + 3) = 4. 0.5: max(1 + 2, 2 + 3) = 5 (C^0).
      {"different multiplicities at two shared knots",
       {clamped(3, {0.25, 0.25, 0.5}), 3},
       {clamped(2, {0.25, 0.5, 0.5}), 2},
       {{0.25, 4}, {0.5, 5}},
       Route::projected},
      // r = 5. 0.25 and 0.75 only in f: 1 + 3. 0.5 in both: max(1 + 3, 1 + 2).
      {"quadratic by cubic",
       {clamped(2, {0.25, 0.5, 0.75}), 2},
       {clamped(3, {0.5}), 3},
       {{0.25, 4}, {0.5, 4}, {0.75, 4}},
       Route::projected},
  };
  return cases;
}

}  // namespace

TEST_CASE_TEMPLATE("product: polynomial identities in the Bernstein basis", T, double, float) {
  // Oracle: closed forms. The data are small dyadic numbers and the inverse binomials involved
  // (1 and 1/2) are exact, so the control points are exact in either precision and are compared
  // for equality.
  const Dir lin{clamped(1, {}), 1};
  const Dir quad{clamped(2, {}), 2};
  const auto control_points = [](const bs::Bspline<T>& b) {
    return std::vector<T>(b.control_points().begin(), b.control_points().end());
  };
  // t * t = t^2, whose Bernstein coefficients are (0, 0, 1).
  const bs::Bspline<T> t = curve<T>(lin, {0.0, 1.0}, false);
  CHECK(control_points(bs::multiply<T>(t, t)) == cast_all<T>({0.0, 0.0, 1.0}));
  // t * (1 - t) = (0, 1/2, 0).
  const bs::Bspline<T> one_minus_t = curve<T>(lin, {1.0, 0.0}, false);
  CHECK(control_points(bs::multiply<T>(t, one_minus_t)) == cast_all<T>({0.0, 0.5, 0.0}));
  // (1 + t)(1 - t) = 1 - t^2 = (1, 1, 0).
  const bs::Bspline<T> one_plus_t = curve<T>(lin, {1.0, 2.0}, false);
  CHECK(control_points(bs::multiply<T>(one_plus_t, one_minus_t)) == cast_all<T>({1.0, 1.0, 0.0}));
  // t * t^2 = t^3: the degrees add, (0, 0, 0, 1).
  const bs::Bspline<T> t_squared = curve<T>(quad, {0.0, 0.0, 1.0}, false);
  const bs::Bspline<T> cube = bs::multiply<T>(t, t_squared);
  CHECK(cube.degrees()[0] == 3);
  CHECK(control_points(cube) == cast_all<T>({0.0, 0.0, 0.0, 1.0}));
  // The product commutes.
  CHECK(control_points(bs::multiply<T>(t_squared, t)) == control_points(cube));
}

TEST_CASE_TEMPLATE("product: the constant one multiplies to the operand itself", T, double, float) {
  // Oracle: the multiplicative identity. 1 has degree 0 and no interior knot, so the minimal
  // product space is the operand's own: same degree, same knot vector (a larger multiplicity
  // rule would give a larger one), and the control points are the operand's up to rounding.
  const Dir dir{clamped(3, {0.25, 0.5, 0.5}), 3};
  const bs::Bspline<T> f = make_spline<T>({dir}, 2, false, 5U);
  const bs::Bspline<T> one = curve<T>({clamped(0, {}), 0}, {1.0, 1.0}, false);  // one row, rank 2
  for (const bool one_first : {false, true}) {
    CAPTURE(one_first);
    const bs::Bspline<T> h = one_first ? bs::multiply<T>(one, f) : bs::multiply<T>(f, one);
    CHECK(h.degrees()[0] == 3);
    CHECK(knots_of<T>(h, 0) == knots_of<T>(f, 0));
    REQUIRE(h.control_points().size() == f.control_points().size());
    const double bound = product_bound<T>(f, one, h, Route::projected);
    for (std::size_t i = 0; i < h.control_points().size(); ++i) {
      CHECK(std::abs(static_cast<double>(h.control_points()[i]) -
                     static_cast<double>(f.control_points()[i])) <= bound);
    }
  }
}

TEST_CASE_TEMPLATE("product: exact-rational values, one direction", T, double, float) {
  // Oracle: exact-rational evaluation of f, g and h at exact rational points; h(x) = f(x) g(x).
  // Bound: product_bound (file header). Non-rational and rational operands, in every pairing.
  for (const Case1& c : open_cases()) {
    for (const Kind kind : kKinds) {
      CAPTURE(c.name);
      CAPTURE(kind.f_rational);
      CAPTURE(kind.g_rational);
      const bs::Bspline<T> f = make_spline<T>({c.f}, 2, kind.f_rational, 11U);
      const bs::Bspline<T> g = make_spline<T>({c.g}, 2, kind.g_rational, 23U);
      const bs::Bspline<T> h = bs::multiply<T>(f, g);
      CHECK(h.rational() == (kind.f_rational || kind.g_rational));
      CHECK(h.rank() == 2);
      expect_product_values<T>(f, g, h, c.route);
    }
  }
}

TEST_CASE_TEMPLATE("product: the product knot vector is the minimal one", T, double, float) {
  // Oracle: the tabulated multiplicities of open_cases() (worked by hand from the Curry-Schoenberg
  // rule), degree p + q, open ends. The values are also checked: a smaller multiplicity than the
  // minimal one cannot carry the product.
  for (const Case1& c : open_cases()) {
    CAPTURE(c.name);
    const bs::Bspline<T> f = make_spline<T>({c.f}, 1, false, 3U);
    const bs::Bspline<T> g = make_spline<T>({c.g}, 1, false, 4U);
    const bs::Bspline<T> h = bs::multiply<T>(f, g);
    const bs::BsplineSpace1D<T> s = dir_space<T>(h, 0);
    CHECK(s.degree() == c.f.degree + c.g.degree);
    CHECK(s.has_open_knots());
    CHECK_FALSE(s.periodic());
    expect_structure(interior_structure<T>(s), c.want, 0.0);
    CHECK(end_multiplicities<T>(s) ==
          std::make_pair(std::int64_t{s.degree()} + 1, std::int64_t{s.degree()} + 1));
    CHECK(domains_of(h) == domains_of(f));
    expect_product_values<T>(f, g, h, c.route);
  }
}

/// An N-D case: one `Case1`-like pair of directions per parametric direction.
struct CaseN {
  const char* name;
  std::vector<Dir> f;
  std::vector<Dir> g;
  std::vector<std::vector<Break>> want;
  Route route;
  std::size_t step;  ///< Every `step`-th sample point per direction is compared.
};

const std::vector<CaseN>& surface_cases() {
  static const std::vector<CaseN> cases = {
      // Direction 0: r = 3. 0.25 only in g: m_g + p = 1 + 2 = 3; 0.5 in both: max(1 + 1, 1 + 2).
      // Direction 1: r = 3. 0.5 only in g: m_g + p = 1 + 1 = 2.
      {"knots one operand lacks, in both directions",
       {{clamped(2, {0.5}), 2}, {clamped(1, {}), 1}},
       {{clamped(1, {0.25, 0.5}), 1}, {clamped(2, {0.5}), 2}},
       {{{0.25, 3}, {0.5, 3}}, {{0.5, 2}}},
       Route::projected,
       2},
      // Direction 0: f is C^-1 at 0.5 (m = 3 = p + 1): 3 + 2 = 5 = r + 1. Direction 1: r = 3.
      // 0.25 only in f: 1 + 1 = 2; 0.75 only in g: 1 + 2 = 3.
      {"a discontinuous direction beside a smooth one",
       {{clamped(2, {0.5, 0.5, 0.5}), 2}, {clamped(2, {0.25}), 2}},
       {{clamped(2, {}), 2}, {clamped(1, {0.75}), 1}},
       {{{0.5, 5}}, {{0.25, 2}, {0.75, 3}}},
       Route::projected,
       2},
      // Direction 0: r = 3, 0.5 in both: max(1 + 2, 1 + 1) = 3 = r. Direction 1: single elements.
      // Nothing is projected.
      {"every direction already at its Bezier multiplicity",
       {{clamped(1, {0.5}), 1}, {clamped(3, {}), 3}},
       {{clamped(2, {0.5}), 2}, {clamped(3, {}), 3}},
       {{{0.5, 3}}, {}},
       Route::bezier,
       2},
  };
  return cases;
}

TEST_CASE_TEMPLATE("product: exact-rational values, two directions", T, double, float) {
  // Oracle: exact-rational evaluation of f, g and h on a tensor grid of exact points. The
  // multi-direction path of `multiply` is its own code (the tensor-product Bernstein formula, a
  // projection in each direction that needs it).
  for (const CaseN& c : surface_cases()) {
    for (const Kind kind : kKinds) {
      CAPTURE(c.name);
      CAPTURE(kind.f_rational);
      CAPTURE(kind.g_rational);
      const bs::Bspline<T> f = make_spline<T>(c.f, 1, kind.f_rational, 31U);
      const bs::Bspline<T> g = make_spline<T>(c.g, 1, kind.g_rational, 47U);
      const bs::Bspline<T> h = bs::multiply<T>(f, g);
      CHECK(h.rational() == (kind.f_rational || kind.g_rational));
      expect_product_values<T>(f, g, h, c.route, c.step);
    }
  }
}

TEST_CASE_TEMPLATE("product: the product knot vectors are minimal in every direction", T, double,
                   float) {
  // Oracle: the multiplicities tabulated by hand in surface_cases(), per direction.
  for (const CaseN& c : surface_cases()) {
    CAPTURE(c.name);
    const bs::Bspline<T> f = make_spline<T>(c.f, 1, false, 5U);
    const bs::Bspline<T> g = make_spline<T>(c.g, 1, false, 6U);
    const bs::Bspline<T> h = bs::multiply<T>(f, g);
    REQUIRE(h.dim() == c.f.size());
    for (std::size_t d = 0; d < h.dim(); ++d) {
      CAPTURE(d);
      const bs::BsplineSpace1D<T> s = dir_space<T>(h, d);
      CHECK(s.degree() == c.f[d].degree + c.g[d].degree);
      CHECK(s.has_open_knots());
      expect_structure(interior_structure<T>(s), c.want[d], 0.0);
    }
  }
}

TEST_CASE_TEMPLATE("product: exact-rational values, three directions", T, double, float) {
  // Oracle: exact-rational evaluation, on three points per direction. Three directions exercise
  // the element odometer and the box copies beyond what a surface does.
  const std::vector<Dir> df = {{clamped(1, {0.5}), 1}, {clamped(1, {}), 1}, {clamped(2, {}), 2}};
  const std::vector<Dir> dg = {{clamped(1, {}), 1}, {clamped(2, {0.5}), 2}, {clamped(1, {0.5}), 1}};
  const bs::Bspline<T> f = make_spline<T>(df, 1, false, 9U);
  const bs::Bspline<T> g = make_spline<T>(dg, 1, false, 10U);
  const bs::Bspline<T> h = bs::multiply<T>(f, g);
  // Direction 0: 0.5 only in f, 1 + 1 = 2 = r. Direction 1: 0.5 only in g, 1 + 1 = 2 < r = 3.
  // Direction 2: 0.5 only in g, 1 + 2 = 3 = r.
  expect_structure(interior_structure<T>(dir_space<T>(h, 0)), {{0.5, 2}}, 0.0);
  expect_structure(interior_structure<T>(dir_space<T>(h, 1)), {{0.5, 2}}, 0.0);
  expect_structure(interior_structure<T>(dir_space<T>(h, 2)), {{0.5, 3}}, 0.0);
  expect_product_values<T>(f, g, h, Route::projected, 3);
}

enum class Boundary : std::uint8_t { open, periodic, unclamped };

/// A boundary case: the product of two directions must have the given boundary form, the interior
/// multiplicities worked by hand (`r = p + q`), and, for a periodic or an unclamped result, the
/// multiplicities of the domain start and end: each `max(m_f + q, m_g + p)` over the operands'
/// multiplicities there (1 for the simple ends used here; the seam multiplicity for a periodic
/// operand, at both ends).
struct BoundaryCase {
  const char* name;
  Dir f;
  Dir g;
  Boundary want;
  std::vector<Break> interior;
  std::pair<std::int64_t, std::int64_t> ends;
  Route route;
};

const Dir kOpen2{clamped(2, {0.25, 0.5, 0.75}), 2};
const Dir kOpen3{clamped(3, {0.5}), 3};
const Dir kPer2{periodic_knots(4, 2), 2, true};
const Dir kPer3{periodic_knots(4, 3), 3, true};
const Dir kUnc2{equispaced(-0.5, 0.25, 8), 2};
const Dir kUnc3{equispaced(-0.75, 0.25, 10), 3};
// Domain [0, 1], the left end a double knot.
const Dir kUncAsym{{-0.5, 0.0, 0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5}, 2};
// Domain [0, 1], both ends double knots.
const Dir kUncBoth{{-0.25, 0.0, 0.0, 0.25, 0.5, 0.75, 1.0, 1.0, 1.25}, 2};

const std::vector<BoundaryCase>& boundary_cases() {
  static const Dir per2_c0_seam{periodic_seam_knots(2, 2, {0.25, 0.5, 0.75}), 2, true};
  static const Dir per1_coarse{periodic_seam_knots(1, 1, {0.5}), 1, true};
  static const std::vector<BoundaryCase> cases = {
      // r = 5. 0.25 only in f: 1 + 3; 0.5 in both: max(1 + 3, 1 + 2); 0.75 only in f: 1 + 3.
      {"open by open",
       kOpen2,
       kOpen3,
       Boundary::open,
       {{0.25, 4}, {0.5, 4}, {0.75, 4}},
       {6, 6},
       Route::projected},
      // r = 5. Every breakpoint in both: max(1 + 3, 1 + 2) = 4. Seam: max(1 + 3, 1 + 2) = 4.
      {"periodic by periodic",
       kPer2,
       kPer3,
       Boundary::periodic,
       {{0.25, 4}, {0.5, 4}, {0.75, 4}},
       {4, 4},
       Route::converted},
      // r = 5, p = 3, q = 2. Breakpoints: max(1 + 2, 1 + 3) = 4. Seam: max(1 + 2, 2 + 3) = 5, a
      // C^0 seam of the product.
      {"periodic by periodic with a C0 seam in one",
       kPer3,
       per2_c0_seam,
       Boundary::periodic,
       {{0.25, 4}, {0.5, 4}, {0.75, 4}},
       {5, 5},
       Route::converted},
      // r = 3, p = 2, q = 1. 0.25 and 0.75 only in f: 1 + 1 = 2; 0.5 in both: max(1 + 1, 1 + 2).
      // Seam: max(1 + 1, 1 + 2) = 3.
      {"periodic by periodic on different meshes",
       kPer2,
       per1_coarse,
       Boundary::periodic,
       {{0.25, 2}, {0.5, 3}, {0.75, 2}},
       {3, 3},
       Route::converted},
      // r = 5. Breakpoints max(1 + 3, 1 + 2) = 4. Ends: max(1 + 3, 1 + 2) = 4 on both sides.
      {"periodic by unclamped",
       kPer2,
       kUnc3,
       Boundary::unclamped,
       {{0.25, 4}, {0.5, 4}, {0.75, 4}},
       {4, 4},
       Route::converted},
      {"unclamped by periodic",
       kUnc3,
       kPer2,
       Boundary::unclamped,
       {{0.25, 4}, {0.5, 4}, {0.75, 4}},
       {4, 4},
       Route::converted},
      {"unclamped by unclamped",
       kUnc2,
       kUnc3,
       Boundary::unclamped,
       {{0.25, 4}, {0.5, 4}, {0.75, 4}},
       {4, 4},
       Route::converted},
      // The ends of the unclamped operand kUncAsym have multiplicity 2 on the left and 1 on the
      // right (kUnc3: 1 and 1). p = 2, q = 3. Left: max(2 + 3, 1 + 2) = 5. Right: max(1 + 3, 1 + 2)
      // = 4. Each end keeps its own (the previous release gave both the smaller, 4, and lost the
      // product near the end needing more where a knot lies a few eps inside it).
      {"unclamped by unclamped, a double knot at one end",
       kUncAsym,
       kUnc3,
       Boundary::unclamped,
       {{0.25, 4}, {0.5, 4}, {0.75, 4}},
       {5, 4},
       Route::converted},
      // kUncBoth has multiplicity 2 on both ends: left max(2 + 3, 1 + 2) = 5, right the same.
      {"unclamped by unclamped, double knots at both ends",
       kUncBoth,
       kUnc3,
       Boundary::unclamped,
       {{0.25, 4}, {0.5, 4}, {0.75, 4}},
       {5, 5},
       Route::converted},
      {"unclamped, a double knot at one end, by unclamped",
       kUnc3,
       kUncAsym,
       Boundary::unclamped,
       {{0.25, 4}, {0.5, 4}, {0.75, 4}},
       {5, 4},
       Route::converted},
      // Either operand open gives an open product. r = 5. 0.25 and 0.75 only in the non-open
      // operand: 1 + 3 (its partner's degree); 0.5 in both: max(1 + 3, 1 + 2) = 4.
      {"open by periodic",
       kOpen3,
       kPer2,
       Boundary::open,
       {{0.25, 4}, {0.5, 4}, {0.75, 4}},
       {6, 6},
       Route::converted},
      {"periodic by open",
       kPer2,
       kOpen3,
       Boundary::open,
       {{0.25, 4}, {0.5, 4}, {0.75, 4}},
       {6, 6},
       Route::converted},
      {"open by unclamped",
       kOpen3,
       kUnc2,
       Boundary::open,
       {{0.25, 4}, {0.5, 4}, {0.75, 4}},
       {6, 6},
       Route::converted},
      {"unclamped by open",
       kUnc2,
       kOpen3,
       Boundary::open,
       {{0.25, 4}, {0.5, 4}, {0.75, 4}},
       {6, 6},
       Route::converted},
  };
  return cases;
}

/// The knots, with repetition, of a list of breakpoints.
std::vector<double> repeated(const std::vector<Break>& interior) {
  std::vector<double> out;
  for (const Break& b : interior) {
    out.insert(out.end(), static_cast<std::size_t>(b.mult), b.knot);
  }
  return out;
}

/// Where the unit-interval cases above are placed: `[a, a + length]`. The second placement has a
/// period other than 1 and an origin other than 0, so that a period read as the right end, or a
/// shift measured from 0, shows.
struct Placement {
  double a;
  double length;
};

const std::array<Placement, 2> kPlacements = {Placement{0.0, 1.0}, Placement{2.0, 4.0}};

/// The direction with every knot `k` sent to `a + length k` (integers or dyadic numbers here).
Dir placed(const Dir& d, const Placement& pl) {
  Dir out = d;
  for (double& k : out.knots) {
    k = pl.a + pl.length * k;
  }
  return out;
}

std::vector<double> placed_knots(std::vector<double> knots, const Placement& pl) {
  for (double& k : knots) {
    k = pl.a + pl.length * k;
  }
  return knots;
}

std::vector<Break> placed_breaks(std::vector<Break> breaks, const Placement& pl) {
  for (Break& b : breaks) {
    b.knot = pl.a + pl.length * b.knot;
  }
  return breaks;
}

template <class T>
void expect_boundary(const bs::BsplineSpace1D<T>& s, Boundary want) {
  switch (want) {
    case Boundary::open:
      CHECK(s.has_open_knots());
      CHECK_FALSE(s.periodic());
      return;
    case Boundary::periodic:
      CHECK(s.periodic());
      CHECK_FALSE(s.has_open_knots());
      return;
    case Boundary::unclamped:
      CHECK_FALSE(s.periodic());
      CHECK_FALSE(s.has_open_knots());
      CHECK_FALSE(s.has_left_end_open());
      CHECK_FALSE(s.has_right_end_open());
      return;
  }
}

TEST_CASE_TEMPLATE("product: each boundary combination gives its boundary form", T, double, float) {
  // Oracle: the tabulated form and multiplicities of boundary_cases() (worked by hand), then
  // exact-rational evaluation of f, g and h over the domain. Open by anything is open; periodic by
  // periodic periodic; every other mix, unclamped. The domain of the product is the operands'.
  for (const Placement pl : kPlacements) {
    for (const BoundaryCase& c : boundary_cases()) {
      CAPTURE(c.name);
      CAPTURE(pl.a);
      const bs::Bspline<T> f = make_spline<T>({placed(c.f, pl)}, 1, false, 13U);
      const bs::Bspline<T> g = make_spline<T>({placed(c.g, pl)}, 1, false, 14U);
      const bs::Bspline<T> h = bs::multiply<T>(f, g);
      const bs::BsplineSpace1D<T> s = dir_space<T>(h, 0);
      const std::int64_t r = c.f.degree + c.g.degree;
      CHECK(s.degree() == r);
      expect_boundary<T>(s, c.want);
      expect_structure(interior_structure<T>(s), placed_breaks(c.interior, pl), 0.0);
      const std::pair<std::int64_t, std::int64_t> ends =
          c.want == Boundary::open ? std::make_pair(r + 1, r + 1) : c.ends;
      CHECK(end_multiplicities<T>(s) == ends);
      CHECK(domains_of(h) == domains_of(f));
      expect_product_values<T>(f, g, h, c.route);
    }
  }
}

TEST_CASE_TEMPLATE("product: a periodic product has the periodic knot vector of its structure", T,
                   double, float) {
  // Oracle: the knot vector rebuilt by hand from the tabulated seam and breakpoints: one period
  // repeated, with `r + 1 - seam` ghost knots each side (integers here, so exact), and the control
  // point count of a periodic space, the sum of the multiplicities over one period. On the unit
  // interval and on `[2, 6]`.
  std::size_t checked = 0;
  for (const Placement pl : kPlacements) {
    for (const BoundaryCase& c : boundary_cases()) {
      if (c.want != Boundary::periodic) {
        continue;
      }
      ++checked;
      CAPTURE(c.name);
      CAPTURE(pl.a);
      const bs::Bspline<T> f = make_spline<T>({placed(c.f, pl)}, 1, false, 15U);
      const bs::Bspline<T> g = make_spline<T>({placed(c.g, pl)}, 1, false, 16U);
      const bs::Bspline<T> h = bs::multiply<T>(f, g);
      const bs::BsplineSpace1D<T> s = dir_space<T>(h, 0);
      const int r = c.f.degree + c.g.degree;
      CHECK(knots_of<T>(h, 0) ==
            cast_all<T>(placed_knots(
                periodic_seam_knots(r, static_cast<int>(c.ends.first), repeated(c.interior)), pl)));
      std::int64_t count = c.ends.first;
      for (const Break& b : c.interior) {
        count += b.mult;
      }
      CHECK(s.num_basis() == count);
      CHECK(h.control_points().size() == static_cast<std::size_t>(count));
    }
  }
  CHECK(checked == 6);  // three periodic cases, two placements
}

TEST_CASE("product: a periodic operand with a C-1 seam is refused at its construction") {
  // A periodic space of positive degree holds its seam at most `degree` times, so no product
  // meets a discontinuous seam: the operand that would carry one, its seam repeated
  // `degree + 1 = 3` times, is refused where it is built.
  const std::vector<double> knots = periodic_seam_knots(2, 3, {0.25, 0.5, 0.75});
  CHECK_THROWS_WITH_AS(
      static_cast<void>(bs::BsplineSpace1D<double>(sp(knots), 2, true)),
      "a periodic space of degree 2 repeats its seam knot 0.0 3 times, more than "
      "degree = 2: the basis is discontinuous (C^-1) at the seam, which a periodic "
      "space cannot represent. Use the open form instead: a non-periodic space, "
      "as to_open_bspline returns.",
      pantr::value_error);
}

TEST_CASE_TEMPLATE("product: periodic operands give a product that closes at the seam", T, double,
                   float) {
  // Oracle: exact-rational values at the two domain ends, where a periodic operand has f(a) =
  // f(b) exactly (the stored control points repeat), so h(a) = f(a) g(a) = h(b) up to the bound.
  // A seam closed in the knot vector but not in the control points, or the reverse, opens here.
  std::size_t checked = 0;
  for (const Placement pl : kPlacements) {
    for (const BoundaryCase& c : boundary_cases()) {
      if (c.want != Boundary::periodic) {
        continue;
      }
      ++checked;
      CAPTURE(c.name);
      CAPTURE(pl.a);
      const bs::Bspline<T> f = make_spline<T>({placed(c.f, pl)}, 2, true, 17U);
      const bs::Bspline<T> g = make_spline<T>({placed(c.g, pl)}, 2, true, 18U);
      const bs::Bspline<T> h = bs::multiply<T>(f, g);
      const std::vector<Rational> a = {oracle::exact(domains_of(f)[0].first)};
      const std::vector<Rational> b = {oracle::exact(domains_of(f)[0].second)};
      REQUIRE(oracle::exact_value<T>(f, a) == oracle::exact_value<T>(f, b));
      REQUIRE(oracle::exact_value<T>(g, a) == oracle::exact_value<T>(g, b));
      const double bound = product_bound<T>(f, g, h, Route::converted);
      const std::vector<Rational> ha = oracle::exact_value<T>(h, a);
      const std::vector<Rational> hb = oracle::exact_value<T>(h, b);
      const std::vector<Rational> want =
          product_of(oracle::exact_value<T>(f, a), true, oracle::exact_value<T>(g, a), true);
      REQUIRE(ha.size() == want.size());
      for (std::size_t k = 0; k < ha.size(); ++k) {
        CAPTURE(k);
        CHECK(static_cast<double>(abs_of(ha[k] - hb[k])) <= 2.0 * bound);
        CHECK(static_cast<double>(abs_of(ha[k] - want[k])) <= bound);
      }
    }
  }
  CHECK(checked == 6);  // three periodic cases, two placements
}

TEST_CASE_TEMPLATE("product: boundary forms in two directions", T, double, float) {
  // Oracle: the tabulated forms per direction and exact-rational evaluation on a tensor grid.
  // Direction 0 periodic by periodic and direction 1 open by open; then direction 0 unclamped by
  // periodic and direction 1 periodic by open, whose product is unclamped in direction 0 and open
  // in direction 1. The directions convert independently.
  struct Surface {
    const char* name;
    Dir f0;
    Dir g0;
    Dir f1;
    Dir g1;
    Boundary want0;
    Boundary want1;
    std::int64_t ends0;
  };
  const std::vector<Surface> surfaces = {
      {"periodic by periodic, open by open", kPer2, kPer3, kOpen2, kOpen3, Boundary::periodic,
       Boundary::open, 4},
      {"unclamped by periodic, periodic by open", kUnc2, kPer2, kPer3, kOpen3, Boundary::unclamped,
       Boundary::open, 3},
  };
  for (const Surface& sf : surfaces) {
    for (const Kind kind : kKinds) {
      CAPTURE(sf.name);
      CAPTURE(kind.f_rational);
      CAPTURE(kind.g_rational);
      // Direction 0 on [2, 6], direction 1 on [-1, 3].
      const Placement p0{2.0, 4.0};
      const Placement p1{-1.0, 4.0};
      const bs::Bspline<T> f =
          make_spline<T>({placed(sf.f0, p0), placed(sf.f1, p1)}, 1, kind.f_rational, 19U);
      const bs::Bspline<T> g =
          make_spline<T>({placed(sf.g0, p0), placed(sf.g1, p1)}, 1, kind.g_rational, 20U);
      const bs::Bspline<T> h = bs::multiply<T>(f, g);
      expect_boundary<T>(dir_space<T>(h, 0), sf.want0);
      expect_boundary<T>(dir_space<T>(h, 1), sf.want1);
      CHECK(end_multiplicities<T>(dir_space<T>(h, 0)) == std::make_pair(sf.ends0, sf.ends0));
      CHECK(domains_of(h) == domains_of(f));
      expect_product_values<T>(f, g, h, Route::converted, 2);
    }
  }
}

TEST_CASE_TEMPLATE("product: knots closer than the tolerance are one breakpoint", T, double,
                   float) {
  // Oracle: tabulated structure. g's double knot sits a quarter of the tolerance from f's simple
  // knot at 0.5 (a few units in the last place): one breakpoint, near 0.5, of multiplicity
  // max(m_f + q, m_g + p) = max(1 + 2, 2 + 3) = 5. Four tolerances away they are two breakpoints:
  // 0.5 only in f, 1 + 2 = 3, and the other only in g, 2 + 3 = 5.
  const Dir fd{clamped(3, {0.5}), 3};
  const bs::Bspline<T> f = make_spline<T>({fd}, 1, false, 7U);
  const double tol = dir_space<T>(f, 0).tolerance();
  for (const double factor : {0.25, 4.0}) {
    CAPTURE(factor);
    const double knot = static_cast<double>(static_cast<T>(0.5 + factor * tol));
    REQUIRE(knot != 0.5);
    const Dir gd{clamped(2, {knot, knot}), 2};
    const bs::Bspline<T> g = make_spline<T>({gd}, 1, false, 8U);
    const bs::Bspline<T> h = bs::multiply<T>(f, g);
    const std::vector<Break> got = interior_structure<T>(dir_space<T>(h, 0));
    if (factor < 1.0) {
      expect_structure(got, {{0.5, 5}}, tol);
    } else {
      expect_structure(got, {{0.5, 3}, {knot, 5}}, tol);
    }
  }
}

TEST_CASE("product: a short direction beside a long one leaves no control point unwritten") {
  // Oracle: determinism. Direction 0's three knots 0.4e-6 apart, in float on [0, 4e-6], are
  // closer than direction 1's tolerance (about 1e-6 on [0, 1]). The previous release grouped every
  // direction's knots at that largest tolerance, which merged them into one class of multiplicity
  // 3 + 1 = 4 in the degree-2 product, whose Bezier form then had a row no element wrote; each
  // direction is now grouped at its own tolerance (the next test checks the values). What is
  // pinned here is that the result depends on the operands only. The heap is first filled with
  // NaN in the sizes the product allocates, so a row left as allocated reads NaN.
  const Dir d0{{0.0, 0.0, 1.5e-6, 1.9e-6, 2.3e-6, 4e-6, 4e-6}, 1};
  const Dir d1{{0.0, 0.0, 1.0, 1.0}, 1};
  const bs::Bspline<float> f = make_spline<float>({d0, d1}, 1, false, 3U);
  const bs::Bspline<float> g = make_spline<float>({d0, d1}, 1, false, 4U);
  {
    std::vector<std::vector<float>> junk;
    for (std::size_t n = 1; n <= 256; ++n) {
      junk.emplace_back(n, std::numeric_limits<float>::quiet_NaN());
    }
  }
  const bs::Bspline<float> h = bs::multiply<float>(f, g);
  for (const float v : h.control_points()) {
    REQUIRE(std::isfinite(v));
  }
}

TEST_CASE("product: a breakpoint above degree + 1 zero-fills the row no element writes") {
  // Oracle: the documented zero, and the exact products at the ends. At degree 0, where a space
  // does not limit a repeat (one of positive degree refuses a class above degree + 1), operands
  // whose interior knot 0.5 repeats twice give the degree-0 product a breakpoint of multiplicity
  // 2 there, one above degree + 1 = 1, so the Bezier form has a row no element writes: row 1,
  // between the two elements, the function of empty support. The heap is first filled with NaN in
  // the sizes the product allocates, so a row left as allocated reads NaN; the row must be zero,
  // and the end rows are the one-rounding products of the operands' end coefficients.
  const Dir d{{0.0, 0.5, 0.5, 1.0}, 0};
  const bs::Bspline<double> f = make_spline<double>({d}, 1, false, 3U);
  const bs::Bspline<double> g = make_spline<double>({d}, 1, false, 4U);
  {
    std::vector<std::vector<double>> junk;
    for (std::size_t n = 1; n <= 256; ++n) {
      junk.emplace_back(n, std::numeric_limits<double>::quiet_NaN());
    }
  }
  const bs::Bspline<double> h = bs::multiply<double>(f, g);
  REQUIRE(interior_structure<double>(dir_space<double>(h, 0)).at(0).mult == 2);
  REQUIRE(h.control_points().size() == 3);
  CHECK(h.control_points()[1] == 0.0);
  CHECK(h.control_points()[0] == f.control_points()[0] * g.control_points()[0]);
  CHECK(h.control_points()[2] == f.control_points()[2] * g.control_points()[2]);
}

TEST_CASE_TEMPLATE("product: a degree-0 double knot times a positive degree drops the extra copy",
                   T, double, float) {
  // Issue #60. A degree-0 operand may repeat a knot (degree 0 is not limited), and its product
  // with a degree-q operand repeats it `2 + q` times at degree `q`, one more than a space of
  // positive degree accepts. The extra copy goes with its function, which is identically zero
  // (all its knots are the one breakpoint): the product constructs, has one control point fewer
  // per such knot in each direction, and its values are those of `f g`. Oracle: the exact values
  // of the operands, multiplied exactly, against the exact value of the product, under the file's
  // derived bound (the Bezier route: no change of representation). Both directions are reduced in
  // the 2D case, so the copy is dropped along either axis of the control net.
  const Dir double0{{0.0, 0.5, 0.5, 1.0}, 0};
  const Dir clamped2{{0.0, 0.0, 0.0, 1.0, 1.0, 1.0}, 2};
  const Dir clamped1{{0.0, 0.0, 1.0, 1.0}, 1};
  for (const bool rational : {false, true}) {
    CAPTURE(rational);
    const bs::Bspline<T> f = make_spline<T>({double0}, 2, false, 41U);
    const bs::Bspline<T> g = make_spline<T>({clamped2}, 2, rational, 42U);
    const bs::Bspline<T> h = bs::multiply<T>(f, g);
    CHECK(knots_of<T>(h, 0) == cast_all<T>({0, 0, 0, 0.5, 0.5, 0.5, 1, 1, 1}));
    CHECK(h.shape()[0] == 6);
    expect_product_values<T>(f, g, h, Route::bezier);

    const bs::Bspline<T> f2 = make_spline<T>({double0, clamped1}, 1, rational, 43U);
    const bs::Bspline<T> g2 = make_spline<T>({clamped2, double0}, 1, false, 44U);
    const bs::Bspline<T> h2 = bs::multiply<T>(f2, g2);
    CHECK(knots_of<T>(h2, 0) == cast_all<T>({0, 0, 0, 0.5, 0.5, 0.5, 1, 1, 1}));
    CHECK(knots_of<T>(h2, 1) == cast_all<T>({0, 0, 0.5, 0.5, 1, 1}));
    CHECK(h2.shape()[0] == 6);
    CHECK(h2.shape()[1] == 4);
    expect_product_values<T>(f2, g2, h2, Route::bezier);
  }
}

TEST_CASE_TEMPLATE("product: a dropped copy leaves the projected product too", T, double, float) {
  // The simple knot 0.25 of `g` is raised to Bezier form and projected back, so the product goes
  // through the projection onto its minimal knots, which must lose the extra copy of 0.5 as the
  // Bezier knots do. Oracle as above, under the file's bound for the projected route.
  const bs::Bspline<T> f = make_spline<T>({Dir{{0.0, 0.5, 0.5, 1.0}, 0}}, 1, false, 47U);
  const bs::Bspline<T> g = make_spline<T>({Dir{{0, 0, 0, 0.25, 1, 1, 1}, 2}}, 1, false, 48U);
  const bs::Bspline<T> h = bs::multiply<T>(f, g);
  CHECK(knots_of<T>(h, 0) == cast_all<T>({0, 0, 0, 0.25, 0.5, 0.5, 0.5, 1, 1, 1}));
  expect_product_values<T>(f, g, h, Route::projected);
}

TEST_CASE_TEMPLATE("product: a degree-0 start repeat reads the operand's live functions", T, double,
                   float) {
  // Issue #75. A degree-0 space may repeat its first knot: on [0, 0, 0.5, 1] the first function
  // has the empty support [0, 0), so it is identically zero and the space ignores its
  // coefficient. Each element of the product must read the functions after the dead ones. The
  // dead coefficients (5, -4) differ from the live ones, so reading one is an error of order 1.
  // Oracle: the exact values of the operands, multiplied exactly, against the exact value of the
  // product, under the file's bound for the Bezier route: a simple degree-0 knot times degree q
  // gives m_f + q = 1 + q = r + 1 in the Bezier and the minimal form alike, and a product of
  // degree 0 keeps each operand's multiplicity. Both operand orders, rational and not, and the
  // repeat in either direction of a 2D product. A start repeat beside an end repeat, whose
  // function of empty support is past the last element, checks that only the start is skipped.
  const Dir one_dead{{0.0, 0.0, 0.5, 1.0}, 0};
  const Dir two_dead{{0.0, 0.0, 0.0, 0.5, 1.0}, 0};
  const Dir both_ends{{0.0, 0.0, 0.5, 1.0, 1.0}, 0};
  const Dir linear{clamped(1, {}), 1};
  const Dir quadratic{clamped(2, {}), 2};
  for (const bool rational : {false, true}) {
    CAPTURE(rational);
    const bs::Bspline<T> g = rational ? curve<T>(linear, {0.3, 1.0, 1.7, 2.0}, true)
                                      : curve<T>(linear, {0.3, 1.7}, false);
    const bs::Bspline<T> f1 = curve<T>(one_dead, {5.0, 2.0, 3.0}, false);
    const bs::Bspline<T> f2 = curve<T>(two_dead, {5.0, -4.0, 2.0, 3.0}, false);
    const bs::Bspline<T> f3 = curve<T>(both_ends, {5.0, 2.0, 3.0, -1.0}, false);
    for (const bs::Bspline<T>* f : {&f1, &f2, &f3}) {
      expect_product_values<T>(*f, g, bs::multiply<T>(*f, g), Route::bezier);
      expect_product_values<T>(g, *f, bs::multiply<T>(g, *f), Route::bezier);
    }
    const bs::Bspline<T> f1r =
        rational ? curve<T>(one_dead, {5.0, 1.5, 2.0, 1.0, 3.0, 2.0}, true) : f1;
    expect_product_values<T>(f1r, f2, bs::multiply<T>(f1r, f2), Route::bezier);

    const bs::Bspline<T> a = make_spline<T>({linear, one_dead}, 1, rational, 51U);
    const bs::Bspline<T> b = make_spline<T>({two_dead, quadratic}, 1, false, 52U);
    expect_product_values<T>(a, b, bs::multiply<T>(a, b), Route::bezier);
    expect_product_values<T>(b, a, bs::multiply<T>(b, a), Route::bezier);
  }
}

TEST_CASE_TEMPLATE("product: a degree-0 repeat beside a projecting direction keeps its values", T,
                   double, float) {
  // Issue #76. Direction 0 is of degree 0 in both operands, with the double knot 0.5 in f, so its
  // product is of degree 0 and keeps the function of empty support over the double knot. Direction
  // 1 times a degree-0 operand needs a projection (the simple knot 0.3 of the quadratic is raised
  // to Bezier form and projected back), and a direction whose minimal knots are its Bezier knots
  // must keep its values through it. Oracle: the exact values of the operands, multiplied exactly,
  // against the exact value of the product, homogeneous coordinate by homogeneous coordinate, so
  // the rational twin checks the product's weight function too, under the file's bound for the
  // projected route. The double knot, and once #75's start repeat, in both operand orders.
  const Dir quadratic{{0, 0, 0, 0.3, 1, 1, 1}, 2};
  const Dir constant{{0.0, 1.0}, 0};
  const bs::Bspline<T> g(bspline_test::space_of<T>({constant, constant}), sp(cast_all<T>({1.7})),
                         false);
  for (const Dir& repeat : {Dir{{0.0, 0.5, 0.5, 1.0}, 0}, Dir{{0.0, 0.0, 0.5, 1.0}, 0}}) {
    for (const bool rational : {false, true}) {
      CAPTURE(repeat.knots);
      CAPTURE(rational);
      const bs::Bspline<T> f = make_spline<T>({repeat, quadratic}, 1, rational, 61U);
      for (const bool swap : {false, true}) {
        CAPTURE(swap);
        const bs::Bspline<T> h = swap ? bs::multiply<T>(g, f) : bs::multiply<T>(f, g);
        // The premise: direction 1 is projected back to the simple knot 0.3.
        const bs::BsplineSpace1D<T>& s1 = dir_space<T>(h, 1);
        expect_structure(interior_structure<T>(s1), {{0.3, 1}}, s1.tolerance());
        expect_product_values<T>(swap ? g : f, swap ? f : g, h, Route::projected);
      }
    }
  }
}

TEST_CASE_TEMPLATE("product: a periodic degree-0 repeat keeps the live coefficient after it", T,
                   double, float) {
  // Issue #82. f is periodic of degree 0 on [0, 0.5, 0.5, 1]: its middle function has the empty
  // support [0.5, 0.5), so its coefficient (99, a product that read it would be off by order 1)
  // does not enter f. g is periodic of degree 0 on [0, 0.5, 1]. Their product is periodic of
  // degree 0 and keeps the function of empty support, and its conversion from open form fits the
  // control points by least squares, which that function's coefficient (zero in the open product)
  // must not constrain (it did: the live coefficient after the repeat came out as half the
  // product). Oracle: the exact values of the operands, multiplied exactly, against the exact
  // value of the product, homogeneous coordinate by homogeneous coordinate, at sample points on
  // both sides of the repeat, under the file's bound for the converted route. The rational twin
  // checks the weight function too. Both operand orders.
  const Dir repeat{{0.0, 0.5, 0.5, 1.0}, 0, true};
  const Dir simple{{0.0, 0.5, 1.0}, 0, true};
  for (const bool rational : {false, true}) {
    CAPTURE(rational);
    const bs::Bspline<T> f = rational ? curve<T>(repeat, {2.0, 1.0, 99.0, 1.5, 4.5, 1.5}, true)
                                      : curve<T>(repeat, {2.0, 99.0, 3.0}, false);
    const bs::Bspline<T> g = rational ? curve<T>(simple, {5.0, 1.0, 14.0, 2.0}, true)
                                      : curve<T>(simple, {5.0, 7.0}, false);
    for (const bool swap : {false, true}) {
      CAPTURE(swap);
      const bs::Bspline<T> h = swap ? bs::multiply<T>(g, f) : bs::multiply<T>(f, g);
      CHECK(dir_space<T>(h, 0).periodic());
      expect_structure(interior_structure<T>(dir_space<T>(h, 0)), {{0.5, 2}}, 0.0);
      expect_product_values<T>(swap ? g : f, swap ? f : g, h, Route::converted);
    }
  }
}

TEST_CASE_TEMPLATE("product: periodic degree-0 repeats of every count keep their values", T, double,
                   float) {
  // Issue #82, beyond the reproduction: a triple knot (two functions of empty support in a row)
  // and repeats in both operands at different breakpoints. Oracle as in the reproduction's test,
  // under the converted route's bound. Both operand orders, rational and not.
  const Dir triple{{0.0, 0.5, 0.5, 0.5, 1.0}, 0, true};
  const Dir double_quarter{{0.0, 0.25, 0.25, 0.5, 1.0}, 0, true};
  const Dir simple{{0.0, 0.5, 1.0}, 0, true};
  const std::array<std::pair<const Dir*, const Dir*>, 3> pairs = {
      std::pair{&triple, &simple}, std::pair{&triple, &double_quarter},
      std::pair{&double_quarter, &simple}};
  for (const bool rational : {false, true}) {
    CAPTURE(rational);
    for (const auto& [a, b] : pairs) {
      CAPTURE(a->knots);
      CAPTURE(b->knots);
      const bs::Bspline<T> f = make_spline<T>({*a}, 1, rational, 83U);
      const bs::Bspline<T> g = make_spline<T>({*b}, 1, rational, 84U);
      for (const bool swap : {false, true}) {
        CAPTURE(swap);
        const bs::Bspline<T> h = swap ? bs::multiply<T>(g, f) : bs::multiply<T>(f, g);
        CHECK(dir_space<T>(h, 0).periodic());
        expect_product_values<T>(swap ? g : f, swap ? f : g, h, Route::converted);
      }
    }
  }
}

TEST_CASE_TEMPLATE("product: a periodic degree-0 operand times a periodic linear one is refused", T,
                   double, float) {
  // A periodic degree-0 space is discontinuous (C^-1) at its seam, so its product with a periodic
  // operand of positive degree is C^-1 there too: the seam of the product, of degree 1, would
  // repeat 2 times, more than its degree, which no periodic space holds. `multiply` refuses it by
  // name before it builds anything, with the operand degrees and the product's seam, not with the
  // construction message of a space the caller never made. Both operand orders, rational and not.
  const Dir triple{{0.0, 0.5, 0.5, 0.5, 1.0}, 0, true};
  const Dir linear{periodic_seam_knots(1, 1, {0.25, 0.5, 0.75}), 1, true};
  for (const bool rational : {false, true}) {
    CAPTURE(rational);
    const bs::Bspline<T> f = make_spline<T>({triple}, 1, rational, 83U);
    const bs::Bspline<T> g = make_spline<T>({linear}, 1, rational, 84U);
    for (const bool swap : {false, true}) {
      CAPTURE(swap);
      const std::string degrees = swap ? "1 and 0" : "0 and 1";
      const std::string want =
          "Cannot multiply periodic B-splines in direction 0 (operand degrees " + degrees +
          "): the product's seam would repeat 2 times at degree 1, so it is discontinuous at the "
          "seam and has no periodic representation. Multiply the open forms instead: "
          "to_open_bspline on each operand, then multiply.";
      CHECK_THROWS_WITH_AS(static_cast<void>(swap ? bs::multiply<T>(g, f) : bs::multiply<T>(f, g)),
                           want.c_str(), pantr::value_error);
    }
  }
}

TEST_CASE("product: the refusal of a periodic seam names the direction that carries it") {
  // The second direction of a surface is the periodic degree-0 by linear one; the first is open
  // in both operands and does not matter.
  const Dir open_dir{clamped(1, {0.4}), 1};
  const Dir triple{{0.0, 0.5, 0.5, 0.5, 1.0}, 0, true};
  const Dir linear{periodic_seam_knots(1, 1, {0.25, 0.5, 0.75}), 1, true};
  const bs::Bspline<double> f = make_spline<double>({open_dir, triple}, 1, false, 85U);
  const bs::Bspline<double> g = make_spline<double>({open_dir, linear}, 1, false, 86U);
  CHECK_THROWS_WITH_AS(static_cast<void>(bs::multiply<double>(f, g)),
                       doctest::Contains("Cannot multiply periodic B-splines in direction 1 "
                                         "(operand degrees 0 and 1)"),
                       pantr::value_error);
}

TEST_CASE_TEMPLATE("product: a periodic degree-0 repeat in a surface keeps its values", T, double,
                   float) {
  // Issue #82 on the multi-direction path. The periodic degree-0 direction of the reproduction (a
  // double knot in f) is paired with an open linear direction, placed first and then second.
  // Oracle as in the reproduction's test, under the converted route's bound. Both operand orders,
  // rational and not.
  const Dir repeat{{0.0, 0.5, 0.5, 1.0}, 0, true};
  const Dir simple{{0.0, 0.5, 1.0}, 0, true};
  const Dir linear{{0.0, 0.0, 0.4, 1.0, 1.0}, 1};
  for (const bool repeat_first : {true, false}) {
    CAPTURE(repeat_first);
    const std::vector<Dir> df =
        repeat_first ? std::vector<Dir>{repeat, linear} : std::vector<Dir>{linear, repeat};
    const std::vector<Dir> dg =
        repeat_first ? std::vector<Dir>{simple, linear} : std::vector<Dir>{linear, simple};
    for (const bool rational : {false, true}) {
      CAPTURE(rational);
      const bs::Bspline<T> f = make_spline<T>(df, 1, rational, 85U);
      const bs::Bspline<T> g = make_spline<T>(dg, 1, rational, 86U);
      for (const bool swap : {false, true}) {
        CAPTURE(swap);
        const bs::Bspline<T> h = swap ? bs::multiply<T>(g, f) : bs::multiply<T>(f, g);
        CHECK(dir_space<T>(h, repeat_first ? 0 : 1).periodic());
        expect_product_values<T>(swap ? g : f, swap ? f : g, h, Route::converted);
      }
    }
  }
}

TEST_CASE_TEMPLATE(
    "product: the slope bound of the move term reads the element's own control points", T, double,
    float) {
  // Oracle: closed forms. The control points of the derivative of a spline of degree p are
  // `p (c_{k+1} - c_k) / (t_{k+p+1} - t_{k+1})` (de Boor), and `derivative_control_bound` takes
  // the largest modulus of the p of them that act on the element, over the coordinates. A
  // quadratic on the knots 0, 0, 0, 1/4, 1, 1, 1 and the control points 0, 1, 3, 2 has the
  // derivative control points 2 (1 - 0) / (1/4) = 8, 2 (3 - 1) / 1 = 4 and 2 (2 - 3) / (3/4) =
  // -8/3. The first element reads the first two, so 8, and the second the last two, so 4: a bound
  // that took the largest of all would give 8 on the second element too. A second coordinate
  // 0, 5, 5, 0 has 2 (5 - 0) / (1/4) = 40, 0 and 2 (0 - 5) / (3/4) = -40/3: the largest over the
  // coordinates is 40 on the first element and 40/3 on the second. The data are exact in `T`, so
  // the value differs from the closed form by one rounding of the exact quotient to double (`u`),
  // here with 4 `u` of slack.
  const Dir quad{clamped(2, {0.25}), 2};
  const bs::Bspline<T> one = curve<T>(quad, {0.0, 1.0, 3.0, 2.0}, false);
  const bs::Bspline<T> two = curve<T>(quad, {0.0, 0.0, 1.0, 5.0, 3.0, 5.0, 2.0, 0.0}, false);
  const Rational first = oracle::exact(0.125);
  const Rational second = oracle::exact(0.5);
  const double tol = 4.0 * unit_roundoff<double>();
  CHECK(derivative_control_bound<T>(one, first) == doctest::Approx(8.0).epsilon(tol));
  CHECK(derivative_control_bound<T>(one, second) == doctest::Approx(4.0).epsilon(tol));
  CHECK(derivative_control_bound<T>(two, first) == doctest::Approx(40.0).epsilon(tol));
  CHECK(derivative_control_bound<T>(two, second) == doctest::Approx(40.0 / 3.0).epsilon(tol));
}

TEST_CASE_TEMPLATE("product: knots merged into one breakpoint keep both operands' multiplicity", T,
                   double, float) {
  // Issue #77. Two operand knots within the tolerance become one breakpoint at their midpoint,
  // and each operand keeps its own multiplicity there. The midpoint lies above the lower knot as
  // soon as the two are about 2 units in the last place apart, which a lookup of the midpoint
  // among the knots at or above it misses. A simple knot 0.5 of two linear operands (the
  // multiplicity max(1 + 1, 1 + 1) = 2 = r) and a double knot 0.3 of two quadratic ones
  // (max(2 + 2, 2 + 2) = 4 = r), n units in the last place apart, from 2 to the most the
  // tolerance merges. Oracle: tabulated structure, one breakpoint of that multiplicity above the
  // lower knot (the case the lookup missed), and the exact values of the operands, multiplied
  // exactly, against the exact value of the product under the file's bound for the Bezier route,
  // with its stage 4 term: the merge moves each operand's knot to the midpoint, by at most
  // (n + 1) / 2 units in the last place, and the product's values carry that move times the
  // operand's slope there. At the double knot's widest pair the move is about the size of the
  // rounding bound, which the data's margin alone absorbed; the term keeps the check inside its
  // bound by derivation. Both operand orders.
  struct Merged {
    double knot;
    int degree;
    std::int64_t mult;
  };
  for (const Merged c : {Merged{0.5, 1, 2}, Merged{0.3, 2, 4}}) {
    const auto x = static_cast<T>(c.knot);
    const auto ulp = static_cast<double>(std::nextafter(x, T{1}) - x);
    const std::vector<double> repeat(static_cast<std::size_t>(c.degree), static_cast<double>(x));
    const bs::Bspline<T> f =
        make_spline<T>({Dir{clamped(c.degree, repeat), c.degree}}, 1, false, 71U);
    const double tol = dir_space<T>(f, 0).tolerance();
    const auto widest = static_cast<int>(tol / ulp);
    REQUIRE(widest >= 2);
    for (const int n : {2, widest}) {
      CAPTURE(c.knot);
      CAPTURE(n);
      T y = x;
      for (int i = 0; i < n; ++i) {
        y = std::nextafter(y, T{1});
      }
      const std::vector<double> upper(static_cast<std::size_t>(c.degree), static_cast<double>(y));
      const bs::Bspline<T> g =
          make_spline<T>({Dir{clamped(c.degree, upper), c.degree}}, 1, false, 72U);
      for (const bool swap : {false, true}) {
        CAPTURE(swap);
        const bs::Bspline<T>& a = swap ? g : f;
        const bs::Bspline<T>& b = swap ? f : g;
        const bs::Bspline<T> h = bs::multiply<T>(a, b);
        const std::vector<Break> got = interior_structure<T>(dir_space<T>(h, 0));
        expect_structure(got, {{c.knot, c.mult}}, tol);
        CHECK(got.at(0).knot > static_cast<double>(x));
        const double move = 0.5 * (static_cast<double>(n) + 1.0) * ulp;
        expect_product_values<T>(a, b, h, Route::bezier, 1, KnotMoves{.f = move, .g = move});
      }
    }
  }
}

TEST_CASE_TEMPLATE("product: the function over a knot absorbed into the start class is skipped", T,
                   double, float) {
  // The product groups a direction's knots at the larger of its operands' tolerances. `g` is
  // restored with a stored tolerance wider than the distance from the start to `f`'s knot
  // `delta`, so there `delta` joins `f`'s start class, which the product takes as one point: the
  // function over `[0, delta)` is treated as zero and each element must read `f` from past it.
  // The first element then reads `f`'s live coefficients over `[delta, 0.5]` as a polynomial
  // over `[0, 0.5]`: `f~`, the knot `delta` moved to the start, so the values move by `delta`
  // times `f`'s slope there, the stage 4 term of the file's bound (`f` moved by `delta`, `g` not
  // at all). Three `f`: constant over `[delta, 0.5]` (live coefficients 2 and 2), where `f~ = f`
  // and the move term is zero by the data, so no move is named and the rounding bound alone
  // applies; not constant (2 and 4), where the move shows and the bound has to carry it; and a
  // rational one whose numerator (2 and 6) and weight (1 and 1.5) both move, which the term's
  // weight coordinate carries. Nothing is evaluated below `delta`, off the interval the knot moved
  // over. Oracle: the exact values of the operands, multiplied exactly, against the exact value of
  // the product under the file's bound for the Bezier route (both operands linear with no shared
  // interior knot: `m_h = 1 + 1 = r` at 0.5), and the premise that `delta` was absorbed: the
  // product keeps no breakpoint but 0.5. Reading `f` from its front takes the coefficient 5 for
  // the first element, an error of order 1. Both operand orders.
  struct Live {
    std::string name;
    std::vector<double> control_points;
    bool rational;
    double f_move;
  };
  const double delta = 0x1p-12;
  const double wide = 0x1p-8;
  const std::vector<T> kg = cast_all<T>({0.0, 0.0, 1.0, 1.0});
  const bs::Bspline<T> g(
      bs::BsplineSpace<T>({bs::BsplineSpace1D<T>::from_state(sp(kg), 1, false, wide)}),
      sp(cast_all<T>({0.3, 1.7})), false);
  REQUIRE(dir_space<T>(g, 0).tolerance() > delta);
  const std::array<Live, 3> lives = {
      Live{.name = "constant over the absorbed element",
           .control_points = {5.0, 2.0, 2.0, 3.0},
           .rational = false,
           .f_move = 0.0},
      Live{.name = "not constant over the absorbed element",
           .control_points = {5.0, 2.0, 4.0, 3.0},
           .rational = false,
           .f_move = delta},
      Live{.name = "rational, numerator and weight not constant",
           .control_points = {5.0, 5.0, 2.0, 1.0, 6.0, 1.5, 3.0, 1.0},
           .rational = true,
           .f_move = delta}};
  for (const Live& live : lives) {
    CAPTURE(live.name);
    const bs::Bspline<T> f =
        curve<T>(Dir{{0.0, 0.0, delta, 0.5, 1.0, 1.0}, 1}, live.control_points, live.rational);
    REQUIRE(dir_space<T>(f, 0).tolerance() < delta);
    for (const bool swap : {false, true}) {
      CAPTURE(swap);
      const bs::Bspline<T>& a = swap ? g : f;
      const bs::Bspline<T>& b = swap ? f : g;
      const bs::Bspline<T> h = bs::multiply<T>(a, b);
      const bs::BsplineSpace1D<T> s0 = dir_space<T>(h, 0);
      expect_structure(interior_structure<T>(s0), {{0.5, 2}}, s0.tolerance());
      const KnotMoves moves =
          swap ? KnotMoves{.f = 0.0, .g = live.f_move} : KnotMoves{.f = live.f_move, .g = 0.0};
      expect_product_values<T>(a, b, h, Route::bezier, 1, moves);
    }
  }
}

TEST_CASE("product: a positive-degree class chained only at the product's tolerance is refused") {
  // Three knots of a linear float operand are separate classes under its own tolerance, but the
  // product groups breakpoints at its tolerance rounded to float, a hair above, where they chain
  // into one breakpoint of 3 copies at degree 1. That is not a degree-0 repeat, so nothing is
  // dropped (a dropped copy would move values inside the cluster) and the product's space refuses
  // the class, in either order. The knots come from a search for gaps in that window; the premise
  // asserts its lower end (separate classes of the operand), and the refusal its upper.
  const float lo = -0.082945026F;
  const float hi = 0.55987614F;
  const std::vector<float> kf = {lo, lo, 9.24729e-08F, 7.0551494e-07F, 1.318557e-06F, hi, hi};
  const std::vector<float> kg = {lo, lo, hi, hi};
  const std::vector<float> cf = {1.0F, -1.0F, 2.0F, 0.5F, 1.5F};
  const std::vector<float> cg = {1.0F, 2.0F};
  const bs::BsplineSpace1D<float> sf(sp(kf), 1);
  const auto classes = sf.unique_knots_and_multiplicity(false);
  REQUIRE(std::vector<std::int64_t>(classes.second.begin(), classes.second.end()) ==
          std::vector<std::int64_t>{2, 1, 1, 1, 2});
  const bs::Bspline<float> f(bs::BsplineSpace<float>({sf}), sp(cf), false);
  const bs::Bspline<float> g(bs::BsplineSpace<float>({bs::BsplineSpace1D<float>(sp(kg), 1)}),
                             sp(cg), false);
  for (const bool swap : {false, true}) {
    CAPTURE(swap);
    CHECK_THROWS_WITH_AS(
        static_cast<void>(swap ? bs::multiply<float>(g, f) : bs::multiply<float>(f, g)),
        doctest::Contains("repeats 4 times at degree 2"), pantr::value_error);
  }
}

TEST_CASE("product: breakpoints that chain within the tolerance are still refused") {
  // Issue #60. Each operand's knots are classes of at most `degree + 1` under its own tolerance
  // `t`, but 0.5, 0.5 + 0.6 t and 0.5 + 1.2 t chain into one class of the product's space, of 4
  // knots at degree 2. No breakpoint of the product repeats past `degree + 1`, so nothing is
  // dropped, and the space refuses the class, naming it.
  const double t = bs::BsplineSpace1D<double>(sp(std::vector<double>{0, 0, 1, 1}), 1).tolerance();
  const bs::Bspline<double> f =
      make_spline<double>({Dir{{0, 0, 0.5, 0.5 + 1.2 * t, 1, 1}, 1}}, 1, false, 45U);
  const bs::Bspline<double> g =
      make_spline<double>({Dir{{0, 0, 0.5 + 0.6 * t, 1, 1}, 1}}, 1, false, 46U);
  CHECK_THROWS_WITH_AS(
      static_cast<void>(bs::multiply<double>(f, g)),
      doctest::Contains("repeats 4 times at degree 2: a knot may repeat at most degree + 1 = 3 "
                        "times."),
      pantr::value_error);
}

TEST_CASE("product: each direction groups its knots at its own tolerance") {
  // Oracle: exact-rational values, and tabulated structure. Direction 0 (float, [0, 4e-6]) has
  // three interior knots 0.4e-6 apart, far above its own tolerance (about 4e-12) and below that
  // of the unit direction (about 1e-6). Grouped at its own tolerance, each simple knot of the
  // degree-1 operands is a breakpoint of multiplicity max(1 + 1, 1 + 1) = 2 in the degree-2
  // product. Both orders of the directions.
  const Dir short_dir{{0.0, 0.0, 1.5e-6, 1.9e-6, 2.3e-6, 4e-6, 4e-6}, 1};
  const Dir unit_dir{{0.0, 0.0, 1.0, 1.0}, 1};
  std::vector<Break> want;
  for (const double k : {1.5e-6, 1.9e-6, 2.3e-6}) {
    want.push_back({static_cast<double>(static_cast<float>(k)), 2});
  }
  for (const std::size_t at : {std::size_t{0}, std::size_t{1}}) {
    CAPTURE(at);
    const std::vector<Dir> dirs =
        at == 0 ? std::vector<Dir>{short_dir, unit_dir} : std::vector<Dir>{unit_dir, short_dir};
    const bs::Bspline<float> f = make_spline<float>(dirs, 1, false, 3U);
    const bs::Bspline<float> g = make_spline<float>(dirs, 1, false, 4U);
    const bs::Bspline<float> h = bs::multiply<float>(f, g);
    expect_structure(interior_structure<float>(dir_space<float>(h, at)), want,
                     dir_space<float>(f, at).tolerance());
    expect_product_values<float>(f, g, h, Route::projected);
  }
}

TEST_CASE_TEMPLATE("product: the stereographic circle, closed forms", T, double, float) {
  // Oracle: closed forms. x = (1 - t^2) / (1 + t^2) and y = 2 t / (1 + t^2) have the homogeneous
  // Bernstein control points (1, 1), (1, 1), (0, 2) and (0, 1), (1, 1), (2, 2) on [0, 1], integers
  // all, so the operands are exact. At rational t the products are rational numbers known in
  // closed form: x y = 2 t (1 - t^2) / (1 + t^2)^2, x^2 = (1 - t^2)^2 / (1 + t^2)^2 and
  // y^2 = 4 t^2 / (1 + t^2)^2 (which add to 1). The comparison is of the quotient N / W of the
  // product's homogeneous value against the closed form c, exactly: |N / W - c| <= (B + |c| B) /
  // (W_c - B), with B the product bound on N and on W and W_c = (1 + t^2)^2 the weight of the
  // exact product.
  const Dir quad{clamped(2, {}), 2};
  const bs::Bspline<T> x0 = curve<T>(quad, {1, 1, 1, 1, 0, 2}, true);
  const bs::Bspline<T> y0 = curve<T>(quad, {0, 1, 1, 1, 2, 2}, true);
  const auto quotient_error = [](const bs::Bspline<T>& h, const Rational& t, const Rational& want,
                                 double bound) {
    const std::vector<Rational> v = oracle::exact_value<T>(h, std::vector<Rational>{t});
    const Rational weight = (1 + t * t) * (1 + t * t);
    const double q_err = static_cast<double>(abs_of(v[0] / v[1] - want));
    const double q_bound =
        (bound + static_cast<double>(abs_of(want)) * bound) / (static_cast<double>(weight) - bound);
    return q_err / q_bound;
  };
  for (const bool refine : {false, true}) {
    CAPTURE(refine);
    const bs::Bspline<T> x = refine ? insert_in<T>(x0, 0, {0.5}) : x0;
    const bs::Bspline<T> y = refine ? insert_in<T>(y0, 0, {0.25, 0.75}) : y0;
    const bs::Bspline<T> xy = bs::multiply<T>(x, y);
    const bs::Bspline<T> xx = bs::multiply<T>(x, x);
    const bs::Bspline<T> yy = bs::multiply<T>(y, y);
    CHECK(xy.degrees()[0] == 4);
    const double bound = product_bound<T>(x, y, xy, Route::projected);
    for (const Rational& t :
         {Rational(1, 5), Rational(1, 3), Rational(3, 8), Rational(2, 3), Rational(7, 8)}) {
      CAPTURE(static_cast<double>(t));
      const Rational d = 1 + t * t;
      CHECK(quotient_error(xy, t, 2 * t * (1 - t * t) / (d * d), bound) <= 1.0);
      CHECK(quotient_error(xx, t, (1 - t * t) * (1 - t * t) / (d * d), bound) <= 1.0);
      CHECK(quotient_error(yy, t, 4 * t * t / (d * d), bound) <= 1.0);
    }
  }
}

TEST_CASE("product: refusals and their messages") {
  using pantr::value_error;
  const Dir unit{clamped(2, {0.5}), 2};
  const Dir wide{{0.0, 0.0, 0.0, 2.0, 2.0, 2.0}, 2};
  const bs::Bspline<double> f1 = make_spline<double>({unit}, 1, false, 1U);
  const bs::Bspline<double> f1_rank2 = make_spline<double>({unit}, 2, false, 1U);
  const bs::Bspline<double> f2 = make_spline<double>({unit, unit}, 1, false, 2U);
  const bs::Bspline<double> f2_rank2 = make_spline<double>({unit, unit}, 2, false, 2U);
  const bs::Bspline<double> f3 = make_spline<double>({unit, unit, unit}, 1, false, 3U);
  const auto product = [](const bs::Bspline<double>& f, const bs::Bspline<double>& g) {
    return bs::multiply<double>(f, g);
  };

  // Dimension. The one-direction wording when f is 1D, the multi-direction one otherwise.
  CHECK_THROWS_WITH_AS(static_cast<void>(product(f1, f2)), "g must be a 1D B-spline, got dim=2",
                       value_error);
  CHECK_THROWS_WITH_AS(static_cast<void>(product(f2, f3)),
                       "f and g must have the same parametric dimension. Got f.dim=2 and g.dim=3.",
                       value_error);
  CHECK_THROWS_WITH_AS(static_cast<void>(product(f2, f1)),
                       "f and g must have the same parametric dimension. Got f.dim=2 and g.dim=1.",
                       value_error);

  // Rank, in the one-direction and the multi-direction wording. The rank, not the number of
  // stored columns: a rational rank-1 spline and a non-rational rank-2 one both store two.
  CHECK_THROWS_WITH_AS(static_cast<void>(product(f1, f1_rank2)),
                       "f and g must have the same rank, got 1 and 2", value_error);
  CHECK_THROWS_WITH_AS(static_cast<void>(product(f2, f2_rank2)),
                       "f and g must have the same rank. Got 1 and 2.", value_error);
  const bs::Bspline<double> rational_rank1 = make_spline<double>({unit}, 1, true, 4U);
  CHECK_THROWS_WITH_AS(static_cast<void>(product(rational_rank1, f1_rank2)),
                       "f and g must have the same rank, got 1 and 2", value_error);

  // Order of the checks: dimension before rank before domain.
  CHECK_THROWS_WITH_AS(static_cast<void>(product(f1, f2_rank2)),
                       "g must be a 1D B-spline, got dim=2", value_error);
  const bs::Bspline<double> wide_rank2 = make_spline<double>({wide}, 2, false, 5U);
  CHECK_THROWS_WITH_AS(static_cast<void>(product(f1, wide_rank2)),
                       "f and g must have the same rank, got 1 and 2", value_error);

  // Domain: the one-direction message, then the direction in the multi-direction one.
  const bs::Bspline<double> wide1 = make_spline<double>({wide}, 1, false, 6U);
  CHECK_THROWS_WITH_AS(
      static_cast<void>(product(f1, wide1)),
      "f and g must share the same parametric domain. Got (0.0, 1.0) and (0.0, 2.0).", value_error);
  const bs::Bspline<double> wide_second = make_spline<double>({unit, wide}, 1, false, 7U);
  CHECK_THROWS_WITH_AS(static_cast<void>(product(f2, wide_second)),
                       "f and g must share the same parametric domain in direction 1. Got (0.0, "
                       "1.0) and (0.0, 2.0).",
                       value_error);
  // Only the left end differs.
  const Dir shifted{{-1.0, -1.0, -1.0, 1.0, 1.0, 1.0}, 2};
  CHECK_THROWS_WITH_AS(
      static_cast<void>(product(f1, make_spline<double>({shifted}, 1, false, 9U))),
      "f and g must share the same parametric domain. Got (0.0, 1.0) and (-1.0, 1.0).",
      value_error);
  const bs::Bspline<double> wide_first = make_spline<double>({wide, unit}, 1, false, 8U);
  CHECK_THROWS_WITH_AS(static_cast<void>(product(f2, wide_first)),
                       "f and g must share the same parametric domain in direction 0. Got (0.0, "
                       "1.0) and (0.0, 2.0).",
                       value_error);
}

TEST_CASE_TEMPLATE("product: the domains agree up to the tolerance and no further", T, double,
                   float) {
  // Oracle: the documented rule, domains equal if their ends differ by at most the larger
  // tolerance of the operands. An end 4 units in the last place away is the same end (the
  // tolerance is 8 epsilon); 32 away is not.
  const Dir unit{clamped(2, {0.5}), 2};
  const bs::Bspline<T> f = make_spline<T>({unit}, 1, false, 1U);
  const double eps = static_cast<double>(std::numeric_limits<T>::epsilon());
  REQUIRE(dir_space<T>(f, 0).tolerance() > 4.0 * eps);
  REQUIRE(dir_space<T>(f, 0).tolerance() < 32.0 * eps);
  const double close_end = 1.0 + 4.0 * eps;
  const double distant_end = 1.0 + 32.0 * eps;
  const Dir close_dir{{0.0, 0.0, 0.0, close_end, close_end, close_end}, 2};
  const Dir distant_dir{{0.0, 0.0, 0.0, distant_end, distant_end, distant_end}, 2};
  CHECK_NOTHROW(static_cast<void>(bs::multiply<T>(f, make_spline<T>({close_dir}, 1, false, 2U))));
  CHECK_THROWS_AS(
      static_cast<void>(bs::multiply<T>(f, make_spline<T>({distant_dir}, 1, false, 3U))),
      pantr::value_error);
}

// ---------------------------------------------------------------------------------------------
// derivative_rational
// ---------------------------------------------------------------------------------------------

namespace {

/// The columns `[first, first + count)` of a B-spline's control points, as a non-rational spline
/// over the same space.
template <class T>
bs::Bspline<T> columns_of(const bs::Bspline<T>& b, std::size_t first, std::size_t count) {
  const std::size_t cp = b.cp_size();
  const std::span<const T> src = b.control_points();
  std::vector<T> out;
  for (std::size_t i = 0; i < src.size() / cp; ++i) {
    for (std::size_t c = 0; c < count; ++c) {
      out.push_back(src[i * cp + first + c]);
    }
  }
  return bs::Bspline<T>(b.space(), sp(out), false);
}

/// Bounds on the error of the homogeneous numerator `N` and weight `W` of the derivative of a
/// rational spline `(A, w)` in one direction, against the quotient rule `N_c = A'_c w - A_c w'`,
/// `W_c = w^2`. `N` is `A' w - A w'` built from the degree-keeping derivatives (each within the
/// conservative tier of `pantr::tolerance` times its scale, the bound the derivative tests assert
/// for that quantity), two products (`product_units`, `Route` as given), a subtraction of control
/// points (one rounding of the larger term) and a refinement of both to a common knot vector (the
/// Oslo count `sum_d (6 (2 p_d) + 1)` of the file header); `W` is `w^2` and that refinement.
template <class T>
std::pair<double, double> derivative_bounds(const bs::Bspline<T>& b, std::size_t direction,
                                            Route route) {
  const std::size_t rank = b.rank();
  const bs::Bspline<T> a = columns_of<T>(b, 0, rank);
  const bs::Bspline<T> w = columns_of<T>(b, rank, 1);
  const auto scale = [](const bs::Bspline<T>& s) {
    return (std::max)(1.0, oracle::max_abs_control_point<T>(s));
  };
  const double m_a = scale(a);
  const double m_w = scale(w);
  const double m_da =
      scale(bs::derivative_keep_degree_nonrational<T>(a, static_cast<long long>(direction)));
  const double m_dw =
      scale(bs::derivative_keep_degree_nonrational<T>(w, static_cast<long long>(direction)));
  const double tier = static_cast<double>(pantr::tolerance::get_conservative<T>());
  const double u = unit_roundoff<T>();
  double refine = 0.0;
  for (const std::size_t p : b.degrees()) {
    refine += 12.0 * static_cast<double>(p) + 1.0;
  }
  const double units = product_units(b.degrees(), b.degrees(), route, nonopen_directions<T>(b));
  const double numerator =
      tier * (m_da * m_w + m_dw * m_a) + (units + 1.0 + refine) * u * (m_da * m_w + m_a * m_dw);
  const double weight = (units + refine) * u * m_w * m_w;
  return {numerator, weight};
}

/// The worst ratio, over a grid, of the error of the derivative `d` of the rational `b` to its
/// bound, for the homogeneous numerator, the weight and the quotient `N / W`.
struct QuotientRatios {
  double numerator = 0.0;
  double weight = 0.0;
  double quotient = 0.0;
};

template <class T>
QuotientRatios derivative_ratios(const bs::Bspline<T>& b, const bs::Bspline<T>& d,
                                 std::size_t direction, Route route,
                                 const std::vector<std::vector<Rational>>& points) {
  const std::size_t rank = b.rank();
  const auto [bound_n, bound_w] = derivative_bounds<T>(b, direction, route);
  std::vector<int> orders(b.dim(), 0);
  orders[direction] = 1;
  QuotientRatios worst;
  for (const std::vector<Rational>& x : points) {
    const std::vector<Rational> value = oracle::exact_value<T>(b, x);
    const std::vector<Rational> slope = oracle::exact_value<T>(b, x, orders);
    const std::vector<Rational> got = oracle::exact_value<T>(d, x);
    REQUIRE(got.size() == rank + 1);
    const Rational w = value[rank];
    const Rational w_prime = slope[rank];
    const Rational want_w = w * w;
    worst.weight =
        (std::max)(worst.weight, static_cast<double>(abs_of(got[rank] - want_w)) / bound_w);
    for (std::size_t c = 0; c < rank; ++c) {
      const Rational want_n = slope[c] * w - value[c] * w_prime;
      worst.numerator =
          (std::max)(worst.numerator, static_cast<double>(abs_of(got[c] - want_n)) / bound_n);
      const Rational want_q = want_n / want_w;
      const double q_err = static_cast<double>(abs_of(got[c] / got[rank] - want_q));
      const double q_bound = (bound_n + static_cast<double>(abs_of(want_q)) * bound_w) /
                             (static_cast<double>(want_w) - bound_w);
      worst.quotient = (std::max)(worst.quotient, q_err / q_bound);
    }
  }
  return worst;
}

template <class T>
void expect_derivative_at(const bs::Bspline<T>& b, const bs::Bspline<T>& d, std::size_t direction,
                          Route route, const std::vector<std::vector<Rational>>& points) {
  const QuotientRatios r = derivative_ratios<T>(b, d, direction, route, points);
  CAPTURE(r.numerator);
  CAPTURE(r.weight);
  CAPTURE(r.quotient);
  CHECK(r.numerator <= 1.0);
  CHECK(r.weight <= 1.0);
  CHECK(r.quotient <= 1.0);
}

template <class T>
void expect_derivative_values(const bs::Bspline<T>& b, const bs::Bspline<T>& d,
                              std::size_t direction, Route route, std::size_t step = 1) {
  expect_derivative_at<T>(b, d, direction, route, grid_of(domains_of(d), step));
}

struct DerivativeCase {
  const char* name;
  std::vector<Dir> dirs;
  std::size_t rank;
  std::size_t direction;
  Route route;
  /// Interior structure of the result in `direction`: a knot of multiplicity `m` at degree `p`
  /// becomes `m + p + 1` at degree `2 p` (numerator `A' w`: `max(m + 1 + p, m + p)`; `w^2`:
  /// `m + p`; the common refinement takes the larger), worked by hand per case.
  std::vector<Break> want;
  /// Multiplicity of the result's domain ends in `direction`: `2 p + 1` for an open direction,
  /// the seam multiplicity `p + m_bdy + 1` for a periodic one.
  std::int64_t ends;
};

const std::vector<DerivativeCase>& derivative_cases() {
  static const Dir per_c1{periodic_seam_knots(3, 2, {0.25, 0.5, 0.75}), 3, true};
  static const std::vector<DerivativeCase> cases = {
      // p = 2, m = 1: 1 + 2 + 1 = 4 at each knot.
      {"quadratic, two knots",
       {{clamped(2, {0.25, 0.5}), 2}},
       2,
       0,
       Route::projected,
       {{0.25, 4}, {0.5, 4}},
       5},
      // p = 3, m = 2: 2 + 3 + 1 = 6.
      {"cubic, a double knot",
       {{clamped(3, {0.5, 0.5}), 3}},
       1,
       0,
       Route::projected,
       {{0.5, 6}},
       7},
      // p = 2, m = 2 = p: the derivative jumps, 2 + 2 + 1 = 5 = 2 p + 1 (C^-1).
      {"quadratic, a C0 knot",
       {{clamped(2, {0.5, 0.5}), 2}},
       1,
       0,
       Route::projected,
       {{0.5, 5}},
       5},
      // p = 1, m = 1: 1 + 1 + 1 = 3 = 2 p + 1.
      {"linear", {{clamped(1, {0.5}), 1}}, 2, 0, Route::projected, {{0.5, 3}}, 3},
      {"cubic, no knot", {{clamped(3, {}), 3}}, 1, 0, Route::projected, {}, 7},
      // Surface, p = (2, 1). Direction 0: m = 1, 1 + 2 + 1 = 4.
      {"surface, direction 0",
       {{clamped(2, {0.5}), 2}, {clamped(1, {0.25}), 1}},
       1,
       0,
       Route::projected,
       {{0.5, 4}},
       5},
      // Direction 1 of the same surface: p = 1, 1 + 1 + 1 = 3.
      {"surface, direction 1",
       {{clamped(2, {0.5}), 2}, {clamped(1, {0.25}), 1}},
       1,
       1,
       Route::projected,
       {{0.25, 3}},
       3},
      // Periodic, p = 2, seam 1: every breakpoint 1 + 2 + 1 = 4.
      {"periodic quadratic",
       {{periodic_knots(4, 2), 2, true}},
       1,
       0,
       Route::converted,
       {{0.25, 4}, {0.5, 4}, {0.75, 4}},
       4},
      // p = 3, seam 1: 1 + 3 + 1 = 5.
      {"periodic cubic",
       {{periodic_knots(4, 3), 3, true}},
       2,
       0,
       Route::converted,
       {{0.25, 5}, {0.5, 5}, {0.75, 5}},
       5},
      // p = 3, seam 2 (C^1): the breakpoints 1 + 3 + 1 = 5, the seam 2 + 3 + 1 = 6.
      {"periodic cubic with a C1 seam",
       {per_c1},
       1,
       0,
       Route::converted,
       {{0.25, 5}, {0.5, 5}, {0.75, 5}},
       6},
      // The same on other domains, whose period is not 1 and whose origin is not 0.
      {"periodic quadratic on [2, 6]",
       {placed({periodic_knots(4, 2), 2, true}, kPlacements[1])},
       1,
       0,
       Route::converted,
       {{3.0, 4}, {4.0, 4}, {5.0, 4}},
       4},
      {"periodic cubic with a C1 seam on [-1, 3]",
       {placed(per_c1, Placement{-1.0, 4.0})},
       1,
       0,
       Route::converted,
       {{0.0, 5}, {1.0, 5}, {2.0, 5}},
       6},
      // A periodic direction beside an open one: differentiate either.
      {"surface periodic in direction 1, derivative in direction 0",
       {{clamped(2, {0.5}), 2}, {periodic_knots(4, 2), 2, true}},
       1,
       0,
       Route::converted,
       {{0.5, 4}},
       5},
      {"surface periodic in direction 1, derivative in direction 1",
       {{clamped(2, {0.5}), 2}, {periodic_knots(4, 2), 2, true}},
       1,
       1,
       Route::converted,
       {{0.25, 4}, {0.5, 4}, {0.75, 4}},
       4},
  };
  return cases;
}

}  // namespace

TEST_CASE_TEMPLATE("derivative_rational: the quotient rule at exact rational points", T, double,
                   float) {
  // Oracle: exact-rational evaluation of the numerator A, the weight w and their first
  // derivatives (bspline_exact_eval.hpp differentiates the recursive basis by the Leibniz rule),
  // assembled as (A' w - A w') / w^2 and compared with N / W of the result, which is rational.
  // The homogeneous N and W are compared as well, each with its own bound (derivative_bounds).
  for (const DerivativeCase& c : derivative_cases()) {
    CAPTURE(c.name);
    const bs::Bspline<T> b = make_spline<T>(c.dirs, c.rank, true, 41U);
    const bs::Bspline<T> d = bs::derivative_rational<T>(b, static_cast<long long>(c.direction));
    CHECK(d.rational());
    CHECK(d.rank() == c.rank);
    expect_derivative_values<T>(b, d, c.direction, c.route, c.dirs.size() > 1 ? 2 : 1);
  }
}

TEST_CASE_TEMPLATE("derivative_rational: the result has the doubled degree and the tabulated knots",
                   T, double, float) {
  // Oracle: tabulated structure (derivative_cases(), by hand). Degree 2 p in every direction
  // (`multiply` adds the operands' degrees in every direction); the differentiated direction keeps
  // a periodic form exactly when it had one, with the seam multiplicity p + m + 1 of the header of
  // derivative_rational.hpp; the other directions keep their forms.
  for (const DerivativeCase& c : derivative_cases()) {
    CAPTURE(c.name);
    const bs::Bspline<T> b = make_spline<T>(c.dirs, c.rank, true, 42U);
    const bs::Bspline<T> d = bs::derivative_rational<T>(b, static_cast<long long>(c.direction));
    REQUIRE(d.dim() == b.dim());
    for (std::size_t k = 0; k < d.dim(); ++k) {
      CAPTURE(k);
      CHECK(d.degrees()[k] == 2 * b.degrees()[k]);
      CHECK(dir_space<T>(d, k).periodic() == c.dirs[k].periodic);
    }
    const bs::BsplineSpace1D<T> s = dir_space<T>(d, c.direction);
    expect_structure(interior_structure<T>(s), c.want, 0.0);
    CHECK(end_multiplicities<T>(s) == std::make_pair(c.ends, c.ends));
  }
}

TEST_CASE_TEMPLATE("derivative_rational: the stereographic circle, closed forms", T, double,
                   float) {
  // Oracle: closed forms. The circle c(t) = (x, y) of the product tests has the homogeneous
  // control points (1, 0, 1), (1, 1, 1), (0, 2, 2); its derivative is x' = -4 t / (1 + t^2)^2 and
  // y' = 2 (1 - t^2) / (1 + t^2)^2, whose weight is (1 + t^2)^2. The quotient N / W of the result
  // is compared exactly, within (B_N + |c| B_W) / (W_c - B_W) (derivative_bounds), on the Bezier
  // curve and on the curve refined at 1/4 and 1/2.
  const Dir quad{clamped(2, {}), 2};
  const bs::Bspline<T> c0 = curve<T>(quad, {1, 0, 1, 1, 1, 1, 0, 2, 2}, true);
  for (const bool refine : {false, true}) {
    CAPTURE(refine);
    const bs::Bspline<T> c = refine ? insert_in<T>(c0, 0, {0.25, 0.5}) : c0;
    const bs::Bspline<T> d = bs::derivative_rational<T>(c, 0);
    const auto [bound_n, bound_w] = derivative_bounds<T>(c, 0, Route::projected);
    for (const Rational& t :
         {Rational(1, 5), Rational(1, 3), Rational(3, 8), Rational(2, 3), Rational(7, 8)}) {
      CAPTURE(static_cast<double>(t));
      const Rational w = (1 + t * t) * (1 + t * t);
      const std::vector<Rational> v = oracle::exact_value<T>(d, std::vector<Rational>{t});
      REQUIRE(v.size() == 3);
      const std::array<Rational, 2> want = {-4 * t / w, 2 * (1 - t * t) / w};
      for (std::size_t k = 0; k < 2; ++k) {
        CAPTURE(k);
        const double q_err = static_cast<double>(abs_of(v[k] / v[2] - want[k]));
        const double q_bound = (bound_n + static_cast<double>(abs_of(want[k])) * bound_w) /
                               (static_cast<double>(w) - bound_w);
        CHECK(q_err <= q_bound);
      }
    }
  }
}

TEST_CASE_TEMPLATE("derivative_rational: a periodic derivative closes at the seam", T, double,
                   float) {
  // Oracle: exact-rational evaluation at the two ends of the periodic direction. The operand's
  // seam is C^1 or smoother in every case, so its exact value and first derivative agree at the
  // two ends (checked, from the exact evaluation), and the quotient rule gives one value there;
  // the derivative must meet it from both sides.
  std::size_t checked = 0;
  for (const DerivativeCase& c : derivative_cases()) {
    if (!c.dirs[c.direction].periodic) {
      continue;
    }
    ++checked;
    CAPTURE(c.name);
    const bs::Bspline<T> b = make_spline<T>(c.dirs, c.rank, true, 43U);
    const bs::Bspline<T> d = bs::derivative_rational<T>(b, static_cast<long long>(c.direction));
    const std::vector<Domain> doms = domains_of(d);
    std::vector<std::vector<Rational>> ends(2);
    for (std::size_t k = 0; k < d.dim(); ++k) {
      const Rational lo = oracle::exact(doms[k].first);
      const Rational hi = oracle::exact(doms[k].second);
      ends[0].push_back(k == c.direction ? lo : lo + (hi - lo) * Rational(37, 100));
      ends[1].push_back(k == c.direction ? hi : lo + (hi - lo) * Rational(37, 100));
    }
    std::vector<int> orders(d.dim(), 0);
    orders[c.direction] = 1;
    REQUIRE(oracle::exact_value<T>(b, ends[0]) == oracle::exact_value<T>(b, ends[1]));
    REQUIRE(oracle::exact_value<T>(b, ends[0], orders) ==
            oracle::exact_value<T>(b, ends[1], orders));
    expect_derivative_at<T>(b, d, c.direction, c.route, ends);
  }
  CHECK(checked == 6);
}

TEST_CASE("derivative_rational: refusals and their messages") {
  using pantr::value_error;
  const Dir quad{clamped(2, {0.5}), 2};
  const Dir constant{clamped(0, {0.5}), 0};
  const bs::Bspline<double> rational = make_spline<double>({quad}, 1, true, 1U);
  const bs::Bspline<double> plain = make_spline<double>({quad}, 1, false, 1U);
  const bs::Bspline<double> surface = make_spline<double>({quad, constant}, 1, true, 2U);
  const auto derive = [](const bs::Bspline<double>& b, long long direction) {
    return bs::derivative_rational<double>(b, direction);
  };

  CHECK_THROWS_WITH_AS(static_cast<void>(derive(plain, 0)),
                       "derivative_rational is for rational B-splines.", value_error);
  // The kind of the spline is checked before the direction.
  CHECK_THROWS_WITH_AS(static_cast<void>(derive(plain, 7)),
                       "derivative_rational is for rational B-splines.", value_error);
  CHECK_THROWS_WITH_AS(static_cast<void>(derive(rational, 1)),
                       "direction must be in [0, 1), got 1.", value_error);
  CHECK_THROWS_WITH_AS(static_cast<void>(derive(rational, -1)),
                       "direction must be in [0, 1), got -1.", value_error);
  CHECK_THROWS_WITH_AS(static_cast<void>(derive(surface, 2)), "direction must be in [0, 2), got 2.",
                       value_error);
  CHECK_THROWS_WITH_AS(static_cast<void>(derive(surface, 1)),
                       "Derivative of a degree-0 B-spline is not defined.", value_error);

  // A periodic direction whose seam is C^0 or worse (seam multiplicity >= degree) has no periodic
  // derivative; one multiplicity less (C^1 at degree 2) is served (derivative_cases()).
  const Dir c0_quadratic{periodic_seam_knots(2, 2, {0.25, 0.5, 0.75}), 2, true};
  const Dir c0_cubic{periodic_seam_knots(3, 3, {0.25, 0.5, 0.75}), 3, true};
  CHECK_THROWS_WITH_AS(
      static_cast<void>(derive(make_spline<double>({c0_quadratic}, 1, true, 3U), 0)),
      "Cannot differentiate a periodic rational B-spline whose seam is not C^1 (seam multiplicity "
      "2 >= degree 2): its derivative is discontinuous at the seam and has no periodic "
      "representation.",
      value_error);
  CHECK_THROWS_WITH_AS(
      static_cast<void>(derive(make_spline<double>({c0_cubic}, 1, true, 4U), 0)),
      "Cannot differentiate a periodic rational B-spline whose seam is not C^1 (seam multiplicity "
      "3 >= degree 3): its derivative is discontinuous at the seam and has no periodic "
      "representation.",
      value_error);
  // The refusal concerns the direction differentiated: the same surface, differentiated along
  // its open direction, is served.
  const Dir open_dir{clamped(2, {0.5}), 2};
  CHECK_NOTHROW(
      static_cast<void>(derive(make_spline<double>({open_dir, c0_quadratic}, 1, true, 5U), 0)));
  CHECK_THROWS_WITH_AS(
      static_cast<void>(derive(make_spline<double>({open_dir, c0_quadratic}, 1, true, 5U), 1)),
      "Cannot differentiate a periodic rational B-spline whose seam is not C^1 (seam multiplicity "
      "2 >= degree 2): its derivative is discontinuous at the seam and has no periodic "
      "representation.",
      value_error);
  // A discontinuous (C^-1) seam, multiplicity p + 1, never reaches the derivative: the space that
  // would carry it is refused at construction, so the refusal above meets multiplicity p alone.
  const Dir cm1_quadratic{periodic_seam_knots(2, 3, {0.25, 0.5, 0.75}), 2, true};
  CHECK_THROWS_WITH_AS(
      static_cast<void>(make_spline<double>({cm1_quadratic}, 1, true, 3U)),
      "a periodic space of degree 2 repeats its seam knot 0.0 3 times, more than "
      "degree = 2: the basis is discontinuous (C^-1) at the seam, which a periodic "
      "space cannot represent. Use the open form instead: a non-periodic space, "
      "as to_open_bspline returns.",
      value_error);

  // The degree-keeping derivative of the numerator refuses what it refuses for a non-rational
  // spline: an unclamped direction, and a C^-1 interior knot.
  const bs::Bspline<double> unclamped =
      make_spline<double>({{{0, 1, 2, 3, 4, 5, 6, 7, 8}, 2}}, 1, true, 6U);
  const std::string got = message_of([&] { static_cast<void>(derive(unclamped, 0)); });
  CHECK(got.find("Degree-preserving derivative in direction 0 (its degree-1 hodograph) needs a "
                 "clamped knot vector") == 0);
  const bs::Bspline<double> jump =
      make_spline<double>({{clamped(2, {0.5, 0.5, 0.5}), 2}}, 1, true, 7U);
  CHECK_THROWS_WITH_AS(
      static_cast<void>(derive(jump, 0)),
      "Degree-preserving derivative in direction 0 (its degree-1 hodograph) cannot walk a knot "
      "vector that repeats the knot 0.5 3 times at degree 1: a knot may repeat at most degree + 1 "
      "= 2 times.",
      value_error);
}

// ---------------------------------------------------------------------------------------------
// linalg::lstsq_min_norm
// ---------------------------------------------------------------------------------------------

namespace {

template <class T>
la::RowMatrix<T> matrix_of(std::size_t rows, std::size_t cols, const std::vector<double>& v) {
  REQUIRE(v.size() == rows * cols);
  la::RowMatrix<T> m(static_cast<Eigen::Index>(rows), static_cast<Eigen::Index>(cols));
  for (std::size_t i = 0; i < rows; ++i) {
    for (std::size_t j = 0; j < cols; ++j) {
      m(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) =
          static_cast<T>(v[i * cols + j]);
    }
  }
  return m;
}

/// Whether the solution has the extents `(rows, cols)` and each entry is within `tol` of `want`
/// (row-major).
template <class T>
bool solution_matches(const pantr::NdArray<T>& got, std::size_t rows, std::size_t cols,
                      const std::vector<double>& want, double tol) {
  if (got.shape().size() != 2 || got.shape()[0] != rows || got.shape()[1] != cols) {
    return false;
  }
  bool ok = true;
  for (std::size_t i = 0; i < rows * cols; ++i) {
    const double err = std::abs(static_cast<double>(got.data()[i]) - want[i]);
    INFO("entry " << i << ": got " << static_cast<double>(got.data()[i]) << ", want " << want[i]
                  << ", error " << err << ", tolerance " << tol);
    ok = ok && err <= tol;
  }
  return ok;
}

constexpr double kEpsDouble = std::numeric_limits<double>::epsilon();

/// The error allowed for a solution of size `scale` from a backward-stable solve (SVD or QR) in
/// double of a system of `n` unknowns and condition number `kappa_power` (the condition number, or
/// its square for the residual-dependent part of an inconsistent system), then rounded to `T`: `32
/// n kappa eps_double scale + u_T scale`. The factor `32 n` is admitted as a heuristic: the
/// polynomial in `n` of an SVD solve's backward error is not derived here, only bounded generously
/// for the sizes below; the second term is the rounding of the result to `T`.
template <class T>
double solve_tolerance(std::size_t n, double kappa_power, double scale) {
  return (32.0 * static_cast<double>(n) * kappa_power * kEpsDouble + unit_roundoff<T>()) * scale;
}

/// A least-squares solver under test.
template <class T>
using Solver = pantr::NdArray<T> (*)(const la::RowMatrix<T>&, const la::RowMatrix<T>&);

/// The SVD solver and the banded QR one, which promises the SVD's answer up to rounding; every
/// `lstsq_min_norm` case below runs on both.
template <class T>
std::array<std::pair<const char*, Solver<T>>, 2> solvers() {
  return {
      {{"lstsq_min_norm", [](const la::RowMatrix<T>& a,
                             const la::RowMatrix<T>& b) { return la::lstsq_min_norm<T>(a, b); }},
       {"lstsq_min_norm_banded", [](const la::RowMatrix<T>& a, const la::RowMatrix<T>& b) {
          return la::lstsq_min_norm_banded<T>(a, b);
        }}}};
}

/// Whether two arrays hold the same values bit for bit, NaNs included at the same places.
template <class T>
bool same_bits(const pantr::NdArray<T>& x, const pantr::NdArray<T>& y) {
  if (!std::ranges::equal(x.shape(), y.shape())) {
    return false;
  }
  return std::memcmp(x.data(), y.data(), x.flat().size() * sizeof(T)) == 0;
}

}  // namespace

TEST_CASE_TEMPLATE("lstsq_min_norm: a square full-rank system returns its constructed solution", T,
                   double, float) {
  // Oracle: a solution fixed by construction. A is the tridiagonal (2, 1; 1, 2, 1; 1, 2), whose
  // eigenvalues 2 - sqrt 2, 2, 2 + sqrt 2 give the condition number (2 + sqrt 2) / (2 - sqrt 2) =
  // 5.83; X is chosen and B = A X formed by hand (small dyadic numbers, exact).
  const la::RowMatrix<T> a = matrix_of<T>(3, 3, {2, 1, 0, 1, 2, 1, 0, 1, 2});
  const std::vector<double> x = {1, 2, -1, 0.5, 3, -2};
  const la::RowMatrix<T> b = matrix_of<T>(3, 2, {1, 4.5, 2, 1, 5, -3.5});
  for (const auto& [name, solve] : solvers<T>()) {
    CAPTURE(name);
    const pantr::NdArray<T> got = solve(a, b);
    CHECK(solution_matches<T>(got, 3, 2, x, solve_tolerance<T>(3, 5.83, 3.0)));
  }
}

TEST_CASE_TEMPLATE(
    "lstsq_min_norm: an overdetermined inconsistent system gives the normal equations", T, double,
    float) {
  // Oracle: closed form. Fitting a line to (0, 1), (1, 3), (2, 2), (3, 5): with mean abscissa 3/2
  // and mean ordinate 11/4, slope = S_xy / S_xx = 5.5 / 5 = 1.1 and intercept = 11/4 - 1.1 (3/2) =
  // 1.1. A^T A = (4, 6; 6, 14) has eigenvalues 9 +- sqrt 61, so kappa(A)^2 = 14.1.
  const la::RowMatrix<T> a = matrix_of<T>(4, 2, {1, 0, 1, 1, 1, 2, 1, 3});
  const la::RowMatrix<T> b = matrix_of<T>(4, 1, {1, 3, 2, 5});
  for (const auto& [name, solve] : solvers<T>()) {
    CAPTURE(name);
    const pantr::NdArray<T> got = solve(a, b);
    CHECK(solution_matches<T>(got, 2, 1, {1.1, 1.1}, solve_tolerance<T>(2, 14.2, 1.1)));
  }
}

TEST_CASE_TEMPLATE("lstsq_min_norm: an underdetermined system returns the minimum-norm solution", T,
                   double, float) {
  // Oracle: x = A^T (A A^T)^-1 b for a full-row-rank A. A = (1, 0, 1; 0, 1, 1), A A^T = (2, 1; 1,
  // 2) with inverse (2, -1; -1, 2) / 3, b = (1, 2): (A A^T)^-1 b = (0, 1), x = (0, 1, 1), of norm
  // sqrt 2 where (1, 2, 0), another solution, has sqrt 5. kappa(A) = sqrt 3.
  const la::RowMatrix<T> a = matrix_of<T>(2, 3, {1, 0, 1, 0, 1, 1});
  const la::RowMatrix<T> b = matrix_of<T>(2, 1, {1, 2});
  for (const auto& [name, solve] : solvers<T>()) {
    CAPTURE(name);
    const pantr::NdArray<T> got = solve(a, b);
    CHECK(solution_matches<T>(got, 3, 1, {0, 1, 1}, solve_tolerance<T>(3, 1.8, 1.0)));
  }
}

TEST_CASE_TEMPLATE("lstsq_min_norm: a rank-deficient matrix gives the pseudoinverse solution", T,
                   double, float) {
  // Oracle: the pseudoinverse of a rank-one matrix in closed form, A = u v^T gives A^+ = v u^T /
  // (|u|^2 |v|^2). A is the 3 x 2 matrix of ones (u = (1, 1, 1), v = (1, 1), |u|^2 |v|^2 = 6).
  // b = (2, 2, 2) is consistent, A x = b, x = (1, 1) the minimum-norm solution of x_1 + x_2 = 2;
  // b = (1, 0, 0) is not, and the least-squares minimum-norm solution is v (u . b) / 6 = (1/6,
  // 1/6). The second singular value is rounding noise far below the rank cutoff; without the
  // cutoff its reciprocal would dominate the answer.
  const la::RowMatrix<T> a = matrix_of<T>(3, 2, {1, 1, 1, 1, 1, 1});
  const la::RowMatrix<T> b = matrix_of<T>(3, 2, {2, 1, 2, 0, 2, 0});
  for (const auto& [name, solve] : solvers<T>()) {
    CAPTURE(name);
    const pantr::NdArray<T> got = solve(a, b);
    CHECK(solution_matches<T>(got, 2, 2, {1, 1.0 / 6.0, 1, 1.0 / 6.0},
                              solve_tolerance<T>(2, 1.0, 1.0)));
  }
}

TEST_CASE_TEMPLATE("lstsq_min_norm: a null column of the matrix gets the entry zero", T, double,
                   float) {
  // Oracle: constructed. A = (1, 0, 2; 0, 0, 3) has a zero column, so the second unknown does not
  // enter A x and the minimum-norm solution sets it to 0. b = (5, 6): 3 x_3 = 6, x_3 = 2, x_1 =
  // 5 - 4 = 1.
  const la::RowMatrix<T> a = matrix_of<T>(2, 3, {1, 0, 2, 0, 0, 3});
  const la::RowMatrix<T> b = matrix_of<T>(2, 1, {5, 6});
  for (const auto& [name, solve] : solvers<T>()) {
    CAPTURE(name);
    const pantr::NdArray<T> got = solve(a, b);
    CHECK(solution_matches<T>(got, 3, 1, {1, 0, 2}, solve_tolerance<T>(3, 4.0, 2.0)));
    CHECK(got.data()[1] == T(0));
  }
}

TEST_CASE_TEMPLATE(
    "lstsq_min_norm: singular values at or below eps(double) max(m, n) s_max are zero", T, double,
    float) {
  // Oracle: the rule of numpy.linalg.lstsq with rcond = None: a singular value s_i <= eps max(m, n)
  // s_max is dropped. A = diag(s_1, s_2) (padded with zeros) has its entries as singular values,
  // exactly. For b = (1, 1), the kept answer is (1 / s_1, 1 / s_2) and the dropped one
  // (1 / s_1, 0). The cutoff is 3 eps s_1 for a 3 x 2 and a 2 x 3 matrix (the larger extent: 2 eps
  // would keep 2.5 eps), relative to the largest singular value (s_1 of 1, 1024 and 1/1024 tell
  // it from an absolute one), and the comparison is strict (s_2 = 3 eps s_1 is dropped).
  const double eps = kEpsDouble;
  struct Cutoff {
    double s1;
    double s2_over_eps_s1;
    bool kept;
  };
  const double big = 1024.0;
  const std::vector<Cutoff> cases = {
      {1.0, 2.5, false},       {1.0, 3.0, false},        {1.0, 3.5, true},
      {big, 2.5, false},       {big, 3.0, false},        {big, 3.5, true},
      {1.0 / big, 2.5, false}, {1.0 / big, 3.0, false},  {1.0 / big, 3.5, true},
      {1.0, 1e-9 / eps, true}, {1.0, 1e-17 / eps, false}};
  for (const Cutoff& c : cases) {
    for (const bool tall : {true, false}) {
      const double s2 = c.s2_over_eps_s1 * eps * c.s1;
      CAPTURE(c.s1);
      CAPTURE(c.s2_over_eps_s1);
      CAPTURE(tall);
      const la::RowMatrix<T> a = tall ? matrix_of<T>(3, 2, {c.s1, 0, 0, s2, 0, 0})
                                      : matrix_of<T>(2, 3, {c.s1, 0, 0, 0, s2, 0});
      const la::RowMatrix<T> b = tall ? matrix_of<T>(3, 1, {1, 1, 0}) : matrix_of<T>(2, 1, {1, 1});
      for (const auto& [name, solve] : solvers<T>()) {
        CAPTURE(name);
        const pantr::NdArray<T> got = solve(a, b);
        const double first = 1.0 / static_cast<double>(static_cast<T>(c.s1));
        const double second = c.kept ? 1.0 / static_cast<double>(static_cast<T>(s2)) : 0.0;
        CHECK(solution_matches<T>(
            got, tall ? 2 : 3, 1,
            tall ? std::vector<double>{first, second} : std::vector<double>{first, second, 0},
            solve_tolerance<T>(2, 1.0, (std::max)(first, second))));
      }
    }
  }
}

TEST_CASE("lstsq_min_norm: a single-precision matrix is decomposed in double") {
  // Oracle: numpy decomposes in double whatever the storage type. A = diag(1, 1e-9) held in
  // float has a second singular value, 1e-9, below float's eps(float) * 2 (2.4e-7) and so zero
  // for a single-precision decomposition, but far above eps(double) * 2: the answer for b = (1, 1)
  // is (1, 1 / stored 1e-9), not (1, 0).
  const la::RowMatrix<float> a = matrix_of<float>(2, 2, {1, 0, 0, 1e-9});
  const la::RowMatrix<float> b = matrix_of<float>(2, 1, {1, 1});
  const double stored = static_cast<double>(static_cast<float>(1e-9));
  for (const auto& [name, solve] : solvers<float>()) {
    CAPTURE(name);
    const pantr::NdArray<float> got = solve(a, b);
    CHECK(solution_matches<float>(got, 2, 1, {1.0, 1.0 / stored},
                                  solve_tolerance<float>(2, 1.0, 1e9)));
  }
}

TEST_CASE_TEMPLATE("lstsq_min_norm_banded: a banded system with dense trailing columns", T, double,
                   float) {
  // Oracle: a solution fixed by construction. A (8 x 6) has, in its first four columns, a 2 in
  // column i / 2 of row i and a 1 after it in odd rows; column 4 is 0.5 in the first four rows and
  // column 5 alternates 1, -1. Held dense (`border` 2), the last two columns leave the rest banded
  // with width 2; with `border` 0 every row spans up to all six columns, and the answer is the
  // same. B = A X with X = (j + 1, -(j + 1)) by row j. kappa_2(A) = 25.5 (numpy.linalg.cond).
  const std::size_t m = 8;
  const std::size_t n = 6;
  std::vector<double> av(m * n, 0.0);
  for (std::size_t i = 0; i < m; ++i) {
    const std::size_t j = i / 2;
    av[i * n + j] = 2.0;
    if (i % 2 == 1 && j + 1 < 4) {
      av[i * n + j + 1] = 1.0;
    }
    av[i * n + 4] = i < 4 ? 0.5 : 0.0;
    av[i * n + 5] = (i % 2 == 0) ? 1.0 : -1.0;
  }
  std::vector<double> x(n * 2);
  for (std::size_t j = 0; j < n; ++j) {
    x[j * 2] = static_cast<double>(j + 1);
    x[j * 2 + 1] = -static_cast<double>(j + 1);
  }
  std::vector<double> bv(m * 2, 0.0);
  for (std::size_t i = 0; i < m; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      bv[i * 2] += av[i * n + j] * x[j * 2];
      bv[i * 2 + 1] += av[i * n + j] * x[j * 2 + 1];
    }
  }
  const la::RowMatrix<T> a = matrix_of<T>(m, n, av);
  const la::RowMatrix<T> b = matrix_of<T>(m, 2, bv);
  for (const Eigen::Index border : {Eigen::Index{2}, Eigen::Index{0}}) {
    CAPTURE(border);
    const std::optional<pantr::NdArray<T>> got = la::try_lstsq_banded<T>(a, b, border);
    REQUIRE(got.has_value());
    CHECK(solution_matches<T>(*got, n, 2, x, solve_tolerance<T>(n, 25.6, 6.0)));
  }
}

TEST_CASE_TEMPLATE("try_lstsq_banded: the full-rank cases above are answered by the QR", T, double,
                   float) {
  // Oracle: the constructed solutions of the square and the overdetermined `lstsq_min_norm` cases
  // above (kappa 5.83 and kappa^2 14.1). Both are far inside the certificate's margin, so the QR
  // must answer them itself rather than leave them to the SVD.
  const la::RowMatrix<T> sq = matrix_of<T>(3, 3, {2, 1, 0, 1, 2, 1, 0, 1, 2});
  const std::optional<pantr::NdArray<T>> x_sq =
      la::try_lstsq_banded<T>(sq, matrix_of<T>(3, 2, {1, 4.5, 2, 1, 5, -3.5}));
  REQUIRE(x_sq.has_value());
  CHECK(solution_matches<T>(*x_sq, 3, 2, {1, 2, -1, 0.5, 3, -2}, solve_tolerance<T>(3, 5.83, 3.0)));
  const la::RowMatrix<T> tall = matrix_of<T>(4, 2, {1, 0, 1, 1, 1, 2, 1, 3});
  const std::optional<pantr::NdArray<T>> x_tall =
      la::try_lstsq_banded<T>(tall, matrix_of<T>(4, 1, {1, 3, 2, 5}));
  REQUIRE(x_tall.has_value());
  CHECK(solution_matches<T>(*x_tall, 2, 1, {1.1, 1.1}, solve_tolerance<T>(2, 14.2, 1.1)));
}

TEST_CASE_TEMPLATE("lstsq_min_norm_banded: where it cannot certify full rank it is the SVD", T,
                   double, float) {
  // Oracle: `lstsq_min_norm` itself, bit for bit, on each input the documented fallbacks name: a
  // non-finite right-hand side (the NaN must spread as the SVD spreads it), a ratio of singular
  // values between the SVD's cutoff and the QR's margin sqrt(eps) (1e-10 here), one at the
  // cutoff (1e-17), an exactly dependent column, and more columns than rows.
  const T nan = std::numeric_limits<T>::quiet_NaN();
  struct Fallback {
    const char* what;
    la::RowMatrix<T> a;
    la::RowMatrix<T> b;
  };
  la::RowMatrix<T> b_nan = matrix_of<T>(3, 1, {1, 2, 3});
  b_nan(1, 0) = nan;
  const std::vector<Fallback> cases = {
      {"non-finite b", matrix_of<T>(3, 2, {2, 1, 0, 2, 1, 0}), b_nan},
      {"ratio 1e-10", matrix_of<T>(3, 2, {1, 0, 0, 1e-10, 0, 0}), matrix_of<T>(3, 1, {1, 1, 1})},
      {"ratio 1e-17", matrix_of<T>(3, 2, {1, 0, 0, 1e-17, 0, 0}), matrix_of<T>(3, 1, {1, 1, 1})},
      {"dependent column", matrix_of<T>(3, 2, {1, 2, 2, 4, 3, 6}), matrix_of<T>(3, 1, {1, 0, 1})},
      {"wide", matrix_of<T>(2, 3, {1, 0, 1, 0, 1, 1}), matrix_of<T>(2, 1, {1, 2})},
  };
  for (const Fallback& c : cases) {
    CAPTURE(c.what);
    CHECK_FALSE(la::try_lstsq_banded<T>(c.a, c.b).has_value());
    CHECK(same_bits<T>(la::lstsq_min_norm_banded<T>(c.a, c.b), la::lstsq_min_norm<T>(c.a, c.b)));
  }
}

TEST_CASE_TEMPLATE("try_lstsq_banded_known_rank: a full-rank system the certificate declines", T,
                   double, float) {
  // Oracle: a solution fixed by construction, X = (1, 2), B = A X. The singular values of A are 1
  // and 1e-10: full rank, so the SVD keeps both (its cutoff is 3 eps), while the rank certificate's
  // margin sqrt(eps) declines it. The QR answers it, and agrees with the SVD; kappa_2 = 1e10.
  const la::RowMatrix<T> a = matrix_of<T>(3, 2, {1, 0, 0, 1e-10, 0, 0});
  const la::RowMatrix<T> b = matrix_of<T>(3, 1, {1, 2e-10, 0});
  REQUIRE_FALSE(la::try_lstsq_banded<T>(a, b).has_value());
  const std::optional<pantr::NdArray<T>> got = la::try_lstsq_banded_known_rank<T>(a, b);
  REQUIRE(got.has_value());
  const double tol = solve_tolerance<T>(2, 1e10, 2.0);
  CHECK(solution_matches<T>(*got, 2, 1, {1, 2}, tol));
  CHECK(solution_matches<T>(la::lstsq_known_rank_banded<T>(a, b), 2, 1, {1, 2}, tol));
  CHECK(solution_matches<T>(la::lstsq_min_norm<T>(a, b), 2, 1, {1, 2}, tol));
}

TEST_CASE_TEMPLATE("try_lstsq_banded_known_rank: where it gives no answer it is the SVD", T, double,
                   float) {
  // Oracle: `lstsq_min_norm` itself, bit for bit, on each input the documented refusals name: a
  // zero column (rank-deficient whatever the caller believed), a non-finite right-hand side, and
  // more columns than rows.
  const T nan = std::numeric_limits<T>::quiet_NaN();
  struct Refusal {
    const char* what;
    la::RowMatrix<T> a;
    la::RowMatrix<T> b;
  };
  la::RowMatrix<T> b_nan = matrix_of<T>(3, 1, {1, 2, 3});
  b_nan(1, 0) = nan;
  const std::vector<Refusal> cases = {
      {"zero column", matrix_of<T>(3, 2, {1, 0, 2, 0, 3, 0}), matrix_of<T>(3, 1, {1, 0, 1})},
      {"non-finite b", matrix_of<T>(3, 2, {2, 1, 0, 2, 1, 0}), b_nan},
      {"wide", matrix_of<T>(2, 3, {1, 0, 1, 0, 1, 1}), matrix_of<T>(2, 1, {1, 2})},
  };
  for (const Refusal& c : cases) {
    CAPTURE(c.what);
    CHECK_FALSE(la::try_lstsq_banded_known_rank<T>(c.a, c.b).has_value());
    CHECK(same_bits<T>(la::lstsq_known_rank_banded<T>(c.a, c.b), la::lstsq_min_norm<T>(c.a, c.b)));
  }
}

TEST_CASE_TEMPLATE("try_lstsq_banded_known_rank: a solution that is not finite in T is refused", T,
                   double, float) {
  // Oracle: the documented refusal, then `lstsq_min_norm` bit for bit. A = (0.5), B = (max T): the
  // solution 2 max overflows `double` already for `T = double`, and is finite in `double` but
  // overflows on the rounding to `float`. Every other refusal lets the input through: A and B
  // finite, a square system, a nonzero pivot.
  const la::RowMatrix<T> a = matrix_of<T>(1, 1, {0.5});
  const la::RowMatrix<T> b =
      matrix_of<T>(1, 1, {static_cast<double>(std::numeric_limits<T>::max())});
  CHECK_FALSE(la::try_lstsq_banded_known_rank<T>(a, b).has_value());
  CHECK(same_bits<T>(la::lstsq_known_rank_banded<T>(a, b), la::lstsq_min_norm<T>(a, b)));
}

TEST_CASE_TEMPLATE("try_lstsq_banded_known_rank: a non-finite entry of A is refused", T, double,
                   float) {
  // Oracle: the documented refusal, then `lstsq_min_norm`'s own refusal of the input. A =
  // diag(inf, 1): the infinite pivot is never rotated against, so without the input check the
  // back substitution would give the finite (0, 1).
  la::RowMatrix<T> a = matrix_of<T>(2, 2, {1, 0, 0, 1});
  a(0, 0) = std::numeric_limits<T>::infinity();
  const la::RowMatrix<T> b = matrix_of<T>(2, 1, {1, 1});
  CHECK_FALSE(la::try_lstsq_banded_known_rank<T>(a, b).has_value());
  CHECK_THROWS_WITH_AS(static_cast<void>(la::lstsq_known_rank_banded<T>(a, b)),
                       "SVD did not converge in Linear Least Squares", pantr::value_error);
}

TEST_CASE_TEMPLATE("try_lstsq_banded_known_rank: keeps a singular value the SVD drops", T, double,
                   float) {
  // Oracle: a solution fixed by construction, X = (1, 2), B = A X, with A = diag(1, 1e-17) on top
  // of a zero row. The SVD's cutoff, max(m, n) eps times the largest singular value, drops the
  // second; the QR of a diagonal matrix rotates nothing and keeps it. So the two give (1, 2) and
  // (1, 0): the documented departure past the SVD's cutoff. The tolerance only separates the two
  // answers.
  const la::RowMatrix<T> a = matrix_of<T>(3, 2, {1, 0, 0, 1e-17, 0, 0});
  const la::RowMatrix<T> b = matrix_of<T>(3, 1, {1, 2e-17, 0});
  const std::optional<pantr::NdArray<T>> got = la::try_lstsq_banded_known_rank<T>(a, b);
  REQUIRE(got.has_value());
  CHECK(solution_matches<T>(*got, 2, 1, {1, 2}, 1e-6));
  CHECK(solution_matches<T>(la::lstsq_min_norm<T>(a, b), 2, 1, {1, 0}, 1e-6));
}

namespace {

/// A matrix held by its banded rows and dense trailing columns, with the storage the view points
/// into.
template <class T>
struct OwnedBands {
  std::vector<T> values;
  std::vector<std::int64_t> first_col;
  Eigen::Index width;
  Eigen::Index cols;
  std::vector<T> border{};
  Eigen::Index border_cols{0};

  [[nodiscard]] la::BandedRows<T> view() const {
    return {.values = values,
            .first_col = first_col,
            .width = width,
            .cols = cols,
            .border = border,
            .border_cols = border_cols};
  }
};

/// Five rows of width 3 over four columns, row `i` starting at column `i - 1`: the first row's run
/// starts before column 0 and the last two end past column 3, and every slot outside the matrix
/// holds a NaN, which the matrix does not contain. Dense, it is
/// `[[4,1,0,0],[1,4,1,0],[0,1,4,1],[0,0,1,4],[0,0,0,2]]`.
template <class T>
OwnedBands<T> five_by_four_bands() {
  const T nan = std::numeric_limits<T>::quiet_NaN();
  return {.values = {nan, 4, 1, 1, 4, 1, 1, 4, 1, 1, 4, nan, 2, nan, nan},
          .first_col = {-1, 0, 1, 2, 3},
          .width = 3,
          .cols = 4};
}

}  // namespace

TEST_CASE_TEMPLATE("lstsq_known_rank_banded: banded rows give the solution of their matrix", T,
                   double, float) {
  // Oracle: a solution fixed by construction, X = (1, 2, -1, 3), B = A X in integers, so exact in
  // `T`. The NaNs in the slots outside the matrix are not entries of it, so the solve answers.
  // The tolerance is `solve_tolerance` at the matrix's own 2-norm condition number, from its SVD.
  const OwnedBands<T> bands = five_by_four_bands<T>();
  const la::RowMatrix<T> dense =
      matrix_of<T>(5, 4, {4, 1, 0, 0, 1, 4, 1, 0, 0, 1, 4, 1, 0, 0, 1, 4, 0, 0, 0, 2});
  const la::RowMatrix<T> b = matrix_of<T>(5, 1, {6, 8, 1, 11, 6});
  const Eigen::JacobiSVD<Eigen::MatrixXd> svd(dense.template cast<double>());
  const double kappa = svd.singularValues()(0) / svd.singularValues()(3);
  const double tol = solve_tolerance<T>(4, kappa, 3.0);
  const std::vector<double> want = {1, 2, -1, 3};

  const std::optional<pantr::NdArray<T>> got = la::try_lstsq_banded_known_rank<T>(bands.view(), b);
  REQUIRE(got.has_value());
  CHECK(solution_matches<T>(*got, 4, 1, want, tol));
  CHECK(solution_matches<T>(la::lstsq_known_rank_banded<T>(bands.view(), b), 4, 1, want, tol));
  CHECK(solution_matches<T>(la::lstsq_known_rank_banded<T>(dense, b), 4, 1, want, tol));
}

TEST_CASE_TEMPLATE("lstsq_known_rank_banded: banded rows it refuses go to the SVD of their matrix",
                   T, double, float) {
  // Oracle: `lstsq_min_norm` over the dense matrix the bands hold, bit for bit: the fallback hands
  // it that same matrix. Each input is one of the documented refusals: a column no row's run
  // reaches, a non-finite right-hand side, fewer rows than columns.
  const T nan = std::numeric_limits<T>::quiet_NaN();
  struct Refusal {
    const char* what;
    OwnedBands<T> bands;
    la::RowMatrix<T> dense;
    la::RowMatrix<T> b;
  };
  la::RowMatrix<T> b_nan = matrix_of<T>(5, 1, {6, 8, 1, 11, 6});
  b_nan(2, 0) = nan;
  const std::vector<Refusal> cases = {
      {"zero column",
       {.values = {1, 2, 3}, .first_col = {0, 0, 0}, .width = 1, .cols = 2},
       matrix_of<T>(3, 2, {1, 0, 2, 0, 3, 0}),
       matrix_of<T>(3, 1, {1, 0, 1})},
      {"non-finite b", five_by_four_bands<T>(),
       matrix_of<T>(5, 4, {4, 1, 0, 0, 1, 4, 1, 0, 0, 1, 4, 1, 0, 0, 1, 4, 0, 0, 0, 2}), b_nan},
      {"wide",
       {.values = {1, 1, 1, 1}, .first_col = {0, 1}, .width = 2, .cols = 3},
       matrix_of<T>(2, 3, {1, 1, 0, 0, 1, 1}),
       matrix_of<T>(2, 1, {1, 2})},
  };
  for (const Refusal& c : cases) {
    CAPTURE(c.what);
    CHECK_FALSE(la::try_lstsq_banded_known_rank<T>(c.bands.view(), c.b).has_value());
    CHECK(same_bits<T>(la::lstsq_known_rank_banded<T>(c.bands.view(), c.b),
                       la::lstsq_min_norm<T>(c.dense, c.b)));
  }
}

TEST_CASE_TEMPLATE("try_lstsq_banded_known_rank: a non-finite banded entry is refused", T, double,
                   float) {
  // Oracle: the documented refusal, then `lstsq_min_norm`'s own refusal of the dense matrix. A =
  // diag(inf, 1) by rows of width 1, as in the dense case above: the infinite pivot is never
  // rotated against, so without the input check the back substitution would give the finite
  // (0, 1) and the output check would not catch it.
  const OwnedBands<T> bands{.values = {std::numeric_limits<T>::infinity(), 1},
                            .first_col = {0, 1},
                            .width = 1,
                            .cols = 2};
  const la::RowMatrix<T> b = matrix_of<T>(2, 1, {1, 1});
  CHECK_FALSE(la::try_lstsq_banded_known_rank<T>(bands.view(), b).has_value());
  CHECK_THROWS_WITH_AS(static_cast<void>(la::lstsq_known_rank_banded<T>(bands.view(), b)),
                       "SVD did not converge in Linear Least Squares", pantr::value_error);
}

namespace {

/// The eight by six matrix of the dense-trailing-columns case above, its first four columns held
/// by banded rows of width 2 and its last two dense. Row `i`'s run starts at column `i / 2`; the
/// last row's second slot falls on column 4, a dense column, and holds a NaN, which is not an
/// entry of the matrix.
template <class T>
OwnedBands<T> eight_by_six_bordered() {
  OwnedBands<T> out{
      .values = {}, .first_col = {}, .width = 2, .cols = 6, .border = {}, .border_cols = 2};
  for (std::int64_t i = 0; i < 8; ++i) {
    const std::int64_t j = i / 2;
    out.first_col.push_back(j);
    out.values.push_back(T(2));
    out.values.push_back(i % 2 == 1 && j + 1 < 4 ? T(1) : T(0));
    out.border.push_back(i < 4 ? T(0.5) : T(0));
    out.border.push_back(i % 2 == 0 ? T(1) : T(-1));
  }
  out.values.back() = std::numeric_limits<T>::quiet_NaN();
  return out;
}

/// The dense matrix `eight_by_six_bordered` holds.
template <class T>
la::RowMatrix<T> eight_by_six_dense() {
  std::vector<double> av(8 * 6, 0.0);
  for (std::size_t i = 0; i < 8; ++i) {
    const std::size_t j = i / 2;
    av[i * 6 + j] = 2.0;
    if (i % 2 == 1 && j + 1 < 4) {
      av[i * 6 + j + 1] = 1.0;
    }
    av[i * 6 + 4] = i < 4 ? 0.5 : 0.0;
    av[i * 6 + 5] = (i % 2 == 0) ? 1.0 : -1.0;
  }
  return matrix_of<T>(8, 6, av);
}

}  // namespace

TEST_CASE_TEMPLATE("lstsq_known_rank_banded: banded rows with dense columns solve their matrix", T,
                   double, float) {
  // Oracle: a solution fixed by construction, X = (j + 1) by row j, B = A X in integers and
  // halves, so exact in `T`; kappa_2(A) = 25.5 (numpy.linalg.cond), the tolerance
  // `solve_tolerance` at it. The NaN in a slot past the banded columns is not read.
  const OwnedBands<T> bands = eight_by_six_bordered<T>();
  const la::RowMatrix<T> dense = eight_by_six_dense<T>();
  const std::vector<double> want = {1, 2, 3, 4, 5, 6};
  Eigen::VectorXd x(6);
  for (Eigen::Index j = 0; j < 6; ++j) {
    x(j) = static_cast<double>(j + 1);
  }
  const Eigen::VectorXd bd = dense.template cast<double>() * x;
  la::RowMatrix<T> b(8, 1);
  b.col(0) = bd.template cast<T>();
  const double tol = solve_tolerance<T>(6, 25.6, 6.0);

  const std::optional<pantr::NdArray<T>> got = la::try_lstsq_banded_known_rank<T>(bands.view(), b);
  REQUIRE(got.has_value());
  CHECK(solution_matches<T>(*got, 6, 1, want, tol));
  CHECK(solution_matches<T>(la::lstsq_known_rank_banded<T>(dense, b, 2), 6, 1, want, tol));
  CHECK(same_bits<T>(la::lstsq_min_norm<T>(la::detail::to_dense<T>(bands.view()), b),
                     la::lstsq_min_norm<T>(dense, b)));
}

TEST_CASE_TEMPLATE(
    "lstsq_known_rank_banded: bordered rows it refuses go to the SVD of their matrix", T, double,
    float) {
  // Oracle: `lstsq_min_norm` over the dense matrix the bands and dense columns hold, bit for bit,
  // on each documented refusal: a banded column no row reaches (column 3 emptied), and a non-finite
  // right-hand side. A non-finite dense entry is refused, and the SVD then refuses it too.
  const T nan = std::numeric_limits<T>::quiet_NaN();
  const la::RowMatrix<T> b = matrix_of<T>(8, 1, {1, 2, 3, 4, 5, 6, 7, 8});

  OwnedBands<T> no_col3 = eight_by_six_bordered<T>();
  la::RowMatrix<T> dense_no_col3 = eight_by_six_dense<T>();
  for (std::size_t i = 0; i < 8; ++i) {
    for (std::size_t l = 0; l < 2; ++l) {
      if (no_col3.first_col[i] + static_cast<std::int64_t>(l) == 3) {
        no_col3.values[i * 2 + l] = T(0);
      }
    }
  }
  dense_no_col3.col(3).setZero();
  CHECK_FALSE(la::try_lstsq_banded_known_rank<T>(no_col3.view(), b).has_value());
  CHECK(same_bits<T>(la::lstsq_known_rank_banded<T>(no_col3.view(), b),
                     la::lstsq_min_norm<T>(dense_no_col3, b)));

  la::RowMatrix<T> b_nan = b;
  b_nan(5, 0) = nan;
  const OwnedBands<T> bands = eight_by_six_bordered<T>();
  CHECK_FALSE(la::try_lstsq_banded_known_rank<T>(bands.view(), b_nan).has_value());
  CHECK(same_bits<T>(la::lstsq_known_rank_banded<T>(bands.view(), b_nan),
                     la::lstsq_min_norm<T>(eight_by_six_dense<T>(), b_nan)));

  OwnedBands<T> inf_border = eight_by_six_bordered<T>();
  inf_border.border[7] = std::numeric_limits<T>::infinity();
  CHECK_FALSE(la::try_lstsq_banded_known_rank<T>(inf_border.view(), b).has_value());
  CHECK_THROWS_WITH_AS(static_cast<void>(la::lstsq_known_rank_banded<T>(inf_border.view(), b)),
                       "SVD did not converge in Linear Least Squares", pantr::value_error);
}

TEST_CASE_TEMPLATE("oslo_rows_product: the banded rows of a product of two Oslo matrices", T,
                   double, float) {
  // Oracle: the dense product, in double, of the two dense Oslo matrices (`oslo_matrix_dense`),
  // the first times the rows of the second from `b_first_row`, as `ghost_to_open` chains them.
  // The second refines an unclamped knot vector, so its first rows start before column 0. Each
  // entry of the banded product sums three products of entries in `[0, 1]` whose partial sums stay
  // in `[0, 1]` (the rows are non-negative and the first matrix's rows sum to 1), at most five
  // roundings in `T`, `5 u`. The oracle sums the same three terms in double (its other terms are
  // exact zeros), at most `5 u_double` more: the tolerance is their sum. The knots are not
  // dyadic, so the entries are rounded.
  const int p = 2;
  const std::vector<T> ghost = cast_all<T>({-0.3, -0.1, 0.0, 0.3, 0.5, 0.7, 1.0, 1.1, 1.3});
  const std::vector<T> inter =
      cast_all<T>({-0.3, -0.1, 0.0, 0.0, 0.0, 0.3, 0.5, 0.7, 1.0, 1.0, 1.0, 1.1, 1.3});
  const std::size_t n_left = 2;
  const std::span<const T> per_open = std::span<const T>(inter).subspan(n_left, 9);
  const std::vector<T> open = cast_all<T>({0.0, 0.0, 0.0, 0.3, 0.5, 0.6, 0.6, 0.7, 1.0, 1.0, 1.0});
  const auto n_ghost = static_cast<std::int64_t>(ghost.size()) - p - 1;
  const auto n_per_open = static_cast<std::int64_t>(per_open.size()) - p - 1;

  const bs::detail::OsloRows<T> first = bs::detail::oslo_rows<T>(p, per_open, open);
  const bs::detail::OsloRows<T> second = bs::detail::oslo_rows<T>(p, ghost, inter);
  REQUIRE(second.first_col.front() < 0);
  const bs::detail::OsloRows<T> chain =
      bs::detail::oslo_rows_product<T>(first, n_per_open, second, n_left, n_ghost);

  const pantr::NdArray<T> d1 = bs::detail::oslo_matrix_dense<T>(p, per_open, open);
  const pantr::NdArray<T> d2 = bs::detail::oslo_matrix_dense<T>(p, ghost, inter);
  const Eigen::Index rows = static_cast<Eigen::Index>(d1.shape()[0]);
  const auto m1 = Eigen::Map<const la::RowMatrix<T>>(d1.data(), rows, n_per_open);
  const auto m2 = Eigen::Map<const la::RowMatrix<T>>(
      d2.data(), static_cast<Eigen::Index>(d2.shape()[0]), n_ghost);
  const Eigen::MatrixXd want =
      m1.template cast<double>() *
      m2.middleRows(static_cast<Eigen::Index>(n_left), n_per_open).template cast<double>();

  REQUIRE(chain.first_col.size() == static_cast<std::size_t>(rows));
  const la::BandedRows<T> view{
      .values = std::span<const T>(chain.alphas.data(), chain.alphas.size()),
      .first_col = std::span<const std::int64_t>(chain.first_col),
      .width = static_cast<Eigen::Index>(chain.alphas.shape()[1]),
      .cols = n_ghost};
  const la::RowMatrix<T> got = la::detail::to_dense<T>(view);
  const double tol = 5.0 * unit_roundoff<T>() + 5.0 * unit_roundoff<double>();
  for (Eigen::Index i = 0; i < rows; ++i) {
    for (Eigen::Index j = 0; j < n_ghost; ++j) {
      CAPTURE(i);
      CAPTURE(j);
      CHECK(std::abs(static_cast<double>(got(i, j)) - want(i, j)) <= tol);
    }
  }
}

TEST_CASE_TEMPLATE("lstsq_min_norm: a non-finite entry of the matrix is refused", T, double,
                   float) {
  // Oracle: the documented refusal, with numpy's message. Eigen's SVD would return NaN singular
  // values that the rank cutoff silently drops. The entry may sit anywhere.
  const T not_a_number = std::numeric_limits<T>::quiet_NaN();
  const T infinity = std::numeric_limits<T>::infinity();
  const la::RowMatrix<T> b = matrix_of<T>(3, 1, {1, 2, 3});
  for (const T bad : {not_a_number, infinity, -infinity}) {
    for (const Eigen::Index at : {Eigen::Index{0}, Eigen::Index{4}, Eigen::Index{8}}) {
      la::RowMatrix<T> a = matrix_of<T>(3, 3, {2, 1, 0, 1, 2, 1, 0, 1, 2});
      a.data()[at] = bad;
      CAPTURE(static_cast<double>(bad));
      CAPTURE(at);
      for (const auto& [name, solve] : solvers<T>()) {
        CAPTURE(name);
        CHECK_THROWS_WITH_AS(static_cast<void>(solve(a, b)),
                             "SVD did not converge in Linear Least Squares", pantr::value_error);
      }
    }
  }
}

// Oracle: the knot vector itself. Its end runs are three copies of each domain end, the outer copy
// moved inside by a relative 1e-6 (far beyond the knot tolerance at every scale), so two copies
// of each end lie within the tolerance and the third does not. The count must stay two at every
// scale: a relative-tolerance leak (a fixed `rtol` window) would absorb the moved copy. Ported
// from the meaning of tests/test_knot_tolerance_absolute.py's boundary-multiplicity test, which
// read the same count through the product module's Python helper before the port. `double` only,
// as there: in `float` the 1e-6 move is inside the knot tolerance (8 eps(float) times the scale).
TEST_CASE_TEMPLATE("product: end-run multiplicities ignore a near-boundary knot at every scale", T,
                   double) {
  for (const double base : {1.0, 100.0, 1e6}) {
    std::vector<T> knots;
    for (const double k : {1.0, 1.0, 1.0, 1.5, 2.0, 2.0, 2.0}) {
      knots.push_back(static_cast<T>(k * base));
    }
    knots.front() = static_cast<T>(static_cast<double>(knots.front()) - 1e-6 * base);
    knots.back() = static_cast<T>(static_cast<double>(knots.back()) + 1e-6 * base);
    const pantr::bspline::BsplineSpace1D<T> space(std::span<const T>(knots), 2, false, false);
    const auto [left, right] =
        pantr::bspline::detail::boundary_multiplicities<T>(space, space.tolerance());
    CHECK(left == 2);
    CHECK(right == 2);
  }
}

// Oracle: the knot vector itself. A periodic space may store its seam's copies past its first
// `degree + 1` knots; the count reads each end's class whole (issue #197). The same space stored
// one period earlier puts both copies in that window. The ends are `0` and `1`, each stored twice.
TEST_CASE_TEMPLATE("product: end-class multiplicities count copies past the first degree + 1 knots",
                   T, double, float) {
  for (const std::vector<double>& k : {std::vector<double>{-1, -0.5, 0, 0, 0.5, 1, 1, 1.5},
                                       std::vector<double>{-0.5, 0, 0, 0.5, 1, 1, 1.5}}) {
    std::vector<T> knots;
    for (const double v : k) {
      knots.push_back(static_cast<T>(v));
    }
    CAPTURE(knots.size());
    const pantr::bspline::BsplineSpace1D<T> space(std::span<const T>(knots), 2, true);
    const auto [start, end] =
        pantr::bspline::detail::boundary_multiplicities<T>(space, space.tolerance());
    CHECK(start == 2);
    CHECK(end == 2);
  }
}

// Oracle: the classification's own rule, a step above the tolerance in double. `-G` lies below
// the domain start `0` by `G`, the tolerance rounded to float: above the tolerance in double, so
// no copy of the start, and equal to it in float (issue #197, merged from #200). The last knot
// fixes the tolerance, 8 eps(float) times the span `2 - 2^-23 + G`, at `G` less `2^-43 - 2^-59`.
TEST_CASE(
    "product: end-class multiplicities compare in double, not at the tolerance rounded to T") {
  const double gap = std::ldexp(1.0, -19) + std::ldexp(1.0, -39);
  const std::vector<float> knots{static_cast<float>(-gap), 0.0F, 0.5F, 1.0F,
                                 static_cast<float>(2.0 - std::ldexp(1.0, -23))};
  const pantr::bspline::BsplineSpace1D<float> space(std::span<const float>(knots), 1);
  REQUIRE(space.tolerance() < gap);
  REQUIRE(static_cast<double>(static_cast<float>(space.tolerance())) == gap);
  const auto [start, end] =
      pantr::bspline::detail::boundary_multiplicities<float>(space, space.tolerance());
  CHECK(start == 1);
  CHECK(end == 1);
}

namespace {

/// The open product knots of a uniform unclamped degree-`p` operand over `p + 1` intervals of
/// `[0, 1]` times itself: degree `2 p`, each interior breakpoint `j / (p + 1)` repeated `p + 1`
/// times, and `2 p + 1` copies of each end. The breakpoints are not dyadic, so they are rounded.
template <class T>
std::vector<T> uniform_open_product_knots(int p) {
  std::vector<T> knots(static_cast<std::size_t>(2 * p + 1), T(0));
  for (int j = 1; j <= p; ++j) {
    const auto x = static_cast<T>(static_cast<double>(j) / static_cast<double>(p + 1));
    knots.insert(knots.end(), static_cast<std::size_t>(p + 1), x);
  }
  knots.insert(knots.end(), static_cast<std::size_t>(2 * p + 1), T(1));
  return knots;
}

/// The open product knots behind the unclamped direction `s` of a product: its interior
/// breakpoints with their multiplicities and `degree + 1` copies of each domain end.
template <class T>
std::vector<T> open_knots_of(const bs::BsplineSpace1D<T>& s) {
  const auto [knots, mults] = s.unique_knots_and_multiplicity(true);
  const auto ends = static_cast<std::size_t>(s.degree()) + 1;
  std::vector<T> out(ends, knots.front());
  for (std::size_t i = 1; i + 1 < knots.size(); ++i) {
    out.insert(out.end(), static_cast<std::size_t>(mults[i]), knots[i]);
  }
  out.insert(out.end(), ends, knots.back());
  return out;
}

/// The system `ghost_to_open` forms for an unclamped target, dense, with its block sizes.
template <class T>
struct UnclampedSystem {
  bs::detail::OsloRows<T> chain;
  la::RowMatrix<T> dense;
  Eigen::Index n_left;
  Eigen::Index n_right;
};

template <class T>
UnclampedSystem<T> unclamped_system(const std::vector<T>& open, int r,
                                    bs::detail::EndMultiplicities ends, double class_tol) {
  auto [ghost, chain] = bs::detail::ghost_to_open<T>(open, r, ends, class_tol);
  const auto cols = static_cast<Eigen::Index>(ghost.size()) - r - 1;
  const la::BandedRows<T> view{
      .values = std::span<const T>(chain.alphas.data(), chain.alphas.size()),
      .first_col = std::span<const std::int64_t>(chain.first_col),
      .width = static_cast<Eigen::Index>(chain.alphas.shape()[1]),
      .cols = cols};
  la::RowMatrix<T> dense = la::detail::to_dense<T>(view);
  return {.chain = std::move(chain),
          .dense = std::move(dense),
          .n_left = r + 1 - ends.start,
          .n_right = r + 1 - ends.end};
}

/// Check that the system is square and `diag(U_L, I, U_R)`, `U_L` upper and `U_R` lower
/// triangular (the knot-counting argument's form; the solve needs only the blocks), each entry
/// outside the blocks within the unit roundoff `u` of `T` of the identity's. The solve reads the
/// system as that form, so an entry off by `delta` that it ignores changes the residual, hence the
/// converted values, by `delta` times a coefficient: `u` keeps that at the order of the
/// solution's own rounding to `T`.
template <class T>
void expect_end_block_form(const UnclampedSystem<T>& sys) {
  const la::RowMatrix<T>& a = sys.dense;
  REQUIRE(a.rows() == a.cols());
  const Eigen::Index n = a.rows();
  REQUIRE(sys.n_left + sys.n_right < n);
  const double u = unit_roundoff<T>();
  // Counted, then checked once: a dense system of degree 80 has millions of entries.
  std::size_t off = 0;
  std::pair<Eigen::Index, Eigen::Index> first_off{-1, -1};
  for (Eigen::Index i = 0; i < n; ++i) {
    for (Eigen::Index j = 0; j < n; ++j) {
      const bool in_left = i < sys.n_left && j < sys.n_left && j >= i;
      const bool in_right = i >= n - sys.n_right && j >= n - sys.n_right && j <= i;
      if (in_left || in_right) {
        continue;
      }
      const double want = i == j && i >= sys.n_left && i < n - sys.n_right ? 1.0 : 0.0;
      if (!(std::abs(static_cast<double>(a(i, j)) - want) <= u)) {
        first_off = off == 0 ? std::pair{i, j} : first_off;
        ++off;
      }
    }
  }
  CAPTURE(first_off.first);
  CAPTURE(first_off.second);
  CHECK(off == 0);
}

/// A deterministic right-hand side in `[-1, 1)`, `(rows, cols)`, from a 64-bit linear congruential
/// generator (Knuth's MMIX constants): the same values on every platform, unlike a standard
/// distribution.
template <class T>
la::RowMatrix<T> lcg_matrix(Eigen::Index rows, Eigen::Index cols, std::uint64_t seed) {
  la::RowMatrix<T> out(rows, cols);
  std::uint64_t state = seed;
  for (Eigen::Index i = 0; i < rows; ++i) {
    for (Eigen::Index c = 0; c < cols; ++c) {
      state = state * 6364136223846793005ULL + 1442695040888963407ULL;
      out(i, c) = static_cast<T>(std::ldexp(static_cast<double>(state >> 11U), -52) - 1.0);
    }
  }
  return out;
}

/// Unclamped operands of degree 2 on `[0, 1]` clamped at one end: a product with either is
/// clamped at that end, so its end block there is empty.
const Dir kLeftClamped{{0.0, 0.0, 0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5}, 2};
const Dir kRightClamped{{-0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.0, 1.0}, 2};

}  // namespace

TEST_CASE_TEMPLATE("product: an unclamped conversion's system is the identity but its end blocks",
                   T, double, float) {
  // Issue #190: the unclamped conversion copies the middle of its system and solves only the two
  // end blocks, which is right only if the system has that form. Oracle: the knot-counting
  // argument in `design/port_design.md` (section 6), which says the conversion's system is
  // `diag(U_L, I, U_R)` with triangular blocks of `r + 1 - m` rows at an end of multiplicity `m`
  // (the multiplicities of `boundary_cases()` are worked by hand). Checked on every unclamped case
  // of `boundary_cases()` at both placements (asymmetric ends included), on operands clamped at
  // one end (an empty block), and on the uniform operands of degree 20 and 40 whose breakpoints
  // are not dyadic.
  std::vector<std::tuple<std::string, Dir, Dir, std::pair<std::int64_t, std::int64_t>>> cases;
  for (const BoundaryCase& c : boundary_cases()) {
    if (c.want == Boundary::unclamped) {
      cases.emplace_back(c.name, c.f, c.g, c.ends);
    }
  }
  REQUIRE(cases.size() == 6);
  // `kLeftClamped` by `kUnc3`: start `max(3 + 3, 1 + 2) = 6 = r + 1`, end `max(1 + 3, 1 + 2) = 4`.
  cases.emplace_back("left clamped by unclamped", kLeftClamped, kUnc3, std::pair{6, 4});
  cases.emplace_back("right clamped by unclamped", kRightClamped, kUnc3, std::pair{4, 6});
  for (const Placement pl : kPlacements) {
    for (const auto& [name, fd, gd, want_ends] : cases) {
      CAPTURE(name);
      CAPTURE(pl.a);
      const bs::Bspline<T> f = make_spline<T>({placed(fd, pl)}, 1, false, 13U);
      const bs::Bspline<T> g = make_spline<T>({placed(gd, pl)}, 1, false, 14U);
      const bs::BsplineSpace1D<T> s = dir_space<T>(bs::multiply<T>(f, g), 0);
      const auto [start, end] = end_multiplicities<T>(s);
      const UnclampedSystem<T> sys = unclamped_system<T>(
          open_knots_of<T>(s), s.degree(), {.start = start, .end = end}, s.tolerance());
      CHECK(sys.n_left == s.degree() + 1 - want_ends.first);
      CHECK(sys.n_right == s.degree() + 1 - want_ends.second);
      expect_end_block_form<T>(sys);
    }
  }
  for (const int p : {20, 40}) {
    CAPTURE(p);
    const std::vector<T> open = uniform_open_product_knots<T>(p);
    const bs::BsplineSpace1D<T> space(std::span<const T>(open), 2 * p);
    const UnclampedSystem<T> sys =
        unclamped_system<T>(open, 2 * p, {.start = p + 1, .end = p + 1}, space.tolerance());
    REQUIRE(sys.n_left == p);
    expect_end_block_form<T>(sys);
  }
}

TEST_CASE_TEMPLATE(
    "product: an unclamped conversion drops exactly the end blocks' small directions", T, double,
    float) {
  // Issues #190 and #223: each end block is truncated at numpy's cutoff for the whole system's
  // size, and in `float` never below `eps(float)` relative. A cutoff for the block's size keeps
  // directions this drops (#190 used one, and #223 found it losing the values of products
  // converted in two directions), and without the floor the `float` conversion keeps directions it
  // drops.
  //
  // Oracle: the truncation rule `unclamped_end_cutoff` states, read on each end block's own SVD: a
  // singular direction with `s <= max(n eps(double), eps(T)) s_max` (`n` the system's size,
  // `s_max` the block's largest singular value) has no component in the solution, and a direction
  // above it has its least-squares one. Uniform degree 40 over 41 intervals: the end blocks'
  // singular values reach far below `eps(double) s_max`, and the knots are not dyadic. Premises,
  // checked, each counting only directions whose least-squares component is more than twice the
  // bounds below: in `double`, some dropped direction lies above `k eps(double) s_max`, `k` the
  // block's size, which a cutoff for the block's size keeps; in `float`, some dropped direction
  // lies above `n eps(double) s_max`, which the cutoff without the floor keeps. The oracle reads
  // the directions off the same thin `BDCSVD` of the same block in `double` that
  // `truncated_svd_solve` computes; another SVD in either would move the directions near the
  // cutoff, and this test with them. The synthetic test below pins the cutoff's value.
  //
  // Bound on a dropped direction's component of the solution `x` (one column): the solution is
  // `V y` in double rounded to `T`. Rounding to `T` moves it by at most `u_T |x|_2`; the product
  // `V y`, `k` terms a row, is within `k u |V| |y|` of exact, at most `k sqrt(k) u |x|_2` in the
  // 2-norm; the computed `V`'s columns are orthonormal within `k u` (a backward-stable SVD, the
  // constant admitted as 1, a heuristic); and the test's own dot product `v_i^T x` adds `k u
  // |x|_2`. So the component is at most `(u_T + (k sqrt(k) + 2 k) u) |x|_2`, `u` that of double. A
  // kept direction's component is `u_i^T b / s_i` (`b` the block's right-hand side) to within that
  // bound plus the rounding of that quotient, computed in the solve and here: a dot product `k u
  // |b|_2 / s_i` in each, and three roundings `u |u_i^T b / s_i|` (the reciprocal and the product
  // in the solve, the division here).
  const int p = 40;
  const int r = 2 * p;
  const std::vector<T> open = uniform_open_product_knots<T>(p);
  const bs::BsplineSpace1D<T> space(std::span<const T>(open), r);
  const bs::detail::EndMultiplicities ends{.start = p + 1, .end = p + 1};
  const UnclampedSystem<T> sys = unclamped_system<T>(open, r, ends, space.tolerance());
  const Eigen::Index n = sys.dense.rows();
  const la::RowMatrix<T> rhs = lcg_matrix<T>(n, 2, 190U);
  const pantr::NdArray<T> x = bs::detail::solve_unclamped_conversion<T>(sys.chain, rhs, r, ends);
  REQUIRE(x.shape()[0] == static_cast<std::size_t>(n));
  const auto xm = Eigen::Map<const la::RowMatrix<T>>(x.data(), n, 2);
  // The middle is the right-hand side's.
  CHECK(xm.middleRows(sys.n_left, n - sys.n_left - sys.n_right) ==
        rhs.middleRows(sys.n_left, n - sys.n_left - sys.n_right));

  const double u = unit_roundoff<double>();
  const double eps_double = std::numeric_limits<double>::epsilon();
  const double eps_t = static_cast<double>(std::numeric_limits<T>::epsilon());
  int block_drops = 0;
  int floor_drops = 0;
  int kept = 0;
  int dropped = 0;
  for (const auto& [first, k] :
       {std::pair{Eigen::Index{0}, sys.n_left}, std::pair{n - sys.n_right, sys.n_right}}) {
    CAPTURE(first);
    const Eigen::MatrixXd block = sys.dense.block(first, first, k, k).template cast<double>();
    const Eigen::BDCSVD<Eigen::MatrixXd, Eigen::ComputeThinU | Eigen::ComputeThinV> svd(block);
    REQUIRE(svd.info() == Eigen::Success);
    const Eigen::VectorXd& s = svd.singularValues();
    const double kd = static_cast<double>(k);
    const double nd = static_cast<double>(n);
    const double cutoff = (std::max)(nd * eps_double, eps_t) * s(0);
    const Eigen::MatrixXd xe = xm.middleRows(first, k).template cast<double>();
    const Eigen::MatrixXd be = rhs.middleRows(first, k).template cast<double>();
    for (Eigen::Index c = 0; c < 2; ++c) {
      const double bound =
          (unit_roundoff<T>() + (kd * std::sqrt(kd) + 2.0 * kd) * u) * xe.col(c).norm();
      for (Eigen::Index i = 0; i < k; ++i) {
        CAPTURE(c);
        CAPTURE(i);
        CAPTURE(s(i) / s(0));
        const double component = svd.matrixV().col(i).dot(xe.col(c));
        const double want = svd.matrixU().col(i).dot(be.col(c)) / s(i);
        const double slack = 2.0 * kd * u * be.col(c).norm() / s(i) + 3.0 * u * std::abs(want);
        CAPTURE(component);
        CAPTURE(want);
        CAPTURE(bound);
        // A direction whose least-squares component is far from zero, so either rule decides it.
        const bool counted = c == 0 && std::abs(want) > 2.0 * (bound + slack);
        if (s(i) <= cutoff) {
          CHECK(std::abs(component) <= bound);
          dropped += c == 0 ? 1 : 0;
          block_drops += counted && s(i) > kd * eps_double * s(0) ? 1 : 0;
          floor_drops += counted && s(i) > nd * eps_double * s(0) ? 1 : 0;
          continue;
        }
        CHECK(std::abs(component - want) <= bound + slack);
        kept += c == 0 ? 1 : 0;
      }
    }
  }
  CAPTURE(kept);
  CAPTURE(block_drops);
  CAPTURE(floor_drops);
  CAPTURE(dropped);
  CHECK(kept > 0);
  CHECK(dropped > 0);
  if constexpr (std::is_same_v<T, float>) {
    CHECK(floor_drops > 0);
  } else {
    CHECK(block_drops > 0);
  }
}

TEST_CASE_TEMPLATE("product: an unclamped end block's cutoff is max(n eps(double), eps(T))", T,
                   double, float) {
  // Issues #190 and #223: pins the cutoff's value, which the test above resolves only within the
  // spacing of the singular values that happen to lie near it. Oracle: a synthetic system whose
  // end blocks are diagonal, so their singular values are their entries, set at twice and half the
  // cutoff `max(n eps(double), eps(T)) s_max` the rule states (`n = 9` the system's size,
  // `s_max = 1`), both exact in `T`. The solution's component along an entry `d` is `b / d` where
  // `d` is above the cutoff and 0 below it, so a cutoff moved up by a factor 2 or down by more
  // than 2 (the block's size, `k = 4`, gives 4/9 of it in `double`), or no floor in `float`, gives
  // the wrong one. The middle row is the identity's. Bound: a diagonal block's SVD is exact
  // but for its factors' orthonormality, within `k u` (admitted as for the test above), which mixes
  // the kept components into a dropped one by at most `k u` times the largest; a kept component
  // rounds three times in `double` and once to `T`.
  constexpr std::size_t kSize = 4;
  const auto k = static_cast<Eigen::Index>(kSize);
  const Eigen::Index n = 2 * k + 1;
  const int degree = static_cast<int>(2 * k);
  const bs::detail::EndMultiplicities ends{.start = degree + 1 - k, .end = degree + 1 - k};
  const double cutoff = (std::max)(static_cast<double>(n) * std::numeric_limits<double>::epsilon(),
                                   static_cast<double>(std::numeric_limits<T>::epsilon()));
  // Left block in decreasing order, the right one permuted, so the solve's reading of either is
  // checked too.
  const std::array<double, kSize> left{1.0, 2.0 * cutoff, 0.5 * cutoff, 0.25 * cutoff};
  const std::array<double, kSize> right{0.5 * cutoff, 1.0, 0.25 * cutoff, 2.0 * cutoff};
  std::vector<double> diag(left.begin(), left.end());
  diag.push_back(1.0);
  diag.insert(diag.end(), right.begin(), right.end());
  bs::detail::OsloRows<T> chain{
      .alphas = pantr::NdArray<T>({static_cast<std::size_t>(n), 1}),
      .first_col = std::vector<std::int64_t>(static_cast<std::size_t>(n))};
  for (Eigen::Index i = 0; i < n; ++i) {
    const auto d = static_cast<T>(diag[static_cast<std::size_t>(i)]);
    REQUIRE(static_cast<double>(d) == diag[static_cast<std::size_t>(i)]);
    chain.alphas.data()[i] = d;
    chain.first_col[static_cast<std::size_t>(i)] = i;
  }
  const la::RowMatrix<T> rhs = lcg_matrix<T>(n, 1, 190U);
  const pantr::NdArray<T> x = bs::detail::solve_unclamped_conversion<T>(chain, rhs, degree, ends);
  REQUIRE(x.shape()[0] == static_cast<std::size_t>(n));
  double largest = 0.0;
  for (Eigen::Index i = 0; i < n; ++i) {
    const double d = diag[static_cast<std::size_t>(i)];
    largest =
        d > cutoff ? (std::max)(largest, std::abs(static_cast<double>(rhs(i, 0)) / d)) : largest;
  }
  const double u = unit_roundoff<double>();
  const double kd = static_cast<double>(k);
  for (Eigen::Index i = 0; i < n; ++i) {
    CAPTURE(i);
    const double d = diag[static_cast<std::size_t>(i)];
    const double got = static_cast<double>(x.data()[i]);
    if (d > cutoff) {
      const double want = static_cast<double>(rhs(i, 0)) / d;
      CHECK(std::abs(got - want) <=
            (3.0 * u + unit_roundoff<T>()) * std::abs(want) + kd * u * largest);
    } else {
      CHECK(std::abs(got) <= kd * u * largest);
    }
  }
}

TEST_CASE_TEMPLATE("product: an unclamped end block that is not finite is refused loudly", T,
                   double, float) {
  // Issue #190: the end blocks are solved by an SVD, which reports its failure rather than
  // returning a solution. A finite knot vector gives finite blocks, so the solve is reached here
  // directly, one entry of the start block made NaN. Oracle: the documented refusal.
  const int p = 3;
  const std::vector<T> open = uniform_open_product_knots<T>(p);
  const bs::BsplineSpace1D<T> space(std::span<const T>(open), 2 * p);
  const bs::detail::EndMultiplicities ends{.start = p + 1, .end = p + 1};
  UnclampedSystem<T> sys = unclamped_system<T>(open, 2 * p, ends, space.tolerance());
  REQUIRE(sys.chain.first_col.front() == 0);
  sys.chain.alphas.data()[0] = std::numeric_limits<T>::quiet_NaN();
  const la::RowMatrix<T> rhs = lcg_matrix<T>(sys.dense.rows(), 1, 190U);
  CHECK_THROWS_WITH_AS(
      static_cast<void>(bs::detail::solve_unclamped_conversion<T>(sys.chain, rhs, 2 * p, ends)),
      "SVD did not converge", pantr::value_error);
}

TEST_CASE_TEMPLATE("product: a least-squares step whose finite column overflows is refused", T,
                   double, float) {
  // Issue #224: the projection onto the minimal knots and the periodic and unclamped conversions
  // all solve through `solve_finite_columns`, and a solution rounded to `T` can overflow where its
  // right-hand side is finite. The solver is a stub returning `scale` times its right-hand side,
  // so the case does not depend on how close a real system's solution comes to the range. Oracle:
  // the documented refusal, and the NaN policy of a non-finite column.
  const auto times = [](T scale) {
    return [scale](const la::RowMatrix<T>& b) {
      pantr::NdArray<T> x({static_cast<std::size_t>(b.rows()), static_cast<std::size_t>(b.cols())},
                          pantr::for_overwrite);
      Eigen::Map<la::RowMatrix<T>>(x.data(), b.rows(), b.cols()) = b * scale;
      return x;
    };
  };
  const T huge = std::numeric_limits<T>::max();
  la::RowMatrix<T> rhs(3, 2);
  rhs << T(1), T(2), T(3), T(4), T(5), T(6);
  SUBCASE("a finite right-hand side whose solution overflows") {
    CHECK_THROWS_AS(static_cast<void>(bs::detail::solve_finite_columns<T>(rhs, 3, times(huge))),
                    std::overflow_error);
  }
  SUBCASE("a finite right-hand side whose solution is finite") {
    const pantr::NdArray<T> x = bs::detail::solve_finite_columns<T>(rhs, 3, times(T(2)));
    for (std::size_t i = 0; i < 6; ++i) {
      CHECK(x.data()[i] == T(2) * rhs.data()[i]);
    }
  }
  rhs(1, 0) = std::numeric_limits<T>::quiet_NaN();
  SUBCASE("a NaN column stays NaN and its finite sibling is solved") {
    const pantr::NdArray<T> x = bs::detail::solve_finite_columns<T>(rhs, 3, times(T(2)));
    for (std::size_t i = 0; i < 3; ++i) {
      CHECK(std::isnan(x.data()[2 * i]));
      CHECK(x.data()[2 * i + 1] == T(2) * rhs(static_cast<Eigen::Index>(i), 1));
    }
  }
  SUBCASE("a finite sibling of a NaN column that overflows is refused") {
    CHECK_THROWS_AS(static_cast<void>(bs::detail::solve_finite_columns<T>(rhs, 3, times(huge))),
                    std::overflow_error);
  }
}

TEST_CASE_TEMPLATE("product: an operand clamped at one end converts with an empty end block", T,
                   double, float) {
  // Issue #190: a clamped end gives an empty end block. Oracle: exact-rational evaluation of f, g
  // and h over the domain, and the end multiplicities worked by hand. `f` is clamped at one end
  // only, so the product is unclamped, and that end of the product has multiplicity `max(3 + 3, 1 +
  // 2) = 6 = r + 1` (p = 2, q = 3): it is clamped, its end block empty. The other end: `max(1 + 3,
  // 1 + 2) = 4`. Breakpoints: `max(1 + 3, 1 + 2) = 4`.
  for (const Placement pl : kPlacements) {
    for (const bool left : {true, false}) {
      CAPTURE(pl.a);
      CAPTURE(left);
      const bs::Bspline<T> f =
          make_spline<T>({placed(left ? kLeftClamped : kRightClamped, pl)}, 1, false, 13U);
      const bs::Bspline<T> g = make_spline<T>({placed(kUnc3, pl)}, 1, false, 14U);
      const bs::Bspline<T> h = bs::multiply<T>(f, g);
      const bs::BsplineSpace1D<T> s = dir_space<T>(h, 0);
      CHECK(s.degree() == 5);
      CHECK_FALSE(s.periodic());
      CHECK_FALSE(s.has_open_knots());
      CHECK(s.has_left_end_open() == left);
      CHECK(s.has_right_end_open() == !left);
      CHECK(end_multiplicities<T>(s) == (left ? std::make_pair(std::int64_t{6}, std::int64_t{4})
                                              : std::make_pair(std::int64_t{4}, std::int64_t{6})));
      expect_structure(interior_structure<T>(s),
                       placed_breaks({{0.25, 4}, {0.5, 4}, {0.75, 4}}, pl), 0.0);
      expect_product_values<T>(f, g, h, Route::converted);
    }
  }
}
