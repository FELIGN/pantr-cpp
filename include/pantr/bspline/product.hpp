/// @file product.hpp
/// @brief The exact pointwise product of two B-splines (`multiply`), in any parametric dimension.
///
/// Both operands are refined to Bézier form, the Bernstein product formula is applied element by
/// element, and the result is re-expressed on the **minimal** product knot vectors. Per direction
/// the product has degree `r = p + q`, and at a breakpoint `xi` the multiplicity
///
///     m_h(xi) = max{ m_f(xi) + q : xi a knot of f } ∪ { m_g(xi) + p : xi a knot of g },
///
/// the maximum over the operands that carry a knot there: `h = f g` is `C^min(s_f, s_g)` at `xi`
/// with `s = degree - multiplicity`, and the Curry-Schoenberg theorem (Curry and Schoenberg,
/// *J. Analyse Math.* 17, 1966, 71-107; Lyche and Mørken, *Spline Methods*, Thm 3.25) identifies
/// the spline space with the piecewise polynomials of that smoothness, so the multiplicity is
/// minimal, not merely sufficient. A `C^-1` operand (`m = p + 1`) is inside the range. A degree-0
/// operand may repeat a knot past `p + 1`, giving `m_h > r + 1` there: at `r > 0` the functions
/// over the extra copies are identically zero and are dropped with them, so `m_h` is capped at
/// `r + 1` (see `multiply_open_nonrational`); a product of degree 0 keeps them, as a space of
/// degree 0 does. A repeat of its first knot puts identically zero functions before its first
/// element, whose coefficients the product does not read (`Breakpoints::first_live`).
///
/// A direction whose minimal knots differ from its Bézier knots is projected onto them by a
/// least-squares solve whose matrix, the Oslo matrix from the minimal to the Bézier knots, is held
/// by its banded rows (`detail::oslo_rows`, `linalg::BandedRows`): for `m` Bézier coefficients,
/// degree `r` and `c` right-hand sides it costs `O(m r (r + c))` time and `O(m (r + c))` memory
/// where the banded QR answers (see `multiply_open_nonrational`). It declines a solution that is
/// not finite, and the dense matrix is then formed and solved by a dense SVD, cubic in its size.
///
/// Rational operands are multiplied in homogeneous form: numerators and weights separately, a
/// non-rational operand taking unit weights. Each direction's boundary structure is kept: either
/// operand open gives an open direction, both periodic a periodic one, otherwise unclamped. The
/// product is formed in open form and a non-open direction is converted at the end through its
/// ghost knot vector and a least-squares change of representation. That conversion forms its
/// system as the banded product of two Oslo matrices' rows (`detail::oslo_rows_product`), `O(m
/// r^2)` for `m` open coefficients of degree `r`. A periodic direction holds the system by those
/// rows and the `k` columns the wrap makes dense, and solves it by a banded QR costing `O(m (w +
/// k) (w + k + c))`, for the system's band width `w` and `c` right-hand sides; the system has full
/// column rank (see `convert_product_boundary`). A product of degree 0 with a function of empty
/// support is rank-deficient, and is solved by a dense SVD, cubic in the system's size. An
/// unclamped direction's system is the identity but for two end blocks of at most `e = min(p, q)`
/// rows each, for operand degrees `p` and `q`: its solve copies the other coefficients and solves
/// the blocks by a truncated SVD, `O(e^3 + e w + (e^2 + m) c)`, the `e w` reading the blocks from
/// the rows (see `solve_unclamped_conversion`). In `float` the truncation keeps the coefficients
/// of uniform operands far smaller than without its floor, and drops ones of operands whose
/// exterior knots cluster at an end that their values need (observed; see `unclamped_end_cutoff`).
///
/// A column of a least-squares step's right-hand side (one coordinate at one index of the other
/// directions) that holds a NaN or an infinity is not solved: its solution is NaN throughout
/// (`solve_finite_columns`). A finite column whose solution is not finite overflowed `T`, and is
/// refused with `std::overflow_error`, as the Bézier product refuses one.
///
/// The arithmetic follows the Python implementation this replaces step by step, including where it
/// rounded in the storage type `T` (knot arithmetic on `float32` arrays) and where in `double`
/// (Python floats, and `numpy.linalg.lstsq`, which decomposes in `double`;
/// `linalg::lstsq_known_rank_banded`, which gives its solution by a banded QR where the rank is
/// known, and the unclamped conversion's truncated SVD of its end blocks, also in `double`).
/// Twelve departures from it: each direction groups its knots at its own
/// tolerance (that implementation used the largest of any direction), a boundary conversion groups
/// the open product's knots at the open space's own tolerance in a product of several directions
/// as in one (see `convert_product_boundary`; that implementation used the operands' larger
/// tolerance there, which can merge two classes of the open product's knots, so the converted
/// spline was not the product or its space refused the merged knot), a control point of the Bézier
/// form no element writes is zero (it was left as `numpy.empty` left it), each element reads an
/// operand from past the copies of its start class beyond `degree + 1` (see
/// `Breakpoints::first_live`; it read from the front), only the directions whose minimal knots
/// differ from their Bézier knots are projected (see `multiply_open_nonrational`), each operand's
/// multiplicity at a merged breakpoint is that of the knot the merge paired into it (see
/// `merge_breakpoints`), the least-squares fit of a boundary conversion ignores the open functions
/// of empty support (see `convert_product_boundary`; it fitted their rows too), a boundary
/// conversion reads each knot vector at the tolerance its classes were formed at (see
/// `convert_product_boundary` and `periodic_product_seam`): the converted space carries the open
/// space's tolerance and counts its own periodic basis, and each operand's end runs (the knots at
/// each end of its domain, the seam for a periodic one) are counted at that operand's tolerance.
/// That implementation read them at a larger tolerance: the converted space at that of its ghost
/// knot vector, the periodic basis and the end runs at the operands' larger one. Two classes of
/// the open product could then read as one, so it refused a product whose open form is valid, or
/// repeated a converted end more than the product needs. And the projection
/// onto the minimal knots and the periodic conversion keep every singular value of their systems,
/// which have full column rank in exact arithmetic but for a degree-0 conversion with a function of
/// empty support (see `multiply_open_nonrational` and `convert_product_boundary`;
/// `numpy.linalg.lstsq` dropped those below `max(m, n) eps` times the largest, a high-degree regime
/// only, where its coefficients were the closer to the exact product's and the spline's values
/// match to rounding in both), a boundary conversion counts each operand's end multiplicities over
/// the whole class of the end, compared in `double` as the space classifies its knots (see
/// `boundary_multiplicities`; it counted among the first and last `degree + 1` knots only, in `T`,
/// so a seam stored past them was undercounted, and a knot at the tolerance rounded to `float` was
/// counted as a copy of the end, though the space keeps it apart), an unclamped conversion
/// gives each end its own multiplicity (see `convert_product_boundary`; it gave both ends the
/// smaller), and it truncates each of its end blocks at numpy's cutoff for the whole system's
/// size, never below `eps(T)` relative (see `unclamped_end_cutoff`; it truncated the whole system
/// at that cutoff with no floor, so in `float` it kept directions below `eps(float)` relative,
/// which the floor drops).
#pragma once

#include "pantr/bezier/product.hpp"
#include "pantr/bspline/bspline.hpp"
#include "pantr/bspline/detail/oslo.hpp"
#include "pantr/bspline/detail/refine_common.hpp"
#include "pantr/bspline/fit.hpp"
#include "pantr/bspline/knot_insertion.hpp"
#include "pantr/bspline/knots.hpp"
#include "pantr/bspline/periodic.hpp"
#include "pantr/bspline/space.hpp"
#include "pantr/bspline/space_1d.hpp"
#include "pantr/config.hpp"
#include "pantr/core/errors.hpp"
#include "pantr/core/format.hpp"
#include "pantr/core/mdspan.hpp"
#include "pantr/core/ndarray.hpp"
#include "pantr/core/scalar.hpp"
#include "pantr/linalg/banded_lstsq.hpp"
#include "pantr/linalg/dense.hpp"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace pantr::bspline {

namespace detail {

/// The boundary structure one direction of a product keeps.
enum class ProductBoundary : std::uint8_t {
  open,      ///< Either operand is open (clamped, non-periodic).
  periodic,  ///< Both operands are periodic.
  nonopen,   ///< Otherwise: unclamped.
};

/// The interior breakpoints of a clamped space, their multiplicities, and where its live functions
/// start.
///
/// Attributes:
///     knots (std::vector<T>): Interior breakpoints, ascending.
///     mults (std::vector<std::int64_t>): Their multiplicities.
///     first_live (std::size_t): The copies of the start class beyond `degree + 1`. Degree 0 may
///         repeat its first knot, and a tolerance larger than the space's own (the product
///         groups at the larger of its operands') can take a knot near the start into the class.
///         The functions over those copies have their support within the class, so the product
///         treats them as zero, as it treats the class as one point: the first element's control
///         points start past them.
template <StorageFloat T>
struct Breakpoints {
  std::vector<T> knots;
  std::vector<std::int64_t> mults;
  std::size_t first_live = 0;
};

/// Strip the two domain-end classes off the in-domain knot classes of a clamped knot vector.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed): the start class holds at least
///     `degree + 1` knots.
template <StorageFloat T>
[[nodiscard]] Breakpoints<T> interior_classes(std::span<const T> knots, int degree, double tol) {
  KnotClasses<T> c = unique_knots_and_multiplicity<T>(knots, degree, tol, true);
  Breakpoints<T> out;
  out.first_live = static_cast<std::size_t>(c.multiplicities.front() - degree - 1);
  if (c.knots.size() > 2) {
    out.knots.assign(c.knots.begin() + 1, c.knots.end() - 1);
    out.mults.assign(c.multiplicities.begin() + 1, c.multiplicities.end() - 1);
  }
  return out;
}

/// The union of two operands' breakpoints and each operand's multiplicity at every one of them.
///
/// Attributes:
///     knots (std::vector<T>): The merged breakpoints, ascending.
///     mults_f (std::vector<std::int64_t>): The first operand's multiplicity at each (0 if absent).
///     mults_g (std::vector<std::int64_t>): The second operand's.
template <StorageFloat T>
struct MergedBreakpoints {
  std::vector<T> knots;
  std::vector<std::int64_t> mults_f;
  std::vector<std::int64_t> mults_g;
};

/// Merge two operands' interior breakpoints into their union; two within `tol` become their
/// midpoint.
///
/// The sum of the pair is rounded in `T` and halved in `double`, as the Python did (`float(a + b)
/// / 2.0` on two `T` scalars); the result is stored in `T`. Each merged breakpoint carries the
/// multiplicity of the knot each operand gave it, so a knot the merge paired is counted where it
/// was paired: the midpoint can lie above the lower knot of the pair, where the Python's search
/// for it (`numpy.searchsorted`) missed it.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed).
template <StorageFloat T>
[[nodiscard]] MergedBreakpoints<T> merge_breakpoints(const Breakpoints<T>& f,
                                                     const Breakpoints<T>& g, double tol) {
  MergedBreakpoints<T> out;
  const std::size_t total = f.knots.size() + g.knots.size();
  out.knots.reserve(total);
  out.mults_f.reserve(total);
  out.mults_g.reserve(total);
  const auto push = [&out](T knot, std::int64_t mf, std::int64_t mg) {
    out.knots.push_back(knot);
    out.mults_f.push_back(mf);
    out.mults_g.push_back(mg);
  };
  std::size_t i = 0;
  std::size_t j = 0;
  while (i < f.knots.size() && j < g.knots.size()) {
    const auto a = static_cast<double>(f.knots[i]);
    const auto b = static_cast<double>(g.knots[j]);
    if (std::abs(a - b) <= tol) {
      const T sum = f.knots[i] + g.knots[j];
      push(static_cast<T>(static_cast<double>(sum) / 2.0), f.mults[i], g.mults[j]);
      ++i;
      ++j;
    } else if (a < b) {
      push(f.knots[i], f.mults[i], 0);
      ++i;
    } else {
      push(g.knots[j], 0, g.mults[j]);
      ++j;
    }
  }
  for (; i < f.knots.size(); ++i) {
    push(f.knots[i], f.mults[i], 0);
  }
  for (; j < g.knots.size(); ++j) {
    push(g.knots[j], 0, g.mults[j]);
  }
  return out;
}

/// The breakpoint structure of one direction shared by two operands and their product.
///
/// Attributes:
///     breakpoints (std::vector<T>): Union of the interior breakpoints, ascending.
///     mults_f (std::vector<std::int64_t>): Multiplicity in the first operand (0 if absent).
///     mults_g (std::vector<std::int64_t>): Multiplicity in the second operand.
///     product (std::vector<std::int64_t>): Minimal multiplicity in the product, in `[1, p+q+1]`.
///     first_f (std::size_t): The first operand's first live function (`Breakpoints::first_live`).
///     first_g (std::size_t): The second operand's.
template <StorageFloat T>
struct ProductMesh {
  std::vector<T> breakpoints;
  std::vector<std::int64_t> mults_f;
  std::vector<std::int64_t> mults_g;
  std::vector<std::int64_t> product;
  std::size_t first_f = 0;
  std::size_t first_g = 0;
};

/// Build the product mesh of two 1D spaces of degrees `p` and `q`.
///
/// `tol` groups knots; the breakpoint classes of each space are taken at `tol` rounded to `T`, the
/// merge at `tol` itself, as in the Python.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed).
template <StorageFloat T>
[[nodiscard]] ProductMesh<T> product_mesh(const BsplineSpace1D<T>& f, const BsplineSpace1D<T>& g,
                                          double tol) {
  const auto tol_typed = static_cast<double>(static_cast<T>(tol));
  const Breakpoints<T> bf = interior_classes<T>(f.knots(), f.degree(), tol_typed);
  const Breakpoints<T> bg = interior_classes<T>(g.knots(), g.degree(), tol_typed);
  MergedBreakpoints<T> merged = merge_breakpoints<T>(bf, bg, tol);
  ProductMesh<T> m;
  m.breakpoints = std::move(merged.knots);
  m.mults_f = std::move(merged.mults_f);
  m.mults_g = std::move(merged.mults_g);
  m.first_f = bf.first_live;
  m.first_g = bg.first_live;
  m.product.resize(m.breakpoints.size());
  const std::int64_t p = f.degree();
  const std::int64_t q = g.degree();
  for (std::size_t k = 0; k < m.breakpoints.size(); ++k) {
    const std::int64_t from_f = m.mults_f[k] > 0 ? m.mults_f[k] + q : 0;
    const std::int64_t from_g = m.mults_g[k] > 0 ? m.mults_g[k] + p : 0;
    m.product[k] = (std::max)(from_f, from_g);
  }
  return m;
}

/// Raise interior multiplicities to Bézier form (`degree` each) without lowering a `C^-1` one.
[[nodiscard]] inline std::vector<std::int64_t> bezier_multiplicities(
    std::int64_t degree, std::span<const std::int64_t> mults) {
  std::vector<std::int64_t> out(mults.size());
  for (std::size_t k = 0; k < mults.size(); ++k) {
    out[k] = (std::max)(degree, mults[k]);
  }
  return out;
}

/// Index of each element's first control point in a Bézier-form direction: `first`, the first live
/// function, then the running sum of the Bézier multiplicities (a `C^-1` breakpoint keeps
/// `degree + 1` and its two elements share no control point).
[[nodiscard]] inline std::vector<std::size_t> element_offsets(
    std::size_t first, std::span<const std::int64_t> bezier_mults) {
  std::vector<std::size_t> out(bezier_mults.size() + 1, first);
  for (std::size_t k = 0; k < bezier_mults.size(); ++k) {
    out[k + 1] = out[k] + static_cast<std::size_t>(bezier_mults[k]);
  }
  return out;
}

/// The knots to insert to bring a space with multiplicities `mults` at `breakpoints` to Bézier
/// form.
template <StorageFloat T>
[[nodiscard]] std::vector<T> knots_for_bezier_form(std::int64_t degree,
                                                   std::span<const T> breakpoints,
                                                   std::span<const std::int64_t> mults) {
  std::vector<T> out;
  for (std::size_t k = 0; k < breakpoints.size(); ++k) {
    const std::int64_t deficit = (std::max)(degree, mults[k]) - mults[k];
    out.insert(out.end(), static_cast<std::size_t>(deficit), breakpoints[k]);
  }
  return out;
}

/// A clamped knot vector on `[a, b]` with `degree + 1` end copies and the given interior ones.
template <StorageFloat T>
[[nodiscard]] std::vector<T> clamped_product_knots(T a, T b, std::span<const T> breakpoints,
                                                   std::span<const std::int64_t> mults,
                                                   std::int64_t degree) {
  std::vector<T> out(static_cast<std::size_t>(degree + 1), a);
  for (std::size_t k = 0; k < breakpoints.size(); ++k) {
    out.insert(out.end(), static_cast<std::size_t>(mults[k]), breakpoints[k]);
  }
  out.insert(out.end(), static_cast<std::size_t>(degree + 1), b);
  return out;
}

/// The multiplicities of the two ends of a direction's domain.
///
/// Attributes:
///     start (std::int64_t): The multiplicity of the domain start.
///     end (std::int64_t): The multiplicity of the domain end.
struct EndMultiplicities {
  std::int64_t start = 0;
  std::int64_t end = 0;
};

/// The multiplicities of the classes of a space's two domain ends, grouped at `tol`.
///
/// The classes are cut as the space cuts its own (`classify_knots`: a step formed in `T` and
/// compared in `double`), so a knot the space keeps apart from an end is no copy of it in any
/// dtype, and each class is counted whole, wherever the stored vector puts its copies: a periodic
/// space may store its seam's copies past its first `degree + 1` knots (`[-1, -0.5, 0, 0, 0.5, 1,
/// 1, 1.5]` at degree 2).
///
/// Note:
///     Inputs are assumed to be correct (no validation performed).
template <StorageFloat T>
[[nodiscard]] EndMultiplicities boundary_multiplicities(const BsplineSpace1D<T>& s, double tol) {
  const KnotClassification<T> c = classify_knots<T>(s.knots(), s.degree(), tol);
  return {.start = c.classes.multiplicities[c.lo_class],
          .end = c.classes.multiplicities[c.hi_class]};
}

/// The multiplicities of a product's domain ends, each `max(m_f + q, m_g + p)` for the operands'
/// multiplicities `m_f`, `m_g` there and their degrees `p`, `q` (the minimal multiplicity of the
/// product's knots, see the file note).
///
/// Each operand's ends are counted by `boundary_multiplicities` at its own tolerance, the one its
/// classes were formed at: the other operand's can be larger, and would take a knot the operand
/// keeps apart from an end, but closer to it than that larger tolerance, for a copy of the end.
///
/// A space of positive degree holds no class of more than `degree + 1` copies at its tolerance
/// (`check_no_class_exceeds_degree_plus_one`), so a product of two such operands repeats each end
/// at most `p + q + 1` times, and its ghost knot vector needs no negative number of knots past an
/// end. Of degree 0, a non-periodic operand is open, and a product with an open operand is not
/// converted; a periodic one can repeat its seam more, and `multiply` refuses such a product before
/// any conversion: `check_periodic_product_seam` where both operands are periodic and the product's
/// degree is positive, else the operand's open form (`open_ends`, "more than degree + 1").
///
/// Note:
///     Inputs are assumed to be correct (no validation performed).
template <StorageFloat T>
[[nodiscard]] EndMultiplicities product_end_multiplicities(const BsplineSpace1D<T>& f,
                                                           const BsplineSpace1D<T>& g) {
  const std::int64_t p = f.degree();
  const std::int64_t q = g.degree();
  const EndMultiplicities mf = boundary_multiplicities<T>(f, f.tolerance());
  const EndMultiplicities mg = boundary_multiplicities<T>(g, g.tolerance());
  const auto product = [&](std::int64_t m_f, std::int64_t m_g) {
    return (std::max)(m_f + q, m_g + p);
  };
  return {.start = product(mf.start, mg.start), .end = product(mf.end, mg.end)};
}

/// The seam multiplicity of the product of two periodic directions: the multiplicity of its domain
/// start (`product_end_multiplicities`).
template <StorageFloat T>
[[nodiscard]] std::int64_t periodic_product_seam(const BsplineSpace1D<T>& f,
                                                 const BsplineSpace1D<T>& g) {
  return product_end_multiplicities<T>(f, g).start;
}

/// Refuse a periodic product whose seam would repeat more than the product's degree.
///
/// A periodic space of positive degree holds its seam at most `degree` times
/// (`check_periodic_seam`), and the product of a periodic degree-0 direction by a periodic one of
/// degree `q > 0` has degree `q` and a seam of `q + 1` copies: discontinuous (C^-1), as the
/// degree-0 operand is. It is refused here, naming the operation, the direction and the operand
/// degrees, before the product is formed, where the product's own space would refuse it with a
/// message about a space the caller never made. At product degree 0 (both operands of degree 0) the
/// seam is not limited, as a space does not. Of two operands of positive degree the seam is
/// `max(m_f + q, m_g + p)` with `m_f <= p` and `m_g <= q`, at most the product's degree `p + q`, so
/// only a degree-0 operand reaches it.
///
/// Args:
///     f (const BsplineSpace1D<T>&): The first operand's periodic space in the direction.
///     g (const BsplineSpace1D<T>&): The second operand's periodic space.
///     direction (std::size_t): The direction, for the message.
///
/// Raises:
///     value_error: The product's seam repeats more than its degree, which is positive.
template <StorageFloat T>
void check_periodic_product_seam(const BsplineSpace1D<T>& f, const BsplineSpace1D<T>& g,
                                 std::size_t direction) {
  const std::int64_t r = static_cast<std::int64_t>(f.degree()) + g.degree();
  const std::int64_t seam = periodic_product_seam<T>(f, g);
  if (r == 0 || seam <= r) {
    return;
  }
  throw value_error("Cannot multiply periodic B-splines in direction " + std::to_string(direction) +
                    " (operand degrees " + std::to_string(f.degree()) + " and " +
                    std::to_string(g.degree()) + "): the product's seam would repeat " +
                    std::to_string(seam) + " times at degree " + std::to_string(r) +
                    ", so it is discontinuous at the seam and has no periodic representation. "
                    "Multiply the open forms instead: to_open_bspline on each operand, then "
                    "multiply.");
}

/// A ghost-extended knot vector with the given interior breakpoints and end multiplicities.
///
/// Past each end the knots continue a period, the tile `[a^m, xi_1^{m_1}, ...]` with `m` that
/// end's multiplicity: `degree + 1 - m` ghost knots, shifted by multiples of the period `b - a` (a
/// `double`). Each shifted knot is the tile entry plus the shift rounded to `T`, summed in `T`, as
/// the Python's `T` array plus a Python float. With equal end multiplicities, as a periodic
/// direction has, it is the periodic knot vector of that seam multiplicity.
template <StorageFloat T>
[[nodiscard]] std::vector<T> ghost_product_knots(T a, T b, std::span<const T> breakpoints,
                                                 std::span<const std::int64_t> mults,
                                                 EndMultiplicities ends, std::int64_t degree) {
  const double period = static_cast<double>(b) - static_cast<double>(a);
  const auto tile_for = [&](std::int64_t m) {
    std::vector<T> tile(static_cast<std::size_t>(m), a);
    for (std::size_t k = 0; k < breakpoints.size(); ++k) {
      tile.insert(tile.end(), static_cast<std::size_t>(mults[k]), breakpoints[k]);
    }
    return tile;
  };
  const auto shifted = [&](std::span<const T> src, long long s, std::vector<T>& dst) {
    const T shift = static_cast<T>(static_cast<double>(s) * period);
    for (const T v : src) {
      const T sum = v + shift;
      dst.push_back(sum);
    }
  };
  const auto tiles_for = [](std::int64_t n_ghost, std::size_t tile_size) {
    const auto len = static_cast<std::int64_t>((std::max)(tile_size, std::size_t{1}));
    return static_cast<long long>((n_ghost + len - 1) / len + 2);
  };
  const std::int64_t n_left = degree + 1 - ends.start;
  const std::int64_t n_right = degree + 1 - ends.end;
  std::vector<T> out;
  if (n_left > 0) {
    const std::vector<T> tile = tile_for(ends.start);
    const long long n_tiles = tiles_for(n_left, tile.size());
    std::vector<T> left;
    for (long long s = -n_tiles; s < 0; ++s) {
      shifted(tile, s, left);
    }
    out.assign(left.end() - n_left, left.end());
  }
  out.insert(out.end(), static_cast<std::size_t>(ends.start), a);
  for (std::size_t k = 0; k < breakpoints.size(); ++k) {
    out.insert(out.end(), static_cast<std::size_t>(mults[k]), breakpoints[k]);
  }
  out.insert(out.end(), static_cast<std::size_t>(ends.end), b);
  if (n_right > 0) {
    const std::vector<T> tile = tile_for(ends.end);
    const long long n_tiles = tiles_for(n_right, tile.size());
    const std::span<const T> interior =
        std::span<const T>(tile).subspan(static_cast<std::size_t>(ends.end));
    std::vector<T> right;
    shifted(interior, 1, right);
    for (long long s = 2; s < n_tiles + 2; ++s) {
      shifted(tile, s, right);
    }
    out.insert(out.end(), right.begin(), right.begin() + n_right);
  }
  return out;
}

/// The ghost knot vector of one product direction and the matrix mapping control points over it
/// to control points over the open product knots `open_knots` (the Oslo chain: ghost to
/// ghost-with-clamped-ends, trimmed, then to the open knots).
///
/// The chain is formed from the two refinement matrices' banded rows by `oslo_rows_product`,
/// `O(n r^2)` for `n` open coefficients and degree `r`, and is held by its banded rows.
///
/// Args:
///     open_knots (std::span<const T>): The open product knot vector of the direction.
///     degree (int): The product degree.
///     ends (EndMultiplicities): The end multiplicities of the ghost knot vector.
///     class_tol (double): Tolerance at which the open knots are grouped into breakpoints.
///
/// Returns:
///     std::pair<std::vector<T>, OsloRows<T>>: The ghost knot vector and the rows of the matrix,
///     one per open control point, over the `ghost.size() - degree - 1` ghost control points,
///     multiplied in `T`.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed).
template <StorageFloat T>
[[nodiscard]] std::pair<std::vector<T>, OsloRows<T>> ghost_to_open(std::span<const T> open_knots,
                                                                   int degree,
                                                                   EndMultiplicities ends,
                                                                   double class_tol) {
  const auto r = static_cast<std::size_t>(degree);
  const Breakpoints<T> inner = interior_classes<T>(open_knots, degree, class_tol);
  const T a = open_knots[r];
  const T b = open_knots[open_knots.size() - r - 1];
  std::vector<T> ghost = ghost_product_knots<T>(a, b, inner.knots, inner.mults, ends, degree);

  const auto n_left = static_cast<std::size_t>(static_cast<std::int64_t>(r) + 1 - ends.start);
  const auto n_right = static_cast<std::size_t>(static_cast<std::int64_t>(r) + 1 - ends.end);
  const T ga = ghost[r];
  const T gb = ghost[ghost.size() - r - 1];
  std::vector<T> inter = ghost;
  inter.insert(inter.end(), n_left, ga);
  inter.insert(inter.end(), n_right, gb);
  std::sort(inter.begin(), inter.end());
  const OsloRows<T> oslo1 = oslo_rows<T>(degree, ghost, inter);

  const std::span<const T> per_open =
      std::span<const T>(inter).subspan(n_left, inter.size() - n_left - n_right);
  const std::size_t n_per_open = per_open.size() - r - 1;
  const OsloRows<T> oslo2 = oslo_rows<T>(degree, per_open, open_knots);
  const auto n_ghost = static_cast<std::int64_t>(ghost.size() - r - 1);
  OsloRows<T> chain =
      oslo_rows_product<T>(oslo2, static_cast<std::int64_t>(n_per_open), oslo1, n_left, n_ghost);
  return {std::move(ghost), std::move(chain)};
}

/// Solve one direction's least-squares step by `solve`, column by column of its right-hand side
/// where some column holds a NaN or an infinity: that column's solution is NaN throughout and is
/// not computed, and the finite columns are solved together.
///
/// A least-squares fit of a non-finite right-hand side has no solution to give, and the banded QR
/// declines one for the dense SVD, cubic in the system's size, which only spreads the NaN. The
/// finite columns are unaffected by the split: the factorization reads the matrix alone, and each
/// column of the solution its own right-hand side.
///
/// A finite column whose solution is not finite overflowed `T`: the solution can be larger than the
/// right-hand side (the projection's and the unclamped conversion's `float32` solutions at high
/// degree, issue #224), and the solvers round a `double` solution to `T`. That is refused rather
/// than returned, one pass over the solution.
///
/// Args:
///     rhs (const linalg::RowMatrix<T>&): The right-hand side, extents `(m, cols)`.
///     n (std::size_t): Rows of the solution.
///     solve (const Solve&): Solves the system for a right-hand side of the same rows, returning
///         `n` rows.
///
/// Returns:
///     NdArray<T>: Extents `(n, cols)`.
///
/// Raises:
///     std::overflow_error: The solution of a finite column is not finite.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed): `solve` returns `n` rows.
template <StorageFloat T, std::invocable<const linalg::RowMatrix<T>&> Solve>
[[nodiscard]] NdArray<T> solve_finite_columns(const linalg::RowMatrix<T>& rhs, std::size_t n,
                                              const Solve& solve) {
  const auto solve_checked = [&solve](const linalg::RowMatrix<T>& b) {
    NdArray<T> x = solve(b);
    const auto finite = [](T v) { return std::isfinite(v); };
    if (!std::all_of(x.flat().begin(), x.flat().end(), finite)) {
      throw std::overflow_error(
          "The product of these finite control points overflows the range of its dtype in its "
          "least-squares re-expression (the conversion to periodic or unclamped form, or the "
          "projection onto the minimal knots)");
    }
    return x;
  };
  if (rhs.allFinite()) {
    return solve_checked(rhs);
  }
  const Eigen::Index cols = rhs.cols();
  std::vector<Eigen::Index> finite;
  for (Eigen::Index c = 0; c < cols; ++c) {
    if (rhs.col(c).allFinite()) {
      finite.push_back(c);
    }
  }
  NdArray<T> out({n, static_cast<std::size_t>(cols)}, for_overwrite);
  std::fill_n(out.data(), out.size(), std::numeric_limits<T>::quiet_NaN());
  if (finite.empty()) {
    return out;
  }
  const auto n_finite = static_cast<Eigen::Index>(finite.size());
  linalg::RowMatrix<T> sub(rhs.rows(), n_finite);
  for (Eigen::Index k = 0; k < n_finite; ++k) {
    sub.col(k) = rhs.col(finite[static_cast<std::size_t>(k)]);
  }
  const NdArray<T> x = solve_checked(sub);
  const auto ucols = static_cast<std::size_t>(cols);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t k = 0; k < finite.size(); ++k) {
      out.data()[i * ucols + static_cast<std::size_t>(finite[k])] = x.data()[i * finite.size() + k];
    }
  }
  return out;
}

/// The relative cutoff of the singular values of the end blocks of the unclamped conversion
/// (`solve_unclamped_conversion`): a singular value `s` of an end block is kept where
/// `s > max(lstsq_rcond(n, n), eps(T)) s_max`, `n` the size of the whole system and `s_max` the
/// block's largest.
///
/// `lstsq_rcond(n, n)` is numpy's rank cutoff for the whole system, the cutoff the previous
/// release applied to it: it is chosen for parity with that release, not derived from the blocks'
/// error, and since `n` grows with the number of intervals while the blocks do not, the number of
/// directions kept falls as intervals are added. The system's singular values and directions are
/// those of `U_L`, `I` and `U_R`. Each block's rows are knot-insertion rows, convex combinations
/// whose entries all lie in the block, so its largest singular value is at least 1 and the
/// system's is the larger of the two blocks'. Truncating each block relative to its own largest
/// therefore drops what an SVD of the whole system drops where the two ends are alike, and where
/// they differ keeps, in the block whose largest singular value is smaller, directions down to the
/// ratio of the two below the whole system's cutoff.
///
/// Issue #190 truncated each block at numpy's cutoff for the block's size, `lstsq_rcond(k, k)`,
/// smaller since `k < n`, keeping the directions whose singular values fall between the two. In
/// one converted direction both cutoffs leave the values of uniform operands of high degree at
/// rounding level, the whole system's at most a few tens of rounding errors farther (observed).
/// In two converted directions the block-size cutoff cost them (issue #223): `double` products
/// unclamped in both directions of high degree, with random coefficients, missed the suite's
/// `multiply` tolerance on more seeds and by more, with far larger coefficients, than with the
/// whole system's cutoff, which misses it on about as many seeds as the previous release did
/// (observed). That the loss is the rounding of the right-hand side amplified along a pair of kept
/// directions by the product of their two singular values' reciprocals, one from each direction,
/// is inferred. Singular values lie close to the cutoff on some operands, so which side one falls
/// on can change with the number of intervals, the rounding of the knots or the SVD.
///
/// The floor `eps(T)` binds in `float`, and is a heuristic that serves one class of operands at
/// the cost of another (issue #190), observed rather than derived. A direction kept at singular
/// value `s` carries the right-hand side's rounding along it amplified by `1 / s`. Without the
/// floor, the coefficients of uniform operands of high degree grow many orders past their values,
/// and the product's values lose accuracy near the domain's ends, past the bar of issue #190 for
/// some random operands of high degree, and by orders of magnitude for some operands unclamped in
/// two directions (observed; that the loss is the large coefficients' rounding to `float` is
/// inferred). With the floor the first was not seen, and the second loses far less, though some
/// operands of higher degree still exceed that bar (observed, #221). Its cost: dropping
/// direction `i` changes the residual by `s_i (v_i^T x) u_i`, for `x` the block's untruncated
/// solution, and the converted values by at most that change's largest entry, the open B-splines
/// being a partition of unity. On operands whose own exterior knots cluster near an end, the
/// components of `x` along the directions the floor drops are genuine coefficients, large because
/// their B-splines barely reach into the domain (inferred), so dropping them loses the values
/// (#221).
///
/// Args:
///     n (Eigen::Index): The size of the whole system.
///
/// Returns:
///     double: The cutoff relative to the block's largest singular value.
template <StorageFloat T>
[[nodiscard]] double unclamped_end_cutoff(Eigen::Index n) {
  return (std::max)(linalg::lstsq_rcond(n, n),
                    static_cast<double>(std::numeric_limits<T>::epsilon()));
}

/// Solve the unclamped conversion's system `chain x = rhs` by its two end blocks.
///
/// For an unclamped target the system is block diagonal, `chain = diag(U_L, I, U_R)`, square, with
/// `U_L` the first `n_L = degree + 1 - ends.start` rows and columns and `U_R` the last
/// `n_R = degree + 1 - ends.end`, `n_L, n_R <= min(p, q)` for operand degrees `p` and `q`, and
/// `n_L + n_R <= degree < n`: the blocks never meet (the knot-counting argument is in
/// `design/port_design.md`, section 6). The middle coefficients are therefore the right-hand
/// side's, copied, and each end block is read from the rows, `O(n_L w + n_R w)` for the rows' width
/// `w`, solved by a truncated SVD in `double` (`truncated_svd_solve`) at `unclamped_end_cutoff`
/// and rounded to `T`: `O(n_L^3 + n_R^3 + (n_L^2 + n_R^2 + n) c)` for `c` right-hand sides, where
/// an SVD of the whole system costs `O(n^3)`.
///
/// Args:
///     chain (const OsloRows<T>&): The rows of the system (`ghost_to_open`), `n` of them over `n`
///         columns.
///     rhs (const linalg::RowMatrix<T>&): The right-hand side, extents `(n, c)`, finite.
///     degree (int): The product degree.
///     ends (EndMultiplicities): The end multiplicities of the ghost knot vector.
///
/// Returns:
///     NdArray<T>: The solution, extents `(n, c)`.
///
/// Raises:
///     value_error: The SVD of an end block does not converge ("SVD did not converge").
///
/// Note:
///     Inputs are assumed to be correct (no validation performed): `chain` is block diagonal as
///     above, which is argued in `design/port_design.md` and checked by the tests, not at run
///     time.
template <StorageFloat T>
[[nodiscard]] NdArray<T> solve_unclamped_conversion(const OsloRows<T>& chain,
                                                    const linalg::RowMatrix<T>& rhs, int degree,
                                                    EndMultiplicities ends) {
  using MatD = linalg::RowMatrix<double>;
  const Eigen::Index n = rhs.rows();
  const Eigen::Index cols = rhs.cols();
  const auto width = static_cast<Eigen::Index>(chain.alphas.shape()[1]);
  NdArray<T> out({static_cast<std::size_t>(n), static_cast<std::size_t>(cols)}, for_overwrite);
  Eigen::Map<linalg::RowMatrix<T>> x(out.data(), n, cols);
  x = rhs;
  const double cutoff = unclamped_end_cutoff<T>(n);
  const auto solve_block = [&chain, &rhs, &x, width, cols, cutoff](Eigen::Index first,
                                                                   Eigen::Index k) {
    // An end of the target clamped like the open product's (`k = 0`) has an empty block, which
    // `truncated_svd_solve` answers with no rows.
    MatD block = MatD::Zero(k, k);
    for (Eigen::Index i = 0; i < k; ++i) {
      const auto row = static_cast<std::size_t>(first + i);
      const T* run = chain.alphas.data() + row * static_cast<std::size_t>(width);
      const Eigen::Index base = static_cast<Eigen::Index>(chain.first_col[row]) - first;
      for (Eigen::Index l = 0; l < width; ++l) {
        const Eigen::Index j = base + l;
        // The slots outside the block hold zeros: block diagonal, or padding past the row's end.
        if (j >= 0 && j < k) {
          block(i, j) = static_cast<double>(run[l]);
        }
      }
    }
    const MatD b = rhs.middleRows(first, k).template cast<double>();
    const NdArray<double> y = truncated_svd_solve<double>(block, b, cutoff);
    x.middleRows(first, k) = Eigen::Map<const MatD>(y.data(), k, cols).template cast<T>();
  };
  solve_block(0, static_cast<Eigen::Index>(degree) + 1 - ends.start);
  const Eigen::Index n_right = static_cast<Eigen::Index>(degree) + 1 - ends.end;
  solve_block(n - n_right, n_right);
  return out;
}

/// Convert one direction's flattened open product control points to its target boundary form.
///
/// The converted control points are the least-squares fit, through the Oslo chain of
/// `ghost_to_open`, of the open ones; the rows of the open functions of empty support are left out
/// of the fit, since their coefficients do not enter the spline.
///
/// Args:
///     open_space (const BsplineSpace1D<T>&): The open product space of the direction.
///     flat (mdview<const T, 2>): Control points flattened along the direction, `(n_open, rest)`.
///     target (ProductBoundary): `periodic` or `nonopen`.
///     f (const BsplineSpace1D<T>&): The first operand's original space in the direction.
///     g (const BsplineSpace1D<T>&): The second operand's original space.
///
/// Returns:
///     std::pair<BsplineSpace1D<T>, NdArray<T>>: The converted space, which carries the open
///     space's tolerance, and the flattened points.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed).
template <StorageFloat T>
[[nodiscard]] std::pair<BsplineSpace1D<T>, NdArray<T>> convert_product_boundary(
    const BsplineSpace1D<T>& open_space, mdview<const T, 2> flat, ProductBoundary target,
    const BsplineSpace1D<T>& f, const BsplineSpace1D<T>& g) {
  using Mat = linalg::RowMatrix<T>;
  const int r = open_space.degree();
  // Each end keeps its own multiplicity, the seam's at both ends of a periodic direction. One for
  // both, the smaller, left a ghost B-spline over a short last element `[u, b]` at the end that
  // needs more, whose coefficient in the product grows as the element shrinks, so the fit lost
  // the product there (issue #198).
  const EndMultiplicities product_ends = product_end_multiplicities<T>(f, g);
  const EndMultiplicities ends =
      target == ProductBoundary::periodic
          ? EndMultiplicities{.start = product_ends.start, .end = product_ends.start}
          : product_ends;
  // The open knots are grouped at the open space's own tolerance, in a product of any number of
  // directions: a larger one, such as the operands', can merge two of its classes, and the ghost
  // knot vector would then lack a breakpoint of the product.
  auto [ghost, chain] = ghost_to_open<T>(open_space.knots(), r, ends, open_space.tolerance());
  // An open function of empty support (knots `i` and `i + r + 1` coincide) does not enter the
  // spline, so its coefficient must not constrain the fit. Only a product of degree 0 has one: a
  // space of positive degree refuses a knot class of more than `r + 1` copies. The Oslo matrix
  // gives it the row of the live function its knot falls in, so the least squares would average
  // the live coefficient with the dead ones (zero in the open product); its row is zeroed, and
  // the fit reads only live rows. No live row reaches the column of a converted function of empty
  // support either, so that column is zero and the system rank-deficient: the banded QR leaves
  // its row of `R` unset and gives no answer, and the minimum-norm solve it falls back to gives
  // that function's coefficient 0.
  const std::span<const T> open_knots = open_space.knots();
  const std::size_t width = chain.alphas.shape()[1];
  for (std::size_t k = 0; k < chain.first_col.size(); ++k) {
    if (!(open_knots[k] < open_knots[k + static_cast<std::size_t>(r) + 1])) {
      std::fill_n(chain.alphas.data() + k * width, width, T(0));
    }
  }
  const auto n_full = static_cast<Eigen::Index>(ghost.size()) - r - 1;
  const linalg::BandedRows<T> chain_rows{
      .values = std::span<const T>(chain.alphas.data(), chain.alphas.size()),
      .first_col = std::span<const std::int64_t>(chain.first_col),
      .width = static_cast<Eigen::Index>(width),
      .cols = n_full};

  const Mat rhs =
      Eigen::Map<const Mat>(flat.data_handle(), static_cast<Eigen::Index>(flat.extent(0)),
                            static_cast<Eigen::Index>(flat.extent(1)));
  // The periodic solve below runs the banded QR without a rank certificate, which would decline
  // the system once its conditioning grows with the degree, for a dense SVD cubic in its size. The
  // system has full column rank in exact arithmetic (argued, not proved formally), but for the
  // zero columns of degree 0 above. The open space was built by the snapping constructor, which
  // merges each class of knots within its tolerance onto one value, so each class
  // `interior_classes` forms at that tolerance is one stored value of `open_knots`, and the ghost
  // interior knots are the open ones. So column `i` of `chain` holds the coefficients, in the open
  // B-splines, of ghost B-spline `i` restricted to `[a, b] = [ghost[r], ghost[N]]` for `N` ghost
  // B-splines, knot insertion being exact (the cited text proves the knot-insertion relation for
  // regular knot vectors and leaves this case to its exercises). The ghost knot vector is
  // `(r + 1)`-extended there: `N >= r + 1`, `ghost[r] = a < ghost[r + 1]`,
  // `ghost[N - 1] < ghost[N] = b`, and no value repeats past `r + 1` times. So the ghost B-splines
  // are linearly independent on `[a, b]` (Lyche and Mørken, Spline Methods, University of Oslo
  // notes, Definition 3.9 and Theorem 3.10 in the edition of 6 May 2026): a combination whose open
  // coefficients all vanish is zero there, hence has zero coefficients, and `chain` is injective.
  // The periodic wrap sends periodic coefficient `c` to every ghost coefficient `i` with
  // `i % n_per = c`, among them `i = c`, so it is injective, and so is `chain` times it. As
  // rounded to `T`, the matrix can come within rounding of rank-deficient at high degree: the
  // coefficients are then not the exact ones, but the residual stays at rounding, as at the
  // projection in `multiply_open_nonrational`.
  //
  // The converted space carries the open space's tolerance (`periodic_result_space`, which says
  // why), the one the ghost was grouped at, and the periodic basis is counted by that space, so its
  // classes are the open product's. The ghost is stored as built, without the snapping the
  // constructor does; none is owed, since each of its classes is already
  // one value. In the domain a class is one open knot. Outside it, each side takes `r + 1 - m <=
  // min(p, q)` knots, `m >= 1 + max(p, q)` that end's multiplicity, while every interior class of
  // the open product repeats at least `1 + min(p, q)` times, so each side holds copies of one open
  // knot under one shift, the same sum for every copy. The constructor's refusals still run at that
  // tolerance.
  const double open_tol = open_space.tolerance();
  if (target == ProductBoundary::periodic) {
    BsplineSpace1D<T> space =
        detail::periodic_result_space<T>(std::span<const T>(ghost), r, open_tol);
    const auto n_per = static_cast<Eigen::Index>(space.num_basis());
    // `chain` times the wrap matrix (ghost column `i` onto periodic column `i % n_per`), with the
    // periodic columns that receive a wrapped ghost column, `[0, n_wrap)`, moved last: they are the
    // dense trailing columns of the banded solve, and the rest stay banded. The banded part is the
    // chain's own rows shifted `n_wrap` columns left: ghost columns `[n_wrap, n_per)` are periodic
    // ones moved to `[0, n_per - n_wrap)`, and a run's entries outside that range are the wrapped
    // ghost columns, which `BandedRows` does not read there. Those are summed into the dense
    // columns, in increasing ghost column.
    const Eigen::Index n_wrap = (std::min)(n_full - n_per, n_per);
    const auto moved = [&](Eigen::Index c) { return c < n_wrap ? n_per - n_wrap + c : c - n_wrap; };
    const auto rows = static_cast<Eigen::Index>(chain.first_col.size());
    std::vector<std::int64_t> first_col(chain.first_col.size());
    std::vector<T> border(static_cast<std::size_t>(rows * n_wrap), T(0));
    for (Eigen::Index i = 0; i < rows; ++i) {
      const auto row = static_cast<std::size_t>(i);
      const std::int64_t base = chain.first_col[row];
      first_col[row] = base - static_cast<std::int64_t>(n_wrap);
      for (std::size_t l = 0; l < width; ++l) {
        // `oslo_rows_product` starts every run at column 0 or later; slots past a row's end hold
        // zero and may fall past the last ghost column.
        const Eigen::Index j = static_cast<Eigen::Index>(base) + static_cast<Eigen::Index>(l);
        if (j >= n_full || (j >= n_wrap && j < n_per)) {
          continue;
        }
        border[static_cast<std::size_t>(i * n_wrap + j % n_per)] +=
            chain.alphas.data()[row * width + l];
      }
    }
    const linalg::BandedRows<T> system{.values = chain_rows.values,
                                       .first_col = std::span<const std::int64_t>(first_col),
                                       .width = chain_rows.width,
                                       .cols = n_per,
                                       .border = std::span<const T>(border),
                                       .border_cols = n_wrap};
    const NdArray<T> x = solve_finite_columns<T>(
        rhs, static_cast<std::size_t>(n_per),
        [&system](const Mat& b) { return linalg::lstsq_known_rank_banded<T>(system, b); });
    NdArray<T> ctrl({static_cast<std::size_t>(n_per), x.shape()[1]}, for_overwrite);
    const std::size_t cols = x.shape()[1];
    for (Eigen::Index c = 0; c < n_per; ++c) {
      std::copy_n(x.data() + static_cast<std::size_t>(moved(c)) * cols, cols,
                  ctrl.data() + static_cast<std::size_t>(c) * cols);
    }
    return {std::move(space), std::move(ctrl)};
  }
  // The unclamped solve truncates: `chain` alone has full column rank by the argument above, but
  // the ghost B-splines that barely reach into `[a, b]` make it so ill-conditioned at high degree
  // that its exact solution from the rounded data is large, and solved without truncation the
  // `float` conversion loses the values' accuracy (observed, issue #190). The system is block
  // diagonal, and only its two end blocks are solved; `unclamped_end_cutoff` says what its cutoff
  // keeps and drops.
  NdArray<T> ctrl = solve_finite_columns<T>(
      rhs, static_cast<std::size_t>(n_full), [&rows = chain, r, ends](const Mat& b) {
        return solve_unclamped_conversion<T>(rows, b, r, ends);
      });
  return {BsplineSpace1D<T>::from_state(std::span<const T>(ghost), r, false, open_tol),
          std::move(ctrl)};
}

/// Copy the box `[start_d, start_d + count_d)` of a row-major array of extents `shape` (the last
/// extent, the coordinates, taken whole) into a contiguous buffer, or write one back.
template <StorageFloat T>
void copy_box(const T* src, std::span<const std::size_t> src_shape,
              std::span<const std::size_t> start, std::span<const std::size_t> count, T* dst,
              std::span<const std::size_t> dst_shape, std::span<const std::size_t> dst_start) {
  const std::size_t dim = count.size();
  const std::size_t cp = src_shape.back();
  std::vector<std::size_t> src_stride(dim + 1, cp);
  std::vector<std::size_t> dst_stride(dim + 1, cp);
  for (std::size_t d = dim; d-- > 0;) {
    src_stride[d] = src_stride[d + 1] * (d + 1 < dim ? src_shape[d + 1] : 1);
    dst_stride[d] = dst_stride[d + 1] * (d + 1 < dim ? dst_shape[d + 1] : 1);
  }
  std::vector<std::size_t> idx(dim, 0);
  while (true) {
    std::size_t s = 0;
    std::size_t t = 0;
    for (std::size_t d = 0; d < dim; ++d) {
      s += (start[d] + idx[d]) * src_stride[d];
      t += (dst_start[d] + idx[d]) * dst_stride[d];
    }
    std::copy_n(src + s, cp, dst + t);
    std::size_t d = dim;
    while (d > 0) {
      --d;
      if (++idx[d] < count[d]) {
        break;
      }
      idx[d] = 0;
      if (d == 0) {
        return;
      }
    }
    if (dim == 0) {
      return;
    }
  }
}

/// Multiply two non-rational B-splines that are open in every direction, on the minimal product
/// knot vectors.
///
/// The Bézier-form product is projected onto the minimal knot vectors (an exact change of
/// representation by least squares, the minimal knot vector being a subsequence of the Bézier
/// one) in each direction where the two differ. The Python projected every direction when any
/// needed it; where they are equal the projection is the identity, except at degree 0 with a
/// repeated knot, whose refinement matrix gives the function of empty support its live
/// neighbor's row, so that the least squares halved the neighbor's coefficient.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed).
template <StorageFloat T>
[[nodiscard]] Bspline<T> multiply_open_nonrational(const Bspline<T>& f0, const Bspline<T>& g0) {
  const BsplineSpace<T> space_f = f0.space();
  const BsplineSpace<T> space_g = g0.space();
  const std::vector<BsplineSpace1D<T>>& sf = space_f.spaces();
  const std::vector<BsplineSpace1D<T>>& sg = space_g.spaces();
  const std::size_t dim = sf.size();

  std::vector<ProductMesh<T>> meshes;
  std::vector<std::vector<std::int64_t>> bez_h(dim);
  std::vector<std::vector<std::size_t>> off_f(dim);
  std::vector<std::vector<std::size_t>> off_g(dim);
  std::vector<std::vector<std::size_t>> off_h(dim);
  std::vector<std::vector<T>> ins_f(dim);
  std::vector<std::vector<T>> ins_g(dim);
  std::vector<std::int64_t> deg_h(dim);
  bool any_f = false;
  bool any_g = false;
  for (std::size_t d = 0; d < dim; ++d) {
    // Each direction groups its knots at its own tolerance: another direction's can be larger
    // than the distance between two of its distinct knots.
    meshes.push_back(
        product_mesh<T>(sf[d], sg[d], (std::max)(sf[d].tolerance(), sg[d].tolerance())));
    const ProductMesh<T>& m = meshes.back();
    const std::int64_t p = sf[d].degree();
    const std::int64_t q = sg[d].degree();
    deg_h[d] = p + q;
    bez_h[d] = bezier_multiplicities(deg_h[d], m.product);
    off_f[d] = element_offsets(m.first_f, bezier_multiplicities(p, m.mults_f));
    off_g[d] = element_offsets(m.first_g, bezier_multiplicities(q, m.mults_g));
    off_h[d] = element_offsets(0, bez_h[d]);
    ins_f[d] = knots_for_bezier_form<T>(p, m.breakpoints, m.mults_f);
    ins_g[d] = knots_for_bezier_form<T>(q, m.breakpoints, m.mults_g);
    any_f = any_f || !ins_f[d].empty();
    any_g = any_g || !ins_g[d].empty();
  }
  const auto refine = [dim](const Bspline<T>& b, const std::vector<std::vector<T>>& ins) {
    std::vector<std::span<const T>> spans(dim);
    for (std::size_t d = 0; d < dim; ++d) {
      spans[d] = ins[d];
    }
    return insert_knots<T>(b, spans);
  };
  const Bspline<T> f = any_f ? refine(f0, ins_f) : f0;
  const Bspline<T> g = any_g ? refine(g0, ins_g) : g0;

  // Element by element, in row-major element order; a control point two elements share is written
  // twice with the same value (the later write stands, as in the Python).
  const std::size_t cp = f.cp_size();
  std::vector<std::size_t> shape_h(dim + 1, cp);
  std::vector<std::size_t> n_elem(dim);
  for (std::size_t d = 0; d < dim; ++d) {
    shape_h[d] = off_h[d].back() + static_cast<std::size_t>(deg_h[d]) + 1;
    n_elem[d] = meshes[d].breakpoints.size() + 1;
  }
  // Zero-initialized: a breakpoint class above `deg_h + 1` puts a gap between two elements that
  // no element writes. At degree 0, where a space does not limit a repeat, a product of operands
  // with a double knot keeps it; at positive degree its rows are dropped below.
  NdArray<T> ctrl_h(shape_h);
  std::vector<std::size_t> pf(dim + 1, cp);
  std::vector<std::size_t> pg(dim + 1, cp);
  std::vector<std::size_t> cnt_f(dim);
  std::vector<std::size_t> cnt_g(dim);
  std::vector<std::size_t> cnt_h(dim);
  std::vector<std::size_t> zeros(dim, 0);
  std::size_t size_f = cp;
  std::size_t size_g = cp;
  for (std::size_t d = 0; d < dim; ++d) {
    cnt_f[d] = static_cast<std::size_t>(sf[d].degree()) + 1;
    cnt_g[d] = static_cast<std::size_t>(sg[d].degree()) + 1;
    cnt_h[d] = static_cast<std::size_t>(deg_h[d]) + 1;
    pf[d] = cnt_f[d];
    pg[d] = cnt_g[d];
    size_f *= cnt_f[d];
    size_g *= cnt_g[d];
  }
  std::vector<T> patch_f(size_f);
  std::vector<T> patch_g(size_g);
  std::vector<std::size_t> e(dim, 0);
  std::vector<std::size_t> st_f(dim);
  std::vector<std::size_t> st_g(dim);
  std::vector<std::size_t> st_h(dim);
  while (true) {
    for (std::size_t d = 0; d < dim; ++d) {
      st_f[d] = off_f[d][e[d]];
      st_g[d] = off_g[d][e[d]];
      st_h[d] = off_h[d][e[d]];
    }
    copy_box<T>(f.control_points().data(), f.shape(), st_f, cnt_f, patch_f.data(), pf, zeros);
    copy_box<T>(g.control_points().data(), g.shape(), st_g, cnt_g, patch_g.data(), pg, zeros);
    const NdArray<T> prod = bezier::bernstein_product<T>(patch_f, pf, patch_g, pg);
    copy_box<T>(prod.data(), prod.shape(), zeros, cnt_h, ctrl_h.data(), shape_h, st_h);
    std::size_t d = dim;
    bool done = true;
    while (d > 0) {
      --d;
      if (++e[d] < n_elem[d]) {
        done = false;
        break;
      }
      e[d] = 0;
    }
    if (done) {
      break;
    }
  }

  std::vector<std::vector<T>> knots_full(dim);
  std::vector<std::vector<T>> knots_opt(dim);
  bool project = false;
  for (std::size_t d = 0; d < dim; ++d) {
    const auto [a, b] = sf[d].domain();
    knots_full[d] = clamped_product_knots<T>(a, b, meshes[d].breakpoints, bez_h[d], deg_h[d]);
    knots_opt[d] =
        clamped_product_knots<T>(a, b, meshes[d].breakpoints, meshes[d].product, deg_h[d]);
    project = project || meshes[d].product != bez_h[d];
  }
  // A degree-0 operand may repeat a knot, which a space of degree 0 accepts, so a breakpoint can
  // repeat `m > deg_h + 1` times (`m_f + q`), which the product's space refuses. The functions
  // over the extra copies have all their knots at that one breakpoint, so they are identically
  // zero, and their rows are those between two elements, which no element writes and `ctrl_h`
  // holds as zero; they are dropped with their copies, as `derivative` drops its own
  // (`excess_copies`). The minimal vector repeats such a breakpoint as often
  // (`bezier_multiplicities` only raises a multiplicity to `deg_h`), so it loses the same copies.
  // Runs are counted at the breakpoints, not at a tolerance: breakpoints that only chain within the
  // space's tolerance are not one, and the space refuses them. Nor is anything dropped in a
  // direction where an operand of positive degree reaches more than `degree + 1` at a breakpoint:
  // its space holds no such class, so its knots there are separate classes that the mesh's
  // tolerance (the larger of the two, rounded to `T`) chains into one; dropping would move values
  // inside that cluster, and the space refuses it instead.
  for (std::size_t d = 0; d < dim; ++d) {
    const auto chained = [](const std::vector<std::int64_t>& mults, std::int64_t degree) {
      return degree > 0 && std::any_of(mults.begin(), mults.end(),
                                       [degree](std::int64_t m) { return m > degree + 1; });
    };
    if (chained(meshes[d].mults_f, sf[d].degree()) || chained(meshes[d].mults_g, sg[d].degree())) {
      continue;
    }
    const auto with_ends = [&](const std::vector<std::int64_t>& interior) {
      std::vector<std::int64_t> out{deg_h[d] + 1};
      out.insert(out.end(), interior.begin(), interior.end());
      out.push_back(deg_h[d] + 1);
      return out;
    };
    const int r = static_cast<int>(deg_h[d]);
    const ExcessCopies drop = excess_copies(with_ends(bez_h[d]), r, knots_full[d].size());
    if (!drop.any) {
      continue;
    }
    knots_full[d] = kept_knots<T>(knots_full[d], drop.keep_knot);
    knots_opt[d] = kept_knots<T>(
        knots_opt[d],
        excess_copies(with_ends(meshes[d].product), r, knots_opt[d].size()).keep_knot);
    const NdArray<T> flat = bezier::detail::flatten_along_axis<T>(ctrl_h.flat(), ctrl_h.shape(), d);
    const NdArray<T> kept = kept_rows<T>(
        mdview<const T, 2>(flat.data(), flat.shape()[0], flat.shape()[1]), drop.keep_row);
    ctrl_h = bezier::detail::unflatten_along_axis<T>(
        mdview<const T, 2>(kept.data(), kept.shape()[0], kept.shape()[1]), ctrl_h.shape(), d);
  }
  std::vector<BsplineSpace1D<T>> full_spaces;
  for (std::size_t d = 0; d < dim; ++d) {
    full_spaces.emplace_back(std::span<const T>(knots_full[d]), static_cast<int>(deg_h[d]));
  }
  Bspline<T> h_full(BsplineSpace<T>(std::move(full_spaces)), std::move(ctrl_h), false);
  if (!project) {
    return h_full;
  }
  return map_directions<T>(
      h_full, [&meshes, &bez_h](std::size_t d) { return meshes[d].product != bez_h[d]; },
      [&](std::size_t d, const BsplineSpace1D<T>& /*space*/,
          mdview<const T, 2> flat) -> std::pair<BsplineSpace1D<T>, NdArray<T>> {
        using Mat = linalg::RowMatrix<T>;
        const int r = static_cast<int>(deg_h[d]);
        // The Oslo matrix is held by its banded rows, `r + 1` entries each, so filling and
        // scanning it is linear in the direction's intervals, where the dense `m` by `n` matrix,
        // both linear in them, is quadratic. Both knot vectors come from
        // `clamped_product_knots`, `r + 1` copies of each end, and `kept_knots` leaves `r + 1`
        // copies of a class that had more (`excess_copies`), so each holds at least `2 (r + 1)`
        // knots, the `r + 2` that `oslo_rows` assumes.
        const OsloRows<T> oslo = oslo_rows<T>(r, knots_opt[d], knots_full[d]);
        const linalg::BandedRows<T> a{
            .values = std::span<const T>(oslo.alphas.data(), oslo.alphas.size()),
            .first_col = std::span<const std::int64_t>(oslo.first_col),
            .width = static_cast<Eigen::Index>(r) + 1,
            .cols = static_cast<Eigen::Index>(knots_opt[d].size()) - r - 1};
        const Mat rhs =
            Eigen::Map<const Mat>(flat.data_handle(), static_cast<Eigen::Index>(flat.extent(0)),
                                  static_cast<Eigen::Index>(flat.extent(1)));
        // Only a direction whose minimal knots differ from its Bézier knots gets here, so
        // `r >= 1` (at degree 0 the Bézier multiplicities are the product's). The Bézier knots
        // repeat no value past `r + 1` times (their space, built above, refuses it) and the
        // minimal knots are a subsequence of them, so the minimal B-splines are linearly
        // independent and each is a combination of the Bézier ones: the exact Oslo matrix has
        // full column rank (Lyche and Mørken, Spline Methods: linear independence on a knot
        // vector repeating no value past `r + 1` times, and the knot-insertion relation). The
        // rank certificate would decline it once its conditioning grows with the degree, for a
        // dense solve, so the QR runs without it. As rounded to `T`, the matrix can come within
        // rounding of rank-deficient at high degree: the coefficients are then not the exact
        // product's (`numpy.linalg.lstsq`'s truncation kept them closer), but the residual stays
        // at rounding, and it bounds the spline's error, the Bézier-knot B-splines being a
        // non-negative partition of unity.
        NdArray<T> ctrl = solve_finite_columns<T>(
            rhs, static_cast<std::size_t>(a.cols),
            [&a](const Mat& b) { return linalg::lstsq_known_rank_banded<T>(a, b); });
        return {BsplineSpace1D<T>(std::span<const T>(knots_opt[d]), r), std::move(ctrl)};
      });
}

/// Split a B-spline's control points into its first `cols` coordinates and the rest, each a
/// non-rational B-spline over the same space.
template <StorageFloat T>
[[nodiscard]] Bspline<T> select_columns(const Bspline<T>& b, std::size_t first, std::size_t count) {
  const std::size_t cp = b.cp_size();
  const std::span<const T> src = b.control_points();
  const std::size_t rows = src.size() / cp;
  std::vector<std::size_t> shape(b.shape().begin(), b.shape().end() - 1);
  shape.push_back(count);
  NdArray<T> out(shape, for_overwrite);
  for (std::size_t i = 0; i < rows; ++i) {
    std::copy_n(src.data() + i * cp + first, count, out.data() + i * count);
  }
  return Bspline<T>(b.space(), std::move(out), false);
}

/// Join two B-splines over one space column-wise, `[a | b]`.
template <StorageFloat T>
[[nodiscard]] Bspline<T> join_columns(const Bspline<T>& a, const Bspline<T>& b, bool rational) {
  const std::size_t ca = a.cp_size();
  const std::size_t cb = b.cp_size();
  const std::size_t rows = a.control_points().size() / ca;
  std::vector<std::size_t> shape(a.shape().begin(), a.shape().end() - 1);
  shape.push_back(ca + cb);
  NdArray<T> out(shape, for_overwrite);
  for (std::size_t i = 0; i < rows; ++i) {
    std::copy_n(a.control_points().data() + i * ca, ca, out.data() + i * (ca + cb));
    std::copy_n(b.control_points().data() + i * cb, cb, out.data() + i * (ca + cb) + ca);
  }
  return Bspline<T>(a.space(), std::move(out), rational);
}

/// The homogeneous form of a B-spline: itself when rational, else with a column of unit weights.
template <StorageFloat T>
[[nodiscard]] Bspline<T> homogeneous(const Bspline<T>& b) {
  if (b.rational()) {
    return b;
  }
  const std::size_t cp = b.cp_size();
  const std::size_t rows = b.control_points().size() / cp;
  std::vector<std::size_t> shape(b.shape().begin(), b.shape().end() - 1);
  shape.push_back(cp + 1);
  NdArray<T> out(shape, for_overwrite);
  for (std::size_t i = 0; i < rows; ++i) {
    std::copy_n(b.control_points().data() + i * cp, cp, out.data() + i * (cp + 1));
    out.data()[i * (cp + 1) + cp] = T(1);
  }
  return Bspline<T>(b.space(), std::move(out), true);
}

}  // namespace detail

/// Compute the exact pointwise product `h = f g` of two B-splines.
///
/// The product has degree `p_d + q_d` per direction and the minimal interior multiplicities (see
/// the file note); a `C^-1` operand gives a `C^-1` product there. Rational operands are multiplied
/// in homogeneous form, a non-rational operand promoted with unit weights when the other is
/// rational. Per direction, either operand open gives an open result, both periodic a periodic
/// one, and otherwise an unclamped one. Where a degree-0 operand's repeated knot makes a breakpoint
/// of a product of positive degree repeat past `degree + 1` (the product's degree), the extra
/// copies are dropped with their identically zero basis functions, so the product has fewer
/// control points and the same values.
///
/// Special values: NaN and infinite control points (weights included) are not refused. The Bézier
/// product propagates them to the control points whose formula reads them, and a direction
/// re-expressed by least squares (the projection onto the minimal knots, the periodic or unclamped
/// conversion) gives NaN throughout each column of control points along it, at one coordinate and
/// one index of the other directions, whose right-hand side holds one; the other columns are solved
/// as for finite data.
///
/// Args:
///     f (const Bspline<T>&): The first operand.
///     g (const Bspline<T>&): The second operand.
///
/// Returns:
///     Bspline<T>: The product.
///
/// Raises:
///     value_error: The operands differ in parametric dimension or in rank, or their parametric
///         domains differ in some direction by more than the larger tolerance of their open forms
///         in that direction. The messages are the previous release's (its one-direction and
///         multi-direction paths worded them differently). Or knots of the operands, separate
///         classes of each, lie within the tolerance of each other in a chain that makes one
///         class of more than `degree + 1` knots: refused by the product's space, naming the first
///         class of its knot vector above its `degree + 1`, or earlier by the knot insertion that
///         brings an operand to Bézier form ("Inserting these knots would exceed the maximum
///         multiplicity", the operand's degree + 1). Or a direction is periodic in both operands,
///         of degree 0 in one and positive in the other: the product's seam would repeat more than
///         its degree, which no periodic space holds, and the call refuses before forming
///         anything, naming the direction and the operand degrees.
///     std::overflow_error: Finite control points give a non-finite product control point: in the
///         Bézier product, or in a least-squares re-expression of a direction, whose solution can
///         be larger than the values (the projection and the unclamped conversion at high
///         degree).
template <StorageFloat T>
[[nodiscard]] Bspline<T> multiply(const Bspline<T>& f, const Bspline<T>& g) {
  using detail::ProductBoundary;
  const std::size_t dim = f.dim();
  const bool one = dim == 1;
  if (one && g.dim() != 1) {
    throw value_error("g must be a 1D B-spline, got dim=" + std::to_string(g.dim()));
  }
  if (!one && g.dim() != dim) {
    throw value_error("f and g must have the same parametric dimension. Got f.dim=" +
                      std::to_string(dim) + " and g.dim=" + std::to_string(g.dim()) + ".");
  }
  if (f.rank() != g.rank()) {
    throw value_error(one ? "f and g must have the same rank, got " + std::to_string(f.rank()) +
                                " and " + std::to_string(g.rank())
                          : "f and g must have the same rank. Got " + std::to_string(f.rank()) +
                                " and " + std::to_string(g.rank()) + ".");
  }
  const BsplineSpace<T> space_f = f.space();
  const BsplineSpace<T> space_g = g.space();
  const std::vector<BsplineSpace1D<T>>& sf = space_f.spaces();
  const std::vector<BsplineSpace1D<T>>& sg = space_g.spaces();
  std::vector<ProductBoundary> target(dim);
  bool f_open = true;
  bool g_open = true;
  for (std::size_t d = 0; d < dim; ++d) {
    const bool fo = sf[d].has_open_knots() && !sf[d].periodic();
    const bool go = sg[d].has_open_knots() && !sg[d].periodic();
    target[d] = (fo || go)                               ? ProductBoundary::open
                : (sf[d].periodic() && sg[d].periodic()) ? ProductBoundary::periodic
                                                         : ProductBoundary::nonopen;
    f_open = f_open && fo;
    g_open = g_open && go;
    if (target[d] == ProductBoundary::periodic) {
      detail::check_periodic_product_seam<T>(sf[d], sg[d], d);
    }
  }
  const Bspline<T> fo = f_open ? f : to_open_bspline<T>(f);
  const Bspline<T> go = g_open ? g : to_open_bspline<T>(g);

  const BsplineSpace<T> open_f = fo.space();
  const BsplineSpace<T> open_g = go.space();
  const std::vector<BsplineSpace1D<T>>& of = open_f.spaces();
  const std::vector<BsplineSpace1D<T>>& og = open_g.spaces();
  for (std::size_t d = 0; d < dim; ++d) {
    const double tol = (std::max)(of[d].tolerance(), og[d].tolerance());
    const auto [fa, fb] = of[d].domain();
    const auto [ga, gb] = og[d].domain();
    const bool differ = std::abs(static_cast<double>(fa) - static_cast<double>(ga)) > tol ||
                        std::abs(static_cast<double>(fb) - static_cast<double>(gb)) > tol;
    if (differ) {
      const std::string where = one ? "" : " in direction " + std::to_string(d);
      throw value_error("f and g must share the same parametric domain" + where + ". Got (" +
                        py_repr(static_cast<double>(fa)) + ", " + py_repr(static_cast<double>(fb)) +
                        ") and (" + py_repr(static_cast<double>(ga)) + ", " +
                        py_repr(static_cast<double>(gb)) + ").");
    }
  }

  Bspline<T> h_open = [&] {
    if (!fo.rational() && !go.rational()) {
      return detail::multiply_open_nonrational<T>(fo, go);
    }
    const Bspline<T> fh = detail::homogeneous<T>(fo);
    const Bspline<T> gh = detail::homogeneous<T>(go);
    const std::size_t n = fh.cp_size() - 1;
    const Bspline<T> num = detail::multiply_open_nonrational<T>(
        detail::select_columns<T>(fh, 0, n), detail::select_columns<T>(gh, 0, n));
    const Bspline<T> den = detail::multiply_open_nonrational<T>(
        detail::select_columns<T>(fh, n, 1), detail::select_columns<T>(gh, n, 1));
    return detail::join_columns<T>(num, den, true);
  }();

  const bool any = std::any_of(target.begin(), target.end(),
                               [](ProductBoundary t) { return t != ProductBoundary::open; });
  if (!any) {
    return h_open;
  }
  return detail::map_directions<T>(
      h_open, [&](std::size_t d) { return target[d] != ProductBoundary::open; },
      [&](std::size_t d, const BsplineSpace1D<T>& space,
          mdview<const T, 2> flat) -> std::pair<BsplineSpace1D<T>, NdArray<T>> {
        return detail::convert_product_boundary<T>(space, flat, target[d], sf[d], sg[d]);
      });
}

}  // namespace pantr::bspline
