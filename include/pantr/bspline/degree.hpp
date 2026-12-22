/// @file degree.hpp
/// @brief Degree elevation (blossom form) and degree reduction of a B-spline.
///
/// Elevation computes each new control point as an average of blossom values of one polynomial
/// piece, each obtained by convex knot insertions (`detail::degree_elevate_kernel`), so its error
/// stays within a bound linear in the degree on every knot vector. Reduction decomposes the spline
/// into Bézier segments and applies a precomputed reduction operator
/// (`bezier::cached_reduction_operator`) to each. A periodic direction is converted to open form,
/// processed and converted back, so that periodicity is preserved.
///
/// The kernels compare knots with `==`, where the rest of the library compares them within the
/// space's tolerance. The two agree on every knot vector a `BsplineSpace1D` built with snapping
/// holds: the space snaps the members of a knot class to its first knot at construction, so two
/// knots of one class are bit-equal and two of different classes differ by more than the
/// tolerance. On a space built with `snap_knots = false` the kernels keep two knots closer than the
/// tolerance apart, and the result keeps them apart, at the input's tolerance.
#pragma once

#include "pantr/bezier/reduce.hpp"
#include "pantr/bspline/bspline.hpp"
#include "pantr/bspline/detail/refine_common.hpp"
#include "pantr/bspline/knot_insertion.hpp"
#include "pantr/bspline/knot_removal.hpp"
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

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace pantr::bspline {

/// The largest degree B-spline elevation accepts: the largest `n` at which the rounding bound of
/// `elevate_degree_1d` holds for every elevation to degree `n` or less.
///
/// The blossom kernel builds no binomial coefficients. Its bound, `gamma_K M` with
/// `gamma_K = K u / (1 - K u)`, `K = 6 p t + 3 t^2 - t` and `u = 2^-53`, needs `K u < 1`. Among the
/// elevations to degree `n = p + t`, `K = 6 n t - 3 t^2 - t` grows with `t`
/// (`K(t + 1) - K(t) = 6 (n - t) - 4 > 0` for `t < n`), so its largest value is `3 n^2 - n`, from
/// degree 0, and the limit is the largest `n` with `3 n^2 - n < 2^53`. One limit serves every
/// starting degree, though a small increment keeps its bound far past it.
///
/// The limit is nominal. The bound holds up to it but grows with `K`, quadratic in the degree, and
/// stops bounding anything useful far below it; and the cost, `O(p^2 log p)` per new control point
/// and degree step, keeps every call far from it. It also keeps a degree, and the sum of two,
/// inside `int`.
inline constexpr long long elevation_max_degree = 54'794'158;
static_assert(3 * elevation_max_degree * elevation_max_degree - elevation_max_degree <
                      (1LL << 53) &&
                  3 * (elevation_max_degree + 1) * (elevation_max_degree + 1) -
                          (elevation_max_degree + 1) >=
                      (1LL << 53),
              "elevation_max_degree is the largest n with 3 n^2 - n < 2^53");

/// Report which ends of a knot vector carry a run of `degree + 1` equal knots.
///
/// Bit-identity rather than a tolerance, because a run is what the degree kernels find by
/// comparing knots with `==`: a run that ties only to within a tolerance is no run to the
/// algorithms, whatever it is to a reader.
///
/// At `degree == 0` both runs are one knot long and the answer is `(true, true)` for any vector.
/// That is right rather than vacuous: a degree-0 curve's domain is the whole knot vector, so every
/// control point already has a piece of the domain under it.
///
/// Args:
///     knots (std::span<const T>): A knot vector of `num_coefficients + degree + 1` entries. The
///         caller guarantees that length and `degree + 1 <= knots.size()`; nothing here checks it.
///     degree (int): The degree that vector carries.
///
/// Returns:
///     std::pair<bool, bool>: Whether the vector opens, and whether it closes, with a run of
///     `degree + 1` bit-identical knots.
template <StorageFloat T>
[[nodiscard]] std::pair<bool, bool> clamped_ends(std::span<const T> knots, int degree) {
  const auto run = static_cast<std::size_t>(degree) + 1;
  const T lo = knots.front();
  const T hi = knots.back();
  bool opens = true;
  bool closes = true;
  for (std::size_t i = 0; i < run; ++i) {
    opens = opens && knots[i] == lo;
    closes = closes && knots[knots.size() - run + i] == hi;
  }
  return {opens, closes};
}

/// Refuse a knot vector the degree kernels cannot walk: one that is not clamped, or that repeats a
/// knot more than `degree + 1` times.
///
/// Both kernels need a run of `degree + 1` equal knots at **each** end, and check for neither:
///
///   * elevation raises the multiplicity of every knot, the end knots included, and computes each
///     new control point from a polynomial piece of the domain under it. With a shorter run at an
///     end, the first or last new control points have no piece of the domain under them, and the
///     kernel reads its window of knots past the start or the end of the vector;
///   * reduction walks Bézier segments: the **opening** run is what makes the first `degree + 1`
///     control points the Bézier form of the first segment, and the **closing** run is what ends
///     the walk, which without it steps past the coefficient array.
///
/// And no knot may repeat more than `degree + 1` times. Elevation would repeat it more than
/// `degree + increment + 1` times, which no space of the elevated degree holds; and the reduction
/// walk takes `degree - multiplicity` as the number of Bézier segments' worth of control points to
/// carry over, so a run of `degree + 2` or more (a raw vector, or a space of degree 0: a space of
/// positive degree refuses one) makes that number less than -1, and the source then wrote below its
/// working arrays. A derivative whose original has a `C^-1` knot (multiplicity `degree + 1`) hands
/// the elevation such a run, at degree `degree - 1`.
///
/// Args:
///     knots (std::span<const T>): The knot vector about to be handed to a kernel.
///     degree (int): The degree that vector carries.
///     what (std::string_view): Description of the requested operation, for the message.
///     elevating (bool): Whether the operation is an elevation (the message gives the elevation's
///         reason) or a reduction.
///
/// Raises:
///     value_error: Either end run is not bit-identical; or a knot repeats more than
///         `degree + 1` times.
template <StorageFloat T>
void check_clamped_knots(std::span<const T> knots, int degree, std::string_view what,
                         bool elevating = true) {
  const auto [opens, closes] = clamped_ends<T>(knots, degree);
  if (!opens || !closes) {
    std::string ends;
    if (!opens) {
      ends = "open";
    }
    if (!closes) {
      ends += ends.empty() ? "close" : " or close";
    }
    const std::string run = std::to_string(degree + 1);
    if (elevating) {
      throw value_error(
          std::string(what) +
          " needs a clamped knot vector: elevation raises the multiplicity of every knot, the end "
          "knots included, and computes each new control point from a piece of the domain under "
          "it, which the first and last new control points have only with a run of " +
          run + " equal knots at each end, and this vector does not " + ends +
          " with one. Elevating an unclamped direction is not supported; "
          "`Bspline.to_open_bspline` converts one to a clamped form that can be elevated.");
    }
    throw value_error(
        std::string(what) +
        " needs a clamped knot vector: the decomposition into Bézier segments "
        "takes the first " +
        run +
        " coefficients as the first segment and walks segments until a run of equal knots reaches "
        "the last knot, so it needs a run of " +
        run + " equal knots at each end, and this vector does not " + ends +
        " with one. Reducing an unclamped direction is not supported; "
        "`Bspline.to_open_bspline` converts one to a clamped form that can be reduced.");
  }
  std::size_t run_start = 0;
  for (std::size_t i = 1; i <= knots.size(); ++i) {
    if (i < knots.size() && knots[i] == knots[run_start]) {
      continue;
    }
    if (i - run_start > static_cast<std::size_t>(degree) + 1) {
      throw value_error(std::string(what) + " cannot walk a knot vector that repeats the knot " +
                        py_repr_of<T>(knots[run_start]) + " " + std::to_string(i - run_start) +
                        " times at degree " + std::to_string(degree) +
                        ": a knot may repeat at most degree + 1 = " + std::to_string(degree + 1) +
                        " times.");
    }
    run_start = i;
  }
}

namespace detail {

/// Grow every run of equal knots by `increment` copies of its value.
///
/// The copies are of the stored value, so the result holds the original knots bit for bit, each
/// multiplicity raised by `increment`: the knot vector of the elevated space.
///
/// Args:
///     knots (std::span<const T>): A non-decreasing knot vector.
///     increment (int): The copies to add per run, at least 0.
///
/// Returns:
///     std::vector<T>: The grown knot vector.
template <StorageFloat T>
[[nodiscard]] std::vector<T> grow_multiplicities(std::span<const T> knots, int increment) {
  std::vector<T> out;
  out.reserve(knots.size() * (static_cast<std::size_t>(increment) + 1));
  for (std::size_t i = 0; i < knots.size(); ++i) {
    out.push_back(knots[i]);
    if (i + 1 == knots.size() || !(knots[i + 1] == knots[i])) {
      out.insert(out.end(), static_cast<std::size_t>(increment), knots[i]);
    }
  }
  return out;
}

/// The control points of one polynomial piece of a spline over a window of knots, refined by knot
/// insertion.
///
/// The piece is the span `[knots[l], knots[l + 1]]` of a vector of degree `p`. The window holds
/// `2 p` knots `w` and `p + 1` control points `c`, `c[q]` being the blossom of the piece at
/// `w[q], ..., w[q + p - 1]`; it starts as `knots[l - p + 1 .. l + p]` and the control points
/// `l - p .. l`, so `w[p - 1]` and `w[p]` are the ends of the piece. Inserting a knot by Boehm's
/// rule keeps that identity: one more copy of the piece's left end enters the lower half and the
/// first knot and control point leave the window; a knot at or above its right end enters the
/// upper half and the last ones leave. Each new control point is `beta c[q - 1] + alpha c[q]` with
/// `alpha`, `beta` in `[0, 1]`, formed separately from knot differences (their computed sum is 1
/// within three roundings), so an insertion passes an error already present on within a factor
/// `1 + gamma_5` and adds no amplification of its own. Values are held in `double` for both storage
/// types.
///
/// An insertion mutates the window: it is working storage for `elevate_once`, which resets one
/// window per new control point and copies it to branch (`SharedRefinements`). The windows keep
/// their storage from one control point to the next, so the kernel allocates nothing per control
/// point once they have grown to the degree.
///
/// Attributes:
///     knots_ (std::vector<T>): The `2 p` window knots `w`.
///     ctrl_ (std::vector<double>): The `p + 1` control points `c`, row-major `(p + 1, rank)`.
///     rank_ (std::size_t): The coordinates per control point.
///     p_ (std::size_t): The degree `p`.
template <StorageFloat T>
class PieceWindow {
 public:
  /// Take the window of the piece `[knots[piece], knots[piece + 1]]`.
  ///
  /// Args:
  ///     knots (std::span<const T>): The knot vector, `piece - degree + 1 >= 0`,
  ///         `piece + degree < knots.size()` and `knots[piece] < knots[piece + 1]`: the piece has
  ///         positive length.
  ///     ctrl (std::span<const double>): The control points, row-major `(n, rank)`.
  ///     rank (std::size_t): The coordinates per control point.
  ///     piece (std::size_t): The span index `l`, at least `degree`.
  ///     degree (std::size_t): The degree `p`, at least 1.
  void reset(std::span<const T> knots, std::span<const double> ctrl, std::size_t rank,
             std::size_t piece, std::size_t degree) {
    knots_.assign(knots.begin() + static_cast<std::ptrdiff_t>(piece + 1 - degree),
                  knots.begin() + static_cast<std::ptrdiff_t>(piece + degree + 1));
    ctrl_.assign(ctrl.begin() + static_cast<std::ptrdiff_t>((piece - degree) * rank),
                 ctrl.begin() + static_cast<std::ptrdiff_t>((piece + 1) * rank));
    rank_ = rank;
    p_ = degree;
  }

  /// Insert one more copy of the piece's left end.
  ///
  /// The first window knot above `x` is `w[p]`, since the piece has positive length, so every new
  /// control point `q` (`1 .. p`, stored at `q - 1`) has `x` among its knots and is a blend.
  /// Ascending order reads `c[q]` before it is overwritten. The window then drops `w[0]` and holds
  /// copies of the end at `w[p - 2]` and `w[p - 1]`.
  ///
  /// Args:
  ///     x (T): The end, equal to `w[p - 1]`. The caller's copy is used rather than the window's:
  ///         equal knots can differ in the sign of zero, which the weights carry.
  ///
  /// Returns:
  ///     std::size_t: The blends formed, `p`.
  std::size_t insert_left_end(T x) {
    for (std::size_t q = 1; q <= p_; ++q) {
      blend(q, q - 1, x);
    }
    std::copy(knots_.begin() + 1, knots_.begin() + static_cast<std::ptrdiff_t>(p_), knots_.begin());
    return p_;
  }

  /// Insert a knot at or above the piece's right end and below the window's last knot.
  ///
  /// Args:
  ///     x (T): The knot, in `[w[p], w[2 p - 1])`.
  ///
  /// Returns:
  ///     std::size_t: The blends formed, `2 p - s`: one per window knot above `x`, counted as the
  ///     loop forms them.
  std::size_t insert_above(T x) {
    // `s` is the first window knot above `x`, in `[p + 1, 2 p - 1]` by the precondition, so
    // control point `q <= p` is `c[q]` when `q + p <= s` and a blend otherwise (`q = p` always
    // is). Descending order reads `c[q - 1]` before it is overwritten.
    const auto s = static_cast<std::size_t>(std::upper_bound(knots_.begin(), knots_.end(), x) -
                                            knots_.begin());
    std::size_t blends = 0;
    for (std::size_t k = 0; k < p_; ++k) {
      const std::size_t q = p_ - k;
      if (q + p_ <= s) {
        break;
      }
      blend(q, q, x);
      ++blends;
    }
    std::copy_backward(knots_.begin() + static_cast<std::ptrdiff_t>(s), knots_.end() - 1,
                       knots_.end());
    knots_[s] = x;
    return blends;
  }

  /// Get coordinate `c` of local control point `q`.
  ///
  /// Args:
  ///     q (std::size_t): The local index, in `[0, p]`.
  ///     c (std::size_t): The coordinate.
  ///
  /// Returns:
  ///     double: The blossom of the piece at `w[q], ..., w[q + p - 1]`, coordinate `c`.
  [[nodiscard]] double value(std::size_t q, std::size_t c) const { return ctrl_[q * rank_ + c]; }

  /// Get the number of control points the window holds.
  ///
  /// Returns:
  ///     std::size_t: `p + 1`.
  [[nodiscard]] std::size_t rows() const { return p_ + 1; }

 private:
  /// Store `beta c[q - 1] + alpha c[q]` at `dst`, the Boehm combination for the knot `x`.
  ///
  /// The callers' ranges give `w[q - 1] <= x < w[q + p - 1]`, so the denominator is positive and
  /// both weights are in `[0, 1]`.
  void blend(std::size_t q, std::size_t dst, T x) {
    const auto lo = static_cast<double>(knots_[q - 1]);
    const auto hi = static_cast<double>(knots_[q + p_ - 1]);
    const auto xd = static_cast<double>(x);
    const double den = hi - lo;
    const double alpha = (xd - lo) / den;
    const double beta = (hi - xd) / den;
    for (std::size_t c = 0; c < rank_; ++c) {
      ctrl_[dst * rank_ + c] = beta * ctrl_[(q - 1) * rank_ + c] + alpha * ctrl_[q * rank_ + c];
    }
  }

  std::vector<T> knots_;
  std::vector<double> ctrl_;
  std::size_t rank_{};
  std::size_t p_{};
};

/// The work of the elevation kernel (`elevate_once`), counted for the tests of the binding's
/// estimates of it (`bindings/src/arrays.hpp`). Counting adds one addition per insertion and per
/// window copy to the kernel's work, none per blend.
///
/// Attributes:
///     rows (std::size_t): The new control points written, copied or averaged.
///     blends (std::size_t): The Boehm combinations (`PieceWindow::blend`) formed.
///     averaged_rows (std::size_t): The new control points formed as an average, not copied.
///     window_rows (std::size_t): The control points copied into windows: `p + 1` per window
///         reset from the net and per window copied from another, `p` the degree of the step.
struct ElevationCounts {
  std::size_t rows{};
  std::size_t blends{};
  std::size_t averaged_rows{};
  std::size_t window_rows{};
};

/// The refinements of one window that each leave out one of `D` values, all of them missing once
/// from it, with their common insertions shared: `elevate_once`'s blossoms that leave out a value
/// strictly inside `R`.
///
/// The refinement leaving out `v_s` inserts every other value once. Instead of `D` refinements of
/// `D - 1` insertions each, a divide and conquer over the range of left-out indices: a window
/// holding every value outside `[a, b)` branches at `mid = a + (b - a) / 2` into a copy that
/// receives `[mid, b)` and serves `[a, mid)`, and itself, which then receives `[a, mid)` and serves
/// `[mid, b)`. Each level of the recursion inserts each value once, so the `D` refinements take
/// `I(D) = sum_s depth(s) <= D ceil(log2 D)` insertions and `D - 1` window copies, where separate
/// refinements take `D (D - 1)` insertions and `D` copies. The copies need `bit_width(D)` windows,
/// one per count of first branches taken on the way down. Insertions commute in exact arithmetic
/// (the refined window depends only on the knots inserted), and every insertion keeps the window's
/// precondition, since a value is missing from the window until it is inserted (`elevate_once`), so
/// the order is free; each refinement is still a sequence of at most `p` insertions applied to the
/// one window (a window copy is exact), which is what the error bound counts
/// (`degree_elevate_kernel`).
///
/// The window the sweep starts from is consumed: it ends holding every value but the last.
///
/// Attributes:
///     windows_ (std::vector<PieceWindow<T>>): The window at each depth of the recursion, the
///         first the caller's; kept from one sweep to the next, so a sweep allocates nothing once
///         they have grown.
template <StorageFloat T>
class SharedRefinements {
 public:
  /// Get the window a sweep starts from, to reset and refine before `sweep`.
  ///
  /// Returns:
  ///     PieceWindow<T>&: The window at depth 0.
  PieceWindow<T>& root() {
    if (windows_.empty()) {
      windows_.emplace_back();
    }
    return windows_.front();
  }

  /// Read the control point `q0` of each refinement leaving out one of `values`, coordinate by
  /// coordinate, into row `s` of `out` for `values[s]`.
  ///
  /// Args:
  ///     values (std::span<const T>): The `D >= 1` values, ascending, each missing once from
  ///         `root()` and each one insertable there (`PieceWindow::insert_above`) after any subset
  ///         of the others.
  ///     q0 (std::size_t): The local index each refinement is read at.
  ///     out (std::span<double>): `D` rows of the window's rank, written.
  ///     counts (ElevationCounts*): Where to add the blends and the window rows, or null.
  void sweep(std::span<const T> values, std::size_t q0, std::span<double> out,
             ElevationCounts* counts) {
    const auto depth = static_cast<std::size_t>(std::bit_width(values.size()));
    if (windows_.size() < depth) {
      windows_.resize(depth);
    }
    visit(Sweep{.values = values, .q0 = q0, .out = out, .counts = counts}, 0, 0, values.size());
  }

 private:
  /// The arguments of one sweep, shared by every node of its recursion.
  ///
  /// Attributes:
  ///     values (std::span<const T>): The values, as `sweep` takes them.
  ///     q0 (std::size_t): The local index each refinement is read at.
  ///     out (std::span<double>): The rows written.
  ///     counts (ElevationCounts*): Where to add the work, or null.
  struct Sweep {
    std::span<const T> values;
    std::size_t q0{};
    std::span<double> out;
    ElevationCounts* counts{};
  };

  /// Serve the left-out indices `[first, past)` from `windows_[level]`, which holds every value
  /// outside them; the window then holds every value of the range but the last.
  ///
  /// Args:
  ///     job (const Sweep&): The sweep's arguments.
  ///     level (std::size_t): The depth of the window that serves the range.
  ///     first (std::size_t): The first left-out index served.
  ///     past (std::size_t): One past the last, above `first`.
  void visit(const Sweep& job, std::size_t level, std::size_t first, std::size_t past) {
    if (past - first == 1) {
      const std::size_t rank = job.out.size() / job.values.size();
      for (std::size_t c = 0; c < rank; ++c) {
        job.out[first * rank + c] = windows_[level].value(job.q0, c);
      }
      return;
    }
    const std::size_t mid = first + (past - first) / 2;
    windows_[level + 1] = windows_[level];
    if (job.counts != nullptr) {
      job.counts->window_rows += windows_[level].rows();
    }
    insert(job, level + 1, mid, past);
    visit(job, level + 1, first, mid);
    insert(job, level, first, mid);
    visit(job, level, mid, past);
  }

  /// Insert `job.values[first .. past)` into `windows_[level]`.
  ///
  /// Args:
  ///     job (const Sweep&): The sweep's arguments.
  ///     level (std::size_t): The depth of the window that receives them.
  ///     first (std::size_t): The first index inserted.
  ///     past (std::size_t): One past the last.
  void insert(const Sweep& job, std::size_t level, std::size_t first, std::size_t past) {
    for (std::size_t v = first; v < past; ++v) {
      const std::size_t blends = windows_[level].insert_above(job.values[v]);
      if (job.counts != nullptr) {
        job.counts->blends += blends;
      }
    }
  }

  std::vector<PieceWindow<T>> windows_;
};

/// Elevate the degree of a clamped B-spline by one, in `double`.
///
/// New control point `i` is the blossom of the elevated spline at the `p + 1` knots
/// `R = e[i + 1 .. i + p + 1]` of the elevated vector `e`, which for a polynomial piece is the
/// average of its degree-`p` blossom over the `p + 1` ways of leaving one of `R` out. With every
/// value of `R` the same, that blossom is an original control point, copied. Otherwise the piece
/// whose left end is the smallest value of `R` lies inside the support, and the blossom at `R`
/// minus one knot is a control point of that piece's window (`PieceWindow`) once the knots of `R`
/// the window lacks are inserted: the window then holds `R` as consecutive knots, every value
/// strictly inside `R` carrying one more copy than the original vector. Leaving out the first or
/// the last knot reads two neighbouring control points of one refinement; leaving out a value
/// strictly inside `R` takes its own refinement with that value's extra copy not inserted. Leaving
/// out copies of one value gives one blossom, weighted by the copies.
///
/// The refinements share their insertions: the window first receives what every refinement
/// inserts (the missing copy of the smallest value, the missing copies of the largest), then the
/// `D` values strictly inside `R`, each missing once, go through `SharedRefinements`, and the
/// window it leaves takes the last of them to become the refinement that leaves nothing out.
///
/// Cost: per control point, at most `2 + (p - 1) + I(D) + 1` insertions of at most `p` blends of
/// `O(rank)`, `D <= (p - 1) / 2` and `I(D) <= D ceil(log2 D)` (`SharedRefinements`), and `D`
/// window copies of `p + 1` rows (one reset from the net), so `O(p^2 log p * rank)`.
///
/// Args:
///     degree (int): The degree `p`.
///     knots (std::span<const T>): The clamped knot vector.
///     elevated (std::span<const T>): `grow_multiplicities(knots, 1)`.
///     ctrl (mdview<const double, 2>): The control points, `(n, rank)`.
///     counts (ElevationCounts*): Where to add the work done, or null to count nothing.
///
/// Returns:
///     std::vector<double>: The elevated control points, row-major `(elevated.size() - p - 2,
///     rank)`.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed): a non-decreasing, NaN-free,
///     clamped knot vector and a net matching it. The walk over the values of `R` advances by the
///     copies of each, which a NaN knot (refused, through `detail::equal_knots`) or an unsorted
///     vector can make zero.
template <StorageFloat T>
[[nodiscard]] std::vector<double> elevate_once(int degree, std::span<const T> knots,
                                               std::span<const T> elevated,
                                               mdview<const double, 2> ctrl,
                                               ElevationCounts* counts) {
  const auto p = static_cast<std::size_t>(degree);
  const std::size_t rank = ctrl.extent(1);
  const std::span<const double> net(ctrl.data_handle(), ctrl.size());
  const std::size_t n_new = elevated.size() - p - 2;
  std::vector<double> out(n_new * rank);
  if (counts != nullptr) {
    counts->rows += n_new;
  }
  // The values of `R` strictly between its smallest and its largest, and their copies in `R`.
  std::vector<T> inner;
  std::vector<double> inner_weight;
  // The blossom value leaving out each of `inner`, row by row.
  std::vector<double> inner_value;
  std::vector<double> acc(rank);
  // The windows, reused for every control point.
  SharedRefinements<T> refinements;
  const auto count = [](std::span<const T> s, T v) {
    const auto [first, past] = equal_knots<T>(s, v);
    return past - first;
  };
  const auto add_blends = [counts](std::size_t blends) {
    if (counts != nullptr) {
      counts->blends += blends;
    }
  };
  // The weights of a new control point sum to `p + 1`, so its weighted sum reaches `(p + 1) M`
  // before the division, past `DBL_MAX` for `M` above `DBL_MAX / (p + 1)`. Each value therefore
  // enters the sum multiplied by `scale = 2^-k`, `k` the least integer with `2^k >= p + 1`
  // (`std::bit_width(p)`), which keeps the sum within `M`, and the sum is divided by
  // `(p + 1) scale`. Multiplying by a power of two is exact for a normal result, and so is
  // forming `(p + 1) scale`: the count of roundings per coefficient is unchanged.
  const double scale = std::ldexp(1.0, -static_cast<std::int32_t>(std::bit_width(p)));
  const double divisor = static_cast<double>(p + 1) * scale;
  for (std::size_t i = 0; i < n_new; ++i) {
    const std::span<const T> run = elevated.subspan(i + 1, p + 1);
    const T lo = run.front();
    const T hi = run.back();
    const auto [lo_first, lo_past] = equal_knots<T>(knots, lo);
    if (lo == hi) {
      // The support's piece left of `lo` where it has one, else the piece right of it. Its blossom
      // at `p` copies of `lo` is the control point whose interior knots are those copies.
      const std::size_t src = elevated[i] < lo ? lo_first - 1 : lo_past - 1 - p;
      std::copy_n(net.begin() + static_cast<std::ptrdiff_t>(src * rank), rank,
                  out.begin() + static_cast<std::ptrdiff_t>(i * rank));
      continue;
    }
    // The piece `[knots[l], knots[l + 1]]`, `knots[l]` the last copy of `lo`.
    const std::size_t l = lo_past - 1;
    const std::span<const T> lower_half = knots.subspan(l + 1 - p, p);
    const std::span<const T> upper_half = knots.subspan(l + 1, p);
    const std::size_t lo_in_run = count(run, lo);
    const std::size_t lo_in_window = count(lower_half, lo);
    const std::size_t hi_in_run = count(run, hi);
    const std::size_t hi_in_window = count(upper_half, hi);
    // An inner value `v` has all `m + 1` copies of `e` in `R` and all `m` of `knots` in the upper
    // half, which holds the `p` knots above `lo` while `R` holds at most `p`, `m + 1` of them `v`:
    // it is missing once.
    inner.clear();
    inner_weight.clear();
    for (std::size_t j = lo_in_run; j + hi_in_run < run.size();) {
      const std::size_t copies = count(run.subspan(j), run[j]);
      inner.push_back(run[j]);
      inner_weight.push_back(static_cast<double>(copies));
      j += copies;
    }

    // A sweep can grow the windows, so the reference to the first is taken again after it.
    PieceWindow<T>* base = &refinements.root();
    base->reset(knots, net, rank, l, p);
    if (counts != nullptr) {
      ++counts->averaged_rows;
      counts->window_rows += p + 1;
    }
    // `R` holds at most `m + 1` copies of `lo`, `m` its multiplicity in `knots`, and at most `p`
    // (`hi` is above it), while the window's lower half, which ends at the last copy, holds
    // `min(m, p)`: the window lacks at most one copy.
    if (lo_in_run > lo_in_window) {
      add_blends(base->insert_left_end(lo));
    }
    // Each `x` inserted is a knot above `lo`, so at or above `w[p] = knots[l + 1]`, the least of
    // them, which no insertion moves. Before each insertion of a copy of `x` the window holds fewer
    // knots in `(lo, x]` than `R`, which holds at most `p` above `lo`, so `x` is below the window's
    // last knot, as `insert_above` requires; whatever the order of the insertions, since none is of
    // a knot `R` lacks.
    for (std::size_t k = hi_in_window; k < hi_in_run; ++k) {
      add_blends(base->insert_above(hi));
    }
    // `R` starts at window knot `p - lo_in_run`: leaving out its last knot reads that control
    // point, leaving out its first reads the next, and a blossom leaving out an inner value, of
    // which the window then holds one copy fewer above the piece, reads the same index as the
    // first.
    const std::size_t q0 = p - lo_in_run;
    if (!inner.empty()) {
      inner_value.resize(inner.size() * rank);
      refinements.sweep(std::span<const T>(inner), q0, std::span<double>(inner_value), counts);
      base = &refinements.root();
      add_blends(base->insert_above(inner.back()));
    }
    const auto lo_weight = static_cast<double>(lo_in_run);
    const auto hi_weight = static_cast<double>(hi_in_run);
    for (std::size_t c = 0; c < rank; ++c) {
      acc[c] =
          lo_weight * (scale * base->value(q0 + 1, c)) + hi_weight * (scale * base->value(q0, c));
    }
    for (std::size_t v = 0; v < inner.size(); ++v) {
      for (std::size_t c = 0; c < rank; ++c) {
        acc[c] += inner_weight[v] * (scale * inner_value[v * rank + c]);
      }
    }
    for (std::size_t c = 0; c < rank; ++c) {
      out[i * rank + c] = acc[c] / divisor;
    }
  }
  return out;
}

/// Degree elevate a B-spline curve by `increment`.
///
/// Elevation preserves smoothness: a breakpoint where the spline is `C^s` stays `C^s`, so its
/// multiplicity goes from `m` to `m + increment` (`grow_multiplicities`), `m = degree + 1` (a
/// `C^-1` breakpoint) included. The control points are computed one degree at a time
/// (`elevate_once`): each is an average, with integer weights, of blossom values of one polynomial
/// piece, every one of them formed from the piece's control points by Boehm knot insertions, whose
/// weights lie in `[0, 1]`. So the exact map from old to new control points is nonnegative with
/// unit row sums, and no step of its evaluation amplifies rounding.
///
/// Accuracy (derived). With `u = 2^-53` and `gamma_k = k u / (1 - k u)`, every coordinate of every
/// new control point is within `gamma_K M` of the exact elevation of the stored control points,
/// `M` the largest magnitude of that coordinate among them and `K = 6 p t + 3 t^2 - t` for degree
/// `p` and increment `t` (`6 p + 2` for `t = 1`). A `float` result `fl(w)` of a `double` value `w`
/// is rounded once more, within `2^-24 |w| + 2^-150` (the second term for a subnormal result), so
/// within `gamma_K M (1 + 2^-24) + 2^-24 M + 2^-150` of the exact elevation. The argument: a Boehm
/// combination of computed weights is within `gamma_5 max(|a|, |b|)` of the exact combination of
/// its inputs, and its exact weights are convex, so at most `p` insertions leave a blossom value
/// within `gamma_{5p} M` (the blossoms share insertions, `SharedRefinements`, but each is still
/// the result of one sequence of at most `p` of them, applied to exact copies); the weighted sum
/// and the division by `p + 1` add `p + 2` roundings per term; a later degree step passes earlier
/// errors through unamplified, so the steps' exponents add.
/// `design/degree_elevation_error_bound.md` carries the argument in full, and
/// `tests/test_degree_elevation_accuracy.py` holds the kernel to the bound against an exact
/// elevation.
///
/// Hypotheses: finite data, a finite span of knots, and no overflow, which holds wherever
/// `(1 + gamma_K) M` is finite (each step's weighted sum scales its values by `2^-k`, `k` the least
/// integer with `2^k >= p + t` at the last step, to stay within `M`); `M >= 2^(k - 1022)`, the
/// least `M` whose scaled values are normal (the tests hold the bound there at `t = 1`; that
/// products which still underflow stay within it is observed, not derived); and gradual underflow.
/// The last is a hypothesis on the floating-point environment, which nothing here checks: with
/// flush-to-zero or denormals-are-zero set, as a library built with fast-math can do at run time, a
/// product that would be subnormal becomes zero and the bound fails at small `M` without any error.
/// Measured under either mode, no excess appeared at `M >= 2^-964` in `double` and `M >= 2^-100`
/// in `float`; that floor is observed on a sample of cases, not derived.
///
/// Arithmetic: knots are compared in the storage type, by `==` on bits; knot differences, weights
/// and control points are `double` for both storage types, and the result is rounded to the storage
/// type once, at the end.
///
/// Cost: `O(p^2 log p * rank)` per new control point and degree step (`elevate_once`). The cheaper
/// Bézier route (decompose, elevate each segment, remove the knots again) is not used: knot
/// removal has weights outside `[0, 1]` and amplifies rounding without bound on graded or nearly
/// coincident knots (#163).
///
/// Args:
///     degree (int): Original degree.
///     ctrl (mdview<const T, 2>): Control points, extents `(n_pts, rank)`.
///     knots (std::span<const T>): Knot vector, **clamped**: a run of `degree + 1` bit-identical
///         knots at each end, so that every new control point has a piece of the domain under it,
///         and no knot repeated more than `degree + 1` times; `check_clamped_knots` is the check
///         that establishes both.
///     increment (int): How much to increase the degree, at least 1.
///     counts (ElevationCounts*): Where to add the work of every step, or null (the default) to
///         count nothing.
///
/// Returns:
///     KnotsAndCtrl<T>: The new knot vector and the new control points `(n_new, rank)`.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed): a non-decreasing, NaN-free,
///     clamped knot vector and a net matching it. For general use, call `elevate_degree_1d`.
template <StorageFloat T>
[[nodiscard]] KnotsAndCtrl<T> degree_elevate_kernel(int degree, mdview<const T, 2> ctrl,
                                                    std::span<const T> knots, int increment,
                                                    ElevationCounts* counts = nullptr) {
  const std::size_t n_pts = ctrl.extent(0);
  const std::size_t rank = ctrl.extent(1);
  std::vector<double> values(n_pts * rank);
  for (std::size_t i = 0; i < n_pts; ++i) {
    for (std::size_t c = 0; c < rank; ++c) {
      values[i * rank + c] = static_cast<double>(ctrl(i, c));
    }
  }
  std::vector<T> current(knots.begin(), knots.end());
  for (int step = 0; step < increment; ++step) {
    std::vector<T> next = grow_multiplicities<T>(std::span<const T>(current), 1);
    const std::size_t rows = current.size() - static_cast<std::size_t>(degree + step) - 1;
    values = elevate_once<T>(degree + step, std::span<const T>(current), std::span<const T>(next),
                             mdview<const double, 2>(values.data(), rows, rank), counts);
    current = std::move(next);
  }
  const std::size_t n_new = current.size() - static_cast<std::size_t>(degree + increment) - 1;
  NdArray<T> out_ctrl({n_new, rank}, for_overwrite);
  T* dst = out_ctrl.data();
  for (std::size_t k = 0; k < values.size(); ++k) {
    dst[k] = static_cast<T>(values[k]);
  }
  return KnotsAndCtrl<T>{std::move(current), std::move(out_ctrl)};
}

/// Count the Bézier segments a reduction sweep will produce, and the jumps among them.
///
/// Counted with the sweep's own advance rule, so the output arrays can be sized exactly (a bound
/// in terms of the number of knots alone is not an upper bound at high degree, where a short vector
/// still yields more segments than that bound allows, and the kernel would then write past the
/// end).
///
/// Args:
///     knots (std::span<const T>): The clamped knot vector.
///     degree (int): The degree.
///     m (std::ptrdiff_t): The last knot index.
///
/// Returns:
///     std::pair<std::size_t, std::size_t>: `(n_seg, n_jump)`, the segments and the interior
///     breakpoints of multiplicity `degree + 1`.
template <StorageFloat T>
[[nodiscard]] std::pair<std::size_t, std::size_t> count_reduction_segments(std::span<const T> knots,
                                                                           int degree,
                                                                           std::ptrdiff_t m) {
  std::size_t n_seg = 0;
  std::size_t n_jump = 0;
  std::ptrdiff_t scan = static_cast<std::ptrdiff_t>(degree) + 1;
  while (scan < m) {
    const std::ptrdiff_t run_start = scan;
    while (scan < m &&
           knots[static_cast<std::size_t>(scan)] == knots[static_cast<std::size_t>(scan) + 1]) {
      ++scan;
    }
    if (scan < m && scan - run_start + 1 > degree) {
      ++n_jump;
    }
    ++n_seg;
    ++scan;
  }
  return {n_seg, n_jump};
}

/// Degree reduce a B-spline curve by `decrement`.
///
/// Decomposes the B-spline into Bézier segments by iterating through knot spans (the same
/// alpha-blending as knot insertion), applies the reduction operator to each segment, and
/// stitches the results into a B-spline in Bézier form.
///
/// Because the operator interpolates the segment endpoints, the last control point of one reduced
/// segment and the first of the next are both the shared breakpoint value of the *original*
/// spline, bit for bit. The junction is therefore written once and the stitch is exactly C0; no
/// averaging of the two sides is involved, and neither segment is perturbed away from its own
/// optimum.
///
/// That argument needs a breakpoint the original spline is continuous at. Where it is not (an
/// interior knot of multiplicity `degree + 1`) the two segments have different endpoint values,
/// both are kept, and the breakpoint carries multiplicity `new_degree + 1` so that the reduced
/// spline jumps where the original does. Reduction preserves smoothness, exactly as elevation does:
/// `C^{degree - m} = C^{new_degree - (m - t)}`.
///
/// Arithmetic: the operator is `double`, the blend of a segment is formed in `double` and rounded
/// to the storage type on every store, and the operator is applied by
/// `bezier::detail::apply_operator`, which accumulates in `double` and rounds once.
///
/// Args:
///     degree (int): Original degree.
///     ctrl (mdview<const T, 2>): Control points, extents `(n_pts, rank)`.
///     knots (std::span<const T>): The clamped knot vector.
///     decrement (int): Degrees to reduce, `1 <= decrement <= degree`.
///     op (const NdArray<double>&): The operator, extents `(degree - decrement + 1, degree + 1)`.
///
/// Returns:
///     KnotsAndCtrl<T>: The knots and control points in Bézier form: every interior breakpoint has
///     multiplicity `new_degree`, or `new_degree + 1` where the input was discontinuous.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed): a clamped knot vector and a net
///     matching it. For general use, call `reduce_degree_1d`.
template <StorageFloat T>
[[nodiscard]] KnotsAndCtrl<T> degree_reduce_kernel(int degree, mdview<const T, 2> ctrl,
                                                   std::span<const T> knots, int decrement,
                                                   const NdArray<double>& op) {
  using Index = std::ptrdiff_t;
  const std::size_t n_pts = ctrl.extent(0);
  const std::size_t rank = ctrl.extent(1);
  const Index d = degree;
  const Index t = decrement;
  const Index new_deg = d - t;

  const auto n = static_cast<Index>(n_pts) - 1;
  const Index m = n + d + 1;  // the last knot index
  const auto sz = [](Index v) { return static_cast<std::size_t>(v); };

  std::vector<T> bpts(sz(d + 1) * rank, T{0});
  std::vector<T> nextbpts(sz(d + 1) * rank, T{0});
  std::vector<double> alfs(sz(d), 0.0);
  const auto row = [rank](std::vector<T>& v, Index r, std::size_t c) -> T& {
    return v[static_cast<std::size_t>(r) * rank + c];
  };

  const auto [n_seg, n_jump] = count_reduction_segments<T>(knots, degree, m);

  // Both outputs follow their own input's storage type, as in the elevation kernel.
  const std::size_t out_rows = n_seg * sz(new_deg) + 1 + n_jump;
  std::vector<T> oc(out_rows * rank, T{0});
  std::vector<T> ok(n_seg * sz(new_deg) + sz(new_deg) + 2 + n_jump, T{0});

  // Initialise: the first boundary knots and the first Bézier segment.
  T ua = knots[0];
  for (Index i = 0; i <= new_deg; ++i) {
    ok[sz(i)] = ua;
  }
  Index kind = new_deg + 1;

  for (Index i = 0; i <= d; ++i) {
    for (std::size_t ii = 0; ii < rank; ++ii) {
      row(bpts, i, ii) = ctrl(sz(i), ii);
    }
  }

  Index cind = 0;  // the output control point index
  Index a = d;
  Index b = d + 1;
  Index r = -1;

  while (b < m) {
    // Find the next distinct knot.
    const Index i = b;
    while (b < m && knots[sz(b)] == knots[sz(b + 1)]) {
      ++b;
    }
    const Index mul = b - i + 1;
    const T ub = knots[sz(b)];
    const Index oldr = r;
    r = d - mul;

    // Extract the Bézier control points for the current span.
    if (r > 0) {
      const T numer = static_cast<T>(ub - ua);
      for (Index q = d; q > mul; --q) {
        alfs[sz(q - mul - 1)] = static_cast<double>(numer / static_cast<T>(knots[sz(a + q)] - ua));
      }

      for (Index j = 1; j <= r; ++j) {
        const Index save = r - j;
        const Index s = mul + j;
        for (Index q = d; q >= s; --q) {
          for (std::size_t ii = 0; ii < rank; ++ii) {
            row(bpts, q, ii) =
                static_cast<T>(alfs[sz(q - s)] * static_cast<double>(row(bpts, q, ii)) +
                               (1.0 - alfs[sz(q - s)]) * static_cast<double>(row(bpts, q - 1, ii)));
          }
        }
        for (std::size_t ii = 0; ii < rank; ++ii) {
          row(nextbpts, save, ii) = row(bpts, d, ii);
        }
      }
    }

    // Reduce the current Bézier segment.
    const NdArray<T> reduced =
        bezier::detail::apply_operator<T>(op, mdview<const T, 2>(bpts.data(), sz(d + 1), rank));

    // The first segment contributes all of its control points; every later one skips its first,
    // which the previous segment already wrote with the identical value. `oldr < 0` says the
    // previous breakpoint had multiplicity `d + 1`, so there is no shared value to skip: the two
    // sides of a jump are different numbers and both belong in the output.
    const Index start = (cind == 0 || oldr < 0) ? 0 : 1;
    for (Index j = start; j <= new_deg; ++j) {
      for (std::size_t ii = 0; ii < rank; ++ii) {
        oc[sz(cind) * rank + ii] = reduced.data()[sz(j) * rank + ii];
      }
      ++cind;
    }

    // Write the previous interior breakpoint: multiplicity new_deg for a C0 junction, new_deg + 1
    // where the spline jumps.
    if (a != d) {
      const Index n_write = oldr < 0 ? new_deg + 1 : new_deg;
      for (Index k = 0; k < n_write; ++k) {
        ok[sz(kind)] = ua;
        ++kind;
      }
    }

    // Prepare for the next span. (`b < m` holds here: the closing knots are written below.)
    if (b < m) {
      for (Index j = 0; j < r; ++j) {
        for (std::size_t ii = 0; ii < rank; ++ii) {
          row(bpts, j, ii) = row(nextbpts, j, ii);
        }
      }
      // `r = -1` (a knot of multiplicity `d + 1`) starts the source's loop at index -1, which wraps
      // to the last row of `bpts` and is overwritten by the last pass of the loop: it starts at 0.
      for (Index j = (std::max)(r, Index{0}); j <= d; ++j) {
        for (std::size_t ii = 0; ii < rank; ++ii) {
          row(bpts, j, ii) = ctrl(sz(b - d + j), ii);
        }
      }
      a = b;
      ++b;
      ua = ub;
    } else {
      // Write the closing knots.
      for (Index k = 0; k <= new_deg; ++k) {
        ok[sz(kind + k)] = ub;
      }
    }
  }

  NdArray<T> out_ctrl({sz(cind), rank}, for_overwrite);
  std::copy(oc.begin(), oc.begin() + static_cast<std::ptrdiff_t>(sz(cind) * rank), out_ctrl.data());
  std::vector<T> out_knots(ok.begin(),
                           ok.begin() + static_cast<std::ptrdiff_t>(sz(kind + new_deg + 1)));
  return KnotsAndCtrl<T>{std::move(out_knots), std::move(out_ctrl)};
}

/// The clause of a refusal naming the degree limit of B-spline elevation,
/// `elevation_max_degree`.
///
/// Returns:
///     std::string: The largest degree B-spline elevation accepts, with its value.
[[nodiscard]] inline std::string elevation_degree_limit_clause() {
  return "the largest degree that B-spline elevation accepts, " +
         std::to_string(elevation_max_degree) +
         ", the largest at which its rounding bound holds from any starting degree";
}

/// Refuse an elevated degree above the limit of B-spline elevation.
///
/// Args:
///     elevated (long long): The degree the operation elevates to.
///     what (std::string_view): Description of the requested operation, for the message.
///
/// Raises:
///     value_error: `elevated > elevation_max_degree`.
inline void check_elevation_degree_limit(long long elevated, std::string_view what) {
  if (elevated > elevation_max_degree) {
    throw value_error(std::string(what) + " exceeds " + elevation_degree_limit_clause() + ".");
  }
}

}  // namespace detail

/// Degree elevate a 1D B-spline by `increment`.
///
/// Accuracy (derived; `detail::degree_elevate_kernel` gives the argument): each coordinate of each
/// new control point is within `gamma_K M` of the exact elevation, `M` the largest magnitude of
/// that coordinate among the control points, `gamma_K = K u / (1 - K u)`, `u = 2^-53`,
/// `K = 6 p t + 3 t^2 - t` for degree `p` and increment `t`; a `float` result adds
/// `2^-24 (1 + gamma_K) M + 2^-150`, the second term for a subnormal result. The bound holds with
/// or without `fma` contraction, which only removes roundings. Its hypotheses: finite data;
/// `(1 + gamma_K) M` finite; `M >= 2^(k - 1022)`, `k` the least integer with `2^k >= p + t`; and
/// gradual underflow, an assumption on the floating-point environment that nothing checks: under
/// flush-to-zero or denormals-are-zero the bound fails at small `M` without any error.
///
/// Special values: a NaN or infinite control point can make non-finite only the new control points
/// whose closed support meets its own, and the others are computed without it; a coordinate that is
/// `-0.0` at every control point stays `-0.0`. NaN and infinite knots are refused, and so are
/// knots whose span overflows `double`.
///
/// Args:
///     degree (int): Original degree, `>= 0`.
///     ctrl (mdview<const T, 2>): Control points, extents `(n + 1, rank)`.
///     knots (std::span<const T>): A clamped knot vector, `n + degree + 2` entries.
///     increment (int): How much to increase the degree, `>= 1`.
///
/// Returns:
///     KnotsAndCtrl<T>: The elevated knot vector (every multiplicity grown by `increment`) and the
///     control points.
///
/// Raises:
///     value_error: The degree or the net does not match the knots; `increment < 1`;
///         `degree + increment` exceeds `elevation_max_degree`; the knots are not non-decreasing
///         (a NaN knot included); their span is not finite (an infinite knot included); the knot
///         vector is not clamped; or it repeats a knot more than `degree + 1` times.
template <StorageFloat T>
[[nodiscard]] KnotsAndCtrl<T> elevate_degree_1d(int degree, mdview<const T, 2> ctrl,
                                                std::span<const T> knots, int increment) {
  detail::check_net_matches("degree elevation", ctrl.extent(0), knots.size(), degree);
  if (increment < 1) {
    throw value_error("degree increment must be at least 1, got " + std::to_string(increment));
  }
  const long long elevated = static_cast<long long>(degree) + increment;
  detail::check_elevation_degree_limit(elevated,
                                       "Degree elevation to degree " + std::to_string(elevated));
  // The kernel locates pieces by binary search; a space's knots are sorted, raw ones need not be.
  for (std::size_t i = 1; i < knots.size(); ++i) {
    if (!(knots[i] >= knots[i - 1])) {
      throw value_error("knots must be non-decreasing");
    }
  }
  // Every knot difference the kernel forms is at most the span, so a finite span keeps its weights
  // finite; an infinite knot, or finite knots too far apart, would make a weight `inf / inf`. A
  // space never holds such knots: its constructor refuses them.
  const double span = static_cast<double>(knots.back()) - static_cast<double>(knots.front());
  if (!std::isfinite(span)) {
    throw value_error("knots must span a finite length, got knots from " +
                      py_repr_of<T>(knots.front()) + " to " + py_repr_of<T>(knots.back()));
  }
  check_clamped_knots<T>(knots, degree, "Degree elevation");
  return detail::degree_elevate_kernel<T>(degree, ctrl, knots, increment);
}

/// Degree reduce a 1D B-spline by `decrement`, to Bézier form.
///
/// Args:
///     degree (int): Original degree, `>= 1`.
///     ctrl (mdview<const T, 2>): Control points, extents `(n + 1, rank)`.
///     knots (std::span<const T>): A clamped knot vector, `n + degree + 2` entries.
///     decrement (int): Degrees to reduce, `1 <= decrement <= degree`.
///
/// Returns:
///     KnotsAndCtrl<T>: The knots and control points in Bézier form (see
///     `detail::degree_reduce_kernel`).
///
/// Raises:
///     value_error: The degree pair is out of range, the net does not match the knots, the knot
///         vector is not clamped, or it repeats a knot more than `degree + 1` times.
template <StorageFloat T>
[[nodiscard]] KnotsAndCtrl<T> reduce_degree_1d(int degree, mdview<const T, 2> ctrl,
                                               std::span<const T> knots, int decrement) {
  detail::check_net_matches("degree reduction", ctrl.extent(0), knots.size(), degree);
  check_clamped_knots<T>(knots, degree, "Degree reduction", false);
  const auto op =
      bezier::cached_reduction_operator(bezier::ReductionKind::interpolating, degree, decrement);
  return detail::degree_reduce_kernel<T>(degree, ctrl, knots, decrement, *op);
}

/// Remove the excess knots of a Bézier-form B-spline after degree reduction.
///
/// After degree reduction the output is in Bézier form: every interior breakpoint has multiplicity
/// `new_degree`, or `new_degree + 1` where the original spline was discontinuous. This removes
/// excess copies of each interior knot so that the final multiplicity is `max(1, m_i - t)`, with
/// `m_i` the original multiplicity and `t` the degree decrement, which restores the original
/// continuity `C^{p - m_i} = C^{(p - t) - (m_i - t)}`.
///
/// A discontinuous breakpoint (`m_i = p + 1`) therefore keeps multiplicity `new_degree + 1` and
/// nothing is removed there. Clamping the target at `new_degree` instead would ask for a C0 space
/// where the function jumps, and the reduction would silently stop being exact on curves that
/// reduce exactly.
///
/// The removal is **forced**: the deviation budget is infinity, which does not loosen the kernel's
/// acceptance test (`dist <= tol`) but removes it. That is deliberate: this removal is structural,
/// restoring the continuity the original spline had, so the requested count is what must hold and
/// the deviation is not a criterion. `Bspline.reduce_degree` documents that this forced removal,
/// not the per-segment reduction, is what sets the final error.
///
/// The removals run in increasing knot order on one `detail::KnotRemovalSweep`, each reading and
/// writing only the knots and rows near its knot, so the whole costs time linear in the knots at
/// fixed degree.
///
/// Args:
///     knots (std::vector<T>): Knot vector of the Bézier-form reduced B-spline.
///     new_degree (int): Degree after reduction.
///     ctrl (NdArray<T>): Control points, extents `(n_pts, rank)`.
///     orig_unique (std::span<const T>): Unique interior knot values of the *original* B-spline
///         (before reduction).
///     orig_mults (std::span<const std::int64_t>): The corresponding multiplicities.
///     degree_decrement (int): How many degrees were reduced.
///     tol_space (double): Tolerance for the knot comparisons.
///
/// Returns:
///     KnotsAndCtrl<T>: The coarsened knots and control points.
template <StorageFloat T>
[[nodiscard]] KnotsAndCtrl<T> coarsen_knots_after_reduction(
    std::vector<T> knots, int new_degree, NdArray<T> ctrl, std::span<const T> orig_unique,
    std::span<const std::int64_t> orig_mults, int degree_decrement, double tol_space) {
  const long long orig_degree = static_cast<long long>(new_degree) + degree_decrement;
  detail::KnotRemovalSweep<T> sweep(std::move(knots), ctrl.template view<2>(), new_degree);
  for (std::size_t idx = 0; idx < orig_unique.size(); ++idx) {
    const auto knot_val = static_cast<double>(orig_unique[idx]);
    const long long m_orig = orig_mults[idx];
    const long long target_mult = (std::max)(1LL, m_orig - degree_decrement);
    // The multiplicity in the Bézier form: new_degree, or new_degree + 1 at a knot the original
    // spline was discontinuous at.
    const long long bezier_mult = m_orig > orig_degree ? new_degree + 1LL : new_degree;
    const long long num_to_remove = bezier_mult - target_mult;
    if (num_to_remove <= 0) {
      continue;
    }
    static_cast<void>(sweep.remove(knot_val, num_to_remove, tol_space,
                                   std::numeric_limits<double>::infinity(), RemovalBudget::fixed));
  }
  RemovalResult<T> removed = std::move(sweep).take();
  return KnotsAndCtrl<T>{std::move(removed.knots), std::move(removed.ctrl)};
}

namespace detail {

/// Whether the sum of two non-negative integers exceeds the largest `long long`.
[[nodiscard]] inline bool sum_overflows(long long a, long long b) noexcept {
  constexpr long long top = (std::numeric_limits<long long>::max)();
  return b > top - a;
}

}  // namespace detail

/// Elevate the degree of a B-spline.
///
/// Accuracy (derived, `elevate_degree_1d`, which states the hypotheses and the special-value
/// policy): along a direction of degree `p` elevated by `t`, each coordinate of each new control
/// point is within `gamma_K M` of the exact elevation of the stored control points, `M` the largest
/// magnitude of that coordinate among them, `gamma_K = K u / (1 - K u)`, `u = 2^-53`,
/// `K = 6 p t + 3 t^2 - t` (about `(3 p + 1)` binary64 machine epsilons, `2^-52`, of `M` for
/// `t = 1`); a `float` result adds `2^-24 (1 + gamma_K) M + 2^-150`, the second term for a
/// subnormal result. The bound assumes gradual underflow, flush-to-zero and denormals-are-zero both
/// clear, a hypothesis on the floating-point environment that nothing checks. Elevating several
/// directions composes those bounds, each step's exact map being nonnegative with unit row sums; a
/// `float` result pays its rounding once per direction elevated. A rational B-spline stores
/// homogeneous control points, which the bound is on. A periodic direction is elevated through its
/// open form, whose conversions back and forth are not covered by this bound.
///
/// Args:
///     b (const Bspline<T>&): The B-spline.
///     increments (std::span<const long long>): The degrees to add per direction, `dim` values, at
///         least one positive.
///
/// Returns:
///     Bspline<T>: The B-spline of the same mapping at the elevated degrees.
///
/// Raises:
///     value_error: The number of increments does not match the dimension; one is negative; none
///         is positive; an elevated degree exceeds `elevation_max_degree` (also when
///         `degree + increment` overflows `long long`, which the message states as a bound and not
///         as a degree); a direction to be elevated repeats a knot more than `degree + 1` times (a
///         space of degree 0 can); one is not periodic and its knot vector is not clamped; one is
///         periodic and `to_open_1d` refuses it (a seam with more than `degree + 1` copies, which
///         only a space of degree 0 holds, or a knot distinct from the seam within `tol` of it);
///         one is periodic of degree 0, whose elevated form repeats the seam `increment + 1` times,
///         above the new degree, a discontinuous seam that `to_periodic_1d` refuses
///         (`check_boundary_multiplicity`; elevate the open form instead); one is periodic and
///         its space holds distinct knots within the tolerance of each other, as only an unsnapped
///         one does, and the elevated form cannot hold them: grouped as one knot they repeat too
///         often or span more than the tolerance, or closing the net again leaves a residual above
///         the round-off budget ("Residual ... exceeds tolerance ..."); one is periodic and a ghost
///         knot of the closed knot vector, rounded, falls within the tolerance of a domain end ("a
///         ghost knot of the periodic knot vector ..."); one is periodic, its stored knots periodic
///         only to rounding, and the product of knots and control points so small that
///         `periodic_knot_allowance` underflows ("Function values do not match ...").
template <StorageFloat T>
[[nodiscard]] Bspline<T> elevate_degree(const Bspline<T>& b,
                                        std::span<const long long> increments) {
  if (increments.size() != b.dim()) {
    throw value_error("Number of degree increments (" + std::to_string(increments.size()) +
                      ") must match dimension (" + std::to_string(b.dim()) + ").");
  }
  bool any = false;
  for (const long long inc : increments) {
    if (inc < 0) {
      throw value_error("Degree increments must be non-negative.");
    }
    any = any || inc > 0;
  }
  if (!any) {
    throw value_error("At least one degree increment must be positive.");
  }

  const BsplineSpace<T> whole = b.space();
  const std::vector<BsplineSpace1D<T>>& spaces = whole.spaces();
  for (std::size_t d = 0; d < spaces.size(); ++d) {
    if (increments[d] > 0) {
      if (detail::sum_overflows(spaces[d].degree(), increments[d])) {
        // The elevated degree does not fit a `long long`, so no number can be printed for it: the
        // message gives the bound it exceeds, and does not state a degree it is not.
        throw value_error("Degree elevation to a degree above " +
                          std::to_string((std::numeric_limits<long long>::max)()) +
                          " in direction " + std::to_string(d) + " is far beyond " +
                          detail::elevation_degree_limit_clause() + ".");
      }
      const long long elevated = spaces[d].degree() + increments[d];
      detail::check_elevation_degree_limit(elevated, "Degree elevation to degree " +
                                                         std::to_string(elevated) +
                                                         " in direction " + std::to_string(d));
    }
  }

  return detail::map_directions<T>(
      b, [&](std::size_t d) { return increments[d] > 0; },
      [&](std::size_t d, const BsplineSpace1D<T>& space,
          mdview<const T, 2> flat) -> std::pair<BsplineSpace1D<T>, NdArray<T>> {
        const int p = space.degree();
        const int inc = static_cast<int>(increments[d]);
        const std::string what = "Degree elevation in direction " + std::to_string(d);
        if (space.periodic()) {
          // Round-trip through open form to preserve periodicity.
          const double tol = space.tolerance();
          const long long m_bdy = space.unique_knots_and_multiplicity(true).second[0];
          KnotsAndCtrl<T> open = to_open_1d<T>(space.knots(), p, flat, true, tol);
          // `to_open_1d` writes both end runs itself, so this states the kernel's precondition on
          // the vector that actually reaches it rather than trusting the conversion. Its end runs
          // cannot fail it, but an interior knot repeated more than `degree + 1` times, which a
          // periodic space of degree 0 holds, is refused here.
          check_clamped_knots<T>(open.knots, p, what);
          KnotsAndCtrl<T> elevated =
              detail::degree_elevate_kernel<T>(p, open.ctrl.template view<2>(), open.knots, inc);
          // Convert back to periodic. Degree elevation increases every knot multiplicity by
          // `inc`, so `m_bdy_new = m_bdy + inc`.
          // The stored knots are periodic to rounding, so the open form's seam is open by as much
          // (`periodic_knot_allowance`).
          const double allowance = periodic_knot_allowance<T>(
              space, std::span<const T>(flat.data_handle(), flat.extent(0) * flat.extent(1)));
          KnotsAndCtrl<T> per =
              to_periodic_1d<T>(elevated.knots, p + inc, elevated.ctrl.template view<2>(),
                                m_bdy + inc, tol, std::nullopt, allowance);
          // At the tolerance its knots were classed at (`periodic_result_space`).
          return {detail::periodic_result_space<T>(std::span<const T>(per.knots), p + inc, tol),
                  std::move(per.ctrl)};
        }
        check_clamped_knots<T>(space.knots(), p, what);
        KnotsAndCtrl<T> elevated = detail::degree_elevate_kernel<T>(p, flat, space.knots(), inc);
        // At the input's tolerance: the elevated knots are its knots, each repeated `inc` times
        // more, and the tolerance they give can be larger and merge two of its classes.
        return {BsplineSpace1D<T>::from_state(std::span<const T>(elevated.knots), p + inc, false,
                                              space.tolerance()),
                std::move(elevated.ctrl)};
      });
}

namespace detail {

/// Refuse the reduction of a periodic direction whose reduced space would have too few functions.
///
/// The reduced periodic space keeps `max(1, m - dec)` copies of the seam and of each interior
/// breakpoint of multiplicity `m` (`coarsen_knots_after_reduction`, and the seam in
/// `reduce_degree`), and a periodic space has as many basis functions as the knots of one period,
/// the seam counted once (`num_basis` of the vector `to_periodic_1d` builds, its seam copies
/// numbering `m_bdy`). A space needs at least `degree + 1` of them (the construction check of
/// `BsplineSpace1D`), so a shortfall is refused here, naming the reduction and the count, before
/// anything is reduced. The count is at least the seam's one copy, so a reduction to degree 0 never
/// meets this and keeps its own refusal (`check_boundary_multiplicity`).
///
/// Args:
///     new_degree (int): The degree after reduction.
///     dec (int): The decrement, `> 0`.
///     m_bdy (std::int64_t): The seam multiplicity of the original.
///     interior_mults (std::span<const std::int64_t>): The multiplicities of its interior
///         breakpoints, those in the domain between the seam's two ends.
///     direction (std::size_t): The direction, for the message.
///
/// Raises:
///     value_error: The reduced space would have fewer than `new_degree + 1` basis functions.
inline void check_periodic_reduction_size(int new_degree, int dec, std::int64_t m_bdy,
                                          std::span<const std::int64_t> interior_mults,
                                          std::size_t direction) {
  std::int64_t count = (std::max)(std::int64_t{1}, m_bdy - dec);
  for (const std::int64_t m : interior_mults) {
    count += (std::max)(std::int64_t{1}, m - dec);
  }
  if (count > new_degree) {
    return;
  }
  throw value_error("Cannot reduce the degree of a periodic B-spline in direction " +
                    std::to_string(direction) + " by " + std::to_string(dec) +
                    ": the reduced space, of degree " + std::to_string(new_degree) +
                    ", would have " + std::to_string(count) + " basis functions, fewer than the " +
                    std::to_string(new_degree + 1) +
                    " (degree + 1) a periodic space needs. Reduce the open form instead: "
                    "to_open_bspline, then reduce_degree.");
}

}  // namespace detail

/// Reduce the degree of a B-spline.
///
/// Decomposes to Bézier segments, reduces each segment, and coarsens the knot vector to restore the
/// original continuity structure. Unlike `elevate_degree`, this operation is **not exact** in
/// general: the result is an approximation of the original mapping.
///
/// Each Bézier segment is reduced on its own, to the closest lower-degree polynomial in `L^2` among
/// those reproducing the segment's endpoint values. Adjacent segments therefore agree at every
/// breakpoint bit for bit and the stitch is exactly C0, with neither side moved off its own
/// optimum. Knots are then removed to restore the original continuity structure, and that step,
/// not the reduction, is what sets the final error on an open direction: it is a forced removal
/// with no deviation bound, so the exact per-segment figure `degree_reduction_error` reports does
/// not carry over to the assembled spline.
///
/// A **periodic** direction has a second such step. The reduction runs on the open form and the
/// periodic seam is then closed by a least-squares projection, also with no deviation bound,
/// because the reduced spline no longer lies in the periodic subspace exactly: for a smooth
/// periodic spline that projection is percent-level, not round-off. So on a periodic direction
/// neither of the two unbounded steps dominates by construction, and the error has to be measured
/// rather than attributed.
///
/// Args:
///     b (const Bspline<T>&): The B-spline.
///     decrements (std::span<const long long>): The degrees to remove per direction, `dim` values,
///         each in `[0, degree]`, at least one positive.
///
/// Returns:
///     Bspline<T>: The reduced B-spline.
///
/// Raises:
///     value_error: Invalid decrements (the number does not match the dimension; one is negative;
///         none is positive; one exceeds the degree); one is not periodic and its knot vector is
///         not clamped; one is periodic and `to_open_1d` refuses it (a knot distinct from the seam
///         within `tol` of it); one is periodic and the reduction reaches degree 0, where a
///         periodic knot vector has no ghost knots (`to_periodic_1d` refuses it by
///         `check_boundary_multiplicity`; reduce the open form instead); one is periodic and its
///         reduced space would have fewer than `degree + 1` basis functions
///         (`detail::check_periodic_reduction_size`); one is periodic and its space holds distinct
///         knots within the tolerance of each other, as only an unsnapped one does, which grouped
///         as one knot repeat too often for the reduced degree; one is periodic and a ghost knot of
///         the closed knot vector, rounded, falls within the tolerance of a domain end ("a ghost
///         knot of the periodic knot vector ..."); one is periodic, its stored knots periodic only
///         to rounding, and the product of knots and control points so small that
///         `periodic_knot_allowance` underflows ("Function values do not match ..."); or a
///         rational result has a control weight that is not strictly positive.
template <StorageFloat T>
[[nodiscard]] Bspline<T> reduce_degree(const Bspline<T>& b, std::span<const long long> decrements) {
  if (decrements.size() != b.dim()) {
    throw value_error("Number of degree decrements (" + std::to_string(decrements.size()) +
                      ") must match dimension (" + std::to_string(b.dim()) + ").");
  }
  bool any = false;
  for (const long long dec : decrements) {
    if (dec < 0) {
      throw value_error("Degree decrements must be non-negative.");
    }
    any = any || dec > 0;
  }
  if (!any) {
    throw value_error("At least one degree decrement must be positive.");
  }
  const BsplineSpace<T> whole = b.space();
  const std::vector<BsplineSpace1D<T>>& spaces = whole.spaces();
  for (std::size_t d = 0; d < spaces.size(); ++d) {
    if (decrements[d] > spaces[d].degree()) {
      throw value_error("Degree decrement (" + std::to_string(decrements[d]) + ") in direction " +
                        std::to_string(d) + " exceeds current degree (" +
                        std::to_string(spaces[d].degree()) + ").");
    }
  }

  Bspline<T> result = detail::map_directions<T>(
      b, [&](std::size_t d) { return decrements[d] > 0; },
      [&](std::size_t d, const BsplineSpace1D<T>& space,
          mdview<const T, 2> flat) -> std::pair<BsplineSpace1D<T>, NdArray<T>> {
        const int p = space.degree();
        const int dec = static_cast<int>(decrements[d]);
        const double tol = space.tolerance();

        // Record the original interior knot multiplicities before the reduction. The boundary
        // knots (the first and last unique in-domain knots) are excluded from the coarsening: they
        // are clamped and stay at full multiplicity.
        const auto [orig_unique, orig_mults] = space.unique_knots_and_multiplicity(true);
        std::span<const T> interior_knots;
        std::span<const std::int64_t> interior_mults;
        if (orig_unique.size() > 2) {
          interior_knots = orig_unique.subspan(1, orig_unique.size() - 2);
          interior_mults = orig_mults.subspan(1, orig_mults.size() - 2);
        }
        const auto op =
            bezier::cached_reduction_operator(bezier::ReductionKind::interpolating, p, dec);
        const int new_degree = p - dec;

        if (space.periodic()) {
          const std::int64_t m_bdy = orig_mults[0];
          detail::check_periodic_reduction_size(new_degree, dec, m_bdy, interior_mults, d);
          KnotsAndCtrl<T> open = to_open_1d<T>(space.knots(), p, flat, true, tol);
          // Neither clause can fail here: `to_open_1d` writes both end runs, and the interior runs
          // are the space's, which the construction check bounds (see the open path below). The
          // call stays to check the conversion's output, as elevation does, not to trust it.
          check_clamped_knots<T>(open.knots, p,
                                 "Degree reduction in direction " + std::to_string(d), false);
          KnotsAndCtrl<T> red = detail::degree_reduce_kernel<T>(p, open.ctrl.template view<2>(),
                                                                open.knots, dec, *op);
          if (!interior_knots.empty()) {
            red = coarsen_knots_after_reduction<T>(std::move(red.knots), new_degree,
                                                   std::move(red.ctrl), interior_knots,
                                                   interior_mults, dec, tol);
          }
          // The same floor as the interior breakpoints in `coarsen_knots_after_reduction`: a
          // breakpoint that has to be present cannot drop below multiplicity 1, and the smoothness
          // the subtraction asks for there (C^{new_degree} or better) is already implied by
          // multiplicity 1. Without it the seam of a maximally smooth periodic spline
          // (`m_bdy = 1`) asks for multiplicity 0 and the reduction fails on a knot vector it
          // never had to build.
          const long long m_bdy_new = (std::max)(1LL, static_cast<long long>(m_bdy) - dec);
          // Infinity removes the closure's least-squares admissibility test rather than loosening
          // it, for the same reason `coarsen_knots_after_reduction` removes the removal kernel's:
          // restoring the seam the original spline had is structural, so the periodic form is what
          // must come out, and its distance from the reduced open form is not a criterion. That
          // distance *is* the reduction's own error. Grading it against a round-off floor asked an
          // approximation to be exact and refused every legitimate reduction of a smooth periodic
          // spline.
          //
          // It does NOT remove the C0 seam test, which keeps its own floor. An approximate
          // reduction does not move the two end control points: the reduction operator's first and
          // last rows are exact unit vectors and `coarsen_knots_after_reduction` touches interior
          // breakpoints only, so the boundary points arrive bit for bit unchanged, and the seam
          // test goes on catching what it was there for. The floor gains the allowance for stored
          // knots that are periodic only to rounding (`periodic_knot_allowance`): the end control
          // points are those of the input's open form, which differ by as much.
          const double allowance = periodic_knot_allowance<T>(
              space, std::span<const T>(flat.data_handle(), flat.extent(0) * flat.extent(1)));
          KnotsAndCtrl<T> per =
              to_periodic_1d<T>(red.knots, new_degree, red.ctrl.template view<2>(), m_bdy_new, tol,
                                std::numeric_limits<double>::infinity(), allowance);
          // At the tolerance its knots were classed at (`periodic_result_space`).
          return {detail::periodic_result_space<T>(std::span<const T>(per.knots), new_degree, tol),
                  std::move(per.ctrl)};
        }

        // A reduction has `degree >= 1` (its decrement is positive and at most the degree). At
        // positive degree the space refuses a class of more than `degree + 1` knots at
        // construction (`check_no_class_exceeds_degree_plus_one`), and a run of equal knots lies
        // in one class, so only the clamped-ends clause can fail here. The run clause is the
        // kernel's precondition, which the raw entry point (`reduce_degree_1d`) reaches.
        check_clamped_knots<T>(space.knots(), p,
                               "Degree reduction in direction " + std::to_string(d), false);
        KnotsAndCtrl<T> red = detail::degree_reduce_kernel<T>(p, flat, space.knots(), dec, *op);
        if (!interior_knots.empty()) {
          red = coarsen_knots_after_reduction<T>(std::move(red.knots), new_degree,
                                                 std::move(red.ctrl), interior_knots,
                                                 interior_mults, dec, tol);
        }
        // At the input's tolerance, at which the reduced knots were coarsened: the one they give
        // can be larger and merge two of its classes.
        return {
            BsplineSpace1D<T>::from_state(std::span<const T>(red.knots), new_degree, false, tol),
            std::move(red.ctrl)};
      });

  if (b.rational()) {
    bezier::detail::refuse_inverted_weight<T>(
        result.control_points(), result.cp_size(),
        "Bspline has no minimize_degree; convert to Bezier form with to_bezier or to_beziers and "
        "use Bezier.minimize_degree on the segments, which reduces only as far as it can without "
        "changing the sign of the weight function.");
  }
  return result;
}

}  // namespace pantr::bspline
