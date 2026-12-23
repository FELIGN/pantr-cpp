/// @file quasi_interpolate.hpp
/// @brief The quasi-interpolant onto a THB space (Speleers and Manni), staged as points then
/// coefficients.
///
/// Each active function `(l, beta)` gets the coefficient of a per-level tensor-product
/// Lee-Lyche-Moerken functional, with no coupling between levels:
/// `c[d] = lambda^l_beta(f)`, the truncation already living in the basis. The functional samples
/// `f` on a box of level-`l` leaf cells inside the function's support: one cell, at
/// `prod(degree + 1)` points, where the rounding allows it, and a wider box where it does not. On
/// such cells the active functions finer than `l` vanish and truncation zeroes every coarser one's
/// component on `B^l_beta`, so any THB spline `s` is there a level-`l` spline with coefficient
/// `c_beta` on `B^l_beta`, and `lambda^l_beta(s) = c_beta`: the operator reproduces the truncated
/// space. The level-`l` coefficients of `s` there are convex combinations of its own, so the
/// rounding bound of `bspline/detail/llm_functional.hpp` holds with the largest of those, and a
/// space it puts past `bspline::detail::llm_accuracy` is refused. For the plain hierarchical basis
/// the operator is a local approximant and not a projector.
#pragma once

#include "pantr/bspline/detail/llm_functional.hpp"
#include "pantr/bspline/quasi_interpolate.hpp"
#include "pantr/bspline/space.hpp"
#include "pantr/bspline/space_1d.hpp"
#include "pantr/config.hpp"
#include "pantr/core/errors.hpp"
#include "pantr/core/mdspan.hpp"
#include "pantr/core/ndarray.hpp"
#include "pantr/core/scalar.hpp"
#include "pantr/parallel/parallel_for.hpp"
#include "pantr/parallel/work_model.hpp"
#include "pantr/thb/space.hpp"
#include "pantr/thb/types.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace pantr::thb {

namespace detail {

/// Contract one function's block of values with its per-direction weights, the first direction
/// first, summing over each direction's samples in increasing order.
///
/// A `noexcept` function of its own so that GCC vectorises it, as `contract_cell`.
///
/// Args:
///     values (const double*): Row-major `(prod(orders), rank)` samples of the function.
///     weights (const double*): The per-direction weight rows, direction after direction,
///         `sum(orders)` entries.
///     orders (const std::size_t*): `dim` samples per direction.
///     dim (std::size_t): Number of directions.
///     rank (std::size_t): Components.
///     cur (double*): Scratch of `prod(orders) * rank` entries.
///     next (double*): Scratch of `prod(orders) * rank` entries.
///     out (double*): `rank` entries, written in full.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed).
inline void contract_block(const double* values, const double* weights, const std::size_t* orders,
                           std::size_t dim, std::size_t rank, double* cur, double* next,
                           double* out) noexcept {
  std::size_t rest = rank;
  for (std::size_t k = 0; k < dim; ++k) {
    rest *= orders[k];
  }
  std::copy(values, values + rest, cur);
  const double* w = weights;
  for (std::size_t k = 0; k < dim; ++k) {
    const std::size_t order = orders[k];
    rest /= order;
    for (std::size_t r = 0; r < rest; ++r) {
      double acc = 0.0;
      for (std::size_t j = 0; j < order; ++j) {
        acc += w[j] * cur[j * rest + r];
      }
      next[r] = acc;
    }
    std::swap(cur, next);
    w += order;
  }
  std::copy(cur, cur + rank, out);
}

}  // namespace detail

/// The staged THB quasi-interpolant: the points to sample, then the coefficients from the samples.
/// Immutable.
///
/// The leaf cell of a function is the candidate nearest to its Greville target, where the
/// candidates are the cells of the function's own level on whose functions it is listed, and the
/// target is the Greville abscissa, at the function's level, of the first candidate's multi-index
/// (the first candidate in increasing cell id). The distance is the square root of the sum of
/// squares in direction order, compared with a strict `<` over the candidates in increasing cell
/// id, so of candidates at equal computed distance the smallest cell id is taken. The rule is
/// deterministic and does not depend on the thread count or the build's contraction. Candidates
/// that are mirror images tie exactly only where the arithmetic is exact (dyadic geometry); at a
/// near-tie within rounding the rule may pick a different leaf than the Python implementation,
/// which takes `np.linalg.norm`, whose rounding depends on the BLAS. Both leaves give a valid
/// quasi-interpolant, and THB splines are reproduced either way.
///
/// Per direction, the functional samples that leaf cell alone wherever its rounding is within
/// `bspline::detail::llm_limits`; otherwise the box grows from the cell over level-`l` leaf cells
/// of the support (`grown_box`), in the directions that need it. A function whose bound still
/// exceeds the accuracy takes, in every direction, the functional of smallest norm found, by which
/// one direction can make up for another.
///
/// The object holds the functionals of every function of the space, in global dof order, or of the
/// functions given to `of_window`, in their order; `dof` in its accessors is a position in that
/// list.
///
/// The points are listed function by function, each function's `block()` points as the tensor grid
/// of its per-direction points, in C order (the last direction fastest). A direction gives every
/// function as many points as the function that needs most; one that needs fewer lists its last
/// point again, with weight 0.
///
/// Attributes:
///     space_ (THBSplineSpace<T>): The target space, whole for `of_window` too.
///     orders_ (std::vector<std::size_t>): Samples per direction, `degree + 1` where every
///         function samples one cell.
///     bound_ (double): The rounding bound of the functionals, the largest over the functions.
///     leaf_ (std::vector<std::int64_t>): Per function, the leaf cell its box grows from.
///     points_ (std::vector<double>): Per function, the per-direction points, direction after
///         direction (`sum(orders_)` entries each).
///     weights_ (std::vector<double>): The matching weight rows.
template <StorageFloat T>
class THBQuasiInterpolation {
 public:
  /// Choose each function's leaf cell and build its per-direction points and weights.
  ///
  /// Args:
  ///     space (THBSplineSpace<T>): The target space.
  ///
  /// Raises:
  ///     state_error: An active function has no leaf cell at its level (a tiling
  ///         `HierarchicalGrid::from_blocks` accepted without validating it).
  ///     value_error: The rounding bound of the coefficients (`reproduction_bound`) exceeds
  ///         `bspline::detail::llm_accuracy`, in a message that names, approximately, the highest
  ///         lower degree accepted on the space's breakpoints and hierarchy.
  ///     index_error: A function is not among the functions of its leaf cell's block (the
  ///         precondition `bspline::detail::llm_target` checks).
  explicit THBQuasiInterpolation(THBSplineSpace<T> space)
      : THBQuasiInterpolation(std::move(space), Unrefused{}) {
    if (!(bound_ <= bspline::detail::llm_accuracy)) {
      const std::span<const int> degrees = space_.degrees();
      const int limit = bspline::detail::llm_degree_limit(
          *std::max_element(degrees.begin(), degrees.end()), [this](int q) {
            const THBQuasiInterpolation lowered(lowered_space(q), Unrefused{});
            return lowered.bound_ <= bspline::detail::llm_accuracy;
          });
      throw bspline::detail::llm_refusal(degrees, bound_, limit);
    }
  }

  /// Take the functionals of the functions a rank owns from those of the whole space.
  ///
  /// Each function keeps the points and weights it has in the whole space, so a rank computes its
  /// coefficients from the cells the serial operator samples, whatever the partition, and from the
  /// same points: the two agree up to the rounding of the samples and of their contraction.
  /// Functionals built on the rank's window could sample other cells, since the window numbers its
  /// cells anew and the number decides between two leaf cells at the same distance. The points of
  /// a function lie in its support, so in the window of the rank that owns it.
  ///
  /// Args:
  ///     whole (const THBQuasiInterpolation&): The functionals of the whole space.
  ///     dofs (std::span<const std::int64_t>): The functions, as numbered in `whole`.
  ///
  /// Returns:
  ///     THBQuasiInterpolation: Their functionals, in the order of `dofs`. Its `space()`, and the
  ///     cells of its `leaf_cell`, are those of `whole`.
  ///
  /// Raises:
  ///     index_error: An entry of `dofs` is out of range.
  [[nodiscard]] static THBQuasiInterpolation of_window(const THBQuasiInterpolation& whole,
                                                       std::span<const std::int64_t> dofs) {
    return THBQuasiInterpolation(whole, dofs);
  }

  /// Get the target space. Holds: a reference valid while the object lives.
  [[nodiscard]] const THBSplineSpace<T>& space() const noexcept { return space_; }

  /// Get the bound on the error of a coefficient of a THB spline of the space, relative to the
  /// spline's largest coefficient, when the samples are its values rounded once.
  ///
  /// At most `bspline::detail::llm_accuracy`; the derivation is in
  /// `bspline/detail/llm_functional.hpp`. For the functions of a window (`of_window`), that of the
  /// whole space.
  [[nodiscard]] double reproduction_bound() const noexcept { return bound_; }

  /// Get the number of samples per function: `prod(degree + 1)` where every function samples one
  /// cell, more where some box is wider.
  [[nodiscard]] std::size_t block() const noexcept { return block_; }

  /// Get the number of functions: `space().num_total_basis()`, or those given to `of_window`.
  [[nodiscard]] std::size_t num_functions() const noexcept { return leaf_.size(); }

  /// Get the leaf cell the box of function `dof` grows from, the one it samples when that is
  /// enough.
  ///
  /// Raises:
  ///     index_error: `dof` is out of range.
  [[nodiscard]] std::int64_t leaf_cell(std::int64_t dof) const { return leaf_[checked(dof)]; }

  /// Get the weight rows of function `dof`, direction after direction.
  ///
  /// Returns:
  ///     std::span<const double>: One row per direction, each as long as the most
  ///     samples a function takes in it, `sum(degree + 1)` entries where every function samples one
  ///     cell.
  ///
  /// Raises:
  ///     index_error: `dof` is out of range.
  [[nodiscard]] std::span<const double> weights(std::int64_t dof) const {
    return std::span<const double>(weights_).subspan(checked(dof) * width_, width_);
  }

  /// Get every sample point.
  ///
  /// Returns:
  ///     NdArray<double>: Extents `(num_functions() * block(), dim)`.
  [[nodiscard]] NdArray<double> points() const {
    const std::size_t d = orders_.size();
    const std::size_t n = num_functions();
    NdArray<double> out({n * block_, d}, for_overwrite);
    double* dst = out.data();
    std::vector<std::size_t> idx(d);
    for (std::size_t dof = 0; dof < n; ++dof) {
      for (std::size_t kk = 0; kk < block_; ++kk) {
        std::size_t rest = kk;
        for (std::size_t k = d; k-- > 0;) {
          idx[k] = rest % orders_[k];
          rest /= orders_[k];
        }
        std::size_t offset = dof * width_;
        for (std::size_t k = 0; k < d; ++k) {
          *dst++ = points_[offset + idx[k]];
          offset += orders_[k];
        }
      }
    }
    return out;
  }

  /// Get the work of `coefficients` per function, for its parallel loop and for a caller deciding
  /// whether to release a lock around it: two operations per entry of each successive intermediate
  /// array, `block() * rank` entries shrinking by the direction's samples at each step.
  [[nodiscard]] parallel::WorkEstimate coefficients_work(std::size_t rank) const {
    double ops = 0.0;
    std::size_t size = block_ * rank;
    for (const std::size_t order : orders_) {
      ops += 2.0 * static_cast<double>(size);
      size /= order;
    }
    return {(std::max)(1.0, ops)};
  }

  /// Get the coefficients from the samples at `points()`.
  ///
  /// Each function's block of values is contracted with its weights one direction at a time, the
  /// first direction first, summing over a direction's samples in increasing order. The functions
  /// are contracted in parallel, each writing its own coefficient, so the result does not depend
  /// on the thread count.
  ///
  /// Args:
  ///     values (mdview<const double, 2>): Extents `(num_functions() * block(), rank)`.
  ///
  /// Returns:
  ///     NdArray<double>: Extents `(num_functions(), rank)`.
  ///
  /// Raises:
  ///     value_error: Another number of rows.
  [[nodiscard]] NdArray<double> coefficients(mdview<const double, 2> values) const {
    const std::size_t n = num_functions();
    const std::size_t rank = values.extent(1);
    if (values.extent(0) != n * block_) {
      throw value_error("THBQuasiInterpolation: expected " + std::to_string(n * block_) +
                        " rows of values, got " + std::to_string(values.extent(0)) + ".");
    }
    NdArray<double> out({n, rank}, for_overwrite);  // every row is written below
    const parallel::WorkEstimate work = coefficients_work(rank);
    const double* src = values.data_handle();
    double* dst = out.data();
    parallel::parallel_for(n, work, [&](std::size_t begin, std::size_t end) {
      std::vector<double> cur(block_ * rank);
      std::vector<double> next(block_ * rank);
      for (std::size_t dof = begin; dof < end; ++dof) {
        detail::contract_block(src + dof * block_ * rank, weights_.data() + dof * width_,
                               orders_.data(), orders_.size(), rank, cur.data(), next.data(),
                               dst + dof * rank);
      }
    });
    return out;
  }

 private:
  using Functional = bspline::detail::LlmFunctional;

  // Marks the constructor that leaves the verdict on the space to its caller.
  struct Unrefused {};

  // The constructor's work. It stops at the first function whose bound exceeds the accuracy,
  // `bound_` then saying so and the tables left empty.
  THBQuasiInterpolation(THBSplineSpace<T> space, Unrefused /*tag*/) : space_(std::move(space)) {
    const std::size_t d = space_.dim();
    const auto n = static_cast<std::size_t>(space_.num_total_basis());
    const auto levels = static_cast<std::size_t>(space_.num_levels());
    std::vector<bspline::BsplineSpace<T>> level_spaces;
    for (std::size_t l = 0; l < levels; ++l) {
      level_spaces.push_back(space_.level_space(static_cast<std::int64_t>(l)));
    }
    // The Greville abscissae of every level and direction, widened to double.
    std::vector<std::vector<std::vector<double>>> greville(levels);
    for (std::size_t l = 0; l < levels; ++l) {
      for (const bspline::BsplineSpace1D<T>& s : level_spaces[l].spaces()) {
        const std::vector<T> g = s.greville();
        greville[l].emplace_back(g.begin(), g.end());
      }
    }

    // One pass over the cells in increasing id. The first candidate of a function fixes its
    // target, so the nearest candidate is tracked as the cells go by; `<` keeps the first of equal
    // distances.
    std::vector<std::int64_t> level_of(n, -1);
    std::vector<double> target(n * d, 0.0);
    std::vector<double> best(n, std::numeric_limits<double>::infinity());
    std::vector<std::int64_t> multi(n * d, 0);
    leaf_.assign(n, -1);
    const grid::HierarchicalGrid grid = space_.grid();
    std::vector<double> centre(d);
    for (std::int64_t cid = 0; cid < grid.num_cells(); ++cid) {
      const std::int64_t level = grid.cell_level(cid);
      const CellContributions cell = space_.contributions(cid);
      const auto [lo, hi] = grid.cell_bounds(cid);
      for (std::size_t k = 0; k < d; ++k) {
        centre[k] = 0.5 * (lo[k] + hi[k]);
      }
      for (std::size_t j = 0; j < cell.size(); ++j) {
        if (cell.levels[j] != level) {
          continue;
        }
        const auto dof = static_cast<std::size_t>(cell.dofs[j]);
        const std::span<const std::int64_t> idx = cell.multi_index(j);
        if (level_of[dof] < 0) {
          level_of[dof] = level;
          for (std::size_t k = 0; k < d; ++k) {
            target[dof * d + k] =
                greville[static_cast<std::size_t>(level)][k][static_cast<std::size_t>(idx[k])];
          }
        }
        // The Euclidean distance: the square root of the sum of squares in direction order, each
        // square its own statement so that no contraction fuses it into the sum. Strict `<` below
        // keeps the first of equal distances, the smallest cell id, since cells go by in
        // increasing id; see the class comment for the rule and its limit against Python.
        double squares = 0.0;
        for (std::size_t k = 0; k < d; ++k) {
          const double diff = centre[k] - target[dof * d + k];
          const double square = diff * diff;
          squares += square;
        }
        const double dist = std::sqrt(squares);
        if (dist < best[dof]) {
          best[dof] = dist;
          leaf_[dof] = cid;
          std::copy(idx.begin(), idx.end(), multi.begin() + static_cast<std::ptrdiff_t>(dof * d));
        }
      }
    }

    std::vector<std::vector<bspline::detail::LlmAxis>> axes(levels);
    for (std::size_t l = 0; l < levels; ++l) {
      for (const bspline::BsplineSpace1D<T>& s : level_spaces[l].spaces()) {
        axes[l].push_back(bspline::detail::llm_axis<T>(s));
      }
    }
    const std::vector<bspline::detail::LlmLimits> limits =
        bspline::detail::llm_limits(space_.degrees());
    // A functional depends only on its direction, level, function, cell and range, which many
    // functions of the space share. The key is the last four and the kind: 0 for the cell's
    // equispaced points, 1 for a box within the limits, 2 for the box of smallest norm.
    std::map<std::array<std::size_t, 2>, std::map<std::array<std::int64_t, 5>, Functional>> known;
    std::vector<const Functional*> chosen(n * d);
    std::vector<bspline::detail::LlmLimits> of_dof(d);
    for (std::size_t dof = 0; dof < n; ++dof) {
      // `HierarchicalGrid::from_blocks` does not validate its tiling, so a space can hold a
      // function that no cell of its own level lists. Without this check `leaf_[dof]` stays -1 and
      // the function's points would be built on no cell, with an unrelated index error at best.
      if (level_of[dof] < 0) {
        throw state_error("active dof " + std::to_string(dof) +
                          " has no leaf cell at its level; the THB space is inconsistent.");
      }
      const auto level = static_cast<std::size_t>(level_of[dof]);
      const auto [lo, hi] = grid.cell_bounds(leaf_[dof]);
      const std::vector<std::int64_t> cell = grid.cell_multi_index(leaf_[dof]);
      // `multi` is the function's index in its level's space, not a global dof.
      const std::span<const std::int64_t> function(multi.data() + dof * d, d);
      std::vector<std::uint8_t> widen(d, 0);
      for (std::size_t k = 0; k < d; ++k) {
        const auto [it, fresh] =
            known[{level, k}].try_emplace({function[k], cell[k], cell[k], cell[k], 0});
        if (fresh) {
          const bspline::detail::LlmAxis& axis = axes[level][k];
          it->second = bspline::detail::llm_on_cell(
              axis, cell[k], bspline::detail::llm_target(axis, cell[k], function[k]), lo[k], hi[k]);
        }
        chosen[dof * d + k] = &it->second;
        widen[k] = it->second.meets(limits[k]) ? 0 : 1;
      }
      const auto choose = [&](std::int64_t kind) {
        const std::vector<bspline::detail::LlmBox> box =
            grown_box(grid, axes[level], level_of[dof], cell, function, widen);
        for (std::size_t k = 0; k < d; ++k) {
          if (widen[k] == 0) {
            continue;
          }
          const auto [it, fresh] =
              known[{level, k}].try_emplace({function[k], cell[k], box[k].lo, box[k].hi, kind});
          if (fresh) {
            it->second =
                bspline::detail::llm_widened(axes[level][k], cell[k], function[k], box[k],
                                             {kind == 2 ? 1.0 : limits[k].norm, limits[k].defect});
          }
          chosen[dof * d + k] = &it->second;
        }
      };
      const auto bound_of = [&] {
        for (std::size_t k = 0; k < d; ++k) {
          of_dof[k] = {chosen[dof * d + k]->norm, chosen[dof * d + k]->defect};
        }
        return bspline::detail::llm_reproduction_bound(of_dof, space_.degrees());
      };
      if (std::find(widen.begin(), widen.end(), 1) != widen.end()) {
        choose(1);
      }
      double bound = bound_of();
      if (!(bound <= bspline::detail::llm_accuracy)) {
        widen.assign(d, 1);
        choose(2);
        bound = bound_of();
      }
      bound_ = (std::max)(bound_, bound);
      if (!(bound <= bspline::detail::llm_accuracy)) {
        bound_ = bound;
        return;
      }
    }

    for (const int p : space_.degrees()) {
      orders_.push_back(static_cast<std::size_t>(p) + 1);
    }
    for (std::size_t i = 0; i < chosen.size(); ++i) {
      orders_[i % d] = (std::max)(orders_[i % d], chosen[i]->points.size());
    }
    for (const std::size_t o : orders_) {
      block_ *= o;
      width_ += o;
    }
    points_.assign(n * width_, 0.0);
    weights_.assign(n * width_, 0.0);
    std::size_t offset = 0;
    for (std::size_t i = 0; i < chosen.size(); ++i) {
      const std::size_t order = orders_[i % d];
      bspline::detail::llm_store(*chosen[i], {points_.data() + offset, order},
                                 {weights_.data() + offset, order});
      offset += order;
    }
  }

  // The work of `of_window`.
  THBQuasiInterpolation(const THBQuasiInterpolation& whole, std::span<const std::int64_t> dofs)
      : space_(whole.space_),
        orders_(whole.orders_),
        bound_(whole.bound_),
        block_(whole.block_),
        width_(whole.width_) {
    leaf_.reserve(dofs.size());
    points_.reserve(dofs.size() * width_);
    weights_.reserve(dofs.size() * width_);
    for (const std::int64_t dof : dofs) {
      const std::span<const double> weights = whole.weights(dof);
      const auto points =
          std::span<const double>(whole.points_).subspan(whole.checked(dof) * width_, width_);
      leaf_.push_back(whole.leaf_cell(dof));
      points_.insert(points_.end(), points.begin(), points.end());
      weights_.insert(weights_.end(), weights.begin(), weights.end());
    }
  }

  // The largest box, of those grown one layer of cells at a time in turn along the directions
  // `widen` marks and first downwards, whose cells are all leaves of `level` in the function's
  // support. Which maximal box is reached is a heuristic; every one of them is valid.
  [[nodiscard]] static std::vector<bspline::detail::LlmBox> grown_box(
      const grid::HierarchicalGrid& grid, const std::vector<bspline::detail::LlmAxis>& axes,
      std::int64_t level, std::span<const std::int64_t> cell,
      std::span<const std::int64_t> function, std::span<const std::uint8_t> widen) {
    const std::size_t d = axes.size();
    std::vector<bspline::detail::LlmBox> box;
    std::vector<bspline::detail::LlmBox> support;
    for (std::size_t k = 0; k < d; ++k) {
      box.push_back({cell[k], cell[k]});
      support.push_back(bspline::detail::llm_support(axes[k], cell[k], function[k]));
    }
    // Whether every cell of the layer at `index` along `axis`, the box's own extent across, is a
    // leaf of `level`.
    const auto all_leaves = [&](std::size_t axis, std::int64_t index) {
      std::vector<std::int64_t> at(d);
      for (std::size_t k = 0; k < d; ++k) {
        at[k] = k == axis ? index : box[k].lo;
      }
      for (;;) {
        if (!grid.is_active_leaf(level, at)) {
          return false;
        }
        std::size_t k = 0;
        for (; k < d; ++k) {
          if (k == axis) {
            continue;
          }
          if (++at[k] <= box[k].hi) {
            break;
          }
          at[k] = box[k].lo;
        }
        if (k == d) {
          return true;
        }
      }
    };
    for (bool grew = true; grew;) {
      grew = false;
      for (std::size_t k = 0; k < d; ++k) {
        if (widen[k] == 0) {
          continue;
        }
        if (box[k].lo > support[k].lo && all_leaves(k, box[k].lo - 1)) {
          --box[k].lo;
          grew = true;
        }
        if (box[k].hi < support[k].hi && all_leaves(k, box[k].hi + 1)) {
          ++box[k].hi;
          grew = true;
        }
      }
    }
    return box;
  }

  // The space on the same hierarchy with each degree lowered to at most `degree`, the knots of
  // `llm_lowered_knots`, and the regularity at the inserted knots capped at the new degree's.
  [[nodiscard]] THBSplineSpace<T> lowered_space(int degree) const {
    std::vector<bspline::BsplineSpace1D<T>> dirs;
    std::vector<std::optional<int>> regularity(space_.regularity().begin(),
                                               space_.regularity().end());
    const bspline::BsplineSpace<T> root = space_.root_space();
    for (std::size_t k = 0; k < space_.dim(); ++k) {
      const bspline::BsplineSpace1D<T>& s = root.spaces()[k];
      const int q = (std::min)(s.degree(), degree);
      const std::vector<double> knots =
          bspline::detail::llm_lowered_knots(bspline::detail::llm_axis<T>(s), q);
      std::vector<T> narrow(knots.size());
      std::transform(knots.begin(), knots.end(), narrow.begin(),
                     [](double t) { return static_cast<T>(t); });
      dirs.push_back(bspline::BsplineSpace1D<T>::from_state(narrow, q, false, s.tolerance()));
      if (regularity[k]) {
        regularity[k] = (std::min)(*regularity[k], q - 1);
      }
    }
    return THBSplineSpace<T>(bspline::BsplineSpace<T>(std::move(dirs)), space_.grid(),
                             space_.truncate(), std::move(regularity));
  }

  [[nodiscard]] std::size_t checked(std::int64_t dof) const {
    if (!(0 <= dof && static_cast<std::size_t>(dof) < leaf_.size())) {
      throw index_error("dof " + std::to_string(dof) + " is out of range [0, " +
                        std::to_string(leaf_.size()) + ").");
    }
    return static_cast<std::size_t>(dof);
  }

  THBSplineSpace<T> space_;
  std::vector<std::size_t> orders_;
  double bound_ = 0.0;
  std::size_t block_ = 1;
  std::size_t width_ = 0;
  std::vector<std::int64_t> leaf_;
  std::vector<double> points_;
  std::vector<double> weights_;
};

}  // namespace pantr::thb
