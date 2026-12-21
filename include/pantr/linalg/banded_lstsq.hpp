/// @file banded_lstsq.hpp
/// @brief `lstsq_min_norm` for a banded matrix of full column rank, by a banded Givens QR.
///
/// The changes of representation in `bspline/product.hpp` solve least-squares systems whose matrix
/// is a knot-insertion (Oslo) matrix or a product of two: each row's nonzeros sit in a run of
/// consecutive columns about the degree long, and a periodic wrap adds a few dense columns. A
/// dense SVD of such a matrix costs `O(m n^2)`. The row-sequential Givens QR here costs
/// `O(m (w + k) (w + k + c))` for a band of width `w`, `k` dense trailing columns and `c`
/// right-hand sides, and the rank certificate below `O(n^2 (w + k))`.
#pragma once

#include "pantr/config.hpp"
#include "pantr/core/ndarray.hpp"
#include "pantr/core/scalar.hpp"
#include "pantr/linalg/dense.hpp"

#include <Eigen/Core>

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace pantr::linalg {

/// A matrix held as one run of `width` consecutive columns per row and, optionally, dense trailing
/// columns, viewed rather than owned.
///
/// Its first `n0 = cols - border_cols` columns are banded: row `i` holds `values[i * width + l]`
/// in column `first_col[i] + l`, for `l < width`; every other entry of the row among them is zero,
/// as is every entry of the run whose column falls outside `[0, n0)`, whatever `values` holds
/// there. Its last `border_cols` columns are dense: row `i` holds `border[i * border_cols + t]` in
/// column `n0 + t`. This is the layout of the rows a knot-insertion (Oslo) recurrence produces
/// (`bspline::detail::OsloRows`), whose first column can be negative, and the dense columns are
/// those a periodic wrap adds.
///
/// Attributes:
///     values (std::span<const T>): `first_col.size() * width` entries, row-major.
///     first_col (std::span<const std::int64_t>): One entry per row.
///     width (Eigen::Index): Entries per row, `>= 1`.
///     cols (Eigen::Index): Columns of the matrix, the dense ones included.
///     border (std::span<const T>): `first_col.size() * border_cols` entries, row-major; empty
///         where `border_cols` is 0.
///     border_cols (Eigen::Index): Dense trailing columns, in `[0, cols]`. Defaults to 0.
template <StorageFloat T>
struct BandedRows {
  std::span<const T> values;
  std::span<const std::int64_t> first_col;
  Eigen::Index width;
  Eigen::Index cols;
  std::span<const T> border{};
  Eigen::Index border_cols{0};
};

namespace detail {

/// What `banded_qr_rows` reads a matrix through: its extents, its finiteness, its entries and, per
/// row, its nonzero run and first nonzero among the first `n0` columns.
template <class S, class T>
concept RowSource = requires(const S& s, Eigen::Index i) {
  { s.rows() } -> std::same_as<Eigen::Index>;
  { s.cols() } -> std::same_as<Eigen::Index>;
  { s.all_finite() } -> std::same_as<bool>;
  { s.at(i, i) } -> std::same_as<T>;
  { s.nonzero_run(i, i) } -> std::same_as<std::pair<Eigen::Index, Eigen::Index>>;
  { s.first_nonzero(i, i) } -> std::same_as<Eigen::Index>;
};

/// The rows of a dense matrix, as `banded_qr_rows` reads them.
///
/// Attributes:
///     a (const RowMatrix<T>&): The matrix.
template <StorageFloat T>
struct DenseRowSource {
  const RowMatrix<T>& a;

  /// Rows of the matrix.
  [[nodiscard]] Eigen::Index rows() const { return a.rows(); }
  /// Columns of the matrix.
  [[nodiscard]] Eigen::Index cols() const { return a.cols(); }
  /// Whether every entry is finite.
  [[nodiscard]] bool all_finite() const { return a.allFinite(); }
  /// Entry `(i, j)`.
  [[nodiscard]] T at(Eigen::Index i, Eigen::Index j) const { return a(i, j); }
  /// The first nonzero column of row `i` in `[0, n0)`, or `n0` where there is none.
  [[nodiscard]] Eigen::Index first_nonzero(Eigen::Index i, Eigen::Index n0) const {
    Eigen::Index j = 0;
    while (j < n0 && a(i, j) == T(0)) {
      ++j;
    }
    return j;
  }
  /// The first and last nonzero column of row `i` in `[0, n0)`, or `(n0, -1)` where there is none.
  [[nodiscard]] std::pair<Eigen::Index, Eigen::Index> nonzero_run(Eigen::Index i,
                                                                  Eigen::Index n0) const {
    Eigen::Index first = n0;
    Eigen::Index last = -1;
    for (Eigen::Index j = 0; j < n0; ++j) {
      if (a(i, j) != T(0)) {
        first = (std::min)(first, j);
        last = j;
      }
    }
    return {first, last};
  }
};

/// The rows of a `BandedRows` matrix, as `banded_qr_rows` reads them: each read touches its row's
/// run and dense columns alone, so a pass over the matrix costs `O(m (w + k))` rather than
/// `O(m n)`.
///
/// Attributes:
///     a (const BandedRows<T>&): The matrix.
template <StorageFloat T>
struct BandRowSource {
  const BandedRows<T>& a;

  /// Rows of the matrix.
  [[nodiscard]] Eigen::Index rows() const { return static_cast<Eigen::Index>(a.first_col.size()); }
  /// Columns of the matrix.
  [[nodiscard]] Eigen::Index cols() const { return a.cols; }
  /// The banded columns, `cols - border_cols`.
  [[nodiscard]] Eigen::Index banded_cols() const { return a.cols - a.border_cols; }
  /// The banded columns `[lo, hi)` row `i`'s run covers.
  [[nodiscard]] std::pair<Eigen::Index, Eigen::Index> run(Eigen::Index i) const {
    const auto base = static_cast<Eigen::Index>(a.first_col[static_cast<std::size_t>(i)]);
    return {(std::max)(base, Eigen::Index{0}), (std::min)(base + a.width, banded_cols())};
  }
  /// Entry `(i, j)`, for `j` in `[0, cols)`: a dense column's entry, or zero outside the row's
  /// run. Every caller reads inside the matrix, so only the run's own bounds are tested.
  [[nodiscard]] T at(Eigen::Index i, Eigen::Index j) const {
    const Eigen::Index n0 = banded_cols();
    if (j >= n0) {
      return a.border[static_cast<std::size_t>(i * a.border_cols + j - n0)];
    }
    const auto base = static_cast<Eigen::Index>(a.first_col[static_cast<std::size_t>(i)]);
    const Eigen::Index l = j - base;
    if (l < 0 || l >= a.width) {
      return T(0);
    }
    return a.values[static_cast<std::size_t>(i * a.width + l)];
  }
  /// Whether every entry inside the matrix is finite.
  [[nodiscard]] bool all_finite() const {
    for (Eigen::Index i = 0; i < rows(); ++i) {
      const auto [lo, hi] = run(i);
      for (Eigen::Index j = lo; j < hi; ++j) {
        if (!std::isfinite(at(i, j))) {
          return false;
        }
      }
    }
    return std::all_of(a.border.begin(), a.border.end(), [](T v) { return std::isfinite(v); });
  }
  /// The first and last nonzero column of row `i` in `[0, n0)`, or `(n0, -1)` where there is none.
  [[nodiscard]] std::pair<Eigen::Index, Eigen::Index> nonzero_run(Eigen::Index i,
                                                                  Eigen::Index n0) const {
    const auto [lo, hi] = run(i);
    Eigen::Index first = n0;
    Eigen::Index last = -1;
    for (Eigen::Index j = lo; j < (std::min)(hi, n0); ++j) {
      if (at(i, j) != T(0)) {
        first = (std::min)(first, j);
        last = j;
      }
    }
    return {first, last};
  }
  /// The first nonzero column of row `i` in `[0, n0)`, or `n0` where there is none.
  [[nodiscard]] Eigen::Index first_nonzero(Eigen::Index i, Eigen::Index n0) const {
    return nonzero_run(i, n0).first;
  }
};

/// An upper-triangular `R` stored as a band plus dense trailing columns, with `Q^T B` beside it.
///
/// Row `j` holds `R(j, j + t)` for `t < w` and `j + t < n0` in `band`, and `R(j, n0 + t)` for
/// `t < k` in `border`, where `n0 = n - k`. Rows of `A` are rotated in one at a time.
///
/// Attributes:
///     n (Eigen::Index): Columns of `A`.
///     n0 (Eigen::Index): Columns of the banded part, `n - k`.
///     w (Eigen::Index): Band width.
///     k (Eigen::Index): Dense trailing columns.
///     band (Eigen::MatrixXd): `(n, w)`.
///     border (Eigen::MatrixXd): `(n, k)`.
///     rhs (Eigen::MatrixXd): `(n, cols of B)`, the leading rows of `Q^T B`.
///     filled (std::vector<char>): Whether row `j` of `R` has been set.
///     a_norm_sq (double): `||A||_F^2`, accumulated in `double` as the rows are read.
struct BandedQr {
  Eigen::Index n;
  Eigen::Index n0;
  Eigen::Index w;
  Eigen::Index k;
  Eigen::MatrixXd band;
  Eigen::MatrixXd border;
  Eigen::MatrixXd rhs;
  std::vector<char> filled;
  double a_norm_sq;

  /// Diagonal entry `R(j, j)`.
  [[nodiscard]] double diag(Eigen::Index j) const {
    return j < n0 ? band(j, 0) : border(j, j - n0);
  }

  /// Back-substitute `R x = y` in place for the rows `[0, last]` (the rows below are zero).
  ///
  /// Note:
  ///     Inputs are assumed to be correct (no validation performed): every row is filled.
  void back_substitute(Eigen::Ref<Eigen::MatrixXd> y, Eigen::Index last) const {
    for (Eigen::Index i = last; i >= 0; --i) {
      for (Eigen::Index c = 0; c < y.cols(); ++c) {
        double s = y(i, c);
        if (i < n0) {
          const Eigen::Index top = (std::min)(w, n0 - i);
          for (Eigen::Index t = 1; t < top; ++t) {
            s -= band(i, t) * y(i + t, c);
          }
        }
        for (Eigen::Index t = (std::max)(Eigen::Index{0}, i + 1 - n0); t < k; ++t) {
          s -= border(i, t) * y(n0 + t, c);
        }
        y(i, c) = s / diag(i);
      }
    }
  }
};

/// A Givens rotation `(c, s)`, applied to a pair of rows `(u, v)` as `(c u + s v, c v - s u)`.
///
/// Attributes:
///     c (double): Cosine.
///     s (double): Sine.
struct Rotation {
  double c;
  double s;
};

/// The Givens rotation that zeros `b` against `a`, for `(a, b)` not both zero.
[[nodiscard]] inline Rotation givens(double a, double b) {
  const double r = std::hypot(a, b);
  return {a / r, b / r};
}

/// Factor `A = Q R` by row-sequential Givens rotations, carrying `Q^T B` along.
///
/// The last `border` columns of `A` are treated as dense; in the others, the band width is the
/// widest run, over the rows, from a row's first to its last nonzero.
///
/// The matrix is read through `a`, a `DenseRowSource` or a `BandRowSource`: both give the same
/// entries, nonzero runs and finiteness verdict for the same matrix, so the factor is the same
/// whichever holds it, and only the cost of reading differs.
///
/// Args:
///     a (const Source&): The rows of `A`, extents `(m, n)`.
///     b (const RowMatrix<T>&): Extents `(m, cols)`.
///     border (Eigen::Index): Trailing columns of `a` held dense, in `[0, n]`.
///
/// Returns:
///     std::optional<BandedQr>: The factor, `Q^T B` and `||A||_F^2`; no value where `A` or `B` is
///     not finite, `A` has fewer rows than columns, or a row of `R` is never set (a column no row
///     reaches with a nonzero, so a zero pivot).
///
/// Note:
///     `a` and `b` are assumed to have the same number of rows and `border` to be in range (no
///     validation performed).
template <StorageFloat T, RowSource<T> Source>
[[nodiscard]] std::optional<BandedQr> banded_qr_rows(const Source& a, const RowMatrix<T>& b,
                                                     Eigen::Index border) {
  const Eigen::Index m = a.rows();
  const Eigen::Index n = a.cols();
  const Eigen::Index nb = b.cols();
  if (m < n || !a.all_finite() || !b.allFinite()) {
    return std::nullopt;
  }

  BandedQr qr;
  qr.n = n;
  qr.k = border;
  qr.n0 = n - border;
  qr.w = 1;
  for (Eigen::Index i = 0; i < m; ++i) {
    const auto [first, last] = a.nonzero_run(i, qr.n0);
    qr.w = (std::max)(qr.w, last - first + 1);
  }
  qr.band = Eigen::MatrixXd::Zero(n, qr.w);
  qr.border = Eigen::MatrixXd::Zero(n, qr.k);
  qr.rhs = Eigen::MatrixXd::Zero(n, nb);
  qr.filled.assign(static_cast<std::size_t>(n), 0);

  Eigen::VectorXd wb(qr.w);
  Eigen::VectorXd wk(qr.k);
  Eigen::VectorXd wr(nb);
  qr.a_norm_sq = 0.0;
  for (Eigen::Index i = 0; i < m; ++i) {
    Eigen::Index j = a.first_nonzero(i, qr.n0);
    wb.setZero();
    for (Eigen::Index t = 0; t < qr.w && j + t < qr.n0; ++t) {
      wb(t) = static_cast<double>(a.at(i, j + t));
    }
    for (Eigen::Index t = 0; t < qr.k; ++t) {
      wk(t) = static_cast<double>(a.at(i, qr.n0 + t));
    }
    for (Eigen::Index c = 0; c < nb; ++c) {
      wr(c) = static_cast<double>(b(i, c));
    }
    qr.a_norm_sq += wb.squaredNorm() + wk.squaredNorm();
    // The banded columns: rotate the row into `R` row by row until it is consumed.
    bool consumed = false;
    for (; j < qr.n0; ++j) {
      if (wb(0) != 0.0) {
        const auto row = static_cast<std::size_t>(j);
        if (qr.filled[row] == 0) {
          qr.band.row(j) = wb.transpose();
          qr.border.row(j) = wk.transpose();
          qr.rhs.row(j) = wr.transpose();
          qr.filled[row] = 1;
          consumed = true;
          break;
        }
        const auto [c, s] = givens(qr.band(j, 0), wb(0));
        for (Eigen::Index t = 0; t < qr.w; ++t) {
          const double u = qr.band(j, t);
          qr.band(j, t) = c * u + s * wb(t);
          wb(t) = c * wb(t) - s * u;
        }
        for (Eigen::Index t = 0; t < qr.k; ++t) {
          const double u = qr.border(j, t);
          qr.border(j, t) = c * u + s * wk(t);
          wk(t) = c * wk(t) - s * u;
        }
        for (Eigen::Index t = 0; t < nb; ++t) {
          const double u = qr.rhs(j, t);
          qr.rhs(j, t) = c * u + s * wr(t);
          wr(t) = c * wr(t) - s * u;
        }
      }
      // Shift the band window one column right; the entry leaving it is zero in exact arithmetic.
      for (Eigen::Index t = 1; t < qr.w; ++t) {
        wb(t - 1) = wb(t);
      }
      wb(qr.w - 1) = 0.0;
      if ((wb.array() == 0.0).all()) {
        break;
      }
    }
    // The dense trailing columns.
    for (Eigen::Index t0 = 0; t0 < qr.k && !consumed; ++t0) {
      const Eigen::Index jj = qr.n0 + t0;
      if (wk(t0) == 0.0) {
        continue;
      }
      const auto row = static_cast<std::size_t>(jj);
      if (qr.filled[row] == 0) {
        qr.border.row(jj) = wk.transpose();
        qr.rhs.row(jj) = wr.transpose();
        qr.filled[row] = 1;
        consumed = true;
        break;
      }
      const auto [c, s] = givens(qr.border(jj, t0), wk(t0));
      for (Eigen::Index t = t0; t < qr.k; ++t) {
        const double u = qr.border(jj, t);
        qr.border(jj, t) = c * u + s * wk(t);
        wk(t) = c * wk(t) - s * u;
      }
      wk(t0) = 0.0;  // zero in exact arithmetic; below the diagonal of any later row
      for (Eigen::Index t = 0; t < nb; ++t) {
        const double u = qr.rhs(jj, t);
        qr.rhs(jj, t) = c * u + s * wr(t);
        wr(t) = c * wr(t) - s * u;
      }
    }
  }
  if (std::any_of(qr.filled.begin(), qr.filled.end(), [](char f) { return f == 0; })) {
    return std::nullopt;
  }
  return qr;
}

/// `banded_qr_rows` over a dense `A`.
///
/// Args:
///     a (const RowMatrix<T>&): Extents `(m, n)`.
///     b (const RowMatrix<T>&): Extents `(m, cols)`.
///     border (Eigen::Index): Trailing columns of `a` held dense, in `[0, n]`.
///
/// Returns:
///     std::optional<BandedQr>: As `banded_qr_rows`.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed), as at `banded_qr_rows`.
template <StorageFloat T>
[[nodiscard]] std::optional<BandedQr> banded_qr(const RowMatrix<T>& a, const RowMatrix<T>& b,
                                                Eigen::Index border) {
  return banded_qr_rows<T>(DenseRowSource<T>{a}, b, border);
}

/// Scatter a `BandedRows` matrix into a dense one.
///
/// Args:
///     a (const BandedRows<T>&): The matrix.
///
/// Returns:
///     RowMatrix<T>: Extents `(rows, a.cols)`, zero outside each row's run and dense columns.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed).
template <StorageFloat T>
[[nodiscard]] RowMatrix<T> to_dense(const BandedRows<T>& a) {
  const BandRowSource<T> src{a};
  RowMatrix<T> out = RowMatrix<T>::Zero(src.rows(), a.cols);
  for (Eigen::Index i = 0; i < src.rows(); ++i) {
    const auto [lo, hi] = src.run(i);
    for (Eigen::Index j = lo; j < hi; ++j) {
      out(i, j) = src.at(i, j);
    }
    for (Eigen::Index j = src.banded_cols(); j < a.cols; ++j) {
      out(i, j) = src.at(i, j);
    }
  }
  return out;
}

/// Back-substitute the solution out of a factor and round it to `T`.
///
/// Args:
///     qr (BandedQr&): A factor from `banded_qr`; its `rhs` is overwritten with the solution.
///
/// Returns:
///     NdArray<T>: Extents `(n, cols of B)`.
///
/// Note:
///     Inputs are assumed to be correct (no validation performed): every row of `R` is set.
template <StorageFloat T>
[[nodiscard]] NdArray<T> banded_solution(BandedQr& qr) {
  qr.back_substitute(qr.rhs, qr.n - 1);
  NdArray<T> out({static_cast<std::size_t>(qr.n), static_cast<std::size_t>(qr.rhs.cols())},
                 for_overwrite);
  Eigen::Map<RowMatrix<T>>(out.data(), qr.n, qr.rhs.cols()) = qr.rhs.template cast<T>();
  return out;
}

}  // namespace detail

/// Solve `A X = B` by a banded Givens QR where that gives `lstsq_min_norm`'s answer up to rounding.
///
/// The last `border` columns of `A` are treated as dense; in the others, the band width is the
/// widest run, over the rows, from a row's first to its last nonzero. Any matrix is solved
/// correctly; the cost is low only when that run is short.
///
/// The QR path is kept when `A` and `B` are finite, `A` has at least as many rows as columns,
/// every column reaches a nonzero pivot, and `||R^-1||_F tau ||A||_F < 1` for the computed factor
/// `R`, with `tau = max(sqrt(eps), 4 (m n eps + rcond))` (`detail::rank_certificate_tau`) and
/// `rcond = lstsq_rcond(m, n)` by default, the cutoff below which `lstsq_min_norm` drops a singular
/// value (a caller whose dense path truncates at another relative cutoff passes that one).
///
/// The argument (argued, not proved formally). Hypotheses: IEEE binary64 with round to nearest
/// and gradual underflow, and no fast-math or flush-to-zero (the test relies on a NaN or an
/// infinity failing it); the computed `R` is the exact factor of `A + E` (`A P + E` for the dense
/// path's pivoting) with `||E||_2 <= gamma ||A||_F` and **`gamma + rcond <= tau / 4`**; each column
/// of the computed `R^-1` is the exact solution of a perturbed system `(R + dR_j) x_j = e_j`,
/// `|dR_j| <= gamma_{n+1} |R|`; and `n + 1 <= 1e7`, `m n + n^2 <= 1e13`. The size bounds keep the
/// test's own relative rounding `delta` and the factor `beta = gamma_{n+1} (1 + ||E||_F / ||A||_F)`
/// small enough that `delta tau + beta <= tau / 4`. The inverse's rounding is not small by itself:
/// it enters as a relative error of at most `beta X` in `||R^-1||_F`, `X = ||R^-1||_F ||A||_F` the
/// certificate's own product, and the passing test then bounds `X` by self-consistency, `X (tau (1
/// - delta) - beta) < 1`. Then the test passing gives `s_min(R) >
/// (3 tau / 4) ||A||_F` and, by Weyl's inequality, `s_min(A) > (tau / 2 + rcond) ||A||_F >= rcond
/// s_max(A)` plus a margin of `(tau / 2) ||A||_F`: the SVD would keep every singular value, its
/// minimum-norm solution is the unique least-squares solution the QR computes, and the two differ
/// by rounding, not by rank. The margin also covers the SVD's thresholding of computed rather than
/// exact singular values (its own error constant is not quantified by LAPACK; observed, not proved,
/// to fit). A zero pivot makes `||R^-1||_F` infinite or NaN, which fails the test.
///
/// Here `gamma` is that of Givens QR, below `4.3 (m + n - 2) eps` for any standard ordering of the
/// rotations (Higham, Accuracy and Stability of Numerical Algorithms, 2nd ed., Theorem 19.10 and
/// eq. 19.25); the row-sequential order of this code is one, its rotations falling in at most `m +
/// n - 2` disjoint stages. The `4 m n eps` term of `tau` gives `gamma + rcond <= tau / 4` once `m n
/// >= 4.3 (m + n - 2)`, that is `(m - 4.3) (n - 4.3) >= 9.9`, which holds for all `m >= n >= 8`
/// and for `n <= 4` only at `m = n = 1`. Wherever it does not, the floor `sqrt(eps)` does, while
/// `4.3 (m + n - 2) eps + rcond <= sqrt(eps) / 4`: with the default `rcond = max(m, n) eps`, for
/// `m` up to about `3.1e6`. Beyond that, with `n <= 4` (a fit of at most four functions to that
/// many samples reaches it), the argument does not cover the answer given. The rotations
/// come from `std::hypot`, and a rotation is skipped only on an exact zero, so no part of a column
/// is dropped below the normal range; that `hypot` is accurate enough for Higham's rotation model
/// is assumed, not checked.
///
/// No answer is given for a non-finite `A` or `B` (the SVD path spreads a NaN or an infinity in
/// its own way), for fewer rows than columns, or where the test fails. Everything is computed in
/// `double` and the solution rounded to `T`, as `lstsq_min_norm` does.
///
/// Args:
///     a (const RowMatrix<T>&): Extents `(m, n)`.
///     b (const RowMatrix<T>&): Extents `(m, cols)`.
///     border (Eigen::Index): Trailing columns of `a` held dense, in `[0, n]`. Defaults to 0.
///     rcond (std::optional<double>): The relative cutoff of the dense path the answer stands for;
///         `lstsq_rcond(m, n)` when absent. A NaN, infinite or negative one gets no answer.
///
/// Returns:
///     std::optional<NdArray<T>>: Extents `(n, cols)`, or no value where the QR's answer is not
///     shown to be `lstsq_min_norm`'s.
///
/// Note:
///     `a` and `b` are assumed to have the same number of rows and `border` to be in range (no
///     validation performed).
template <StorageFloat T>
[[nodiscard]] std::optional<NdArray<T>> try_lstsq_banded(
    const RowMatrix<T>& a, const RowMatrix<T>& b, Eigen::Index border = 0,
    std::optional<double> rcond = std::nullopt) {
  const Eigen::Index m = a.rows();
  const Eigen::Index n = a.cols();
  const auto md = static_cast<double>(m);
  const auto nd = static_cast<double>(n);
  const std::optional<double> tau =
      detail::rank_certificate_tau(md * nd, rcond ? *rcond : lstsq_rcond(m, n));
  if (!tau) {
    return std::nullopt;  // no certificate stands for a NaN, infinite or negative cutoff
  }
  std::optional<detail::BandedQr> qr = detail::banded_qr<T>(a, b, border);
  if (!qr) {
    return std::nullopt;
  }

  // ||R^-1||_F, one column at a time: column `j` of `R^-1` solves `R x = e_j`, zero below `j`.
  double inv_sq = 0.0;
  Eigen::MatrixXd col(n, 1);
  for (Eigen::Index j = 0; j < n; ++j) {
    col.setZero();
    col(j, 0) = 1.0;
    qr->back_substitute(col, j);
    inv_sq += col.topRows(j + 1).squaredNorm();
  }
  if (!detail::rank_certificate_holds(inv_sq, qr->a_norm_sq, *tau)) {
    return std::nullopt;
  }
  return detail::banded_solution<T>(*qr);
}

/// Solve `A X = B` as `lstsq_min_norm` does: by `try_lstsq_banded` where it gives an answer, else
/// by `lstsq_min_norm` itself.
///
/// Args:
///     a (const RowMatrix<T>&): Extents `(m, n)`.
///     b (const RowMatrix<T>&): Extents `(m, cols)`.
///     border (Eigen::Index): Trailing columns of `a` held dense, in `[0, n]`. Defaults to 0.
///
/// Returns:
///     NdArray<T>: Extents `(n, cols)`.
///
/// Raises:
///     value_error: As `lstsq_min_norm`, on the inputs that reach it.
///
/// Note:
///     `a` and `b` are assumed to have the same number of rows and `border` to be in range (no
///     validation performed).
template <StorageFloat T>
[[nodiscard]] NdArray<T> lstsq_min_norm_banded(const RowMatrix<T>& a, const RowMatrix<T>& b,
                                               Eigen::Index border = 0) {
  std::optional<NdArray<T>> x = try_lstsq_banded<T>(a, b, border);
  return x ? std::move(*x) : lstsq_min_norm<T>(a, b);
}

namespace detail {

/// The known-rank solve's answer from a factor: its solution where finite.
///
/// Args:
///     qr (std::optional<BandedQr>): A factor from `banded_qr_rows`, or none.
///
/// Returns:
///     std::optional<NdArray<T>>: The solution rounded to `T`, or no value where `qr` holds none
///     or the solution is not finite.
template <StorageFloat T>
[[nodiscard]] std::optional<NdArray<T>> known_rank_solution(std::optional<BandedQr> qr) {
  if (!qr) {
    return std::nullopt;
  }
  // A filled row's pivot is a nonzero entry or the `hypot` of it and another, so it is nonzero
  // unless `hypot` overflows. A pivot left tiny by cancellation gives a finite answer (not
  // detected here); a division that overflows, or a finite `double` that overflows `T`, leaves a
  // non-finite entry, which this answers with no value.
  NdArray<T> out = detail::banded_solution<T>(*qr);
  const std::span<const T> values(out.data(), out.size());
  if (!std::all_of(values.begin(), values.end(), [](T v) { return std::isfinite(v); })) {
    return std::nullopt;
  }
  return out;
}

}  // namespace detail

/// Solve `A X = B` by the banded Givens QR alone, for an `A` its caller knows to have full column
/// rank.
///
/// It is for a matrix of full column rank by a theorem the caller cites, such as a knot-insertion
/// (Oslo) matrix of positive degree: the B-splines of the coarse space are linearly independent and
/// each is a combination of the fine ones, so the matrix taking coarse coefficients to fine ones is
/// injective. There `try_lstsq_banded`'s certificate asks the wrong question. It declines any
/// matrix with `||R^-1||_F ||A||_F >= 1 / tau`, `tau >= sqrt(eps)`, a Frobenius condition number of
/// about `1 / sqrt(eps)`, whatever its rank, and the dense solve it then falls back to costs `O(m
/// n^2)` where this one costs `O(m (w + k) (w + k + c))`.
///
/// What the answer is (argued, not proved formally). Each column `x_k` is the exact least-squares
/// solution of a perturbed problem `min ||(b_k + db_k) - (A + dA_k) x||`, column `j` of `dA_k`
/// bounded by about `(gamma + n eps) ||a_j||_2`: `gamma` as at `try_lstsq_banded` for the
/// rotations, `n eps` for the back substitution (Higham, Accuracy and Stability of Numerical
/// Algorithms, 2nd ed., Theorems 19.10 and 8.5; Theorem 20.3 states the least-squares form for
/// Householder QR, and its text says essentially the same holds for Givens). With `e` that error
/// relative to `||A||_2` (at most `sqrt(n)` times the columnwise one) and `kappa = kappa_2(A)`,
/// Wedin's theorem (Theorem 20.1) bounds each column's relative distance to its least-squares
/// solution by about `kappa e (2 + (kappa + 1) rho_k)`, `rho_k = ||b_k - A x_k||_2 / (||A||_2
/// ||x_k||_2)`, while `kappa e < 1`; there this is `lstsq_min_norm`'s answer to that order. Past it
/// nothing bounds the forward error: `A` as stored in `T` is then within rounding of a
/// rank-deficient matrix whatever its exact rank, and this answer can be far from the exact
/// solution, farther than the truncated SVD's (`lstsq_min_norm` drops singular values below
/// `lstsq_rcond(m, n)` times the largest). What it keeps is a residual near the backward error.
///
/// No answer is given for a non-finite `A` or `B`, for fewer rows than columns, where a row of `R`
/// is never set (a zero column, as a degree-0 space's functions over a repeated knot give, or
/// columns that cancel exactly), or where the solution is not finite. A numerically rank-deficient
/// `A` whose pivots stay nonzero is not detected: it gives a finite answer. The finiteness test
/// assumes IEEE arithmetic with no fast-math or finite-math-only flags. Everything is computed in
/// `double` and the solution rounded to `T`.
///
/// Args:
///     a (const RowMatrix<T>&): Extents `(m, n)`.
///     b (const RowMatrix<T>&): Extents `(m, cols)`.
///     border (Eigen::Index): Trailing columns of `a` held dense, in `[0, n]`. Defaults to 0.
///
/// Returns:
///     std::optional<NdArray<T>>: Extents `(n, cols)`, or no value in the cases above.
///
/// Note:
///     `a` and `b` are assumed to have the same number of rows and `border` to be in range (no
///     validation performed).
template <StorageFloat T>
[[nodiscard]] std::optional<NdArray<T>> try_lstsq_banded_known_rank(const RowMatrix<T>& a,
                                                                    const RowMatrix<T>& b,
                                                                    Eigen::Index border = 0) {
  return detail::known_rank_solution<T>(detail::banded_qr<T>(a, b, border));
}

/// Solve `A X = B` as `try_lstsq_banded_known_rank` does, for an `A` held by its banded rows.
///
/// The answer and the cases given none are those of the dense overload over the same matrix, its
/// `border` the matrix's dense columns: the factorization reads the same entries in the same
/// order, with no `m` by `n` array formed. Where each row's run starts at or after the previous
/// row's, as in an Oslo matrix's rows, it costs `O(m (w + k) (w + k + c))` time and `O(n (w + k) +
/// m (k + c))` memory, for `k` dense columns: a row's rotations then stop within `w + 1` banded
/// columns of its first nonzero. Rows in another order can each rotate across up to `n` columns.
///
/// Args:
///     a (const BandedRows<T>&): Extents `(m, n)`.
///     b (const RowMatrix<T>&): Extents `(m, cols)`.
///
/// Returns:
///     std::optional<NdArray<T>>: Extents `(n, cols)`, or no value as the dense overload.
///
/// Note:
///     `a` and `b` are assumed to have the same number of rows, and `a` to hold
///     `first_col.size() * width` values with `width >= 1` and `first_col.size() * border_cols`
///     dense ones (no validation performed).
template <StorageFloat T>
[[nodiscard]] std::optional<NdArray<T>> try_lstsq_banded_known_rank(const BandedRows<T>& a,
                                                                    const RowMatrix<T>& b) {
  return detail::known_rank_solution<T>(
      detail::banded_qr_rows<T>(detail::BandRowSource<T>{a}, b, a.border_cols));
}

/// Solve `A X = B` for an `A` of full column rank by a theorem the caller cites: by
/// `try_lstsq_banded_known_rank` where it gives an answer, else by `lstsq_min_norm`.
///
/// Args:
///     a (const RowMatrix<T>&): Extents `(m, n)`.
///     b (const RowMatrix<T>&): Extents `(m, cols)`.
///     border (Eigen::Index): Trailing columns of `a` held dense, in `[0, n]`. Defaults to 0.
///
/// Returns:
///     NdArray<T>: Extents `(n, cols)`.
///
/// Raises:
///     value_error: As `lstsq_min_norm`, on the inputs that reach it.
///
/// Note:
///     `a` and `b` are assumed to have the same number of rows and `border` to be in range (no
///     validation performed).
template <StorageFloat T>
[[nodiscard]] NdArray<T> lstsq_known_rank_banded(const RowMatrix<T>& a, const RowMatrix<T>& b,
                                                 Eigen::Index border = 0) {
  std::optional<NdArray<T>> x = try_lstsq_banded_known_rank<T>(a, b, border);
  return x ? std::move(*x) : lstsq_min_norm<T>(a, b);
}

/// Solve `A X = B` as `lstsq_known_rank_banded` does, for an `A` held by its banded rows: by
/// `try_lstsq_banded_known_rank` where it gives an answer, else by `lstsq_min_norm` over the
/// dense matrix, formed only then.
///
/// Args:
///     a (const BandedRows<T>&): Extents `(m, n)`.
///     b (const RowMatrix<T>&): Extents `(m, cols)`.
///
/// Returns:
///     NdArray<T>: Extents `(n, cols)`.
///
/// Raises:
///     value_error: As `lstsq_min_norm`, on the inputs that reach it.
///
/// Note:
///     `a` and `b` are assumed to have the same number of rows, and `a` to hold
///     `first_col.size() * width` values with `width >= 1` and `first_col.size() * border_cols`
///     dense ones (no validation performed).
template <StorageFloat T>
[[nodiscard]] NdArray<T> lstsq_known_rank_banded(const BandedRows<T>& a, const RowMatrix<T>& b) {
  std::optional<NdArray<T>> x = try_lstsq_banded_known_rank<T>(a, b);
  return x ? std::move(*x) : lstsq_min_norm<T>(detail::to_dense<T>(a), b);
}

}  // namespace pantr::linalg
