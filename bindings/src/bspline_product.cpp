// _pantr.bspline: the product of two B-splines and the rational derivative built on it; in
// _testing, the knot classes of a raw knot vector. The product and the rational derivative reach
// Eigen's SVD (the product's change of representation). Neither reaches the thread pool: each
// releases the GIL when its estimated work reaches `gil_release_min_ops`.
#include "arrays.hpp"
#include "interface.hpp"

#include "pantr/bspline/bspline.hpp"
#include "pantr/bspline/derivative_rational.hpp"
#include "pantr/bspline/extraction.hpp"
#include "pantr/bspline/knots.hpp"
#include "pantr/bspline/product.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/tuple.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace nb = nanobind;

namespace pantr::bindings {

namespace {

template <class T>
using Vec = nb::ndarray<const T, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

/// The operations counted for one element of a product beyond its arithmetic: each element
/// allocates and frees the strides and indices of its box copies, the binomial rows of its
/// Bernstein product and that product, a dozen buffers at least, at some twenty operations each.
/// An admitted heuristic, not derived;
/// without it a product of low degree, whose arithmetic is a small part of an element's cost, would
/// hold the GIL for many times the length `gil_release_min_ops` stands for.
inline constexpr double element_buffer_ops = 256.0;

/// One direction of a product of two B-splines, as `product_ops` counts it.
///
/// Attributes:
///     p (double): The first operand's degree.
///     q (double): The second operand's degree.
///     elements (double): The elements of the product mesh.
///     extent (double): The control points of the minimal product.
///     rotations (double): The Givens rotations of the projection onto its knots.
///     entries (double): The entries of the band those rotations change, one row of each counted.
struct ProductDirection {
  double p;
  double q;
  double elements = 1.0;
  double extent = 0.0;
  double rotations = 0.0;
  double entries = 0.0;

  ProductDirection(double degree_f, double degree_g)
      : p(degree_f), q(degree_g), extent(degree_f + degree_g + 1.0) {}

  /// Count `count` interior breakpoints that the minimal product repeats `mult` times and that `k`
  /// more copies bring to Bezier form (see `product_ops`).
  void add_breakpoints(double count, double mult, double k) {
    elements += count;
    extent += count * mult;
    rotations += count * k * (k + 1.0);
    entries += count * k * (k + 1.0) * (k + 1.0);
  }
};

/// The directions of the product of two spaces of one dimension, on the mesh the product itself
/// forms (`bspline::detail::product_mesh`). Its knot indices mean nothing for a space that is not
/// clamped, and only its multiplicities are read.
///
/// Args:
///     f (const std::vector<bspline::BsplineSpace1D<T>>&): The first operand's directions.
///     g (const std::vector<bspline::BsplineSpace1D<T>>&): The second operand's.
///     repeated (std::size_t): A direction whose breakpoints one operand repeats once more, as a
///         derivative does; none by default.
template <class T>
std::vector<ProductDirection> product_directions(
    const std::vector<bspline::BsplineSpace1D<T>>& f,
    const std::vector<bspline::BsplineSpace1D<T>>& g,
    std::size_t repeated = std::numeric_limits<std::size_t>::max()) {
  std::vector<ProductDirection> out;
  out.reserve(f.size());
  for (std::size_t d = 0; d < f.size(); ++d) {
    const double tol = (std::max)(f[d].tolerance(), g[d].tolerance());
    ProductDirection& direction = out.emplace_back(f[d].degree(), g[d].degree());
    const double r = direction.p + direction.q;
    for (const std::int64_t m : bspline::detail::product_mesh<T>(f[d], g[d], tol).product) {
      const double mult = static_cast<double>(m) + (d == repeated ? 1.0 : 0.0);
      direction.add_breakpoints(1.0, (std::min)(mult, r + 1.0), (std::max)(r - mult, 0.0));
    }
  }
  return out;
}

/// Work of one `bspline::detail::multiply_open_nonrational` with `cols` columns, for the GIL
/// decision only:
///
///  - for every element of the product mesh, a multiplication and an addition for each pair of the
///    operands' coefficients there and each column (`bezier::bernstein_product`), the copies of the
///    two boxes read and the one written, and `element_buffer_ops`;
///  - for every direction, the Givens QR of its projection onto the minimal knots. With `r` the
///    product's degree there, the Bezier form repeats each breakpoint of multiplicity `m < r`
///    another `k = r - m` times, which replaces `k + 1` minimal coefficients by `2 k + 1`: row `t`
///    of that block of the refinement matrix is nonzero in its columns `max(0, t - k)` to
///    `min(t, k)`. The QR takes the rows in order, so row `t <= k` is rotated against the `t` rows
///    already in place and each later one against the `2 k + 1 - t` its run reaches, `k (k + 1)`
///    rotations in all; the blocks of two breakpoints that overlap only widen the runs. A rotation
///    makes four multiplications, their two sums left out, for each entry of the band, at least
///    `k + 1` wide, and of the right-hand side, whose columns are `cols` times the other
///    directions' minimal extents.
///
/// A lower bound but for the heuristic term, on control points and knots that are finite: it leaves
/// out the insertion that brings the operands to Bezier form, the forming of the projection and its
/// back substitution.
double product_ops(const std::vector<ProductDirection>& directions, double cols) {
  double elements = 1.0;
  double box_f = cols;
  double box_g = cols;
  double box_h = cols;
  double points = 1.0;  // of the minimal product net
  for (const ProductDirection& d : directions) {
    elements *= d.elements;
    box_f *= d.p + 1.0;
    box_g *= d.q + 1.0;
    box_h *= d.p + d.q + 1.0;
    points *= d.extent;
  }
  double ops = elements * (2.0 * box_f * box_g / cols + box_f + box_g + box_h + element_buffer_ops);
  for (const ProductDirection& d : directions) {
    ops += 4.0 * (d.entries + d.rotations * cols * points / d.extent);
  }
  return ops;
}

/// Whether `products` products of operands on these spaces, of at most `cols` columns, can reach
/// `gil_release_min_ops` by `product_ops`, read off their degrees and numbers of knots alone.
///
/// The mesh has at most as many interior breakpoints as the operands have knots, `product_ops`
/// counts each as repeated at most `r + 1` times and brought to Bezier form by at most `r` more
/// copies, and it grows with each of these counts: its value at the most of each bounds it from
/// above. So a call this bound shows to be short is told without forming the mesh, which would cost
/// a small product a measurable part of its time. A bound that overflows counts as long. False for
/// spaces of different dimension, which every call refuses.
template <class T>
bool products_may_be_long(const bspline::BsplineSpace<T>& f, const bspline::BsplineSpace<T>& g,
                          double cols, double products) {
  if (f.dim() != g.dim()) {
    return false;
  }
  std::vector<ProductDirection> most;
  most.reserve(f.dim());
  for (std::size_t d = 0; d < f.dim(); ++d) {
    const bspline::BsplineSpace1D<T>& a = f.spaces()[d];
    const bspline::BsplineSpace1D<T>& b = g.spaces()[d];
    ProductDirection& direction = most.emplace_back(a.degree(), b.degree());
    const double r = direction.p + direction.q;
    direction.add_breakpoints(static_cast<double>(a.knots().size() + b.knots().size()), r + 1.0, r);
  }
  return !(products * product_ops(most, cols) < gil_release_min_ops);  // so for a NaN too
}

/// Work of `multiply`, for the GIL decision only: `product_ops` of the product, or for a rational
/// one of its numerator and of its weight, which are multiplied apart. It leaves out the opening of
/// the operands and the conversion of the result to a periodic or unclamped direction. Zero for the
/// operands the call refuses before any product: of different dimension or rank, on different
/// domains, or periodic in a direction whose product cannot be.
template <class T>
double multiply_ops(const bspline::Bspline<T>& f, const bspline::Bspline<T>& g) {
  if (f.dim() != g.dim() || f.rank() != g.rank()) {
    return 0.0;
  }
  const bspline::BsplineSpace<T> space_f = f.space();
  const bspline::BsplineSpace<T> space_g = g.space();
  for (std::size_t d = 0; d < f.dim(); ++d) {
    const bspline::BsplineSpace1D<T>& a = space_f.spaces()[d];
    const bspline::BsplineSpace1D<T>& b = space_g.spaces()[d];
    const double tol = (std::max)(a.tolerance(), b.tolerance());
    const auto [a0, a1] = a.domain();
    const auto [b0, b1] = b.domain();
    if (std::abs(static_cast<double>(a0) - static_cast<double>(b0)) > tol ||
        std::abs(static_cast<double>(a1) - static_cast<double>(b1)) > tol) {
      return 0.0;
    }
    const std::int64_t r = static_cast<std::int64_t>(a.degree()) + b.degree();
    if (a.periodic() && b.periodic() && r > 0 &&
        bspline::detail::periodic_product_seam<T>(a, b) > r) {
      return 0.0;
    }
  }
  const std::vector<ProductDirection> directions =
      product_directions<T>(space_f.spaces(), space_g.spaces());
  const double ops = product_ops(directions, static_cast<double>(f.rank()));
  return f.rational() || g.rational() ? ops + product_ops(directions, 1.0) : ops;
}

/// Work of `derivative_rational`, for the GIL decision only: `product_ops` of the square of the
/// weight and of the two products of the numerator, whose derivative factors repeat each interior
/// knot of `direction` once more. It leaves out the derivatives, their refinement to a common
/// space, the opening of a periodic direction and its closing. Zero for the arguments the call
/// refuses before any work: a non-rational B-spline, a direction out of range, one of degree 0, or
/// a periodic one whose seam repeats as often as its degree.
template <class T>
double derivative_rational_ops(const bspline::Bspline<T>& b, long long direction) {
  if (!b.rational() || direction < 0 || direction >= static_cast<long long>(b.dim())) {
    return 0.0;
  }
  const auto d = static_cast<std::size_t>(direction);
  const bspline::BsplineSpace<T> whole = b.space();
  const bspline::BsplineSpace1D<T>& s = whole.spaces()[d];
  if (s.degree() < 1 ||
      (s.periodic() &&
       bspline::detail::boundary_multiplicities<T>(s, s.tolerance()).start >= s.degree())) {
    return 0.0;
  }
  const double weight = product_ops(product_directions<T>(whole.spaces(), whole.spaces()), 1.0);
  const double numerator = product_ops(product_directions<T>(whole.spaces(), whole.spaces(), d),
                                       static_cast<double>(b.rank()));
  return weight + 2.0 * numerator;
}

template <class T>
void def_product(nb::class_<bspline::Bspline<T>>& cls) {
  using B = bspline::Bspline<T>;
  cls.def(
         "multiply",
         [](const B& f, const B& g) {
           // The numerator and the weight at most. Never reaches the pool.
           const bool may_be_long =
               products_may_be_long<T>(f.space(), g.space(), static_cast<double>(f.rank()), 2.0);
           const ReleaseIfLong release(may_be_long ? multiply_ops<T>(f, g) : 0.0);
           return bspline::multiply<T>(f, g);
         },
         nb::arg("other"), "The exact pointwise product, on the minimal product knot vectors.")
      .def(
          "derivative_rational",
          [](const B& b, long long direction) {
            // The square of the weight and the numerator's two products. Never reaches the pool.
            const bool may_be_long =
                products_may_be_long<T>(b.space(), b.space(), static_cast<double>(b.rank()), 3.0);
            const ReleaseIfLong release(may_be_long ? derivative_rational_ops<T>(b, direction)
                                                    : 0.0);
            return bspline::derivative_rational<T>(b, direction);
          },
          nb::arg("direction"), "The partial derivative of a rational B-spline (quotient rule).");
}

template <class T>
void def_kernels(nb::module_& m, const std::string& suffix) {
  m.def(("unique_knots_and_multiplicity_1d" + suffix).c_str(),
        [](const Vec<T>& knots, long long degree, double tol, bool in_domain) {
          const int p = saturate_degree(degree);
          const std::span<const T> k(knots.data(), knots.shape(0));
          bspline::detail::check_knots_and_degree<T>(k, p);
          bspline::KnotClasses<T> c =
              bspline::unique_knots_and_multiplicity<T>(k, p, tol, in_domain);
          NdArray<T> values({c.knots.size()}, for_overwrite);
          std::copy(c.knots.begin(), c.knots.end(), values.data());
          NdArray<std::int64_t> mults({c.multiplicities.size()}, for_overwrite);
          std::copy(c.multiplicities.begin(), c.multiplicities.end(), mults.data());
          return std::make_tuple(to_numpy(std::move(values)), to_numpy(std::move(mults)));
        },
        nb::arg("knots").noconvert(), nb::arg("degree"), nb::arg("tol"), nb::arg("in_domain"),
        "The knot classes of a raw knot vector at an explicit absolute tolerance, as `(knots, "
        "multiplicities)`.");
  m.def(("multiply_ops" + suffix).c_str(), &multiply_ops<T>, nb::arg("f"), nb::arg("g"),
        "The work estimate `multiply` releases the GIL on.");
  m.def(("derivative_rational_ops" + suffix).c_str(), &derivative_rational_ops<T>, nb::arg("b"),
        nb::arg("direction"), "The work estimate `derivative_rational` releases the GIL on.");
}

}  // namespace

void register_bspline_product(nb::module_& m) {
  // The classes exist already (register_bspline_ops runs first); their methods are bound here.
  auto f64 = nb::borrow<nb::class_<bspline::Bspline<double>>>(m.attr("BsplineF64"));
  auto f32 = nb::borrow<nb::class_<bspline::Bspline<float>>>(m.attr("BsplineF32"));
  def_product<double>(f64);
  def_product<float>(f32);
}

void register_bspline_product_testing(nb::module_& m) {
  def_kernels<double>(m, "");
  def_kernels<float>(m, "_f32");
}

}  // namespace pantr::bindings
