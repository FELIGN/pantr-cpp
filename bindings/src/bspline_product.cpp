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
///     mults (std::vector<std::int64_t>): The product's multiplicity at each interior breakpoint.
struct ProductDirection {
  double p;
  double q;
  std::vector<std::int64_t> mults;
};

/// The directions of the product of two spaces of one dimension, on the mesh the product itself
/// forms (`bspline::detail::product_mesh`). Its knot indices mean nothing for a space that is not
/// clamped, and only its multiplicities are read.
template <class T>
std::vector<ProductDirection> product_directions(const std::vector<bspline::BsplineSpace1D<T>>& f,
                                                 const std::vector<bspline::BsplineSpace1D<T>>& g) {
  std::vector<ProductDirection> out;
  out.reserve(f.size());
  for (std::size_t d = 0; d < f.size(); ++d) {
    const double tol = (std::max)(f[d].tolerance(), g[d].tolerance());
    out.push_back({static_cast<double>(f[d].degree()), static_cast<double>(g[d].degree()),
                   bspline::detail::product_mesh<T>(f[d], g[d], tol).product});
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
  std::vector<double> extents;
  extents.reserve(directions.size());
  for (const ProductDirection& d : directions) {
    const double r = d.p + d.q;
    elements *= static_cast<double>(d.mults.size()) + 1.0;
    box_f *= d.p + 1.0;
    box_g *= d.q + 1.0;
    box_h *= r + 1.0;
    double extent = r + 1.0;
    for (const std::int64_t m : d.mults) {
      extent += (std::min)(static_cast<double>(m), r + 1.0);
    }
    extents.push_back(extent);
    points *= extent;
  }
  double ops = elements * (2.0 * box_f * box_g / cols + box_f + box_g + box_h + element_buffer_ops);
  for (std::size_t d = 0; d < directions.size(); ++d) {
    const double r = directions[d].p + directions[d].q;
    const double rhs = cols * points / extents[d];
    for (const std::int64_t mult : directions[d].mults) {
      const double k = (std::max)(r - static_cast<double>(mult), 0.0);
      ops += 4.0 * k * (k + 1.0) * (k + 1.0 + rhs);
    }
  }
  return ops;
}

/// Work of `multiply`, for the GIL decision only: `product_ops` of the product, or for a rational
/// one of its numerator and of its weight, which are multiplied apart. It leaves out the opening of
/// the operands and the conversion of the result to a periodic or unclamped direction. Zero for the
/// operands the call refuses before any work: of different dimension or rank, on different domains,
/// or periodic in a direction whose product cannot be.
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
  std::vector<ProductDirection> directions = product_directions<T>(whole.spaces(), whole.spaces());
  const double weight = product_ops(directions, 1.0);
  for (std::int64_t& m : directions[d].mults) {
    ++m;
  }
  return weight + 2.0 * product_ops(directions, static_cast<double>(b.rank()));
}

template <class T>
void def_product(nb::class_<bspline::Bspline<T>>& cls) {
  using B = bspline::Bspline<T>;
  cls.def(
         "multiply",
         [](const B& f, const B& g) {
           const ReleaseIfLong release(multiply_ops<T>(f, g));  // never reaches the pool
           return bspline::multiply<T>(f, g);
         },
         nb::arg("other"), "The exact pointwise product, on the minimal product knot vectors.")
      .def(
          "derivative_rational",
          [](const B& b, long long direction) {
            const ReleaseIfLong release(derivative_rational_ops<T>(b, direction));  // as multiply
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
