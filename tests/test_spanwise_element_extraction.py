"""Tests for :class:`SpanwiseElementExtraction`.

Covers:

- Target dispatch (``bezier``, ``lagrange``, ``cardinal``) and construction
  errors (unknown target, periodic directions).
- Shape/dtype and identity-mask properties.
- Per-cell :meth:`apply` / :meth:`apply_transpose` / :meth:`apply_MT_K_M` /
  :meth:`apply_M_K_MT` against a dense reference ``kron(M_0, M_1, …)``.
- :meth:`operator` / :meth:`tabulate` round-trip consistency, including
  user-provided ``out`` arrays.
- Identity-query correctness: :attr:`is_identity`, :attr:`num_identity_elements`,
  :meth:`per_direction_identity_flags`; all three targets use structural (exact)
  identity predicates — no numerical tolerance.
- Cell-index normalization (flat int, tuple, list, ndarray; negative indices
  rejected; IndexError / ValueError / TypeError on invalid input).
- 1D spaces, and spaces of more than three directions.
- Batch :meth:`apply_many` / :meth:`apply_transpose_many` /
  :meth:`apply_MT_K_M_many` / :meth:`apply_M_K_MT_many`: round-trip match
  against per-cell :meth:`apply` for all (d, op_kind, target, dtype) combos,
  flat and per-direction index forms, user-provided ``out``/``scratch`` for all
  four variants (including bilateral), empty batch for all four variants,
  batch-size-1, aliasing rejection, wrong ``out`` shape, and validation errors
  for the batch ``scratch``.
- :func:`normalize_cell_indices`: flat-to-2D conversion, per-direction
  pass-through, negative index rejection, float input rejection, and error cases.
"""

from __future__ import annotations

import copy
import gc
import importlib
import os
import pickle
import sys
import threading
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from pantr._testing import bezier_identity_mask, lagrange_identity_mask, required_scratch_size
from pantr.basis import LagrangeVariant
from pantr.bspline import (
    BsplineSpace,
    BsplineSpace1D,
    ExtractionStructView,
    SpanwiseElementExtraction,
    make_struct_view,
)
from pantr.bspline.spanwise_element_extraction import normalize_cell_indices, operand_shape

RNG = np.random.default_rng(20260421)


def _space_2d() -> BsplineSpace:
    """Build a small 2D open-knot space with a mix of cardinal / non-cardinal intervals."""
    sp1 = BsplineSpace1D([0, 0, 0, 1, 2, 3, 4, 5, 6, 6, 6], 2)
    return BsplineSpace([sp1, sp1])


def _space_3d() -> BsplineSpace:
    """Build a small 3D space suitable for all four apply variants."""
    sp1 = BsplineSpace1D([0, 0, 0, 1, 2, 3, 3, 3], 2)
    return BsplineSpace([sp1, sp1, sp1])


def _dense_operator(
    ext: SpanwiseElementExtraction, cell_idx: int
) -> npt.NDArray[np.float32 | np.float64]:
    """Build the per-cell Kronecker operator from ``ops_1d`` without using ``__getitem__``."""
    multi = np.unravel_index(cell_idx, ext.num_intervals)
    result: npt.NDArray[np.float32 | np.float64] = ext.ops_1d[0][int(multi[0])]
    for k in range(1, ext.dim):
        result = np.kron(result, ext.ops_1d[k][int(multi[k])])
    return result


# ---------------------------------------------------------------- construction


def test_unknown_target_rejected() -> None:
    """Unknown target tags raise ValueError."""
    sp = _space_2d()
    with pytest.raises(ValueError, match="Unknown target"):
        SpanwiseElementExtraction(sp, "spline")  # type: ignore[arg-type]


def test_too_many_directions_for_the_operand_rejected() -> None:
    """33 directions of degree 1 make a two-sided operand of 2**66 entries: ``ValueError``.

    The message names the number of directions, not the 66 extents of the product.
    """
    sp1 = BsplineSpace1D([0, 0, 1, 1], 1)
    with pytest.raises(ValueError, match=r"for d = 33 directions is too large to count") as info:
        SpanwiseElementExtraction(BsplineSpace([sp1] * 33), "bezier")
    assert len(str(info.value)) < 200


def test_periodic_rejected() -> None:
    """Periodic directions raise NotImplementedError in v0."""
    sp1 = BsplineSpace1D([0, 1, 2, 3, 4, 5], 1, periodic=True)
    sp = BsplineSpace([sp1])
    with pytest.raises(NotImplementedError, match="periodic"):
        SpanwiseElementExtraction(sp, "bezier")


@pytest.mark.parametrize("target", ["bezier", "lagrange", "cardinal"])
def test_per_direction_shapes(target: str) -> None:
    """``ops_1d`` and identity masks match the space's per-direction sizes."""
    sp = _space_2d()
    ext = SpanwiseElementExtraction(sp, target)  # type: ignore[arg-type]
    assert ext.dim == 2
    assert ext.num_intervals == (6, 6)
    assert ext.num_total_intervals == 36
    assert len(ext.ops_1d) == 2
    for ops in ext.ops_1d:
        assert ops.shape == (6, 3, 3)
        assert ops.dtype == ext.dtype
    for mask in ext.is_identity_mask_1d:
        assert mask.shape == (6,)
        assert mask.dtype == np.bool_


# ---------------------------------------------------------------- identity detection


def test_cardinal_identity_structural_matches_space() -> None:
    """Cardinal identity mask equals ``BsplineSpace1D.get_cardinal_intervals``."""
    sp = _space_2d()
    ext = SpanwiseElementExtraction(sp, "cardinal")
    for space_1d, mask in zip(sp.spaces, ext.is_identity_mask_1d, strict=True):
        np.testing.assert_array_equal(mask, space_1d.get_cardinal_intervals())


@pytest.mark.parametrize(
    ("dtype", "last_supported"), [(np.float32, 8), (np.float64, 14)], ids=["f32", "f64"]
)
def test_cardinal_target_degree_cap(dtype: type[np.floating], last_supported: int) -> None:
    """The cardinal target is refused past the documented degree cap of any direction."""

    def space(degree: int) -> BsplineSpace:
        knots = [0.0] * (degree + 1) + [0.3, 1.0] + [3.0] * (degree + 1)
        low = BsplineSpace1D(np.asarray([0.0, 0.0, 1.0, 1.0], dtype=dtype), 1)
        return BsplineSpace([low, BsplineSpace1D(np.asarray(knots, dtype=dtype), degree)])

    SpanwiseElementExtraction(space(last_supported), "cardinal")
    with pytest.raises(ValueError, match=rf"degree {last_supported + 1} is outside"):
        SpanwiseElementExtraction(space(last_supported + 1), "cardinal")


def test_bezier_c0_space_is_structurally_identity_everywhere() -> None:
    """A C⁻¹ (Bézier) space has identity Bézier extraction on every element."""
    sp1 = BsplineSpace1D([0, 0, 0, 1, 1, 1, 2, 2, 2], 2)
    sp = BsplineSpace([sp1, sp1])
    ext = SpanwiseElementExtraction(sp, "bezier")
    for mask in ext.is_identity_mask_1d:
        assert mask.all()
    assert ext.is_identity_at(0)
    assert ext.num_identity_elements == ext.num_total_intervals


def test_bezier_partial_identity_integration() -> None:
    """SpanwiseElementExtraction reports partial identity for a mixed-multiplicity space."""
    # degree 2; in-domain mults [3, 3, 2, 3] → elements 0 is identity, 1 and 2 are not
    sp1 = BsplineSpace1D([0, 0, 0, 1, 1, 1, 2, 2, 3, 3, 3], 2)
    sp = BsplineSpace([sp1])
    ext = SpanwiseElementExtraction(sp, "bezier")
    assert ext.is_identity_at(0)
    assert not ext.is_identity_at(1)
    assert not ext.is_identity_at(2)
    assert ext.num_identity_elements == 1
    assert not ext.is_identity
    # Verify apply on identity element returns the input unchanged
    v = RNG.standard_normal(ext.input_shape_per_dir[0]).astype(ext.dtype)
    result = ext.apply(v, 0)
    np.testing.assert_array_equal(result, v)


def test_bezier_structural_identity_mask_only_at_full_multiplicity_knots() -> None:
    """Bezier identity holds only at elements whose boundary knots have mult >= degree+1."""
    # degree 2; boundaries 0 (mult 3) and 4 (mult 3), interior: 1 (mult 2), 2 (mult 3), 3 (mult 2)
    # multiplicities (in-domain): [3, 2, 3, 2, 3]
    # element 0: mults (3,2) → False; element 1: (2,3) → False
    # element 2: (3,2) → False; element 3: (2,3) → False
    sp1 = BsplineSpace1D([0, 0, 0, 1, 1, 2, 2, 2, 3, 3, 4, 4, 4], 2)
    mask = bezier_identity_mask(sp1)
    assert not mask.any()

    # Fully C⁻¹ space: all interior knots have mult = degree+1 = 3
    sp2 = BsplineSpace1D([0, 0, 0, 1, 1, 1, 2, 2, 2], 2)
    mask2 = bezier_identity_mask(sp2)
    assert mask2.all()

    # Smooth space (mult 1 everywhere): no identity
    sp3 = BsplineSpace1D([0, 0, 0, 1, 2, 3, 3, 3], 2)
    mask3 = bezier_identity_mask(sp3)
    assert not mask3.any()


def test_bezier_structural_identity_mask_partial() -> None:
    """Bezier identity mask is selectively True when only some elements are fully isolated."""
    # degree 2; knots [0,0,0,1,1,1,2,2,3,3,3] → in-domain mults [3, 3, 2, 3]
    # element 0 [0,1]: (3,3) → True; element 1 [1,2]: (3,2) → False; element 2 [2,3]: (2,3) → False
    sp1 = BsplineSpace1D([0, 0, 0, 1, 1, 1, 2, 2, 3, 3, 3], 2)
    mask = bezier_identity_mask(sp1)
    expected = np.array([True, False, False])
    np.testing.assert_array_equal(mask, expected)


def test_bezier_structural_identity_mask_degree0() -> None:
    """Degree-0 space: threshold is 1, every knot qualifies, so all elements are identity."""
    sp1 = BsplineSpace1D([0, 1, 2, 3], 0)
    mask = bezier_identity_mask(sp1)
    assert mask.all()
    assert len(mask) == sp1.num_intervals


def test_lagrange_structural_identity_degree0_all_identity() -> None:
    """Lagrange degree-0 space: every element is identity, regardless of variant."""
    sp1 = BsplineSpace1D([0, 1, 2, 3], 0)
    for variant in LagrangeVariant:
        mask = lagrange_identity_mask(sp1, variant)
        assert mask.all()
        assert len(mask) == sp1.num_intervals


def test_lagrange_extraction_of_a_degree0_space_is_identity() -> None:
    """The Lagrange target builds on a degree-0 space, every element the 1x1 identity (#11)."""
    space = BsplineSpace([BsplineSpace1D([0, 1, 2, 3], 0)])
    for variant in LagrangeVariant:
        ext = SpanwiseElementExtraction(space, "lagrange", lagrange_variant=variant)
        assert ext.is_identity
        assert ext.num_identity_elements == space.num_total_intervals


def test_lagrange_structural_identity_smooth_space_never_identity() -> None:
    """Smooth spaces are never Lagrange-identity regardless of degree or variant."""
    for degree in (1, 2, 3):
        # The interior knots are 1 and 2; 3 belongs to the clamp, and listing it here
        # as well gave the last class `degree + 2` knots, which is a space whose basis
        # does not sum to one at that end and is now refused at construction.
        knots = [0.0] * (degree + 1) + [1.0, 2.0] + [3.0] * (degree + 1)
        sp1 = BsplineSpace1D(knots, degree)
        for variant in LagrangeVariant:
            mask = lagrange_identity_mask(sp1, variant)
            assert not mask.any(), f"degree {degree}, variant {variant} should yield no identity"


def test_lagrange_structural_identity_degree1_c_minus1_equispaced() -> None:
    """Degree-1 EQUISPACES/GLL: lagr_to_bzr == I, so C⁻¹ elements are identity."""
    # For degree 1 the Lagrange nodes {0, 1} coincide with Bernstein abscissae → lagr_to_bzr = I
    sp1 = BsplineSpace1D([0, 0, 1, 1, 2, 2, 3, 3], 1)
    for variant in (LagrangeVariant.EQUISPACES, LagrangeVariant.GAUSS_LOBATTO_LEGENDRE):
        mask = lagrange_identity_mask(sp1, variant)
        assert mask.all(), f"C⁻¹ degree-1 space should be all-identity for variant {variant}"


def test_lagrange_structural_identity_degree2_never_identity() -> None:
    """Degree-2 spaces are never Lagrange-identity regardless of variant or knot vector."""
    sp1 = BsplineSpace1D([0, 0, 0, 1, 1, 1, 2, 2, 2], 2)  # C⁻¹, so bezier is identity
    for variant in LagrangeVariant:
        mask = lagrange_identity_mask(sp1, variant)
        assert not mask.any(), f"degree-2 should yield no identity for variant {variant}"


def test_identity_tol_kwarg_removed() -> None:
    """Passing ``identity_tol`` raises ``TypeError`` (parameter no longer exists)."""
    sp = _space_2d()
    with pytest.raises(TypeError):
        SpanwiseElementExtraction(sp, "bezier", identity_tol=1e-10)  # type: ignore[call-arg]


# ---------------------------------------------------------------- apply correctness


@pytest.mark.parametrize("target", ["bezier", "lagrange", "cardinal"])
@pytest.mark.parametrize("cell_idx", [0, 5, 20, 35])
def test_apply_matches_dense_kron(target: str, cell_idx: int) -> None:
    """``apply`` matches ``kron(M_0, M_1) @ v`` for assorted cells."""
    sp = _space_2d()
    ext = SpanwiseElementExtraction(sp, target)  # type: ignore[arg-type]
    n_in = int(np.prod(ext.input_shape_per_dir))
    v = RNG.standard_normal(n_in).astype(ext.dtype)
    result = ext.apply(v, cell_idx)
    expected = _dense_operator(ext, cell_idx) @ v
    np.testing.assert_allclose(result, expected, atol=1e-12)


@pytest.mark.parametrize("target", ["bezier", "lagrange", "cardinal"])
def test_apply_transpose_matches_dense(target: str) -> None:
    """``apply_transpose`` matches ``M.T @ v``."""
    sp = _space_2d()
    ext = SpanwiseElementExtraction(sp, target)  # type: ignore[arg-type]
    n_out = int(np.prod(ext.output_shape_per_dir))
    v = RNG.standard_normal(n_out).astype(ext.dtype)
    result = ext.apply_transpose(v, 7)
    expected = _dense_operator(ext, 7).T @ v
    np.testing.assert_allclose(result, expected, atol=1e-12)


@pytest.mark.parametrize("target", ["bezier", "lagrange", "cardinal"])
def test_apply_MT_K_M_matches_dense(target: str) -> None:
    """``apply_MT_K_M`` matches ``M.T @ K @ M``."""
    sp = _space_2d()
    ext = SpanwiseElementExtraction(sp, target)  # type: ignore[arg-type]
    n_out = int(np.prod(ext.output_shape_per_dir))
    K = RNG.standard_normal((n_out, n_out)).astype(ext.dtype)
    result = ext.apply_MT_K_M(K, 12)
    M = _dense_operator(ext, 12)
    expected = M.T @ K @ M
    np.testing.assert_allclose(result, expected, atol=1e-11)


@pytest.mark.parametrize("target", ["bezier", "lagrange", "cardinal"])
def test_apply_M_K_MT_matches_dense(target: str) -> None:
    """``apply_M_K_MT`` matches ``M @ K @ M.T``."""
    sp = _space_2d()
    ext = SpanwiseElementExtraction(sp, target)  # type: ignore[arg-type]
    n_in = int(np.prod(ext.input_shape_per_dir))
    K = RNG.standard_normal((n_in, n_in)).astype(ext.dtype)
    result = ext.apply_M_K_MT(K, (2, 3))
    M = _dense_operator(ext, int(np.ravel_multi_index((2, 3), ext.num_intervals)))
    expected = M @ K @ M.T
    np.testing.assert_allclose(result, expected, atol=1e-11)


def test_apply_3d_matches_dense() -> None:
    """Sanity check for d=3: apply and bilateral variants match dense references."""
    sp = _space_3d()
    ext = SpanwiseElementExtraction(sp, "bezier")
    cell = (1, 2, 0)
    flat = int(np.ravel_multi_index(cell, ext.num_intervals))

    n_in = int(np.prod(ext.input_shape_per_dir))
    n_out = int(np.prod(ext.output_shape_per_dir))
    v = RNG.standard_normal(n_in).astype(ext.dtype)
    M = _dense_operator(ext, flat)
    np.testing.assert_allclose(ext.apply(v, cell), M @ v, atol=1e-11)

    w = RNG.standard_normal(n_out).astype(ext.dtype)
    np.testing.assert_allclose(ext.apply_transpose(w, flat), M.T @ w, atol=1e-11)

    K = RNG.standard_normal((n_out, n_out)).astype(ext.dtype)
    np.testing.assert_allclose(ext.apply_MT_K_M(K, flat), M.T @ K @ M, atol=1e-10)
    K2 = RNG.standard_normal((n_in, n_in)).astype(ext.dtype)
    np.testing.assert_allclose(ext.apply_M_K_MT(K2, flat), M @ K2 @ M.T, atol=1e-10)


def test_apply_accepts_user_out_and_scratch() -> None:
    """User-provided ``out`` and ``scratch`` are written into and returned."""
    sp = _space_2d()
    ext = SpanwiseElementExtraction(sp, "bezier")
    n_in = int(np.prod(ext.input_shape_per_dir))
    n_out = int(np.prod(ext.output_shape_per_dir))
    v = RNG.standard_normal(n_in).astype(ext.dtype)
    out = np.zeros(n_out, dtype=ext.dtype)
    scratch = np.zeros(4 * n_out * n_in, dtype=ext.dtype)
    result = ext.apply(v, 0, out=out, scratch=scratch)
    assert result is out
    np.testing.assert_allclose(result, _dense_operator(ext, 0) @ v, atol=1e-12)


# ---------------------------------------------------------------- operator / tabulate


@pytest.mark.parametrize("target", ["bezier", "lagrange", "cardinal"])
def test_operator_matches_kron(target: str) -> None:
    """``operator(cell)`` equals the explicit Kronecker product at that cell."""
    sp = _space_2d()
    ext = SpanwiseElementExtraction(sp, target)  # type: ignore[arg-type]
    for cell in (0, 3, 17, 35):
        np.testing.assert_allclose(ext.operator(cell), _dense_operator(ext, cell), atol=1e-12)


def test_tabulate_has_correct_shape_and_matches_per_cell_operator() -> None:
    """``tabulate()`` stacks per-cell operators in row-major order."""
    sp = _space_2d()
    ext = SpanwiseElementExtraction(sp, "lagrange")
    stacked = ext.tabulate()
    n_out = int(np.prod(ext.output_shape_per_dir))
    n_in = int(np.prod(ext.input_shape_per_dir))
    assert stacked.shape == (ext.num_total_intervals, n_out, n_in)
    for flat in range(ext.num_total_intervals):
        np.testing.assert_allclose(stacked[flat], ext.operator(flat), atol=1e-12)


def test_lagrange_variant_is_respected() -> None:
    """Different Lagrange variants produce different operators.

    Uses degree ≥ 3 because for degree ≤ 2 the equispaced and GLL point sets
    coincide, so the resulting extraction operators are identical.
    """
    sp1 = BsplineSpace1D([0, 0, 0, 0, 1, 2, 3, 3, 3, 3], 3)
    sp = BsplineSpace([sp1, sp1])
    eq = SpanwiseElementExtraction(sp, "lagrange", lagrange_variant=LagrangeVariant.EQUISPACES)
    gll = SpanwiseElementExtraction(
        sp, "lagrange", lagrange_variant=LagrangeVariant.GAUSS_LOBATTO_LEGENDRE
    )
    assert not np.allclose(eq.ops_1d[0], gll.ops_1d[0])


# ---------------------------------------------------------------- iteration / indexing


def test_len_and_iter_yield_per_cell_entries() -> None:
    """``len`` and ``__iter__`` match ``num_total_intervals`` and ``__getitem__``."""
    sp = _space_2d()
    ext = SpanwiseElementExtraction(sp, "bezier")
    assert len(ext) == ext.num_total_intervals
    items = list(ext)
    assert len(items) == ext.num_total_intervals
    for flat, (ops, flags) in enumerate(items):
        ref_ops, ref_flags = ext[flat]
        assert flags == ref_flags
        for M, M_ref in zip(ops, ref_ops, strict=True):
            np.testing.assert_array_equal(M, M_ref)


def test_cell_index_accepts_flat_and_multi() -> None:
    """Flat ``int``, tuple, list, and ndarray indices are all accepted."""
    sp = _space_2d()
    ext = SpanwiseElementExtraction(sp, "bezier")
    multi = (4, 1)
    flat = int(np.ravel_multi_index(multi, ext.num_intervals))
    ops_flat, _ = ext[flat]
    ops_tuple, _ = ext[multi]
    ops_list, _ = ext[[4, 1]]
    ops_arr, _ = ext[np.array(multi)]
    for a, b, c, d in zip(ops_flat, ops_tuple, ops_list, ops_arr, strict=True):
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(a, c)
        np.testing.assert_array_equal(a, d)


def test_cell_index_out_of_range() -> None:
    """Out-of-range flat and per-direction indices raise IndexError."""
    sp = _space_2d()
    ext = SpanwiseElementExtraction(sp, "bezier")
    with pytest.raises(IndexError):
        ext.is_identity_at(ext.num_total_intervals)
    with pytest.raises(IndexError):
        ext.is_identity_at((6, 0))


def test_cell_index_wrong_length() -> None:
    """Per-direction index with wrong length raises ValueError."""
    sp = _space_2d()
    ext = SpanwiseElementExtraction(sp, "bezier")
    with pytest.raises(ValueError, match="length"):
        ext.is_identity_at((0, 1, 2))


def test_cell_index_wrong_type() -> None:
    """Non-int, non-sequence cell indices raise TypeError."""
    sp = _space_2d()
    ext = SpanwiseElementExtraction(sp, "bezier")
    with pytest.raises(TypeError):
        ext.is_identity_at("0")  # type: ignore[arg-type]


# ---------------------------------------------------------------- operand_shape helper


def test_operand_shape_returns_vector_and_matrix_shapes() -> None:
    """``operand_shape`` returns the expected vector/matrix shapes per ``op_kind``."""
    sp = _space_2d()
    ext = SpanwiseElementExtraction(sp, "bezier")
    n_in = int(np.prod(ext.input_shape_per_dir))
    n_out = int(np.prod(ext.output_shape_per_dir))
    assert operand_shape(ext, "apply") == ((n_in,), (n_out,))
    assert operand_shape(ext, "apply_T") == ((n_out,), (n_in,))
    assert operand_shape(ext, "MT_K_M") == ((n_out, n_out), (n_in, n_in))
    assert operand_shape(ext, "M_K_MT") == ((n_in, n_in), (n_out, n_out))


# ---------------------------------------------------------------- identity queries (extended)


def test_is_identity_property_true_for_c0_bezier() -> None:
    """``is_identity`` is ``True`` when every element has an identity operator."""
    sp1 = BsplineSpace1D([0, 0, 0, 1, 1, 1, 2, 2, 2], 2)
    sp = BsplineSpace([sp1, sp1])
    ext = SpanwiseElementExtraction(sp, "bezier")
    assert ext.is_identity


def test_is_identity_property_false_for_smooth_space() -> None:
    """``is_identity`` is ``False`` when some elements have non-identity operators."""
    sp = _space_2d()
    ext = SpanwiseElementExtraction(sp, "bezier")
    assert not ext.is_identity


def test_num_identity_elements_formula_is_product_not_sum() -> None:
    """``num_identity_elements`` uses the tensor-product formula, not a sum."""
    sp = _space_2d()
    ext = SpanwiseElementExtraction(sp, "cardinal")
    counts = [int(np.count_nonzero(m)) for m in ext.is_identity_mask_1d]
    assert ext.num_identity_elements == counts[0] * counts[1]
    # Meaningful only when there is more than one identity interval per direction
    assert all(c > 1 for c in counts), "space must have >1 identity per direction"


def test_per_direction_identity_flags_matches_mask_lookup() -> None:
    """``per_direction_identity_flags`` matches per-direction mask lookup for every cell."""
    sp = _space_2d()
    ext = SpanwiseElementExtraction(sp, "cardinal")
    for flat in range(ext.num_total_intervals):
        multi = np.unravel_index(flat, ext.num_intervals)
        expected = tuple(
            bool(m[int(i)]) for m, i in zip(ext.is_identity_mask_1d, multi, strict=True)
        )
        assert ext.per_direction_identity_flags(flat) == expected
        assert ext.per_direction_identity_flags(tuple(int(i) for i in multi)) == expected


# ---------------------------------------------------------------- operator / tabulate (extended)


def test_operator_accepts_user_out() -> None:
    """User-provided ``out`` to ``operator`` is written into and returned."""
    sp = _space_2d()
    ext = SpanwiseElementExtraction(sp, "bezier")
    n_out = int(np.prod(ext.output_shape_per_dir))
    n_in = int(np.prod(ext.input_shape_per_dir))
    out = np.zeros((n_out, n_in), dtype=ext.dtype)
    result = ext.operator(7, out=out)
    assert result is out
    np.testing.assert_allclose(result, _dense_operator(ext, 7), atol=1e-12)


def test_tabulate_accepts_user_out() -> None:
    """User-provided ``out`` to ``tabulate`` is written into and returned."""
    sp = _space_2d()
    ext = SpanwiseElementExtraction(sp, "bezier")
    n_out = int(np.prod(ext.output_shape_per_dir))
    n_in = int(np.prod(ext.input_shape_per_dir))
    out = np.zeros((ext.num_total_intervals, n_out, n_in), dtype=ext.dtype)
    result = ext.tabulate(out=out)
    assert result is out
    for flat in range(ext.num_total_intervals):
        np.testing.assert_allclose(result[flat], _dense_operator(ext, flat), atol=1e-12)


# ---------------------------------------------------------------- 1D spaces


def test_1d_space_apply_matches_dense() -> None:
    """A 1D space (dim=1) works correctly for all four apply variants."""
    sp1 = BsplineSpace1D([0, 0, 0, 1, 2, 3, 3, 3], 2)
    sp = BsplineSpace([sp1])
    ext = SpanwiseElementExtraction(sp, "bezier")
    assert ext.dim == 1
    n_in = ext.input_shape_per_dir[0]
    n_out = ext.output_shape_per_dir[0]
    for cell in range(ext.num_total_intervals):
        M = ext.ops_1d[0][cell]
        v = RNG.standard_normal(n_in).astype(ext.dtype)
        np.testing.assert_allclose(ext.apply(v, cell), M @ v, atol=1e-12)
        w = RNG.standard_normal(n_out).astype(ext.dtype)
        np.testing.assert_allclose(ext.apply_transpose(w, cell), M.T @ w, atol=1e-12)
        K = RNG.standard_normal((n_out, n_out)).astype(ext.dtype)
        np.testing.assert_allclose(ext.apply_MT_K_M(K, cell), M.T @ K @ M, atol=1e-11)
        K2 = RNG.standard_normal((n_in, n_in)).astype(ext.dtype)
        np.testing.assert_allclose(ext.apply_M_K_MT(K2, cell), M @ K2 @ M.T, atol=1e-11)


# ---------------------------------------------------------------- dim > 3


def _space_nd(d: int) -> BsplineSpace:
    """A small ``d``-dimensional space (degree 2, four elements per direction)."""
    sp1 = BsplineSpace1D([0, 0, 0, 1, 2, 3, 3, 3], 2)
    return BsplineSpace([sp1] * d)


@pytest.mark.parametrize("d", [4, 5])
@pytest.mark.parametrize("target", ["bezier", "cardinal"])
def test_more_than_three_directions_apply(d: int, target: str) -> None:
    """Any dimension works: all four apply variants match the dense Kronecker reference.

    Main supported ``d in {1, 2, 3}`` and raised ``NotImplementedError`` for the rest.
    """
    ext = SpanwiseElementExtraction(_space_nd(d), target)  # type: ignore[arg-type]
    assert ext.dim == d
    cell = tuple([1] * d)
    flat = int(np.ravel_multi_index(cell, ext.num_intervals))
    n_in = int(np.prod(ext.input_shape_per_dir))
    n_out = int(np.prod(ext.output_shape_per_dir))
    M = ext.operator(flat)
    assert M.shape == (n_out, n_in)
    v = RNG.standard_normal(n_in)
    np.testing.assert_allclose(ext.apply(v, cell), M @ v, atol=1e-11)
    w = RNG.standard_normal(n_out)
    np.testing.assert_allclose(ext.apply_transpose(w, flat), M.T @ w, atol=1e-11)
    K = RNG.standard_normal((n_out, n_out))
    np.testing.assert_allclose(ext.apply_MT_K_M(K, flat), M.T @ K @ M, atol=1e-9)
    K2 = RNG.standard_normal((n_in, n_in))
    np.testing.assert_allclose(ext.apply_M_K_MT(K2, flat), M @ K2 @ M.T, atol=1e-9)


def test_more_than_three_directions_apply_many() -> None:
    """The batch applies of a 4D space match the one-cell applies."""
    ext = SpanwiseElementExtraction(_space_nd(4), "bezier")
    n_in = int(np.prod(ext.input_shape_per_dir))
    n_out = int(np.prod(ext.output_shape_per_dir))
    flat = np.array([0, 17, 40, ext.num_total_intervals - 1])
    v = RNG.standard_normal((flat.size, n_in))
    out = ext.apply_many(v, flat)
    assert out.shape == (flat.size, n_out)
    for c, f in enumerate(flat):
        np.testing.assert_allclose(out[c], ext.apply(v[c], int(f)), atol=1e-12)


# ---------------------------------------------------------------- negative indices


def test_negative_flat_index_rejected() -> None:
    """Negative flat indices raise IndexError (Python-style wrap-around is not supported)."""
    sp = _space_2d()
    ext = SpanwiseElementExtraction(sp, "bezier")
    with pytest.raises(IndexError):
        ext.is_identity_at(-1)


def test_negative_per_direction_index_rejected() -> None:
    """Negative per-direction indices raise IndexError."""
    sp = _space_2d()
    ext = SpanwiseElementExtraction(sp, "bezier")
    with pytest.raises(IndexError):
        ext.is_identity_at((-1, 0))


# ---------------------------------------------------------------- normalize_cell_indices


def test_normalize_flat_indices_converts_to_2d() -> None:
    """Flat 1-D indices are converted to per-direction 2-D array correctly."""
    num_intervals = (4, 5)
    flat = np.array([0, 1, 9, 19])
    result = normalize_cell_indices(flat, num_intervals)
    assert result.shape == (4, 2)
    for i, f in enumerate(flat):
        expected = np.unravel_index(f, num_intervals)
        np.testing.assert_array_equal(result[i], expected)


def test_normalize_2d_indices_passthrough() -> None:
    """2-D per-direction indices are returned as a numpy array unchanged."""
    num_intervals = (3, 4, 2)
    idx = np.array([[0, 1, 0], [2, 3, 1]])
    result = normalize_cell_indices(idx, num_intervals)
    assert result.shape == (2, 3)
    np.testing.assert_array_equal(result, idx)


def test_normalize_list_of_flat_indices() -> None:
    """A plain Python list of flat integers is accepted."""
    num_intervals = (6, 6)
    result = normalize_cell_indices([0, 7, 35], num_intervals)
    assert result.shape == (3, 2)


def test_normalize_empty_batch() -> None:
    """An empty batch produces a (0, d) output array."""
    result = normalize_cell_indices(np.array([], dtype=np.intp), (3, 4))
    assert result.shape == (0, 2)


def test_normalize_flat_out_of_range() -> None:
    """Flat indices outside [0, total) raise IndexError."""
    with pytest.raises(IndexError, match="Flat cell indices"):
        normalize_cell_indices(np.array([12]), (3, 4))  # 3*4=12, so 12 is OOB


def test_normalize_negative_flat_index_raises() -> None:
    """Negative flat indices raise IndexError."""
    with pytest.raises(IndexError, match="Flat cell indices"):
        normalize_cell_indices(np.array([-1]), (3, 4))


def test_normalize_per_direction_out_of_range() -> None:
    """Per-direction indices outside per-direction bounds raise IndexError."""
    with pytest.raises(IndexError, match="cell_indices"):
        normalize_cell_indices(np.array([[3, 0]]), (3, 4))  # dir-0 max is 2


def test_normalize_float_input_raises() -> None:
    """Float cell_indices raise TypeError."""
    with pytest.raises(TypeError, match="integers"):
        normalize_cell_indices(np.array([0.0, 1.5, 2.9]), (3, 4))


def test_normalize_wrong_ndim_raises() -> None:
    """3-D or 0-D input raises ValueError."""
    with pytest.raises(ValueError, match="ndim"):
        normalize_cell_indices(np.zeros((2, 3, 4), dtype=np.intp), (3, 4))


def test_normalize_wrong_d_raises() -> None:
    """2-D input with wrong number of columns raises ValueError."""
    with pytest.raises(ValueError, match="shape"):
        normalize_cell_indices(np.array([[0, 1, 0]]), (3, 4))  # 3 cols but d=2


# ---------------------------------------------------------------- batch apply helpers


def _space_1d() -> BsplineSpace:
    """Small 1D space for batch d=1 tests."""
    sp1 = BsplineSpace1D([0, 0, 0, 1, 2, 3, 3, 3], 2)
    return BsplineSpace([sp1])


_BATCH_SPACES = [
    pytest.param(1, _space_1d, id="1-sp0"),
    pytest.param(2, _space_2d, id="2-sp1"),
    pytest.param(3, _space_3d, id="3-sp2"),
]

_OP_KINDS = ["apply", "apply_T", "MT_K_M", "M_K_MT"]
_TARGETS = ["bezier", "lagrange", "cardinal"]


def _batch_method(ext: SpanwiseElementExtraction, op_kind: str) -> Any:
    """Return the batch method corresponding to op_kind."""
    if op_kind == "apply":
        return ext.apply_many
    if op_kind == "apply_T":
        return ext.apply_transpose_many
    if op_kind == "MT_K_M":
        return ext.apply_MT_K_M_many
    return ext.apply_M_K_MT_many


def _per_cell_method(ext: SpanwiseElementExtraction, op_kind: str) -> Any:
    """Return the per-cell method corresponding to op_kind."""
    if op_kind == "apply":
        return ext.apply
    if op_kind == "apply_T":
        return ext.apply_transpose
    if op_kind == "MT_K_M":
        return ext.apply_MT_K_M
    return ext.apply_M_K_MT


# ---------------------------------------------------------------- batch correctness


@pytest.mark.parametrize("target", _TARGETS)
@pytest.mark.parametrize("op_kind", _OP_KINDS)
@pytest.mark.parametrize(("d", "make_space"), _BATCH_SPACES)
def test_batch_apply_matches_per_cell(
    d: int,
    make_space: Callable[[], BsplineSpace],
    op_kind: str,
    target: str,
) -> None:
    """Batch apply matches per-cell apply for every (d, op_kind, target) combo."""
    ext = SpanwiseElementExtraction(make_space(), target)  # type: ignore[arg-type]
    n_in = int(np.prod(ext.input_shape_per_dir))
    n_out = int(np.prod(ext.output_shape_per_dir))
    rng = np.random.default_rng(0)
    n_cells = min(ext.num_total_intervals, 8)
    flat_idx = rng.integers(0, ext.num_total_intervals, size=n_cells)
    dt = ext.dtype

    if op_kind == "apply":
        operand = rng.standard_normal((n_cells, n_in)).astype(dt)
    elif op_kind == "apply_T":
        operand = rng.standard_normal((n_cells, n_out)).astype(dt)
    elif op_kind == "MT_K_M":
        operand = rng.standard_normal((n_cells, n_out, n_out)).astype(dt)
    else:
        operand = rng.standard_normal((n_cells, n_in, n_in)).astype(dt)

    batch_fn = _batch_method(ext, op_kind)
    per_cell_fn = _per_cell_method(ext, op_kind)
    out_batch = batch_fn(operand, flat_idx)

    for c in range(n_cells):
        ref = per_cell_fn(operand[c], int(flat_idx[c]))
        np.testing.assert_allclose(out_batch[c], ref, atol=1e-11, rtol=1e-11)


@pytest.mark.parametrize("op_kind", _OP_KINDS)
def test_batch_apply_float32_space(op_kind: str) -> None:
    """Batch apply works correctly on a float32 B-spline space."""
    knots = np.array([0, 0, 0, 1, 2, 3, 3, 3], dtype=np.float32)
    sp1 = BsplineSpace1D(knots, 2)
    sp = BsplineSpace([sp1, sp1])
    ext = SpanwiseElementExtraction(sp, "bezier")
    assert ext.dtype == np.float32
    n_in = int(np.prod(ext.input_shape_per_dir))
    n_out = int(np.prod(ext.output_shape_per_dir))
    rng = np.random.default_rng(99)
    n_cells = 4
    flat_idx = rng.integers(0, ext.num_total_intervals, size=n_cells)

    if op_kind == "apply":
        operand = rng.standard_normal((n_cells, n_in)).astype(np.float32)
    elif op_kind == "apply_T":
        operand = rng.standard_normal((n_cells, n_out)).astype(np.float32)
    elif op_kind == "MT_K_M":
        operand = rng.standard_normal((n_cells, n_out, n_out)).astype(np.float32)
    else:
        operand = rng.standard_normal((n_cells, n_in, n_in)).astype(np.float32)

    batch_fn = _batch_method(ext, op_kind)
    per_cell_fn = _per_cell_method(ext, op_kind)
    out_batch = batch_fn(operand, flat_idx)

    for c in range(n_cells):
        ref = per_cell_fn(operand[c], int(flat_idx[c]))
        np.testing.assert_allclose(out_batch[c], ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("op_kind", _OP_KINDS)
def test_batch_apply_per_direction_index_form(op_kind: str) -> None:
    """2-D per-direction cell_indices produce the same result as flat indices."""
    ext = SpanwiseElementExtraction(_space_2d(), "bezier")
    n_in = int(np.prod(ext.input_shape_per_dir))
    n_out = int(np.prod(ext.output_shape_per_dir))
    rng = np.random.default_rng(1)
    n_cells = 5
    flat = rng.integers(0, ext.num_total_intervals, size=n_cells)
    multi = np.stack(np.unravel_index(flat, ext.num_intervals), axis=1)

    if op_kind == "apply":
        operand = rng.standard_normal((n_cells, n_in))
    elif op_kind == "apply_T":
        operand = rng.standard_normal((n_cells, n_out))
    elif op_kind == "MT_K_M":
        operand = rng.standard_normal((n_cells, n_out, n_out))
    else:
        operand = rng.standard_normal((n_cells, n_in, n_in))

    batch_fn = _batch_method(ext, op_kind)
    out_flat = batch_fn(operand, flat)
    out_multi = batch_fn(operand, multi)
    np.testing.assert_allclose(out_flat, out_multi, atol=1e-14)


@pytest.mark.parametrize("op_kind", _OP_KINDS)
def test_batch_apply_identity_pattern_shortcircuits(op_kind: str) -> None:
    """C⁰ Bézier space (all identity) gives the same result as no operator."""
    sp1 = BsplineSpace1D([0, 0, 0, 1, 1, 1, 2, 2, 2], 2)
    sp = BsplineSpace([sp1, sp1])
    ext = SpanwiseElementExtraction(sp, "bezier")
    assert ext.is_identity, "Space should have all-identity extraction"
    n_in = int(np.prod(ext.input_shape_per_dir))
    n_out = int(np.prod(ext.output_shape_per_dir))
    rng = np.random.default_rng(2)
    n_cells = 4
    flat = rng.integers(0, ext.num_total_intervals, size=n_cells)

    if op_kind in ("apply", "apply_T"):
        operand = rng.standard_normal((n_cells, n_in if op_kind == "apply" else n_out))
        out = _batch_method(ext, op_kind)(operand, flat)
        np.testing.assert_allclose(out, operand, atol=1e-12)
    elif op_kind == "MT_K_M":
        K = rng.standard_normal((n_cells, n_out, n_out))
        out = ext.apply_MT_K_M_many(K, flat)
        np.testing.assert_allclose(out, K, atol=1e-12)
    else:
        K = rng.standard_normal((n_cells, n_in, n_in))
        out = ext.apply_M_K_MT_many(K, flat)
        np.testing.assert_allclose(out, K, atol=1e-12)


# ---------------------------------------------------------------- batch edge cases / validation


def test_batch_apply_empty_batch_returns_correct_shape() -> None:
    """An empty batch (n_cells=0) returns an array with the right shape and no errors."""
    ext = SpanwiseElementExtraction(_space_2d(), "bezier")
    n_in = int(np.prod(ext.input_shape_per_dir))
    n_out = int(np.prod(ext.output_shape_per_dir))
    empty_idx = np.array([], dtype=np.intp)
    out = ext.apply_many(np.empty((0, n_in)), empty_idx)
    assert out.shape == (0, n_out)


def test_batch_apply_accepts_user_out_and_scratch() -> None:
    """User-provided ``out`` and ``scratch`` are written into and returned."""
    ext = SpanwiseElementExtraction(_space_2d(), "bezier")
    n_in = int(np.prod(ext.input_shape_per_dir))
    n_out = int(np.prod(ext.output_shape_per_dir))
    rng = np.random.default_rng(3)
    n_cells = 3
    flat = rng.integers(0, ext.num_total_intervals, size=n_cells)
    v = rng.standard_normal((n_cells, n_in))
    out = np.zeros((n_cells, n_out))
    scratch = np.zeros((n_cells, 4 * n_in * n_out))
    result = ext.apply_many(v, flat, out=out, scratch=scratch)
    assert result is out

    for c in range(n_cells):
        ref = ext.apply(v[c], int(flat[c]))
        np.testing.assert_allclose(out[c], ref, atol=1e-12)


def test_batch_apply_wrong_operand_shape_raises() -> None:
    """Wrong operand shape raises ValueError."""
    ext = SpanwiseElementExtraction(_space_2d(), "bezier")
    n_in = int(np.prod(ext.input_shape_per_dir))
    with pytest.raises(ValueError, match="shape"):
        ext.apply_many(np.zeros((3, n_in + 1)), np.array([0, 1, 2]))


def test_batch_apply_wrong_cell_indices_ndim_raises() -> None:
    """3-D cell_indices raises ValueError."""
    ext = SpanwiseElementExtraction(_space_2d(), "bezier")
    n_in = int(np.prod(ext.input_shape_per_dir))
    with pytest.raises(ValueError):
        ext.apply_many(np.zeros((1, n_in)), np.zeros((1, 1, 2), dtype=np.intp))


def test_batch_apply_out_of_range_cell_index_raises() -> None:
    """Out-of-range cell index raises IndexError."""
    ext = SpanwiseElementExtraction(_space_2d(), "bezier")
    n_in = int(np.prod(ext.input_shape_per_dir))
    with pytest.raises(IndexError):
        ext.apply_many(np.zeros((1, n_in)), np.array([ext.num_total_intervals]))


def test_batch_apply_size_one_matches_per_cell() -> None:
    """A batch of exactly one cell produces the same result as the per-cell method."""
    ext = SpanwiseElementExtraction(_space_2d(), "bezier")
    n_in = int(np.prod(ext.input_shape_per_dir))
    rng = np.random.default_rng(42)
    v = rng.standard_normal((1, n_in))
    cell = 7
    out_batch = ext.apply_many(v, np.array([cell]))
    out_single = ext.apply(v[0], cell)
    np.testing.assert_allclose(out_batch[0], out_single, atol=1e-12)


def test_batch_apply_bilateral_accepts_user_out_and_scratch() -> None:
    """User-provided ``out`` and ``scratch`` work correctly for bilateral variants."""
    ext = SpanwiseElementExtraction(_space_2d(), "bezier")
    n_in = int(np.prod(ext.input_shape_per_dir))
    n_out = int(np.prod(ext.output_shape_per_dir))
    rng = np.random.default_rng(5)
    n_cells = 3
    flat = rng.integers(0, ext.num_total_intervals, size=n_cells)

    # MT_K_M: operand (n_cells, N_out, N_out) → out (n_cells, N_in, N_in)
    K_mtk = rng.standard_normal((n_cells, n_out, n_out))
    scratch_sz = required_scratch_size(ext.input_shape_per_dir, ext.output_shape_per_dir, "MT_K_M")
    out_mtk = np.zeros((n_cells, n_in, n_in))
    scratch_mtk = np.zeros((n_cells, max(scratch_sz, 1)))
    result_mtk = ext.apply_MT_K_M_many(K_mtk, flat, out=out_mtk, scratch=scratch_mtk)
    assert result_mtk is out_mtk
    for c in range(n_cells):
        ref = ext.apply_MT_K_M(K_mtk[c], int(flat[c]))
        np.testing.assert_allclose(out_mtk[c], ref, atol=1e-11)

    # M_K_MT: operand (n_cells, N_in, N_in) → out (n_cells, N_out, N_out)
    K_mkt = rng.standard_normal((n_cells, n_in, n_in))
    scratch_sz2 = required_scratch_size(ext.input_shape_per_dir, ext.output_shape_per_dir, "M_K_MT")
    out_mkt = np.zeros((n_cells, n_out, n_out))
    scratch_mkt = np.zeros((n_cells, max(scratch_sz2, 1)))
    result_mkt = ext.apply_M_K_MT_many(K_mkt, flat, out=out_mkt, scratch=scratch_mkt)
    assert result_mkt is out_mkt
    for c in range(n_cells):
        ref = ext.apply_M_K_MT(K_mkt[c], int(flat[c]))
        np.testing.assert_allclose(out_mkt[c], ref, atol=1e-11)


def test_batch_apply_empty_batch_bilateral_shapes() -> None:
    """Empty batch returns the correct shape for all four variants."""
    ext = SpanwiseElementExtraction(_space_2d(), "bezier")
    n_in = int(np.prod(ext.input_shape_per_dir))
    n_out = int(np.prod(ext.output_shape_per_dir))
    empty = np.array([], dtype=np.intp)

    assert ext.apply_many(np.empty((0, n_in)), empty).shape == (0, n_out)
    assert ext.apply_transpose_many(np.empty((0, n_out)), empty).shape == (0, n_in)
    assert ext.apply_MT_K_M_many(np.empty((0, n_out, n_out)), empty).shape == (0, n_in, n_in)
    assert ext.apply_M_K_MT_many(np.empty((0, n_in, n_in)), empty).shape == (0, n_out, n_out)


def test_batch_apply_bilateral_aliasing_raises() -> None:
    """Passing the same array as both K and out raises ValueError."""
    ext = SpanwiseElementExtraction(_space_2d(), "bezier")
    n_out = int(np.prod(ext.output_shape_per_dir))
    n_in = int(np.prod(ext.input_shape_per_dir))
    rng = np.random.default_rng(7)
    flat = rng.integers(0, ext.num_total_intervals, size=2)

    K = rng.standard_normal((2, n_out, n_out))
    with pytest.raises(ValueError, match="alias"):
        ext.apply_MT_K_M_many(K, flat, out=K)

    K2 = rng.standard_normal((2, n_in, n_in))
    with pytest.raises(ValueError, match="alias"):
        ext.apply_M_K_MT_many(K2, flat, out=K2)


def _space_1d_square() -> BsplineSpace:
    """Degree-3 1D space on 4 intervals, where ``N_in == N_out == 4``.

    Equal input and output sizes are what make an in-place ``apply`` shape-legal in
    the first place, so this is the configuration where aliasing can actually occur.
    """
    degree, n_int = 3, 4
    knots = np.concatenate(
        [np.zeros(degree + 1), np.arange(1.0, n_int), np.full(degree + 1, float(n_int))]
    )
    return BsplineSpace([BsplineSpace1D(knots, degree)])


def test_apply_aliasing_raises() -> None:
    """``out`` aliasing the operand must raise for ``apply``/``apply_T`` too.

    The guard existed only for the bilateral kinds, so an in-place ``apply``
    silently returned wrong numbers: on this degree-3 Bezier target the result
    differed from the correct one by up to 1.13 in absolute value, and the
    corruption is data-dependent -- cell 0's operator is the identity there, so that
    cell happened to agree and a test looking only at it would have seen nothing.
    """
    ext = SpanwiseElementExtraction(_space_1d_square(), "bezier")
    n_in = int(np.prod(ext.input_shape_per_dir))
    assert n_in == int(np.prod(ext.output_shape_per_dir))

    v = RNG.standard_normal(n_in)
    with pytest.raises(ValueError, match="alias"):
        ext.apply(v, 1, out=v)

    w = RNG.standard_normal(n_in)
    with pytest.raises(ValueError, match="alias"):
        ext.apply_transpose(w, 1, out=w)


def test_batch_apply_aliasing_raises() -> None:
    """The batch ``apply_many``/``apply_transpose_many`` share the gap and the fix."""
    ext = SpanwiseElementExtraction(_space_1d_square(), "bezier")
    n_in = int(np.prod(ext.input_shape_per_dir))
    flat = np.arange(3)

    V = RNG.standard_normal((3, n_in))
    with pytest.raises(ValueError, match="alias"):
        ext.apply_many(V, flat, out=V)

    W = RNG.standard_normal((3, n_in))
    with pytest.raises(ValueError, match="alias"):
        ext.apply_transpose_many(W, flat, out=W)


def test_apply_refuses_an_out_that_shares_memory_through_a_view() -> None:
    """A strided ``out`` that overlaps the operand is refused, as it is when contiguous.

    A non-contiguous ``out`` goes through a temporary, which would otherwise hide the overlap
    from the compiled library: ``vv[::-1]`` reversed the operand under it.
    """
    ext = SpanwiseElementExtraction(_space_1d_square(), "bezier")
    n_in = int(np.prod(ext.input_shape_per_dir))
    vv = RNG.standard_normal(n_in)
    before = vv.copy()
    with pytest.raises(ValueError, match="alias"):
        ext.apply(vv, 3, out=vv[::-1])
    with pytest.raises(ValueError, match="alias"):
        ext.apply_transpose(vv, 3, out=vv[::-1])
    np.testing.assert_array_equal(vv, before)

    # A strided operand over the same memory as `out` is the same case.
    buf = RNG.standard_normal(2 * n_in)
    kept = buf.copy()
    with pytest.raises(ValueError, match="alias"):
        ext.apply(buf[::2], 3, out=buf[:n_in])
    np.testing.assert_array_equal(buf, kept)

    # The matrix operations too.
    n_out = int(np.prod(ext.output_shape_per_dir))
    big = RNG.standard_normal((2 * n_out, n_out))
    with pytest.raises(ValueError, match="alias"):
        ext.apply_MT_K_M(big[::2], 3, out=big[::2])
    with pytest.raises(ValueError, match="alias"):
        ext.apply_M_K_MT(big[::2], 3, out=big[::2][:, ::-1])


def test_apply_accepts_interleaved_views_that_share_no_element() -> None:
    """Two strided views of one buffer that touch no common element do not alias.

    Their address ranges overlap, which is what a bounds test would refuse; only the element
    test accepts them.
    """
    ext = SpanwiseElementExtraction(_space_1d_square(), "bezier")
    n_in = int(np.prod(ext.input_shape_per_dir))
    buf = RNG.standard_normal(2 * n_in)
    v = buf[::2]
    expected = ext.apply(v.copy(), 3)
    got = ext.apply(v, 3, out=buf[1::2])
    np.testing.assert_array_equal(got, expected)
    np.testing.assert_array_equal(buf[1::2], expected)


def _identity_space_1d() -> BsplineSpace:
    """Degree-1 space whose Bezier elements are all identity (knots of multiplicity 2)."""
    return BsplineSpace([BsplineSpace1D([0, 0, 1, 1, 2, 2], 1)])


def test_identity_batch_may_overwrite_its_operand_only_in_place() -> None:
    """A batch of copies may write over its operand as the same view, not shifted against it.

    The cells run on several threads: with `out` shifted by a cell (or by one entry) a chunk
    writes what another one reads, and the result would depend on the thread count.
    """
    ext = SpanwiseElementExtraction(_identity_space_1d(), "bezier")
    assert ext.is_identity
    n = 4096
    cells = np.arange(n) % 2
    buf = RNG.standard_normal(2 * n + 2)
    before = buf.copy()

    # In place: the same view.
    operand = buf[: 2 * n].reshape(n, 2)
    got = ext.apply_many(operand, cells, out=operand)
    assert got is operand
    np.testing.assert_array_equal(buf, before)

    # Shifted by one cell, and by one entry: refused, nothing written.
    for shift in (1, 2):
        operand = buf[: 2 * n].reshape(n, 2)
        out = buf[shift : shift + 2 * n].reshape(n, 2)
        with pytest.raises(ValueError, match="alias"):
            ext.apply_many(operand, cells, out=out)
        np.testing.assert_array_equal(buf, before)

    # Another view of the same memory (reversed rows) is not the same view either.
    operand = buf[: 2 * n].reshape(n, 2)
    with pytest.raises(ValueError, match="alias"):
        ext.apply_many(operand, cells, out=operand[::-1])
    np.testing.assert_array_equal(buf, before)


def test_identity_cell_is_a_copy_whatever_the_overlap() -> None:
    """One cell that is the identity is one copy, correct for any overlap with its operand."""
    ext = SpanwiseElementExtraction(_identity_space_1d(), "bezier")
    buf = RNG.standard_normal(3)
    expected = buf[:2].copy()
    got = ext.apply(buf[:2], 0, out=buf[1:3])
    np.testing.assert_array_equal(got, expected)
    np.testing.assert_array_equal(buf[1:], expected)


def test_non_identity_batch_refuses_a_shifted_overlap() -> None:
    """A batch with a non-identity cell refuses `out` shifted against its operand."""
    ext = SpanwiseElementExtraction(_space_1d_square(), "bezier")
    n_in = int(np.prod(ext.input_shape_per_dir))
    n = 64
    buf = RNG.standard_normal(n * n_in + n_in)
    before = buf.copy()
    operand = buf[: n * n_in].reshape(n, n_in)
    out = buf[n_in:].reshape(n, n_in)
    with pytest.raises(ValueError, match="alias"):
        ext.apply_many(operand, np.arange(n) % ext.num_total_intervals, out=out)
    np.testing.assert_array_equal(buf, before)


def test_apply_with_distinct_out_still_works() -> None:
    """A non-aliasing ``out`` must still be accepted and give the allocating answer.

    Guards against the widened check rejecting the ordinary ``out=`` usage.
    """
    ext = SpanwiseElementExtraction(_space_1d_square(), "bezier")
    n_in = int(np.prod(ext.input_shape_per_dir))
    n_out = int(np.prod(ext.output_shape_per_dir))
    v = RNG.standard_normal(n_in)

    buf = np.empty(n_out)
    got = ext.apply(v, 1, out=buf)

    np.testing.assert_array_equal(np.asarray(got), np.asarray(ext.apply(v, 1)))


def test_batch_apply_wrong_out_shape_raises() -> None:
    """Wrong ``out`` shape raises ValueError."""
    ext = SpanwiseElementExtraction(_space_2d(), "bezier")
    n_in = int(np.prod(ext.input_shape_per_dir))
    n_out = int(np.prod(ext.output_shape_per_dir))
    n_cells = 3
    v = np.zeros((n_cells, n_in))
    flat = np.arange(n_cells)
    with pytest.raises(ValueError, match="shape"):
        ext.apply_many(v, flat, out=np.zeros((n_cells, n_out + 1)))


def test_batch_scratch_rejects_invalid() -> None:
    """Every rejection branch of the batch ``scratch`` raises ValueError, with its message."""
    ext = SpanwiseElementExtraction(_space_2d(), "bezier")
    n_in = int(np.prod(ext.input_shape_per_dir))
    need = required_scratch_size(ext.input_shape_per_dir, ext.output_shape_per_dir, "apply")
    n_cells, dtype = 4, np.float64
    v = np.zeros((n_cells, n_in))
    cells = np.arange(n_cells)

    # Wrong ndim
    with pytest.raises(ValueError, match="2D"):
        ext.apply_many(v, cells, scratch=np.zeros(n_cells * need))

    # Wrong dtype
    with pytest.raises(ValueError, match="dtype"):
        ext.apply_many(v, cells, scratch=np.zeros((n_cells, need), dtype=np.float32))

    # Wrong shape[0]
    with pytest.raises(ValueError, match="n_cells"):
        ext.apply_many(v, cells, scratch=np.zeros((n_cells + 1, need), dtype=dtype))

    # Too narrow (scratch.shape[1] < the required width)
    with pytest.raises(ValueError, match="width"):
        ext.apply_many(v, cells, scratch=np.zeros((n_cells, need - 1), dtype=dtype))

    # d=1 case: the vector kernels need no scratch, so the required width is 1; 0 is rejected
    ext1 = SpanwiseElementExtraction(_space_1d(), "bezier")
    v1 = np.zeros((n_cells, ext1.input_shape_per_dir[0]))
    with pytest.raises(ValueError, match="width"):
        ext1.apply_many(
            v1, cells[:n_cells] % ext1.num_total_intervals, scratch=np.zeros((n_cells, 0))
        )

    # Not writeable
    ro = np.zeros((n_cells, need), dtype=dtype)
    ro.flags.writeable = False
    with pytest.raises(ValueError, match="writeable"):
        ext.apply_many(v, cells, scratch=ro)


# ---------------------------------------------------------------- compact storage


@pytest.mark.parametrize("target", ["bezier", "lagrange", "cardinal"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_compact_ops_1d_shape(target: str, dtype: npt.DTypeLike) -> None:
    """``compact_ops_1d[k]`` has exactly as many rows as non-identity elements."""
    sp1 = BsplineSpace1D(np.array([0, 0, 0, 1, 2, 3, 4, 5, 6, 6, 6], dtype=dtype), 2)
    ext = SpanwiseElementExtraction(BsplineSpace([sp1, sp1]), target)  # type: ignore[arg-type]
    for k, (compact_ops, mask) in enumerate(
        zip(ext.compact_ops_1d, ext.is_identity_mask_1d, strict=True)
    ):
        n_non_id = int(np.sum(~mask))
        # Always at least 1 row, so a consumer's kernel can index row 0 unconditionally
        assert compact_ops.shape[0] >= 1, f"dir {k}: compact_ops has 0 rows"
        if n_non_id > 0:
            assert compact_ops.shape[0] == n_non_id, (
                f"dir {k}: expected {n_non_id} compact rows, got {compact_ops.shape[0]}"
            )
        assert compact_ops.shape[1:] == (3, 3)
        assert not compact_ops.flags.writeable


@pytest.mark.parametrize("target", ["bezier", "lagrange", "cardinal"])
def test_idx_maps_1d_shape_and_type(target: str) -> None:
    """``idx_maps_1d[k]`` has length ``n_elements_k``, integer dtype, and is read-only."""
    sp = _space_2d()
    ext = SpanwiseElementExtraction(sp, target)  # type: ignore[arg-type]
    for k, (idx_map, mask) in enumerate(zip(ext.idx_maps_1d, ext.is_identity_mask_1d, strict=True)):
        assert idx_map.ndim == 1, f"dir {k}: idx_map not 1D"
        assert idx_map.shape[0] == mask.shape[0], f"dir {k}: length mismatch"
        assert np.issubdtype(idx_map.dtype, np.integer), f"dir {k}: not integer dtype"
        assert not idx_map.flags.writeable, f"dir {k}: idx_map is writeable"


@pytest.mark.parametrize("target", ["bezier", "lagrange", "cardinal"])
def test_idx_maps_1d_non_negative(target: str) -> None:
    """All values in ``idx_maps_1d[k]`` are non-negative (0 for identity elements)."""
    sp = _space_2d()
    ext = SpanwiseElementExtraction(sp, target)  # type: ignore[arg-type]
    for k, idx_map in enumerate(ext.idx_maps_1d):
        assert int(idx_map.min()) >= 0, f"dir {k}: negative idx_map entry"


def test_compact_ops_saves_memory_for_cardinal() -> None:
    """Cardinal spaces with uniform interior have fewer compact rows than elements."""
    # 10 uniform interior elements → most are cardinal-identity
    sp1 = BsplineSpace1D([0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10, 10], 2)
    ext = SpanwiseElementExtraction(BsplineSpace([sp1, sp1]), "cardinal")
    for k, (compact_ops, mask) in enumerate(
        zip(ext.compact_ops_1d, ext.is_identity_mask_1d, strict=True)
    ):
        n_id = int(np.sum(mask))
        n_el = int(mask.shape[0])
        assert n_id > 0, f"dir {k}: expected some identity elements for cardinal"
        assert compact_ops.shape[0] < n_el, (
            f"dir {k}: compact storage not smaller than dense ({compact_ops.shape[0]} >= {n_el})"
        )


@pytest.mark.parametrize("target", ["bezier", "lagrange", "cardinal"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_ops_1d_round_trip(target: str, dtype: npt.DTypeLike) -> None:
    """Lazy-reconstructed ``ops_1d`` matches ``tabulate`` element-by-element."""
    sp1 = BsplineSpace1D(np.array([0, 0, 0, 1, 2, 3, 4, 5, 6, 6, 6], dtype=dtype), 2)
    sp = BsplineSpace([sp1, sp1])
    ext = SpanwiseElementExtraction(sp, target)  # type: ignore[arg-type]
    tabulated = ext.tabulate()  # shape (n_total, N_out, N_in)
    n_out = int(np.prod(ext.output_shape_per_dir))
    n_in = int(np.prod(ext.input_shape_per_dir))
    for flat in range(ext.num_total_intervals):
        multi = np.unravel_index(flat, ext.num_intervals)
        M_ref = tabulated[flat]
        # Build from ops_1d (cached property)
        M_ops = ext.ops_1d[0][int(multi[0])]
        for k in range(1, ext.dim):
            M_ops = np.kron(M_ops, ext.ops_1d[k][int(multi[k])])
        assert M_ops.shape == (n_out, n_in)
        np.testing.assert_allclose(
            M_ops,
            M_ref,
            atol=1e-6 if np.dtype(dtype) == np.dtype(np.float32) else 1e-12,
            err_msg=f"ops_1d round-trip mismatch at flat index {flat}",
        )


@pytest.mark.parametrize("target", ["bezier", "lagrange", "cardinal"])
def test_compact_idx_map_correctness(target: str) -> None:
    """Non-identity elements map to the correct compact operator via ``idx_maps_1d``."""
    sp = _space_2d()
    ext = SpanwiseElementExtraction(sp, target)  # type: ignore[arg-type]
    for k, (compact_ops, idx_map, mask) in enumerate(
        zip(ext.compact_ops_1d, ext.idx_maps_1d, ext.is_identity_mask_1d, strict=True)
    ):
        full_ops = ext.ops_1d[k]  # reconstructed dense array
        for e in range(int(mask.shape[0])):
            if not mask[e]:
                np.testing.assert_array_equal(
                    compact_ops[idx_map[e]],
                    full_ops[e],
                    err_msg=f"dir {k}, element {e}: compact op != full op",
                )


def test_compact_idx_map_identity_sentinel() -> None:
    """Identity elements have ``idx_map[e] == 0`` (the unused sentinel value)."""
    sp = _space_2d()
    ext = SpanwiseElementExtraction(sp, "cardinal")
    for k, (idx_map, mask) in enumerate(zip(ext.idx_maps_1d, ext.is_identity_mask_1d, strict=True)):
        np.testing.assert_array_equal(
            idx_map[mask],
            0,
            err_msg=f"dir {k}: identity elements should store idx_map sentinel 0",
        )


def test_all_identity_direction_compact_shape() -> None:
    """When all elements are identity the compact array has exactly 1 dummy row."""
    # Bezier decomposition: every interior knot has mult >= degree+1 → all elements identity
    sp1 = BsplineSpace1D([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3], 2)
    ext = SpanwiseElementExtraction(BsplineSpace([sp1, sp1]), "bezier")
    for k, (compact_ops, mask) in enumerate(
        zip(ext.compact_ops_1d, ext.is_identity_mask_1d, strict=True)
    ):
        assert mask.all(), f"dir {k}: expected all-identity for Bezier decomposition space"
        assert compact_ops.shape[0] == 1, (
            f"dir {k}: all-identity compact should have 1 dummy row, got {compact_ops.shape[0]}"
        )


def test_all_non_identity_compact_shape() -> None:
    """When no elements are identity the compact array has exactly n_el_k rows."""
    # Bezier target on a non-decomposed space: no elements are identity
    sp1 = BsplineSpace1D([0, 0, 0, 1, 2, 3, 4, 5, 6, 6, 6], 2)
    ext = SpanwiseElementExtraction(BsplineSpace([sp1, sp1]), "bezier")
    for k, (compact_ops, mask) in enumerate(
        zip(ext.compact_ops_1d, ext.is_identity_mask_1d, strict=True)
    ):
        n_el = int(mask.shape[0])
        assert not mask.any(), f"dir {k}: expected no identity elements"
        assert compact_ops.shape[0] == n_el, (
            f"dir {k}: all-non-identity compact should have {n_el} rows, got {compact_ops.shape[0]}"
        )


@pytest.mark.parametrize("target", ["bezier", "lagrange", "cardinal"])
@pytest.mark.parametrize("space_factory", [_space_1d, _space_2d, _space_3d])
def test_idx_maps_index_the_compact_stack(space_factory: Any, target: str) -> None:
    """Every ``idx_maps_1d`` entry, identity elements included, is a row of the compact stack.

    The batch applies read ``compact_ops_1d[k][idx_maps_1d[k][e]]`` for every element they visit,
    so an entry outside ``[0, n_compact)`` would read outside the stack. The arrays are built by
    the library (a caller cannot hand a malformed map to an apply), so the property is that the
    maps it builds are in range, and that identity elements carry the unused row 0.
    """
    ext = SpanwiseElementExtraction(space_factory(), target)  # type: ignore[arg-type]
    for idx_map, compact, mask in zip(
        ext.idx_maps_1d, ext.compact_ops_1d, ext.is_identity_mask_1d, strict=True
    ):
        assert int(idx_map.min()) >= 0
        assert int(idx_map.max()) < compact.shape[0]
        assert np.all(idx_map[mask] == 0)
        # The non-identity elements address the stack in order, each row once.
        np.testing.assert_array_equal(
            idx_map[~mask], np.arange(int(np.sum(~mask)), dtype=idx_map.dtype)
        )


# ---------------------------------------------------------------- struct view


@pytest.mark.parametrize("target", ["bezier", "lagrange", "cardinal"])
def test_struct_view_is_named_tuple_instance(target: str) -> None:
    """The factory returns an ExtractionStructView (a NamedTuple subclass)."""
    ext = SpanwiseElementExtraction(_space_2d(), target)  # type: ignore[arg-type]
    view = make_struct_view(ext)
    assert isinstance(view, ExtractionStructView)
    assert isinstance(view, tuple)
    # NamedTuple has _fields
    assert set(view._fields) == {
        "compact_ops_1d",
        "idx_maps_1d",
        "is_identity_mask_1d",
        "num_intervals",
        "input_shape_per_dir",
        "output_shape_per_dir",
        "dim",
    }


def _assert_struct_view_mirrors(view: ExtractionStructView, ext: SpanwiseElementExtraction) -> None:
    """Check scalar and tuple metadata on ``view`` match the source extraction."""
    assert view.dim == ext.dim
    assert view.num_intervals == ext.num_intervals
    assert view.input_shape_per_dir == ext.input_shape_per_dir
    assert view.output_shape_per_dir == ext.output_shape_per_dir
    assert len(view.compact_ops_1d) == ext.dim
    assert len(view.idx_maps_1d) == ext.dim
    assert len(view.is_identity_mask_1d) == ext.dim


@pytest.mark.parametrize("target", ["bezier", "lagrange", "cardinal"])
@pytest.mark.parametrize("space_factory", [_space_1d, _space_2d, _space_3d])
def test_struct_view_fields_match_extraction(space_factory: Any, target: str) -> None:
    """The view's fields mirror the extraction's compact storage and shape metadata."""
    ext = SpanwiseElementExtraction(space_factory(), target)  # type: ignore[arg-type]
    view = make_struct_view(ext)
    _assert_struct_view_mirrors(view, ext)
    # Arrays are shared, not copied.
    for k in range(ext.dim):
        assert view.compact_ops_1d[k] is ext.compact_ops_1d[k]
        assert view.idx_maps_1d[k] is ext.idx_maps_1d[k]
        assert view.is_identity_mask_1d[k] is ext.is_identity_mask_1d[k]
        # Shared arrays must remain read-only (the factory's safety guarantee).
        assert not view.compact_ops_1d[k].flags.writeable
        assert not view.idx_maps_1d[k].flags.writeable
        assert not view.is_identity_mask_1d[k].flags.writeable
        # Shape invariants inherited from the extraction
        assert view.compact_ops_1d[k].ndim == 3
        assert view.compact_ops_1d[k].dtype == ext.dtype
        assert view.idx_maps_1d[k].shape == (ext.num_intervals[k],)
        assert view.is_identity_mask_1d[k].shape == (ext.num_intervals[k],)


@pytest.mark.parametrize("target", ["bezier", "lagrange", "cardinal"])
@pytest.mark.parametrize("space_factory", [_space_1d, _space_2d, _space_3d])
def test_struct_view_ints_are_python_ints(space_factory: Any, target: str) -> None:
    """Scalar fields are plain ``int`` (not ``np.int*``), which a user's ``@njit`` code unboxes."""
    ext = SpanwiseElementExtraction(space_factory(), target)  # type: ignore[arg-type]
    view = make_struct_view(ext)
    assert type(view.dim) is int
    for n in view.num_intervals:
        assert type(n) is int
    for n in view.input_shape_per_dir:
        assert type(n) is int
    for n in view.output_shape_per_dir:
        assert type(n) is int


def test_struct_view_unpacks_by_position_and_name() -> None:
    """NamedTuple ordering is stable: positional and keyword access agree."""
    ext = SpanwiseElementExtraction(_space_2d(), "bezier")
    view = make_struct_view(ext)
    compact, idx_maps, masks, num_int, in_shape, out_shape, dim = view
    assert compact is view.compact_ops_1d
    assert idx_maps is view.idx_maps_1d
    assert masks is view.is_identity_mask_1d
    assert num_int is view.num_intervals
    assert in_shape is view.input_shape_per_dir
    assert out_shape is view.output_shape_per_dir
    assert dim == view.dim


def _apply_many_from_view(
    view: ExtractionStructView, cell_indices: npt.NDArray[np.intp], v: npt.NDArray[Any]
) -> npt.NDArray[Any]:
    """Apply the batch operators using nothing but the view's fields and ``numpy.kron``.

    This is what a consumer of the view can do with it: read, per direction, the compact
    operators, the map from elements to rows and the identity flags, and form each element's
    operator.
    """
    out = np.empty((cell_indices.shape[0], int(np.prod(view.output_shape_per_dir))), v.dtype)
    for c, cell in enumerate(cell_indices):
        factors = []
        for k in range(view.dim):
            n_out, n_in = view.output_shape_per_dir[k], view.input_shape_per_dir[k]
            if view.is_identity_mask_1d[k][cell[k]]:
                factors.append(np.eye(n_out, n_in, dtype=v.dtype))
            else:
                factors.append(view.compact_ops_1d[k][view.idx_maps_1d[k][cell[k]]])
        operator = factors[0]
        for factor in factors[1:]:
            operator = np.kron(operator, factor)
        out[c] = operator @ v[c]
    return out


@pytest.mark.parametrize("target", ["bezier", "lagrange", "cardinal"])
@pytest.mark.parametrize(
    ("space_factory", "dim"),
    [(_space_1d, 1), (_space_2d, 2), (_space_3d, 3)],
)
def test_struct_view_reproduces_the_batch_apply(space_factory: Any, dim: int, target: str) -> None:
    """The view's fields are enough to rebuild every element operator, and agree with the class.

    Main's view fed Numba kernels; the property it served is that its arrays, read by a consumer,
    describe the operators the class applies.
    """
    ext = SpanwiseElementExtraction(space_factory(), target)  # type: ignore[arg-type]
    view = make_struct_view(ext)
    assert view.dim == dim

    n_in = int(np.prod(ext.input_shape_per_dir))
    cell_indices = normalize_cell_indices(
        np.arange(ext.num_total_intervals, dtype=np.intp), ext.num_intervals
    )
    n_cells = cell_indices.shape[0]
    v = RNG.standard_normal((n_cells, n_in)).astype(ext.dtype)

    expected = ext.apply_many(v, cell_indices)
    np.testing.assert_allclose(
        _apply_many_from_view(view, cell_indices, v), expected, rtol=1e-12, atol=1e-12
    )


def test_struct_view_float32_reproduces_the_batch_apply() -> None:
    """The same for a float32 space."""
    knots = np.array([0, 0, 0, 1, 2, 3, 3, 3], dtype=np.float32)
    sp1 = BsplineSpace1D(knots, 2)
    ext = SpanwiseElementExtraction(BsplineSpace([sp1, sp1]), "bezier")
    assert ext.dtype == np.float32
    view = make_struct_view(ext)
    assert all(a.dtype == np.float32 for a in view.compact_ops_1d)

    n_in = int(np.prod(ext.input_shape_per_dir))
    cell_indices = normalize_cell_indices(
        np.arange(ext.num_total_intervals, dtype=np.intp), ext.num_intervals
    )
    v = RNG.standard_normal((cell_indices.shape[0], n_in)).astype(np.float32)
    expected = ext.apply_many(v, cell_indices)
    np.testing.assert_allclose(
        _apply_many_from_view(view, cell_indices, v), expected, rtol=1e-5, atol=1e-5
    )


def _read_view(  # pragma: no cover -- executed through Numba.
    view: ExtractionStructView,
) -> tuple[float, int, int, int]:
    """Read every field of a view: operator sum, index-map sum, identity count, int fields."""
    ops_total = 0.0
    idx_total = 0
    n_identity = 0
    for k in range(view.dim):
        ops = view.compact_ops_1d[k]
        for i in range(ops.shape[0]):
            for j in range(ops.shape[1]):
                for m in range(ops.shape[2]):
                    ops_total += ops[i, j, m]
        for i in range(view.idx_maps_1d[k].shape[0]):
            idx_total += view.idx_maps_1d[k][i]
            if view.is_identity_mask_1d[k][i]:
                n_identity += 1
    ints = view.dim
    for n in view.num_intervals:
        ints += n
    for n in view.input_shape_per_dir:
        ints += n
    for n in view.output_shape_per_dir:
        ints += n
    return ops_total, idx_total, n_identity, ints


def _import_numba() -> Any:
    """Import Numba, or skip; with ``PANTR_REQUIRE_NUMBA=1`` a missing Numba is an error.

    Returns:
        Any: The ``numba`` module.

    Raises:
        ImportError: If Numba cannot be imported and ``PANTR_REQUIRE_NUMBA=1``.
    """
    if os.environ.get("PANTR_REQUIRE_NUMBA") == "1":
        return importlib.import_module("numba")
    return pytest.importorskip("numba")


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("target", ["bezier", "cardinal"])
def test_struct_view_is_accepted_by_njit_code(dtype: Any, target: str) -> None:
    """A user's ``@njit`` function takes the view as one argument and reads its arrays.

    This is the property the guide promises (pantr ships no Numba kernels to call): the oracle is
    NumPy reading the same fields. Numba is not a pantr dependency, so the test runs where it is
    installed and is skipped elsewhere, unless ``PANTR_REQUIRE_NUMBA=1`` (set by the CI leg that
    installs Numba) makes a missing Numba an error rather than a skip. The operator sums differ
    from NumPy's only by the order of summation: both are bounded by ``(n - 1) u sum|x|`` in the
    float64 accumulator, so they agree within ``(n - 1) eps_64 sum|x|``.
    """
    knots = np.array([0, 0, 0, 1, 2, 3, 4, 5, 6, 6, 6], dtype=dtype)
    sp1 = BsplineSpace1D(knots, 2)
    ext = SpanwiseElementExtraction(BsplineSpace([sp1, sp1]), target)  # type: ignore[arg-type]
    assert ext.dtype == dtype
    view = make_struct_view(ext)

    numba = _import_numba()
    ops_total, idx_total, n_identity, ints = numba.njit(_read_view)(view)

    # NumPy reads the extraction's own properties, which the view must carry unchanged.
    flat = np.concatenate([a.astype(np.float64).ravel() for a in ext.compact_ops_1d])
    bound = (flat.size - 1) * np.finfo(np.float64).eps * float(np.abs(flat).sum())
    assert abs(ops_total - float(flat.sum())) <= bound
    assert idx_total == sum(int(m.sum()) for m in ext.idx_maps_1d)
    assert n_identity == sum(int(m.sum()) for m in ext.is_identity_mask_1d)
    assert (n_identity > 0) == (target == "cardinal")
    assert ints == (
        ext.dim
        + sum(ext.num_intervals)
        + sum(ext.input_shape_per_dir)
        + sum(ext.output_shape_per_dir)
    )


@pytest.mark.parametrize("required", [True, False])
def test_import_numba_fails_rather_than_skips_when_required(
    monkeypatch: pytest.MonkeyPatch, required: bool
) -> None:
    """``PANTR_REQUIRE_NUMBA=1`` turns a missing Numba into an error; without it, a skip."""
    monkeypatch.setitem(sys.modules, "numba", None)  # `import numba` raises ImportError
    if required:
        monkeypatch.setenv("PANTR_REQUIRE_NUMBA", "1")
    else:
        monkeypatch.delenv("PANTR_REQUIRE_NUMBA", raising=False)
    # Both outcomes are caught, so a skip where an error is required fails here, not skips.
    with pytest.raises((ImportError, pytest.skip.Exception)) as info:
        _import_numba()
    assert isinstance(info.value, ImportError) is required, type(info.value)


def _read_shapes(view: ExtractionStructView) -> Any:
    """Read, per direction, the interval count, input size and output size of a view.

    Args:
        view (ExtractionStructView): The view, as an ``@njit`` caller receives it.

    Returns:
        Any: A ``(3, dim)`` int64 array: intervals, input sizes, output sizes.
    """
    out = np.empty((3, view.dim), dtype=np.int64)
    for k in range(view.dim):
        out[0, k] = view.num_intervals[k]
        out[1, k] = view.input_shape_per_dir[k]
        out[2, k] = view.output_shape_per_dir[k]
    return out


def test_struct_view_njit_reads_each_direction_of_an_anisotropic_space() -> None:
    """Under ``@njit`` each per-direction field of the view keeps its direction.

    The spaces differ per direction (knots and degree), so a view whose ``num_intervals``,
    ``input_shape_per_dir`` or ``output_shape_per_dir`` is reversed fails here, which the test
    above, with one space in both directions, cannot show.
    """
    numba = _import_numba()
    sp_a = BsplineSpace1D(np.array([0, 0, 0, 1, 2, 3, 3, 3], dtype=np.float64), 2)
    sp_b = BsplineSpace1D(np.array([0, 0, 0, 0, 1, 1, 2, 2, 2, 2], dtype=np.float64), 3)
    ext = SpanwiseElementExtraction(BsplineSpace([sp_a, sp_b]), "bezier")
    got = numba.njit(_read_shapes)(make_struct_view(ext))
    want = np.array([ext.num_intervals, ext.input_shape_per_dir, ext.output_shape_per_dir])
    assert want[0, 0] != want[0, 1]  # the two directions differ, or the test cannot see a swap
    np.testing.assert_array_equal(got, want)


# ---------------------------------------------------------------- factors()


def _space_for_degrees(degrees: tuple[int, ...]) -> BsplineSpace:
    """Build an open-knot space with the given per-direction degrees.

    Interior knots are single so the interior intervals are non-identity, while the
    boundary intervals are, giving every direction a mix of both cases.
    """
    spaces = [
        BsplineSpace1D([0.0] * (d + 1) + [1.0, 2.0, 3.0] + [4.0] * (d + 1), d) for d in degrees
    ]
    return BsplineSpace(spaces)


def _kron_from_factors(
    ext: SpanwiseElementExtraction, cell_idx: int
) -> npt.NDArray[np.float32 | np.float64]:
    """Reassemble a cell's dense operator from :meth:`factors`, substituting eye for None."""
    mats = []
    for k, (is_identity, op) in enumerate(ext.factors(cell_idx)):
        compact = ext.compact_ops_1d[k]
        if is_identity:
            mats.append(np.eye(compact.shape[1], compact.shape[2], dtype=compact.dtype))
        else:
            assert op is not None
            mats.append(op)
    result = mats[0]
    for mat in mats[1:]:
        result = np.kron(result, mat)
    return result


def test_factors_identity_directions_are_none() -> None:
    """``None`` appears exactly where the identity flag is set, and flags agree."""
    sp1 = BsplineSpace1D([0, 0, 0, 1, 2, 3, 4, 4, 4], 2)
    sp2 = BsplineSpace1D([0, 0, 0, 1, 2, 3, 3, 3], 2)
    ext = SpanwiseElementExtraction(BsplineSpace([sp1, sp2]), "cardinal")

    for cell in range(ext.num_total_intervals):
        factors = ext.factors(cell)
        flags = ext.per_direction_identity_flags(cell)
        assert tuple(flag for flag, _ in factors) == flags
        for is_identity, op in factors:
            assert (op is None) == is_identity


def test_factors_identity_cell_is_all_none() -> None:
    """A wholly identity element yields ``(True, None)`` in every direction."""
    sp = BsplineSpace1D([0, 0, 0, 1, 2, 3, 4, 4, 4], 2)
    ext = SpanwiseElementExtraction(BsplineSpace([sp, sp]), "cardinal")

    identity_cells = [cell for cell in range(ext.num_total_intervals) if ext.is_identity_at(cell)]
    assert identity_cells, "expected at least one fully-identity element"
    for cell in identity_cells:
        assert ext.factors(cell) == ((True, None), (True, None))


def test_factors_zero_copy_and_readonly() -> None:
    """Non-identity entries are read-only views sharing memory with compact storage.

    The view object is necessarily new on each call -- numpy basic indexing always
    builds one -- so the property that matters is shared memory, not identity.
    """
    ext = SpanwiseElementExtraction(_space_for_degrees((2, 3)), "cardinal")

    saw_non_identity = False
    for cell in range(ext.num_total_intervals):
        for k, (is_identity, op) in enumerate(ext.factors(cell)):
            if is_identity:
                continue
            saw_non_identity = True
            assert op is not None
            assert not op.flags.writeable
            assert np.shares_memory(op, ext.compact_ops_1d[k])
            with pytest.raises(ValueError):
                op[0, 0] = 0.0
    assert saw_non_identity, "expected at least one non-identity direction"


@pytest.mark.parametrize("degrees", [(2,), (2, 3), (1, 2, 2)])
@pytest.mark.parametrize("target", ["bezier", "cardinal"])
def test_factors_kron_matches_operator(degrees: tuple[int, ...], target: str) -> None:
    """The Kronecker product of the factors equals the dense per-cell operator, exactly.

    Both go through the same arithmetic path, so this is an exact comparison rather
    than a tolerance check.
    """
    ext = SpanwiseElementExtraction(_space_for_degrees(degrees), target)  # type: ignore[arg-type]

    for cell in range(ext.num_total_intervals):
        assert np.array_equal(_kron_from_factors(ext, cell), ext.operator(cell))


def test_factors_flat_and_multi_index_agree() -> None:
    """A flat index and its unravelled per-direction form give the same factors."""
    ext = SpanwiseElementExtraction(_space_for_degrees((2, 3)), "cardinal")

    for flat in range(ext.num_total_intervals):
        multi = tuple(int(i) for i in np.unravel_index(flat, ext.num_intervals))
        by_flat = ext.factors(flat)
        by_multi = ext.factors(multi)
        assert tuple(flag for flag, _ in by_flat) == tuple(flag for flag, _ in by_multi)
        for (_, left), (_, right) in zip(by_flat, by_multi, strict=True):
            if left is None:
                assert right is None
            else:
                assert right is not None
                assert np.array_equal(left, right)


def test_factors_validation() -> None:
    """Bad cell indices raise the same errors as the rest of the per-cell API."""
    ext = SpanwiseElementExtraction(_space_for_degrees((2, 3)), "cardinal")

    with pytest.raises(IndexError, match="out of range"):
        ext.factors(ext.num_total_intervals)
    with pytest.raises(IndexError, match="out of range"):
        ext.factors(-1)
    with pytest.raises(IndexError, match="direction"):
        ext.factors((0, ext.num_intervals[1]))
    with pytest.raises(ValueError, match="length"):
        ext.factors((0,))
    with pytest.raises(TypeError, match="must be int or sequence"):
        ext.factors("0")  # type: ignore[arg-type]


# ---------------------------------------------------------------- arrays of any layout


def _operand_and_out_shapes(
    ext: SpanwiseElementExtraction, op_kind: str
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """The shapes of one cell's operand and result for ``op_kind``."""
    return operand_shape(ext, op_kind)  # type: ignore[arg-type]


@pytest.mark.parametrize("op_kind", _OP_KINDS)
def test_per_cell_apply_accepts_any_layout(op_kind: str) -> None:
    """Strided, Fortran-ordered and read-only operands, and strided ``out`` and ``scratch``, work.

    Main refused them with a Numba typing error.
    """
    ext = SpanwiseElementExtraction(_space_2d(), "bezier")
    in_shape, out_shape = _operand_and_out_shapes(ext, op_kind)
    fn = _per_cell_method(ext, op_kind)
    operand = RNG.standard_normal(in_shape)
    expected = fn(operand, 7)

    padded = np.repeat(operand, 2, axis=-1)[..., ::2]  # same values, strides (.., 16)
    assert not padded.flags.c_contiguous
    np.testing.assert_array_equal(fn(padded, 7), expected)
    np.testing.assert_array_equal(fn(np.asfortranarray(operand), 7), expected)
    read_only = operand.copy()
    read_only.flags.writeable = False
    np.testing.assert_array_equal(fn(read_only, 7), expected)

    big = np.zeros(tuple(2 * n for n in out_shape))
    strided_out = big[(slice(None, None, 2),) * len(out_shape)]
    assert not strided_out.flags.c_contiguous
    result = fn(operand, 7, out=strided_out)
    assert result is strided_out
    np.testing.assert_array_equal(strided_out, expected)

    wide = np.full(4096, 7.0)
    np.testing.assert_array_equal(fn(operand, 7, scratch=wide[::2]), expected)
    # The caller's scratch is scratch: its contents are never read.
    np.testing.assert_array_equal(fn(operand, 7, scratch=np.full(4096, np.nan)), expected)


@pytest.mark.parametrize("op_kind", _OP_KINDS)
def test_batch_apply_accepts_any_layout(op_kind: str) -> None:
    """Batch operands, ``out``, ``scratch`` and cell indices of any layout work."""
    ext = SpanwiseElementExtraction(_space_2d(), "bezier")
    in_shape, out_shape = _operand_and_out_shapes(ext, op_kind)
    fn = _batch_method(ext, op_kind)
    cells = np.array([0, 7, 35, 12])
    operand = RNG.standard_normal((cells.size, *in_shape))
    expected = fn(operand, cells)

    padded = np.repeat(operand, 2, axis=-1)[..., ::2]
    assert not padded.flags.c_contiguous
    np.testing.assert_array_equal(fn(padded, cells), expected)
    np.testing.assert_array_equal(fn(np.asfortranarray(operand), cells), expected)

    multi = np.stack(np.unravel_index(cells, ext.num_intervals), axis=1)
    np.testing.assert_array_equal(fn(operand, np.asfortranarray(multi)), expected)
    np.testing.assert_array_equal(fn(operand, np.repeat(multi, 2, axis=0)[::2]), expected)

    big = np.zeros((2 * cells.size, *out_shape))
    strided_out = big[::2]
    result = fn(operand, cells, out=strided_out)
    assert result is strided_out
    np.testing.assert_array_equal(strided_out, expected)

    wide = np.full((cells.size, 4096), 7.0)
    np.testing.assert_array_equal(fn(operand, cells, scratch=wide[:, ::2]), expected)


def test_scratch_sharing_memory_with_the_operand_or_out_raises() -> None:
    """A scratch that overlaps the operand or ``out`` is refused, one cell and batch.

    Main ran the application on it and returned numbers corrupted by its own intermediates.
    """
    ext = SpanwiseElementExtraction(_space_2d(), "bezier")
    buf = np.concatenate([RNG.standard_normal(9), np.zeros(4096)])
    with pytest.raises(ValueError, match="scratch must not overlap"):
        ext.apply(buf[:9], 7, scratch=buf)
    with pytest.raises(ValueError, match="scratch must not overlap"):
        ext.apply(buf[:9].copy(), 7, out=buf[:9], scratch=buf)
    cells = np.array([0, 7])
    shared = np.zeros(2 * 4096)
    with pytest.raises(ValueError, match="scratch must not overlap"):
        ext.apply_many(
            np.ones((2, 9)),
            cells,
            out=shared[:18].reshape(2, 9),
            scratch=shared.reshape(2, 4096),
        )


# ---------------------------------------------------------------- the value and its arrays


@pytest.mark.parametrize("target", ["bezier", "lagrange", "cardinal"])
def test_returned_arrays_are_read_only_views_that_outlive_the_extraction(target: str) -> None:
    """The compact arrays, maps and masks are read-only views of the compiled value.

    They keep the value alive: the extraction object can be dropped and collected.
    """
    ext = SpanwiseElementExtraction(_space_2d(), target)  # type: ignore[arg-type]
    compact, idx_maps, masks = ext.compact_ops_1d, ext.idx_maps_1d, ext.is_identity_mask_1d
    snapshot = [a.copy() for a in (*compact, *idx_maps, *masks)]
    for array in (*compact, *idx_maps, *masks):
        assert not array.flags.writeable
        assert not array.flags.owndata
        with pytest.raises(ValueError, match="read-only"):
            array.flat[0] = 0
        with pytest.raises(ValueError, match="cannot set WRITEABLE"):
            array.flags.writeable = True
    del ext
    gc.collect()
    for kept, array in zip(snapshot, (*compact, *idx_maps, *masks), strict=True):
        np.testing.assert_array_equal(array, kept)


def test_extraction_is_not_changed_by_its_inputs() -> None:
    """The knots are copied into the value: changing the caller's array cannot reach it."""
    knots = np.array([0, 0, 0, 1, 2, 3, 4, 5, 6, 6, 6], dtype=np.float64)
    sp1 = BsplineSpace1D(knots, 2)
    ext = SpanwiseElementExtraction(BsplineSpace([sp1, sp1]), "cardinal")
    before = ext.operator(7).copy()
    compact_before = [a.copy() for a in ext.compact_ops_1d]
    # Move the interior knots, so that a value that read the caller's array again would differ.
    knots[3:8] += 0.3
    moved = SpanwiseElementExtraction(
        BsplineSpace([BsplineSpace1D(knots, 2), BsplineSpace1D(knots, 2)]), "cardinal"
    )
    assert not np.array_equal(moved.operator(7), before)
    np.testing.assert_array_equal(ext.operator(7), before)
    for kept, now in zip(compact_before, ext.compact_ops_1d, strict=True):
        np.testing.assert_array_equal(now, kept)


class _Tagged(SpanwiseElementExtraction):
    """A subclass with an attribute of its own, to see what pickling and copying keep."""


@pytest.mark.parametrize("target", ["bezier", "lagrange", "cardinal"])
def test_pickle_and_copy_round_trip(target: str) -> None:
    """Pickle and the copies rebuild an equal extraction, subclass attributes included."""
    ext = _Tagged(_space_2d(), target, lagrange_variant=LagrangeVariant.GAUSS_LOBATTO_LEGENDRE)  # type: ignore[arg-type]
    ext.tag = "mine"  # type: ignore[attr-defined]
    _ = ext.ops_1d  # a cached property is not part of the pickled state
    v = RNG.standard_normal(int(np.prod(ext.input_shape_per_dir)))
    expected = ext.apply(v, 11)
    for clone in (
        pickle.loads(pickle.dumps(ext)),
        copy.copy(ext),
        copy.deepcopy(ext),
    ):
        assert type(clone) is _Tagged
        assert clone.tag == "mine"  # type: ignore[attr-defined]
        assert clone.target == target
        assert clone.lagrange_variant is LagrangeVariant.GAUSS_LOBATTO_LEGENDRE
        assert clone.num_intervals == ext.num_intervals
        np.testing.assert_array_equal(clone.apply(v, 11), expected)
        for a, b in zip(clone.compact_ops_1d, ext.compact_ops_1d, strict=True):
            np.testing.assert_array_equal(a, b)
        assert clone is not ext


def test_copy_shares_the_value_and_deepcopy_copies_the_space() -> None:
    """A copy shares the compiled value; a deep copy also copies the space object."""
    ext = SpanwiseElementExtraction(_space_2d(), "bezier")
    shallow = copy.copy(ext)
    assert shallow._h is ext._h
    assert shallow.space is ext.space
    deep = copy.deepcopy(ext)
    assert deep._h is ext._h
    assert deep.space is not ext.space
    assert deep.num_intervals == ext.num_intervals


def test_previous_release_pickle_state_is_rebuilt() -> None:
    """A state pickled by the previous release (plain attributes) rebuilds the value."""
    ext = SpanwiseElementExtraction(_space_2d(), "cardinal")
    state = {
        "_space": ext.space,
        "_target": "cardinal",
        "_lagrange_variant": LagrangeVariant.EQUISPACES,
        "_compact_ops_1d": ext.compact_ops_1d,
        "_idx_maps_1d": ext.idx_maps_1d,
        "_is_identity_mask_1d": ext.is_identity_mask_1d,
        "ops_1d": ext.ops_1d,
        "extra": 3,
    }
    clone = object.__new__(SpanwiseElementExtraction)
    clone.__setstate__(state)
    assert clone.extra == 3  # type: ignore[attr-defined]
    np.testing.assert_array_equal(clone.operator(7), ext.operator(7))


def test_invalid_lagrange_variant_is_refused() -> None:
    """A ``lagrange_variant`` that is not a Lagrange variant raises (main took any object)."""
    with pytest.raises(ValueError, match="is not a valid LagrangeVariant"):
        SpanwiseElementExtraction(_space_2d(), "lagrange", lagrange_variant="nope")  # type: ignore[arg-type]
    # The variant is ignored by the other targets, as it always was.
    ext = SpanwiseElementExtraction(_space_2d(), "bezier", lagrange_variant="nope")  # type: ignore[arg-type]
    assert ext.lagrange_variant == "nope"


def test_concurrent_applies_on_one_extraction() -> None:
    """Several Python threads applying on one extraction see the single-thread results."""
    ext = SpanwiseElementExtraction(_space_3d(), "bezier")
    n_in = int(np.prod(ext.input_shape_per_dir))
    cells = np.arange(ext.num_total_intervals)
    operand = RNG.standard_normal((cells.size, n_in))
    expected = ext.apply_many(operand, cells)
    results: list[npt.NDArray[np.float32 | np.float64] | None] = [None] * 6

    def work(slot: int) -> None:
        for _ in range(5):
            results[slot] = ext.apply_many(operand, cells)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(len(results))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for r in results:
        assert r is not None
        np.testing.assert_array_equal(r, expected)
