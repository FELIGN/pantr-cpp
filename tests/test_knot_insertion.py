"""Tests for B-spline knot insertion (insert_knots and subdivide)."""

from __future__ import annotations

import re
from fractions import Fraction
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from pantr import _testing
from pantr._testing import oslo_matrix, oslo_rows
from pantr.bspline import Bspline, BsplineSpace, BsplineSpace1D, create_uniform_periodic_knots
from tests.oracles import bspline_exact, knot_insertion_exact

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_1d_bspline(
    knots: list[float],
    degree: int,
    ctrl: list[list[float]],
    is_rational: bool = False,
) -> Bspline:
    """Create a 1D Bspline from lists."""
    space_1d = BsplineSpace1D(knots, degree)
    space = BsplineSpace([space_1d])
    return Bspline(space, np.array(ctrl, dtype=np.float64), is_rational=is_rational)


def _eval_pts_1d(
    bspline: Bspline, n: int = 50
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float32 | np.float64]]:
    """Return (pts, values) on a dense grid for a 1D Bspline."""
    lo, hi = bspline.space.spaces[0].domain
    pts = np.linspace(float(lo), float(hi), n, dtype=np.float64)
    vals = bspline.evaluate(pts)
    return pts, vals


def _eval_pts_2d(
    bspline: Bspline, nu: int = 15, nv: int = 15
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float32 | np.float64]]:
    """Return (pts, values) on a grid for a 2D Bspline."""
    lo_u, hi_u = bspline.space.spaces[0].domain
    lo_v, hi_v = bspline.space.spaces[1].domain
    us = np.linspace(float(lo_u), float(hi_u), nu, dtype=np.float64)
    vs = np.linspace(float(lo_v), float(hi_v), nv, dtype=np.float64)
    uu, vv = np.meshgrid(us, vs, indexing="ij")
    pts = np.column_stack([uu.ravel(), vv.ravel()])
    vals = bspline.evaluate(pts)
    return pts, vals


# ---------------------------------------------------------------------------
# BsplineSpace1D.insert_knots
# ---------------------------------------------------------------------------


class TestBsplineSpace1DInsertKnots:
    """Test BsplineSpace1D.insert_knots."""

    def test_insert_single_knot_updates_knot_vector(self) -> None:
        """Inserting one knot adds it to the knot vector."""
        space = BsplineSpace1D([0, 0, 0, 1, 2, 2, 2], 2)
        new_space = space.insert_knots([0.5])
        assert np.any(np.isclose(new_space.knots, 0.5))

    def test_insert_single_knot_increases_num_basis(self) -> None:
        """Inserting one new knot adds one basis function."""
        space = BsplineSpace1D([0, 0, 0, 1, 2, 2, 2], 2)
        new_space = space.insert_knots([0.5])
        assert new_space.num_basis == space.num_basis + 1

    def test_insert_multiple_knots(self) -> None:
        """Inserting k knots increases num_basis by k."""
        space = BsplineSpace1D([0, 0, 0, 1, 1, 1], 2)
        new_space = space.insert_knots([0.25, 0.5, 0.75])
        assert new_space.num_basis == space.num_basis + 3

    def test_insert_existing_knot_raises_multiplicity(self) -> None:
        """Inserting a knot that would exceed degree+1 multiplicity raises ValueError."""
        # [0,0,0,1,1,1]: degree 2, knot 0 already has multiplicity 3 = degree+1
        space = BsplineSpace1D([0, 0, 0, 1, 1, 1], 2)
        with pytest.raises(ValueError, match="multiplicity"):
            space.insert_knots([0.0])

    def test_insert_knot_at_multiplicity_limit(self) -> None:
        """Inserting a knot that reaches (but does not exceed) degree+1 is allowed."""
        # [0,0,0,0.5,1,1,1]: interior knot 0.5 has multiplicity 1; inserting once more → 2
        space = BsplineSpace1D([0, 0, 0, 0.5, 1, 1, 1], 2)
        new_space = space.insert_knots([0.5])
        assert np.sum(np.isclose(new_space.knots, 0.5)) == 2
        # Inserting 0.5 once more reaches the maximum multiplicity degree+1=3.
        new_space2 = new_space.insert_knots([0.5])
        assert np.sum(np.isclose(new_space2.knots, 0.5)) == 3

    def test_insert_repeated_knots_in_one_call(self) -> None:
        """Inserting [0.5, 0.5] in one call raises multiplicity from 1 to degree+1=3."""
        # degree=2, so max multiplicity = 3; starting from 1, insert [0.5, 0.5] → 3
        space = BsplineSpace1D([0, 0, 0, 0.5, 1, 1, 1], 2)
        new_space = space.insert_knots([0.5, 0.5])
        assert np.sum(np.isclose(new_space.knots, 0.5)) == 3

    def test_insert_out_of_domain_raises(self) -> None:
        """Values outside the domain raise ValueError."""
        space = BsplineSpace1D([0, 0, 0, 1, 1, 1], 2)
        with pytest.raises(ValueError, match="domain"):
            space.insert_knots([-0.5])
        with pytest.raises(ValueError, match="domain"):
            space.insert_knots([1.5])

    def test_insert_empty_raises(self) -> None:
        """Inserting an empty array raises ValueError."""
        space = BsplineSpace1D([0, 0, 0, 1, 1, 1], 2)
        with pytest.raises(ValueError, match="empty"):
            space.insert_knots([])

    def test_degree_preserved(self) -> None:
        """Degree is preserved after knot insertion."""
        space = BsplineSpace1D([0, 0, 0, 1, 2, 2, 2], 2)
        new_space = space.insert_knots([0.7])
        assert new_space.degree == space.degree


# ---------------------------------------------------------------------------
# BsplineSpace1D.subdivide
# ---------------------------------------------------------------------------


class TestBsplineSpace1DSubdivide:
    """Test BsplineSpace1D.subdivide."""

    def test_subdivide_n_less_than_2_raises(self) -> None:
        """Subdivide with n < 2 (including 1, 0, and negative values) raises ValueError."""
        space = BsplineSpace1D([0, 0, 0, 1, 1, 1], 2)
        for bad in (1, 0, -1, -5):
            with pytest.raises(ValueError, match="n_subdivisions"):
                space.subdivide(bad)

    def test_subdivide_2_single_span(self) -> None:
        """subdivide(2) on a single-span knot vector inserts the midpoint."""
        space = BsplineSpace1D([0, 0, 0, 1, 1, 1], 2)
        new_space = space.subdivide(2)
        assert np.any(np.isclose(new_space.knots, 0.5))

    def test_subdivide_3_single_span(self) -> None:
        """subdivide(3) on a single-span knot vector inserts two equidistant points."""
        space = BsplineSpace1D([0, 0, 0, 1, 1, 1], 2)
        new_space = space.subdivide(3)
        knots = new_space.knots
        assert any(np.isclose(knots, 1 / 3))
        assert any(np.isclose(knots, 2 / 3))

    def test_subdivide_2_multi_span(self) -> None:
        """subdivide(2) on a multi-span knot vector inserts midpoints in each span."""
        space = BsplineSpace1D([0, 0, 0, 1, 2, 2, 2], 2)
        new_space = space.subdivide(2)
        # Unique domain knots were [0, 1, 2]; midpoints 0.5 and 1.5 should appear.
        assert any(np.isclose(new_space.knots, 0.5))
        assert any(np.isclose(new_space.knots, 1.5))

    def test_subdivide_regularity_default_gives_multiplicity_1(self) -> None:
        """Default regularity=degree-1 inserts each knot once (multiplicity 1)."""
        space = BsplineSpace1D([0, 0, 0, 1, 1, 1], 2)
        new_space = space.subdivide(2)  # regularity defaults to degree-1=1
        assert np.sum(np.isclose(new_space.knots, 0.5)) == 1

    def test_subdivide_regularity_0_gives_multiplicity_degree(self) -> None:
        """regularity=0 inserts each knot degree times (C^0 continuity)."""
        # degree=2, regularity=0 → repeat=2
        space = BsplineSpace1D([0, 0, 0, 1, 1, 1], 2)
        new_space = space.subdivide(2, regularity=0)
        assert np.sum(np.isclose(new_space.knots, 0.5)) == 2

    def test_subdivide_regularity_minus1_gives_multiplicity_degree_plus1(self) -> None:
        """regularity=-1 inserts each knot degree+1 times (discontinuous, C^{-1})."""
        # degree=2, regularity=-1 → repeat=3
        space = BsplineSpace1D([0, 0, 0, 1, 1, 1], 2)
        new_space = space.subdivide(2, regularity=-1)
        assert np.sum(np.isclose(new_space.knots, 0.5)) == 3

    def test_subdivide_regularity_out_of_range_raises(self) -> None:
        """Regularity outside [-1, degree-1] raises ValueError."""
        space = BsplineSpace1D([0, 0, 0, 1, 1, 1], 2)
        with pytest.raises(ValueError, match="regularity"):
            space.subdivide(2, regularity=2)  # degree-1=1, so 2 is out of range
        with pytest.raises(ValueError, match="regularity"):
            space.subdivide(2, regularity=-2)


# ---------------------------------------------------------------------------
# Bspline.insert_knots — 1D non-rational
# ---------------------------------------------------------------------------


class TestBsplineInsertKnots1DNonRational:
    """Test Bspline.insert_knots for 1D non-rational B-splines."""

    def test_1d_shorthand_flat_array(self) -> None:
        """A flat 1D array is accepted for a 1D Bspline."""
        bspline = _make_1d_bspline([0, 0, 0, 1, 1, 1], 2, [[0, 0], [0.5, 1], [1, 0]])
        new_bs = bspline.insert_knots(np.array([0.5]))
        assert new_bs.space.spaces[0].num_basis == bspline.space.spaces[0].num_basis + 1

    def test_1d_geometry_preserved_after_insertion(self) -> None:
        """Geometry (evaluated values) is preserved after knot insertion."""
        bspline = _make_1d_bspline(
            [0, 0, 0, 1, 2, 2, 2],
            2,
            [[0.0, 0.0], [1.0, 1.5], [2.0, 0.5], [3.0, 1.0]],
        )
        new_bs = bspline.insert_knots([0.5, 1.5])

        pts = np.linspace(0.0, 2.0, 60, dtype=np.float64)
        old_vals = bspline.evaluate(pts)
        new_vals = new_bs.evaluate(pts)
        np.testing.assert_allclose(new_vals, old_vals, atol=1e-12)

    def test_1d_list_of_knots(self) -> None:
        """A plain Python list of knots is accepted."""
        bspline = _make_1d_bspline([0, 0, 0, 1, 1, 1], 2, [[0, 0], [0.5, 1], [1, 0]])
        new_bs = bspline.insert_knots([0.25, 0.75])
        assert new_bs.space.spaces[0].num_basis == bspline.space.spaces[0].num_basis + 2

    def test_1d_empty_insertion_raises(self) -> None:
        """Inserting an empty array in 1D raises ValueError."""
        bspline = _make_1d_bspline([0, 0, 0, 1, 1, 1], 2, [[0, 0], [0.5, 1], [1, 0]])
        with pytest.raises(ValueError):
            bspline.insert_knots([])

    def test_1d_out_of_domain_raises(self) -> None:
        """Knots outside the domain raise ValueError."""
        bspline = _make_1d_bspline([0, 0, 0, 1, 1, 1], 2, [[0, 0], [0.5, 1], [1, 0]])
        with pytest.raises(ValueError, match="domain"):
            bspline.insert_knots([1.5])

    def test_1d_multiplicity_exceeded_raises(self) -> None:
        """Exceeding maximum multiplicity raises ValueError."""
        bspline = _make_1d_bspline([0, 0, 0, 1, 1, 1], 2, [[0, 0], [0.5, 1], [1, 0]])
        with pytest.raises(ValueError, match="multiplicity"):
            bspline.insert_knots([0.0])

    def test_1d_knot_already_present_increases_multiplicity(self) -> None:
        """Inserting a knot that already exists increases its multiplicity."""
        bspline = _make_1d_bspline(
            [0, 0, 0, 0.5, 1, 1, 1],
            2,
            [[0, 0], [0.25, 1], [0.75, 1], [1, 0]],
        )
        new_bs = bspline.insert_knots([0.5])
        knots = new_bs.space.spaces[0].knots
        assert np.sum(np.isclose(knots, 0.5)) == 2

    def test_1d_repeated_knots_in_one_call_reaches_max_multiplicity(self) -> None:
        """Inserting [0.5, 0.5] in one call raises multiplicity from 1 to degree+1=3."""
        bspline = _make_1d_bspline(
            [0, 0, 0, 0.5, 1, 1, 1],
            2,
            [[0, 0], [0.25, 1], [0.75, 1], [1, 0]],
        )
        new_bs = bspline.insert_knots([0.5, 0.5])
        knots = new_bs.space.spaces[0].knots
        assert np.sum(np.isclose(knots, 0.5)) == 3


# ---------------------------------------------------------------------------
# Bspline.insert_knots — 1D rational (NURBS)
# ---------------------------------------------------------------------------


class TestBsplineInsertKnots1DRational:
    """Test Bspline.insert_knots for 1D rational (NURBS) B-splines."""

    def test_nurbs_geometry_preserved(self) -> None:
        """Geometry of a rational B-spline is preserved after knot insertion.

        Uses a standard quarter-circle NURBS representation (degree 2):
        control points in homogeneous form [wx, wy, w].
        """
        w = np.sqrt(2.0) / 2.0
        knots = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
        ctrl = np.array([[1.0, 0.0, 1.0], [w, w, w], [0.0, 1.0, 1.0]], dtype=np.float64)
        bspline = _make_1d_bspline(knots, 2, ctrl.tolist(), is_rational=True)

        new_bs = bspline.insert_knots([0.5])

        pts = np.linspace(0.0, 1.0, 40, dtype=np.float64)
        old_vals = bspline.evaluate(pts)
        new_vals = new_bs.evaluate(pts)
        np.testing.assert_allclose(new_vals, old_vals, atol=1e-12)


# ---------------------------------------------------------------------------
# Bspline.insert_knots — multi-dimensional
# ---------------------------------------------------------------------------


class TestBsplineInsertKnotsMultiDim:
    """Test Bspline.insert_knots for multi-dimensional B-splines."""

    def _make_bilinear_surface(self) -> Bspline:
        """Create a simple bilinear tensor-product surface."""
        space_u = BsplineSpace1D([0, 0, 1, 1], 1)  # 2 basis functions
        space_v = BsplineSpace1D([0, 0, 1, 1], 1)  # 2 basis functions
        space = BsplineSpace([space_u, space_v])
        # 2x2 grid of 2D control points → shape (2, 2, 2)
        ctrl = np.array([[[0.0, 0.0], [0.0, 1.0]], [[1.0, 0.0], [1.0, 1.0]]], dtype=np.float64)
        return Bspline(space, ctrl, is_rational=False)

    def _make_biquadratic_surface(self) -> Bspline:
        """Create a simple biquadratic tensor-product B-spline surface."""
        space_u = BsplineSpace1D([0, 0, 0, 1, 2, 2, 2], 2)  # 4 basis
        space_v = BsplineSpace1D([0, 0, 0, 1, 1, 1], 2)  # 3 basis
        space = BsplineSpace([space_u, space_v])
        rng = np.random.default_rng(42)
        ctrl = rng.standard_normal((4, 3, 2)).astype(np.float64)
        return Bspline(space, ctrl, is_rational=False)

    def test_2d_insert_one_direction_only(self) -> None:
        """Inserting in one direction (None for other) preserves geometry."""
        bspline = self._make_biquadratic_surface()

        new_bs = bspline.insert_knots([np.array([0.5, 1.5]), None])

        _, old_vals = _eval_pts_2d(bspline)
        _, new_vals = _eval_pts_2d(new_bs)
        np.testing.assert_allclose(new_vals, old_vals, atol=1e-12)

    def test_2d_insert_both_directions(self) -> None:
        """Inserting in both directions preserves geometry."""
        bspline = self._make_biquadratic_surface()

        new_bs = bspline.insert_knots([np.array([0.5, 1.5]), np.array([0.5])])

        _, old_vals = _eval_pts_2d(bspline)
        _, new_vals = _eval_pts_2d(new_bs)
        np.testing.assert_allclose(new_vals, old_vals, atol=1e-12)

    def test_2d_wrong_sequence_length_raises(self) -> None:
        """Sequence length != dim raises ValueError."""
        bspline = self._make_bilinear_surface()
        with pytest.raises(ValueError, match="dim"):
            bspline.insert_knots([np.array([0.5])])  # need length 2

    def test_2d_all_none_raises(self) -> None:
        """A sequence of all-None raises ValueError."""
        bspline = self._make_bilinear_surface()
        with pytest.raises(ValueError):
            bspline.insert_knots([None, None])

    def test_2d_all_empty_raises(self) -> None:
        """A sequence of all-empty arrays raises ValueError."""
        bspline = self._make_bilinear_surface()
        with pytest.raises(ValueError):
            bspline.insert_knots([[], []])


# ---------------------------------------------------------------------------
# Bspline.subdivide — 1D
# ---------------------------------------------------------------------------


class TestBsplineSubdivide1D:
    """Test Bspline.subdivide for 1D B-splines."""

    def test_subdivide_n1_raises(self) -> None:
        """subdivide(1) raises ValueError."""
        bspline = _make_1d_bspline([0, 0, 0, 1, 1, 1], 2, [[0, 0], [0.5, 1], [1, 0]])
        with pytest.raises(ValueError):
            bspline.subdivide(1)

    def test_subdivide_n_less_than_1_raises(self) -> None:
        """Subdivide with n < 1 raises ValueError."""
        bspline = _make_1d_bspline([0, 0, 0, 1, 1, 1], 2, [[0, 0], [0.5, 1], [1, 0]])
        with pytest.raises(ValueError, match="n_subdivisions"):
            bspline.subdivide(0)

    def test_subdivide_2_geometry_preserved(self) -> None:
        """subdivide(2) inserts midpoints and preserves geometry."""
        bspline = _make_1d_bspline(
            [0, 0, 0, 1, 2, 2, 2],
            2,
            [[0.0, 0.0], [1.0, 1.5], [2.0, 0.5], [3.0, 1.0]],
        )
        new_bs = bspline.subdivide(2)

        knots = new_bs.space.spaces[0].knots
        assert any(np.isclose(knots, 0.5))
        assert any(np.isclose(knots, 1.5))

        pts = np.linspace(0.0, 2.0, 60, dtype=np.float64)
        old_vals = bspline.evaluate(pts)
        new_vals = new_bs.evaluate(pts)
        np.testing.assert_allclose(new_vals, old_vals, atol=1e-12)

    def test_subdivide_3_geometry_preserved(self) -> None:
        """subdivide(3) splits each span into 3 and preserves geometry."""
        bspline = _make_1d_bspline([0, 0, 0, 1, 1, 1], 2, [[0, 0], [0.5, 1], [1, 0]])
        new_bs = bspline.subdivide(3)

        pts = np.linspace(0.0, 1.0, 60, dtype=np.float64)
        old_vals = bspline.evaluate(pts)
        new_vals = new_bs.evaluate(pts)
        np.testing.assert_allclose(new_vals, old_vals, atol=1e-12)

    def test_subdivide_regularity_0_gives_multiplicity_degree(self) -> None:
        """regularity=0 inserts each new knot degree times (C^0 continuity)."""
        # degree=2, regularity=0 → repeat=2; midpoint 0.5 inserted twice
        bspline = _make_1d_bspline([0, 0, 0, 1, 1, 1], 2, [[0, 0], [0.5, 1], [1, 0]])
        new_bs = bspline.subdivide(2, regularity=0)
        knots = new_bs.space.spaces[0].knots
        assert np.sum(np.isclose(knots, 0.5)) == 2

    def test_subdivide_regularity_minus1_gives_discontinuous(self) -> None:
        """regularity=-1 inserts each new knot degree+1 times (C^{-1}, discontinuous)."""
        # degree=2, regularity=-1 → repeat=3; midpoint 0.5 inserted three times
        bspline = _make_1d_bspline([0, 0, 0, 1, 1, 1], 2, [[0, 0], [0.5, 1], [1, 0]])
        new_bs = bspline.subdivide(2, regularity=-1)
        knots = new_bs.space.spaces[0].knots
        assert np.sum(np.isclose(knots, 0.5)) == 3

    def test_subdivide_regularity_out_of_range_raises(self) -> None:
        """Regularity outside valid range raises ValueError."""
        bspline = _make_1d_bspline([0, 0, 0, 1, 1, 1], 2, [[0, 0], [0.5, 1], [1, 0]])
        with pytest.raises(ValueError, match="regularity"):
            bspline.subdivide(2, regularity=2)
        with pytest.raises(ValueError, match="regularity"):
            bspline.subdivide(2, regularity=-2)


# ---------------------------------------------------------------------------
# Bspline.subdivide — multi-dimensional
# ---------------------------------------------------------------------------


class TestBsplineSubdivideMultiDim:
    """Test Bspline.subdivide for multi-dimensional B-splines."""

    def _make_biquadratic_surface(self) -> Bspline:
        """Create a simple biquadratic tensor-product B-spline surface."""
        space_u = BsplineSpace1D([0, 0, 0, 1, 2, 2, 2], 2)
        space_v = BsplineSpace1D([0, 0, 0, 1, 1, 1], 2)
        space = BsplineSpace([space_u, space_v])
        rng = np.random.default_rng(7)
        ctrl = rng.standard_normal((4, 3, 2)).astype(np.float64)
        return Bspline(space, ctrl, is_rational=False)

    def test_subdivide_int_broadcasts_to_all_directions(self) -> None:
        """A single int applies to all directions and preserves geometry."""
        bspline = self._make_biquadratic_surface()
        new_bs = bspline.subdivide(2)

        _, old_vals = _eval_pts_2d(bspline)
        _, new_vals = _eval_pts_2d(new_bs)
        np.testing.assert_allclose(new_vals, old_vals, atol=1e-12)

    def test_subdivide_per_direction_with_none(self) -> None:
        """Per-direction sequence with None skips that direction."""
        bspline = self._make_biquadratic_surface()
        new_bs = bspline.subdivide([2, None])

        # Only u direction was refined.
        assert new_bs.space.spaces[0].num_basis > bspline.space.spaces[0].num_basis
        assert new_bs.space.spaces[1].num_basis == bspline.space.spaces[1].num_basis

        _, old_vals = _eval_pts_2d(bspline)
        _, new_vals = _eval_pts_2d(new_bs)
        np.testing.assert_allclose(new_vals, old_vals, atol=1e-12)

    def test_subdivide_sequence_wrong_length_raises(self) -> None:
        """Sequence length != dim raises ValueError."""
        bspline = self._make_biquadratic_surface()
        with pytest.raises(ValueError, match="dim"):
            bspline.subdivide([2])  # dim == 2, need length 2

    def test_subdivide_all_n1_raises(self) -> None:
        """[1, 1] raises ValueError (at least one direction must be >= 2)."""
        bspline = self._make_biquadratic_surface()
        with pytest.raises(ValueError):
            bspline.subdivide([1, 1])

    def test_subdivide_one_direction_n1_ok(self) -> None:
        """[2, 1] is valid — only u is refined, geometry preserved."""
        bspline = self._make_biquadratic_surface()
        new_bs = bspline.subdivide([2, 1])

        assert new_bs.space.spaces[0].num_basis > bspline.space.spaces[0].num_basis
        assert new_bs.space.spaces[1].num_basis == bspline.space.spaces[1].num_basis

        _, old_vals = _eval_pts_2d(bspline)
        _, new_vals = _eval_pts_2d(new_bs)
        np.testing.assert_allclose(new_vals, old_vals, atol=1e-12)

    def test_subdivide_regularity_multi_dim(self) -> None:
        """Regularity parameter is respected for each active direction."""
        bspline = self._make_biquadratic_surface()
        # degree=2 in both directions; regularity=0 → each knot inserted twice
        new_bs = bspline.subdivide(2, regularity=0)

        knots_u = new_bs.space.spaces[0].knots
        knots_v = new_bs.space.spaces[1].knots
        # u: domain [0,2], midpoint 0.5 and 1.5 should appear twice each
        assert np.sum(np.isclose(knots_u, 0.5)) == 2
        # v: domain [0,1], midpoint 0.5 should appear twice
        assert np.sum(np.isclose(knots_v, 0.5)) == 2

        _, old_vals = _eval_pts_2d(bspline)
        _, new_vals = _eval_pts_2d(new_bs)
        np.testing.assert_allclose(new_vals, old_vals, atol=1e-12)


# ---------------------------------------------------------------------------
# Periodic flag behaviour after insert_knots / subdivide
# ---------------------------------------------------------------------------


def _space_route_outcome(space: BsplineSpace1D, new_knots: list[float]) -> BsplineSpace1D | str:
    """Insert into the space alone: the space, or the message of the refusal."""
    try:
        return space.insert_knots(new_knots)
    except ValueError as err:
        return str(err)


def _bspline_route_outcome(space: BsplineSpace1D, new_knots: list[float]) -> BsplineSpace1D | str:
    """Insert through a spline over the space: its space, or the message of the refusal."""
    rng = np.random.default_rng(0)
    ctrl = rng.standard_normal((space.num_basis, 1)).astype(space.dtype)
    bsp = Bspline(BsplineSpace([space]), ctrl)
    try:
        return bsp.insert_knots(np.asarray(new_knots, dtype=space.dtype)).space.spaces[0]
    except ValueError as err:
        return str(err)


def _assert_same_space(got: BsplineSpace1D, want: BsplineSpace1D) -> None:
    """Assert two spaces equal: the knots exactly, and the rest.

    Exact, since both routes build the knots by the same steps (the ghost knots by one
    ``build_periodic_knot_vector``), so equal inputs give equal bits.
    """
    np.testing.assert_array_equal(got.knots, want.knots, strict=True)
    assert got.degree == want.degree
    assert got.periodic == want.periodic
    assert got.num_basis == want.num_basis
    assert got.tolerance == want.tolerance


def _uniform_periodic_space(
    degree: int, shift: float = 0.0, dtype: Any = np.float64
) -> BsplineSpace1D:
    """The uniform periodic space of 8 basis functions over ``[shift, shift + 8]``."""
    knots = np.arange(-degree, 8 + degree + 1, dtype=np.float64) + shift
    return BsplineSpace1D(knots.astype(dtype), degree, periodic=True)


class TestPeriodicInsertKnotsFlag:
    """A periodic space stays periodic through insert_knots and subdivide.

    The oracle is the route through a spline, `Bspline.insert_knots`, which refines a periodic
    direction in open form and closes it again: the space alone must give the space that route
    gives, for any control net. The knot vectors near the seam are also checked against literals
    derived by hand (the seam copy of a value ``x`` is ``x`` shifted by the period, 8).
    """

    @pytest.mark.parametrize(
        "x,expected",
        [
            (2.5, [-2, -1, 0, 1, 2, 2.5, 3, 4, 5, 6, 7, 8, 9, 10]),
            (0.5, [-2, -1, 0, 0.5, 1, 2, 3, 4, 5, 6, 7, 8, 8.5, 9]),
            (7.5, [-1, -0.5, 0, 1, 2, 3, 4, 5, 6, 7, 7.5, 8, 9, 10]),
        ],
    )
    def test_insert_knots_keeps_periodicity(self, x: float, expected: list[float]) -> None:
        """insert_knots on a periodic space gives the periodic space the spline route gives."""
        space = _uniform_periodic_space(2)

        got = space.insert_knots([x])

        assert got.periodic is True
        assert got.num_basis == 9
        np.testing.assert_array_equal(got.knots, np.asarray(expected, dtype=np.float64))
        want = _bspline_route_outcome(space, [x])
        assert isinstance(want, BsplineSpace1D)
        _assert_same_space(got, want)

    @pytest.mark.parametrize("degree", [1, 2, 3])
    @pytest.mark.parametrize("n", [2, 3])
    def test_subdivide_keeps_periodicity(self, degree: int, n: int) -> None:
        """Subdivide on a periodic space gives the periodic space the spline route gives."""
        space = _uniform_periodic_space(degree)
        rng = np.random.default_rng(1)
        bsp = Bspline(BsplineSpace([space]), rng.standard_normal((space.num_basis, 1)))

        got = space.subdivide(n)

        # Splitting each of the 8 spans into n at maximum continuity gives 8 * n periodic basis
        # functions.
        assert got.periodic is True
        assert got.num_basis == 8 * n
        _assert_same_space(got, bsp.subdivide(n).space.spaces[0])

    def test_insert_knots_C0_periodic_keeps_periodicity(self) -> None:
        """insert_knots on a C^0 periodic space returns a periodic space."""
        degree = 2
        knots = create_uniform_periodic_knots(num_intervals=4, degree=degree, continuity=0)
        space = BsplineSpace1D(knots, degree, periodic=True)

        got = space.insert_knots([0.125])

        assert got.periodic is True
        want = _bspline_route_outcome(space, [0.125])
        assert isinstance(want, BsplineSpace1D)
        _assert_same_space(got, want)

    # float32 at 1e5 resolves no knot spacing of this mesh, which the space refuses to build.
    @pytest.mark.parametrize(
        ("dtype", "start"),
        [(np.float64, 1e3), (np.float64, 99999.98545362042), (np.float32, 1e3)],
    )
    @pytest.mark.parametrize("frac", [0.3, 0.02, 0.98, 0.0, 1.0])
    def test_far_from_origin_routes_agree(self, dtype: Any, start: float, frac: float) -> None:
        """Far from the origin, on knots periodic only to rounding, both routes give one space.

        The intervals are not dyadic, so at an offset the stored knots (computed in float64, then
        rounded to ``dtype``) are periodic only up to the rounding of their coordinates (the case
        of the C++ test "insert_knots and elevate_degree: a periodic spline far from the origin is
        not refused"). ``frac`` places the value inside the first or last span, or at either seam
        end.
        """
        length = 0.015914817195152864
        knots = create_uniform_periodic_knots(11, 2, continuity=1, domain=(start, start + length))
        space = BsplineSpace1D(knots.astype(dtype), 2, periodic=True)
        lo, hi = space.domain
        x = float(lo) + frac * (float(hi) - float(lo))

        got = _space_route_outcome(space, [x])
        want = _bspline_route_outcome(space, [x])

        assert isinstance(want, BsplineSpace1D), want
        assert isinstance(got, BsplineSpace1D), got
        _assert_same_space(got, want)

    @pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
    def test_non_finite_value_refused_as_the_spline_route(self, value: float) -> None:
        """A NaN or infinite value is refused, with the spline route's message."""
        space = _uniform_periodic_space(2)

        got = _space_route_outcome(space, [value])
        want = _bspline_route_outcome(space, [value])

        assert isinstance(want, str)
        assert got == want

    def test_seam_refusal_matches_the_spline_route(self) -> None:
        """A seam raised above the degree is refused as the spline route refuses it."""
        space = _uniform_periodic_space(2)

        got = _space_route_outcome(space, [0.0, 8.0])
        want = _bspline_route_outcome(space, [0.0, 8.0])

        assert isinstance(want, str)
        assert got == want

    def test_degree_0_refusal_matches_the_spline_route(self) -> None:
        """A periodic space of degree 0 cannot be closed again, and both routes say so alike."""
        space = BsplineSpace1D(np.arange(0.0, 9.0), 0, periodic=True)

        got = _space_route_outcome(space, [2.5])
        want = _bspline_route_outcome(space, [2.5])

        assert isinstance(want, str)
        assert got == want


# ---------------------------------------------------------------------------
# Periodic Bspline: insert_knots and subdivide preserve periodicity
# ---------------------------------------------------------------------------


def _make_periodic_bspline(
    num_intervals: int,
    degree: int,
    continuity: int | None = None,
    rank: int = 2,
) -> Bspline:
    """Create a 1D periodic B-spline with sequential control points."""
    knots = create_uniform_periodic_knots(num_intervals, degree, continuity=continuity)
    space_1d = BsplineSpace1D(knots, degree, periodic=True)
    space = BsplineSpace([space_1d])
    rng = np.random.default_rng(42)
    ctrl = rng.random((space.num_total_basis, rank))
    return Bspline(space, ctrl)


class TestPeriodicBsplineInsertKnots:
    """Test that Bspline.insert_knots preserves periodicity and geometry."""

    @pytest.mark.parametrize(
        "degree,continuity",
        [(2, None), (3, None), (3, 1), (3, 0), (2, 0)],
    )
    def test_insert_knots_preserves_periodic(self, degree: int, continuity: int | None) -> None:
        """insert_knots on a periodic Bspline returns a periodic Bspline."""
        bsp = _make_periodic_bspline(4, degree, continuity)
        refined = bsp.insert_knots(np.array([0.125, 0.375]))

        assert refined.space.spaces[0].periodic

    @pytest.mark.parametrize(
        "degree,continuity",
        [(2, None), (3, None), (3, 1), (3, 0), (2, 0)],
    )
    def test_insert_knots_preserves_geometry(self, degree: int, continuity: int | None) -> None:
        """insert_knots on a periodic Bspline preserves geometry."""
        bsp = _make_periodic_bspline(4, degree, continuity)
        refined = bsp.insert_knots(np.array([0.125, 0.375]))

        pts = np.linspace(0.01, 0.99, 50)
        orig = bsp.to_open_bspline().evaluate(pts)
        ref = refined.to_open_bspline().evaluate(pts)
        np.testing.assert_allclose(orig, ref, atol=1e-12)

    def test_insert_knots_multidim_mixed_periodic_open(self) -> None:
        """insert_knots preserves periodicity for mixed periodic/open 2D splines."""
        # Direction 0: periodic, direction 1: open
        knots_per = create_uniform_periodic_knots(num_intervals=4, degree=2)
        knots_open = np.array([0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0])
        space = BsplineSpace(
            [
                BsplineSpace1D(knots_per, 2, periodic=True),
                BsplineSpace1D(knots_open, 2),
            ]
        )
        rng = np.random.default_rng(42)
        ctrl = rng.random((*space.num_basis, 2))
        bsp = Bspline(space, ctrl)

        refined = bsp.insert_knots([np.array([0.125]), np.array([0.25])])

        assert refined.space.spaces[0].periodic
        assert not refined.space.spaces[1].periodic

        pts = rng.random((30, 2))
        pts[:, 0] = pts[:, 0] * 0.98 + 0.01
        orig = bsp.to_open_bspline().evaluate(pts)
        ref = refined.to_open_bspline().evaluate(pts)
        np.testing.assert_allclose(orig, ref, atol=1e-12)

    def test_insert_knots_rational_periodic(self) -> None:
        """insert_knots preserves periodic NURBS geometry."""
        knots = create_uniform_periodic_knots(num_intervals=4, degree=3)
        space_1d = BsplineSpace1D(knots, 3, periodic=True)
        space = BsplineSpace([space_1d])
        n = space.num_total_basis
        rng = np.random.default_rng(42)
        ctrl_h = rng.random((n, 3))  # (x, y, w) homogeneous
        ctrl_h[:, -1] = np.abs(ctrl_h[:, -1]) + 0.5  # positive weights
        bsp = Bspline(space, ctrl_h, is_rational=True)

        refined = bsp.insert_knots(np.array([0.125]))

        assert refined.space.spaces[0].periodic
        assert refined.is_rational

        pts = np.linspace(0.01, 0.99, 50)
        orig = bsp.to_open_bspline().evaluate(pts)
        ref = refined.to_open_bspline().evaluate(pts)
        np.testing.assert_allclose(orig, ref, atol=1e-12)


def _periodic_with_seam(seam_copies: int, degree: int) -> Bspline:
    """Build a periodic scalar B-spline of period 1 with ``seam_copies`` copies of the seam 0.

    The domain knots of one period are ``0`` repeated ``seam_copies`` times, then ``0.25``,
    ``0.5`` and ``0.75``; knot ``i`` is the cycle's ``(i - degree) % len(cycle)``-th entry shifted
    by its period, so ``knots[degree]`` is the first copy of the seam.

    Args:
        seam_copies (int): The seam multiplicity, at most ``degree``.
        degree (int): The degree.

    Returns:
        Bspline: The periodic B-spline, control points drawn from a seeded generator.
    """
    cycle = [0.0] * seam_copies + [0.25, 0.5, 0.75]
    n = len(cycle) + 2 * degree + 1
    knots = np.array(
        [cycle[(i - degree) % len(cycle)] + ((i - degree) // len(cycle)) for i in range(n)]
    )
    space = BsplineSpace([BsplineSpace1D(knots, degree, periodic=True)])
    rng = np.random.default_rng(100 * degree + seam_copies)
    return Bspline(space, rng.random((space.num_total_basis, 2)))


class TestPeriodicInsertKnotsAtTheSeam:
    """Issue #106: a knot at a periodic seam raises the seam multiplicity while it stays <= degree.

    The seam of a periodic space holds at most ``degree`` copies, so a seam of ``m <= degree - 1``
    copies takes one more, the same mapping in a space whose seam is less smooth. Insertion used to
    refuse it at every multiplicity, counting the copies against ``degree + 1`` in the open form,
    which holds ``degree + 1`` of each end whatever the seam held.
    """

    @pytest.mark.parametrize(("degree", "seam_copies"), [(2, 1), (3, 1), (3, 2)])
    @pytest.mark.parametrize("end", [0.0, 1.0])
    def test_the_seam_multiplicity_grows_and_the_curve_stays(
        self, degree: int, seam_copies: int, end: float
    ) -> None:
        """The result is periodic with one more seam copy and the input's values.

        Oracle: the input's own values at the tolerance the periodic insertions above assert
        (``atol=1e-12``), through the open form of each.
        """
        bsp = _periodic_with_seam(seam_copies, degree)

        refined = bsp.insert_knots([end])

        space = refined.space.spaces[0]
        assert space.periodic
        assert int(np.sum(space.knots == 0.0)) == seam_copies + 1
        assert space.num_basis == bsp.space.spaces[0].num_basis + 1
        pts = np.linspace(0.01, 0.99, 50)
        np.testing.assert_allclose(
            refined.to_open_bspline().evaluate(pts),
            bsp.to_open_bspline().evaluate(pts),
            atol=1e-12,
        )

    def test_a_seam_knot_and_an_interior_knot_in_one_call(self) -> None:
        """Both are inserted: the seam gains a copy and the interior knot appears once."""
        bsp = _periodic_with_seam(1, 2)

        refined = bsp.insert_knots([0.0, 0.375])

        space = refined.space.spaces[0]
        assert space.periodic
        assert int(np.sum(space.knots == 0.0)) == 2
        assert int(np.sum(space.knots == 0.375)) == 1
        pts = np.linspace(0.01, 0.99, 50)
        np.testing.assert_allclose(
            refined.to_open_bspline().evaluate(pts),
            bsp.to_open_bspline().evaluate(pts),
            atol=1e-12,
        )

    @pytest.mark.parametrize("degree", [1, 2, 3])
    @pytest.mark.parametrize("end", [0.0, 1.0])
    def test_a_seam_of_degree_copies_is_refused_by_the_seam_rule(
        self, degree: int, end: float
    ) -> None:
        """At ``m = degree`` one more copy is a discontinuous seam, refused by its rule.

        The message is the seam rule's (``a periodic space of degree p repeats its seam knot``),
        not the open form's count ("exceed the maximum multiplicity").
        """
        bsp = _periodic_with_seam(degree, degree)
        prefix = (
            "insert_knots: with the inserted seam knots, a periodic space of degree "
            f"{degree} repeats its seam knot 0.0 {degree + 1} times, more than degree = {degree}"
        )

        with pytest.raises(ValueError, match=re.escape(prefix)) as info:
            bsp.insert_knots([end])

        assert "exceed the maximum multiplicity" not in str(info.value)
        assert "to_open_bspline" in str(info.value)


class TestPeriodicInsertKnotsWithinToleranceOfBothNeighbours:
    """A float32 knot within the knot tolerance of both its neighbours (#144).

    At ``|x| ~ 1000`` the float32 knot tolerance (``8 eps max(span, |a|, |b|)``) is about 9.5e-4,
    while 11 intervals on a span of 0.0159 are 1.45e-3 wide: the midpoint of an interval lies
    within the tolerance of both ends, and the ends are not within it of each other.
    """

    @staticmethod
    def _case() -> tuple[Bspline, npt.NDArray[np.float32]]:
        """Build the periodic float32 spline and the knot to insert, the midpoint of its domain.

        Returns:
            tuple[Bspline, npt.NDArray[np.float32]]: The spline and the one-knot array.
        """
        f32 = np.float32
        a, b = f32(1000.0), f32(1000.0 + 0.015914817195152864)
        space_1d = BsplineSpace1D(
            create_uniform_periodic_knots(11, 2, 1, (a, b), f32), 2, periodic=True
        )
        rng = np.random.default_rng(424242)
        ctrl = rng.standard_normal((space_1d.num_basis, 1)).astype(f32)
        bsp = Bspline(BsplineSpace([space_1d]), ctrl)
        lo, hi = space_1d.domain
        return bsp, np.array([0.5 * (lo + hi)], dtype=f32)

    @staticmethod
    def _refusal(bsp: Bspline, x: npt.NDArray[np.float32]) -> str:
        """The refusal's pattern: it names the knot to insert and the knot tolerance.

        Args:
            bsp (Bspline): The spline the knot is inserted into.
            x (npt.NDArray[np.float32]): The one-knot array.

        Returns:
            str: A regular expression the error message must match.
        """
        tol = bsp.space.spaces[0].tolerance
        return rf"Inserting \[{re.escape(str(x[0]))}\] .*tolerance {re.escape(repr(tol))}"

    def test_the_periodic_insertion_refuses_naming_the_knot(self) -> None:
        """The knot would join its two neighbours into one knot, so the insertion is refused.

        A space snaps each knot class onto its first knot; here the class would run from one
        neighbour to the other, more than the tolerance apart, and snapping it would move a knot
        by more than the tolerance while the control points were computed for the knots unmoved.
        """
        bsp, x = self._case()
        with pytest.raises(ValueError, match=self._refusal(bsp, x)):
            bsp.insert_knots(x)

    def test_the_open_form_refuses_alike(self) -> None:
        """The open form refuses the same insertion with the same message."""
        bsp, x = self._case()
        opened = bsp.to_open_bspline()
        with pytest.raises(ValueError, match=self._refusal(opened, x)):
            opened.insert_knots(x)

    def test_a_knot_within_the_tolerance_of_one_neighbour_is_accepted(self) -> None:
        """The refusal is not wider than the join: a knot near one neighbour only is inserted.

        A quarter of the tolerance past an interior knot is within the tolerance of that knot and
        about 1.2 tolerances from the next (the knots are 1.45e-3 apart, the tolerance about
        9.5e-4), so the two are one knot of multiplicity 2. This pins the acceptance only: a knot
        within the tolerance of another is that knot, and the space stores it there.
        """
        bsp, _ = self._case()
        opened = bsp.to_open_bspline()
        knot = opened.space.spaces[0].knots[4]
        x = np.array([knot + np.float32(0.25 * opened.space.spaces[0].tolerance)], dtype=np.float32)

        _, open_mults = opened.insert_knots(x).space.spaces[0].get_unique_knots_and_multiplicity()
        assert int(np.max(open_mults[1:-1])) == 2
        assert bsp.insert_knots(x).space.spaces[0].periodic

    def test_the_space_insertion_and_subdivision_refuse_alike(self) -> None:
        """``BsplineSpace1D.insert_knots`` and ``subdivide`` go through the same refusal.

        In the subdivided space only the interval ``[1000.01, 1000.0114]`` is narrower than twice
        the float32 tolerance (about 9.5e-4) at ``|x| ~ 1000``: its midpoint is within it of both
        ends, and the other midpoints are not.
        """
        bsp, x = self._case()
        with pytest.raises(ValueError, match=r"into one knot"):
            bsp.to_open_bspline().space.spaces[0].insert_knots(x)
        knots = np.array(
            [1000.0] * 3 + [1000.01, 1000.0114, 1000.05] + [1000.1] * 3, dtype=np.float32
        )
        with pytest.raises(ValueError, match=r"into one knot"):
            BsplineSpace1D(knots, 2).subdivide(2)
        ctrl = np.ones((BsplineSpace1D(knots, 2).num_basis, 1), dtype=np.float32)
        with pytest.raises(ValueError, match=r"into one knot"):
            Bspline(BsplineSpace([BsplineSpace1D(knots, 2)]), ctrl).subdivide(2)

    @staticmethod
    def _chained() -> tuple[Bspline, float]:
        """Build an unsnapped open float64 spline holding a chained knot class, and its tolerance.

        Two knots added after an interior knot ``K``, at ``K + 0.6 tol`` and ``K + 1.2 tol``, each
        within the tolerance of the one before, make one class whose ends are more than the
        tolerance apart. ``snap_knots=False`` keeps them; the control points are refined exactly
        (the Oslo matrix of the open knots into the new ones), so the spline is the periodic one
        it was opened from. In float64 on ``[0, 1]`` the seam is exact, which the float32 case at
        ``|x| ~ 1000`` is not.

        Returns:
            tuple[Bspline, float]: The spline and the tolerance of its open form.
        """
        space_1d = BsplineSpace1D(
            create_uniform_periodic_knots(5, 2, 1, (0.0, 1.0), np.float64), 2, periodic=True
        )
        rng = np.random.default_rng(424243)
        ctrl = rng.standard_normal((space_1d.num_basis, 1))
        opened = Bspline(BsplineSpace([space_1d]), ctrl).to_open_bspline()
        open_knots = opened.space.spaces[0].knots
        tol = opened.space.spaces[0].tolerance
        k = open_knots[4]
        knots = np.sort(np.concatenate([open_knots, [k + 0.6 * tol, k + 1.2 * tol]]))
        refined = oslo_matrix(2, np.asarray(open_knots, dtype=np.float64), knots) @ (
            opened.control_points
        )
        return Bspline(BsplineSpace([BsplineSpace1D(knots, 2, snap_knots=False)]), refined), tol

    def test_to_periodic_refuses_a_knot_class_wider_than_the_tolerance(self) -> None:
        """An unsnapped open space holding a chained class is refused by name on its way back."""
        chained, tol = self._chained()
        with pytest.raises(ValueError, match=rf"tolerance {re.escape(repr(tol))} of the next"):
            chained.to_periodic()

    def test_a_space_holding_a_chained_class_refuses_every_insertion(self) -> None:
        """An insertion far from the chained class is refused, naming the class it holds."""
        chained, _ = self._chained()
        with pytest.raises(ValueError, match=r"^The knot vector holds the knots from "):
            chained.insert_knots(np.array([0.1]))


class TestInsertKnotsKeepsTheSplineWhereTheSpaceSnaps:
    """An inserted knot the refined space snaps leaves the spline unchanged (#152).

    The refined space stores each knot class (consecutive steps within its tolerance) as its first
    knot. Knot insertion must compute the control points for the knots the space stores, or the
    returned spline moves by about ``tol * max|f'|``. The oracle is the input spline itself:
    insertion does not change the curve, so the two are compared at sample points against
    ``64 eps`` times the input's size. That factor is a heuristic margin over the rounding of the
    Oslo sums and of evaluation, each of order ``(degree + 1) eps``; the defect is orders of
    magnitude above it in both cases of issue #152.
    """

    @staticmethod
    def _max_change(before: Bspline, after: Bspline, n: int) -> float:
        """The largest change of the spline over ``n`` sample points of its domain.

        Args:
            before (Bspline): The input spline.
            after (Bspline): The refined spline.
            n (int): The number of sample points.

        Returns:
            float: ``max |after(t) - before(t)|``.
        """
        lo, hi = before.space.spaces[0].domain
        dtype = before.control_points.dtype
        t = np.linspace(lo, hi, n, dtype=dtype)
        return float(np.max(np.abs(after.evaluate(t) - before.evaluate(t))))

    def test_a_periodic_run_just_wider_than_the_tolerance_is_kept(self) -> None:
        """Case A: knots at steps just above the input tolerance, in a periodic float64 cubic.

        The steps exceed the input space's tolerance, so the insertion accepts them as separate
        knots; the refined periodic space's ghost knots differ, and with them the tolerance it
        derives, by one ulp, which made it snap the run onto one knot.
        """
        pk = np.array(
            [
                -0.09999999999999999,
                -0.09999999999999999,
                0.0,
                0.0,
                0.09999999999999999,
                0.09999999999999999,
                0.19999999999999998,
                0.19999999999999998,
                0.3,
                0.3,
                0.39999999999999997,
                0.39999999999999997,
            ]
        )
        space_1d = BsplineSpace1D(pk, 3, periodic=True)
        rng = np.random.default_rng(0)
        bsp = Bspline(BsplineSpace([space_1d]), rng.standard_normal((space_1d.num_basis, 1)))
        refined = bsp.insert_knots(np.array([0.1999999999999991, 0.20000000000000087]))

        bound = 64.0 * np.finfo(np.float64).eps * float(np.max(np.abs(bsp.control_points)))
        assert self._max_change(bsp, refined, 20001) <= bound

    @pytest.mark.parametrize("offset", [-0.4, -0.25, 0.25, 0.4])
    @pytest.mark.parametrize("periodic", [False, True])
    def test_a_knot_within_the_tolerance_of_one_knot_is_that_knot(
        self, offset: float, periodic: bool
    ) -> None:
        """Case B: a float32 knot inside one knot's tolerance, at ``|x| ~ 1000``, both forms.

        The knot is ``offset`` tolerances from an interior knot and more than the tolerance from
        every other (the knots are 1.45e-3 apart, the tolerance about 9.5e-4), so it is that knot:
        the insertion repeats it. In open form the oracle is the input spline. In periodic form it
        is the insertion of the existing knot itself: there even that moves the curve far beyond
        the bound, through the open and periodic round trip in float32 this far from the origin, a
        mechanism apart from this one, so only the agreement of the two insertions is #152's.
        """
        bsp, _ = TestPeriodicInsertKnotsWithinToleranceOfBothNeighbours._case()
        target = bsp if periodic else bsp.to_open_bspline()
        opened = bsp.to_open_bspline().space.spaces[0]
        knot = opened.knots[4]
        x = np.array([knot + np.float32(offset * opened.tolerance)], dtype=np.float32)
        refined = target.insert_knots(x)
        oracle = target.insert_knots(np.array([knot], dtype=np.float32)) if periodic else target

        t = np.linspace(*target.space.spaces[0].domain, 2001, dtype=np.float32)
        bound = 64.0 * float(np.finfo(np.float32).eps) * float(np.max(np.abs(target.evaluate(t))))
        assert self._max_change(oracle, refined, 2001) <= bound

    @pytest.mark.parametrize("offset", [-0.4, 0.4])
    def test_the_space_keeps_the_existing_knot_as_the_spline_does(self, offset: float) -> None:
        """``BsplineSpace1D.insert_knots`` stores the existing knot, as ``Bspline.insert_knots``.

        A knot below an existing one is the first of its class, which a space built from the knots
        as merged would store, moving the existing knot; the refined space must hold the original
        one, so the existing knot is kept. The oracle is exact: the knot vector the spline's
        insertion stores, compared value by value.
        """
        bsp, _ = TestPeriodicInsertKnotsWithinToleranceOfBothNeighbours._case()
        opened = bsp.to_open_bspline()
        space = opened.space.spaces[0]
        knot = space.knots[4]
        x = np.array([knot + np.float32(offset * space.tolerance)], dtype=np.float32)

        refined_space = space.insert_knots(x)
        np.testing.assert_array_equal(
            refined_space.knots, opened.insert_knots(x).space.spaces[0].knots
        )
        assert np.count_nonzero(refined_space.knots == knot) == 2

    @pytest.mark.parametrize("dtype", [np.float64, np.float32])
    @pytest.mark.parametrize("ulps", [1, 8])
    def test_knots_stored_apart_without_snapping_are_kept(
        self, dtype: type[np.floating], ulps: int
    ) -> None:
        """An insertion into a space built unsnapped keeps the knots it holds within the tolerance.

        The space holds ``0.5`` and ``0.5 + ulps`` ulp as two knots (``snap_knots=False``), and a
        knot is inserted far from both. Snapping only the inserted knots leaves the existing ones
        as they are, so the refined knot vector contains the input's and the control points are
        those of an exact insertion: the oracle is the input spline. Writing a class's existing
        knots over with one value breaks that containment, and the control points come out of the
        recurrence for a vector that does not refine the input's.
        """
        u = float(np.spacing(dtype(0.5)))
        knots = np.array([0, 0, 0, 0.5, 0.5 + ulps * u, 1, 1, 1], dtype=dtype)
        space = BsplineSpace1D(knots, 2, snap_knots=False)
        assert space.knots[3] != space.knots[4], "the premise: the two knots are stored apart"
        rng = np.random.default_rng(1)
        bsp = Bspline(
            BsplineSpace([space]), rng.standard_normal((space.num_basis, 1)).astype(dtype)
        )
        refined = bsp.insert_knots(np.array([0.25], dtype=dtype))

        t = np.linspace(0.0, 1.0, 4001, dtype=dtype)
        bound = 64.0 * float(np.finfo(dtype).eps) * float(np.max(np.abs(bsp.evaluate(t))))
        assert self._max_change(bsp, refined, 4001) <= bound


class TestInsertIntoAnUnsnappedClass:
    """Inserting into a class of distinct stored knots keeps the knots in order (#227).

    A space built with ``snap_knots=False`` can hold distinct knots within its tolerance of each
    other. A value inserted among them is stored as the nearest of them, the lower on a tie, so the
    knots stay sorted, every original one is kept and the control points are an exact refinement.
    That holds for a non-periodic space only: refining a periodic one keeps only the first knot of
    each class. The oracles are the exact knot vector, by hand or as a sorted union, and the input
    spline, which a non-periodic insertion does not change: the two are compared at the knots,
    inside the class and between, against the bound of
    :class:`TestInsertKnotsKeepsTheSplineWhereTheSpaceSnaps`.
    """

    @staticmethod
    def _assert_same_spline(before: Bspline, after: Bspline) -> None:
        """Check that ``after`` evaluates to ``before``, at the knots and between them.

        Args:
            before (Bspline): The input spline.
            after (Bspline): The refined spline.
        """
        space = before.space.spaces[0]
        dtype = before.control_points.dtype
        lo, hi = space.domain
        inside = space.knots[(space.knots >= lo) & (space.knots <= hi)]
        beside = np.concatenate([np.nextafter(inside, lo), np.nextafter(inside, hi)])
        t = np.concatenate([np.linspace(lo, hi, 201, dtype=dtype), inside, beside])
        bound = 64.0 * float(np.finfo(dtype).eps) * float(np.max(np.abs(before.control_points)))
        change = float(np.max(np.abs(after.evaluate(t) - before.evaluate(t))))
        assert change <= bound

    @pytest.mark.parametrize(
        ("value", "stored"),
        [
            (0.5, 0.5),
            (0.5 + 1e-15, 0.5 + 1e-15),
            (0.5 + 1.2e-15, 0.5 + 1e-15),
            (0.5 + 2e-16, 0.5),
            (0.5 - 2e-16, 0.5),
        ],
    )
    def test_a_value_is_stored_as_the_nearest_knot_of_its_class(
        self, value: float, stored: float
    ) -> None:
        """The issue's space takes each stored knot, a value above both, between and below."""
        knots = np.array([0, 0, 0, 0.5, 0.5 + 1e-15, 1, 1, 1])
        space = BsplineSpace1D(knots, 2, snap_knots=False)
        assert space.knots[4] - space.knots[3] <= space.tolerance, "the premise: one class"
        bsp = Bspline(BsplineSpace([space]), np.arange(5.0)[:, None])

        refined = bsp.insert_knots([value])

        want = np.sort(np.append(knots, stored))
        np.testing.assert_array_equal(refined.space.spaces[0].knots, want)
        np.testing.assert_array_equal(space.insert_knots([value]).knots, want)
        self._assert_same_spline(bsp, refined)

    @pytest.mark.parametrize("degree", [2, 3])
    def test_a_periodic_space_stores_a_class_as_its_first_knot(self, degree: int) -> None:
        """A periodic direction accepts the second knot of a class and loses it.

        Closing the refined open form stores each class as its first knot. This pins that known
        limit on the knots inside the domain. The spline is not compared, since it is not preserved
        in general.
        """
        uniform = create_uniform_periodic_knots(6, degree, degree - 1, (0.0, 1.0), np.float64)
        first = float(uniform[degree + 3])
        value = first + 1e-15
        space = BsplineSpace1D(
            np.sort(np.append(uniform, value)), degree, periodic=True, snap_knots=False
        )
        assert value in space.knots, "the premise: the second knot is stored apart"
        rng = np.random.default_rng(2)
        bsp = Bspline(BsplineSpace([space]), rng.standard_normal((space.num_basis, 1)))

        refined = bsp.insert_knots([value])

        assert refined.space.spaces[0].periodic
        for knots in (refined.space.spaces[0].knots, space.insert_knots([value]).knots):
            inside = knots[(knots >= 0.0) & (knots <= 1.0)]
            np.testing.assert_array_equal(
                inside, np.sort(np.append(uniform[degree:-degree], [first, first]))
            )

    @pytest.mark.parametrize("dtype", [np.float64, np.float32])
    @pytest.mark.parametrize("seed", range(20))
    def test_random_classes_keep_every_knot_in_order(
        self, dtype: type[np.floating], seed: int
    ) -> None:
        """Random spaces with two or three knots in one tolerance, and values inside the class.

        Each insertion returns sorted knots that hold every original one, or refuses in a message
        naming the values, exactly where the class would hold more than ``degree + 1`` knots.
        """
        rng = np.random.default_rng([227, seed])
        accepted = 0
        for _ in range(20):
            degree = int(rng.integers(1, 6))
            start = float(rng.choice([0.0, -3.0, 100.0]))
            ends = np.array([start, start + 1.0], dtype=dtype)
            tol = BsplineSpace1D(np.repeat(ends, degree + 1), degree).tolerance
            first = dtype(start + rng.uniform(0.3, 0.7))
            spacing = np.abs(np.spacing(first))
            steps = int(tol / float(spacing))
            width = int(rng.integers(2, steps + 1))
            offsets = [0, width] if rng.integers(2) else [0, int(rng.integers(1, width)), width]
            members = np.array([first + dtype(k) * spacing for k in offsets], dtype=dtype)
            others = np.array([start + 0.125, start + 0.875], dtype=dtype)
            knots = np.sort(np.concatenate([np.repeat(ends, degree + 1), others, members]))
            if len(members) > degree + 1:
                continue
            space = BsplineSpace1D(knots, degree, snap_knots=False)
            np.testing.assert_array_equal(space.knots, knots)
            assert members[-1] - members[0] <= space.tolerance, "the premise: one class"
            ctrl = rng.uniform(-1.0, 1.0, (space.num_basis, 2)).astype(dtype)
            bsp = Bspline(BsplineSpace([space]), ctrl)
            count = int(rng.integers(1, 4))
            picks = rng.integers(0, width + 1, count)
            values = np.array([first + dtype(k) * spacing for k in picks], dtype=dtype)

            if len(members) + count > degree + 1:
                with pytest.raises(ValueError, match="maximum multiplicity") as info:
                    bsp.insert_knots(values)
                assert all(str(v) in str(info.value) for v in values), str(info.value)
                continue
            refined = bsp.insert_knots(values)
            nearest = [members[int(np.argmin(np.abs(members - v)))] for v in values]
            np.testing.assert_array_equal(
                refined.space.spaces[0].knots, np.sort(np.concatenate([knots, nearest]))
            )
            self._assert_same_spline(bsp, refined)
            accepted += 1
        assert accepted > 0, "the premise: some insertions are accepted"


class TestPeriodicBsplineSubdivide:
    """Test that Bspline.subdivide preserves periodicity and geometry."""

    @pytest.mark.parametrize(
        "degree,continuity",
        [(2, None), (3, None), (3, 1), (2, 0)],
    )
    def test_subdivide_preserves_periodic(self, degree: int, continuity: int | None) -> None:
        """Subdivide on a periodic Bspline returns a periodic Bspline."""
        bsp = _make_periodic_bspline(4, degree, continuity)
        subdivided = bsp.subdivide(2)

        assert subdivided.space.spaces[0].periodic

    @pytest.mark.parametrize(
        "degree,continuity",
        [(2, None), (3, None), (3, 1), (2, 0)],
    )
    def test_subdivide_preserves_geometry(self, degree: int, continuity: int | None) -> None:
        """Subdivide on a periodic Bspline preserves geometry."""
        bsp = _make_periodic_bspline(4, degree, continuity)
        subdivided = bsp.subdivide(2)

        pts = np.linspace(0.01, 0.99, 50)
        orig = bsp.to_open_bspline().evaluate(pts)
        sub = subdivided.to_open_bspline().evaluate(pts)
        np.testing.assert_allclose(orig, sub, atol=1e-12)


# ---------------------------------------------------------------------------
# Banded Oslo rows
# ---------------------------------------------------------------------------

_EPS = float(np.finfo(np.float64).eps)

_OSLO_ATOL_FACTOR = 8.0
"""Safety factor on the agreement between the banded and dense Oslo sweeps.

The two run the same recurrence over the same knot differences in the same
order — the banded one simply skips the entries the dense one computes as exact
zeros — so they agree bit for bit whenever the compiler emits the same
instructions, which is what is observed here. The bound is written in eps rather
than as an equality because the assertion crosses a compilation boundary: the
reference is interpreted NumPy while the kernel is compiled, and a fused
multiply-add contracted by one and not the other moves the last bit without
anything being wrong. Eight eps is the classic forward bound for the three
roundings per entry, with room for that contraction.
"""


def _dense_oslo_reference(
    degree: int,
    old_knots: npt.NDArray[np.float64],
    new_knots: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Build the Oslo matrix by the dense sweep the banded kernel replaced.

    Kept here as an oracle: it walks every column at every order, so it makes no
    assumption about where the discrete B-splines are supported.

    Args:
        degree (int): Polynomial degree.
        old_knots (npt.NDArray[np.float64]): Original knot vector.
        new_knots (npt.NDArray[np.float64]): Refined knot vector.

    Returns:
        npt.NDArray[np.float64]: Dense refinement matrix of shape ``(m+1, n+1)``.
    """
    n = old_knots.shape[0] - degree - 2
    m = new_knots.shape[0] - degree - 2

    previous = np.zeros((m + 1, n + 2))
    current = np.zeros((m + 1, n + 2))

    for i in range(m + 1):
        j = int(np.searchsorted(old_knots, new_knots[i], side="right")) - 1
        previous[i, min(max(j, 0), n)] = 1.0

    for k in range(2, degree + 2):
        current[:] = 0.0
        for i in range(m + 1):
            sik = new_knots[i + k - 1]
            for j in range(n + 1):
                value = 0.0
                denom1 = old_knots[j + k - 1] - old_knots[j]
                if denom1 > 0.0:
                    value += (sik - old_knots[j]) / denom1 * previous[i, j]
                denom2 = old_knots[j + k] - old_knots[j + 1]
                if denom2 > 0.0:
                    value += (old_knots[j + k] - sik) / denom2 * previous[i, j + 1]
                current[i, j] = value
        previous[:] = current

    return previous[:, : n + 1].copy()


def _scatter_oslo_rows(
    alphas: npt.NDArray[np.float64], first_col: npt.NDArray[np.int64], n_cols: int
) -> npt.NDArray[np.float64]:
    """Place banded rows into a dense matrix, dropping columns outside the space.

    Args:
        alphas (npt.NDArray[np.float64]): Bands of shape ``(m+1, degree+1)``.
        first_col (npt.NDArray[np.int64]): Global column of each band's first entry.
        n_cols (int): Number of old control points.

    Returns:
        npt.NDArray[np.float64]: Dense matrix of shape ``(m+1, n_cols)``.
    """
    dense = np.zeros((alphas.shape[0], n_cols))
    for i in range(alphas.shape[0]):
        for offset in range(alphas.shape[1]):
            col = int(first_col[i]) + offset
            if 0 <= col < n_cols:
                dense[i, col] = alphas[i, offset]
    return dense


def _oslo_case(
    degree: int, kind: str, seed: int
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Build an (old, refined) knot-vector pair of the requested shape.

    Args:
        degree (int): Polynomial degree.
        kind (str): One of ``uniform``, ``non_uniform``, ``multiple``,
            ``single_knot``, ``re_insert``, ``many``.
        seed (int): Seed for the random parts.

    Returns:
        tuple: ``(old_knots, new_knots)`` with ``new_knots`` a superset.
    """
    rng = np.random.default_rng(seed)
    if kind == "non_uniform":
        interior = np.sort(rng.random(5))
    elif kind == "multiple":
        # Interior knots repeated up to multiplicity `degree`.
        interior = np.repeat(np.array([0.25, 0.5, 0.75]), max(1, degree))
    else:
        interior = np.linspace(0.0, 1.0, 6)[1:-1]

    old = np.concatenate([np.zeros(degree + 1), interior, np.ones(degree + 1)])

    if kind == "single_knot":
        inserted = np.array([0.37])
    elif kind == "re_insert":
        # Raise the multiplicity of knots that are already there.
        existing = np.unique(old[degree + 1 : old.shape[0] - degree - 1])
        inserted = np.repeat(existing, max(1, degree - 1)) if existing.size else np.array([0.5])
    elif kind == "many":
        inserted = np.sort(rng.random(37))
    else:
        inserted = np.sort(rng.random(4))

    return old, np.sort(np.concatenate([old, inserted]))


_OSLO_KINDS = ["uniform", "non_uniform", "multiple", "single_knot", "re_insert", "many"]


def _inserted_knots(
    old: npt.NDArray[np.float64], new: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Get the knots ``new`` holds beyond ``old``, with multiplicity.

    Args:
        old (npt.NDArray[np.float64]): Original knot vector.
        new (npt.NDArray[np.float64]): Refined knot vector, a superset of ``old``.

    Returns:
        npt.NDArray[np.float64]: The multiset difference, ascending.
    """
    remaining = new.tolist()
    for k in old.tolist():
        remaining.remove(k)
    return np.asarray(remaining, dtype=np.float64)


class TestOsloBandedRows:
    """The banded row recurrence against the dense sweep it replaced.

    Consistency checks (mirror M5): the dense sweep is a Python transcription of the recurrence
    the banded kernel runs, so agreement shows the banding drops nothing, not that the recurrence
    is right. The independent oracle is :class:`TestAgainstBoehmInsertion` below.
    """

    @pytest.mark.parametrize("degree", range(9))
    @pytest.mark.parametrize("kind", _OSLO_KINDS)
    def test_banded_rows_reproduce_the_dense_sweep(self, degree: int, kind: str) -> None:
        """Scattering the bands gives back the dense refinement matrix."""
        old, new = _oslo_case(degree, kind, seed=degree * 10 + len(kind))
        reference = _dense_oslo_reference(degree, old, new)

        alphas, first_col = oslo_rows(degree, old, new)
        scattered = _scatter_oslo_rows(alphas, first_col, reference.shape[1])

        assert alphas.shape == (reference.shape[0], degree + 1)
        assert first_col.shape == (reference.shape[0],)
        np.testing.assert_allclose(scattered, reference, rtol=0.0, atol=_OSLO_ATOL_FACTOR * _EPS)

    @pytest.mark.parametrize("degree", range(9))
    @pytest.mark.parametrize("kind", _OSLO_KINDS)
    def test_dense_wrapper_is_unchanged(self, degree: int, kind: str) -> None:
        """The public dense kernel still returns what the dense sweep returned."""
        old, new = _oslo_case(degree, kind, seed=degree + 3)

        np.testing.assert_allclose(
            oslo_matrix(degree, old, new),
            _dense_oslo_reference(degree, old, new),
            rtol=0.0,
            atol=_OSLO_ATOL_FACTOR * _EPS,
        )

    @pytest.mark.parametrize("degree", range(1, 7))
    @pytest.mark.parametrize("kind", _OSLO_KINDS)
    def test_the_dense_matrix_has_no_nonzeros_outside_the_band(
        self, degree: int, kind: str
    ) -> None:
        """Everything the dense sweep computes outside the band is exactly zero.

        This is the claim the whole change rests on, so it is checked against the
        dense oracle rather than against the banded kernel.
        """
        old, new = _oslo_case(degree, kind, seed=degree * 7 + 1)
        reference = _dense_oslo_reference(degree, old, new)
        _, first_col = oslo_rows(degree, old, new)

        for i in range(reference.shape[0]):
            nonzero = np.flatnonzero(reference[i] != 0.0)
            if nonzero.size:
                assert nonzero.min() >= first_col[i]
                assert nonzero.max() <= first_col[i] + degree

    @pytest.mark.parametrize("degree", range(9))
    @pytest.mark.parametrize("kind", _OSLO_KINDS)
    def test_rows_sum_to_one(self, degree: int, kind: str) -> None:
        """Discrete B-splines form a partition of unity on every row."""
        old, new = _oslo_case(degree, kind, seed=degree * 5 + 2)
        alphas, first_col = oslo_rows(degree, old, new)
        n_cols = old.shape[0] - degree - 1

        sums = _scatter_oslo_rows(alphas, first_col, n_cols).sum(axis=1)

        np.testing.assert_allclose(sums, 1.0, rtol=0.0, atol=_OSLO_ATOL_FACTOR * _EPS)

    @pytest.mark.parametrize("degree", [2, 3, 4, 5])
    def test_periodic_knot_vectors_push_the_band_left_of_the_space(self, degree: int) -> None:
        """A non-clamped knot vector produces bands that start before column 0.

        The clipping in the kernel's consumers is therefore load-bearing, not
        defensive: on these vectors some spans sit inside the first ``degree``
        knots.
        """
        periodic = np.asarray(
            create_uniform_periodic_knots(num_intervals=6, degree=degree), dtype=np.float64
        )
        refined = np.sort(np.concatenate([periodic, np.array([0.05, 0.55])]))

        alphas, first_col = oslo_rows(degree, periodic, refined)
        n_cols = periodic.shape[0] - degree - 1

        assert (first_col < 0).any()
        reference = _dense_oslo_reference(degree, periodic, refined)
        np.testing.assert_allclose(
            _scatter_oslo_rows(alphas, first_col, n_cols),
            reference,
            rtol=0.0,
            atol=_OSLO_ATOL_FACTOR * _EPS,
        )

    @pytest.mark.parametrize("degree", range(1, 7))
    @pytest.mark.parametrize("kind", _OSLO_KINDS)
    def test_insertion_matches_the_dense_matrix_product(self, degree: int, kind: str) -> None:
        """Applying the bands agrees with multiplying by the dense matrix.

        The two sum the same products in a different order, so they are compared
        within the forward bound of a dot product of ``degree + 1`` terms rather
        than by equality.
        """
        rng = np.random.default_rng(degree * 11 + len(kind))
        old, new = _oslo_case(degree, kind, seed=degree + 17)
        ctrl = rng.standard_normal((old.shape[0] - degree - 1, 3))

        space = BsplineSpace([BsplineSpace1D(old, degree)])
        inserted = _inserted_knots(old, new)
        banded = Bspline(space, ctrl).insert_knots(inserted).control_points
        dense = _dense_oslo_reference(degree, old, new) @ ctrl

        atol = (degree + 1) * _EPS * float(np.max(np.abs(ctrl)))
        np.testing.assert_allclose(banded, dense, rtol=0.0, atol=atol)

    @pytest.mark.parametrize("degree", range(1, 7))
    @pytest.mark.parametrize("rational", [False, True])
    def test_geometry_is_preserved(self, degree: int, rational: bool) -> None:
        """Refinement leaves the mapping unchanged at a thousand random points."""
        rng = np.random.default_rng(degree * 3 + int(rational))
        knots = np.concatenate([np.zeros(degree), np.linspace(0.0, 1.0, 7), np.ones(degree)])
        space = BsplineSpace([BsplineSpace1D(knots, degree)])
        ctrl = rng.random((space.num_total_basis, 4)) + 1.0
        bsp = Bspline(space, ctrl, is_rational=rational)

        refined = bsp.insert_knots(np.sort(rng.random(23)))

        pts = np.sort(rng.random(1000))
        atol = 64.0 * _EPS * float(np.max(np.abs(bsp.evaluate(pts))))
        np.testing.assert_allclose(refined.evaluate(pts), bsp.evaluate(pts), rtol=0.0, atol=atol)


# ---------------------------------------------------------------------------
# Independent oracle: Boehm's insertion, exact-rational
# ---------------------------------------------------------------------------


def _dyadic_case(degree: int, kind: str) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Build an (old, inserted) pair whose knots are multiples of 1/64 (exact in float32).

    Args:
        degree (int): Polynomial degree.
        kind (str): One of the ``_OSLO_KINDS``.

    Returns:
        tuple: ``(old_knots, inserted_knots)``.
    """
    rng = np.random.default_rng(1000 + degree * 13 + len(kind))
    if kind == "non_uniform":
        interior = np.sort(rng.integers(1, 63, 5)) / 64.0
    elif kind == "multiple":
        interior = np.repeat(np.array([0.25, 0.5, 0.75]), max(1, degree))
    else:
        interior = np.array([0.125, 0.25, 0.5, 0.625])
    old = np.concatenate([np.zeros(degree + 1), interior, np.ones(degree + 1)])
    if kind == "single_knot":
        inserted = np.array([23 / 64])
    elif kind == "re_insert":
        existing = np.unique(old[degree + 1 : old.shape[0] - degree - 1])
        inserted = np.repeat(existing, max(1, degree - 1))
    elif kind == "many":
        inserted = np.sort(rng.choice(np.arange(1, 64), size=37, replace=False)) / 64.0
    else:
        inserted = np.sort(rng.choice(np.arange(1, 64), size=4, replace=False)) / 64.0
    return old, inserted


def _exact_error(got: npt.NDArray[np.floating[Any]], want: list[list[Fraction]]) -> float:
    """Get the largest ``|got - want|`` against exact fractions, compared exactly.

    Args:
        got (npt.NDArray[np.floating]): The computed array, ``(rows, cols)``.
        want (list[list[Fraction]]): The exact fractions, the same shape.

    Returns:
        float: The largest absolute difference.
    """
    worst = 0.0
    for row_got, row_want in zip(np.atleast_2d(got).tolist(), want, strict=True):
        for g, w in zip(row_got, row_want, strict=True):
            worst = max(worst, float(abs(bspline_exact.exact(g) - w)))
    return worst


class TestAgainstBoehmInsertion:
    """The Oslo matrix, the refined control points and the refined curve against exact Boehm."""

    @pytest.mark.parametrize("dtype", [np.float64, np.float32])
    @pytest.mark.parametrize("degree", range(1, 7))
    @pytest.mark.parametrize("kind", _OSLO_KINDS)
    def test_oslo_matrix_equals_repeated_boehm_insertion(
        self, degree: int, kind: str, dtype: type
    ) -> None:
        """The refinement matrix is the exact insertion applied to the identity.

        Oracle: :mod:`tests.oracles.knot_insertion_exact`, Boehm's one-knot insertion in
        fractions, one knot at a time (the definition of insertion, not the discrete B-spline
        recurrence). Tolerance: each entry is a convex combination built by ``degree`` levels of
        three roundings and one addition of nonnegative terms, so within ``4 degree u`` of the
        exact entry (``u = eps / 2``); ``6 degree u`` keeps a margin of half for contraction and
        vector width.
        """
        old, inserted = _dyadic_case(degree, kind)
        new = np.sort(np.concatenate([old, inserted]))
        fn = _testing.oslo_matrix_f32 if dtype == np.float32 else oslo_matrix
        got = fn(degree, old.astype(dtype), new.astype(dtype))
        want = knot_insertion_exact.oslo_matrix(old, degree, inserted)
        assert got.shape == (len(want), len(want[0]))
        u = float(np.finfo(dtype).eps) / 2
        assert _exact_error(got, want) <= 6.0 * degree * u

    @pytest.mark.parametrize("dtype", [np.float64, np.float32])
    @pytest.mark.parametrize("degree", range(1, 7))
    @pytest.mark.parametrize("kind", _OSLO_KINDS)
    def test_refined_control_points_equal_repeated_boehm_insertion(
        self, degree: int, kind: str, dtype: type
    ) -> None:
        """``insert_knots`` returns the control points exact Boehm insertion gives.

        Oracle: :mod:`tests.oracles.knot_insertion_exact`. Tolerance: the matrix entries are
        within ``6 degree u`` (above) and the dot product of ``degree + 1`` terms adds
        ``(degree + 1) u`` of the sum of magnitudes, so ``8 (degree + 1) u max|P|`` covers both
        with the same margin.
        """
        old, inserted = _dyadic_case(degree, kind)
        rng = np.random.default_rng(degree * 5 + len(kind))
        n = old.shape[0] - degree - 1
        ctrl: npt.NDArray[Any] = (rng.integers(-64, 65, (n, 3)) / 64.0).astype(dtype)
        space = BsplineSpace([BsplineSpace1D(old.astype(dtype), degree)])
        refined = Bspline(space, ctrl).insert_knots(inserted)
        _, want = knot_insertion_exact.insert_knots(old, degree, ctrl.astype(np.float64), inserted)
        u = float(np.finfo(dtype).eps) / 2
        got = refined.control_points.reshape(-1, 3)
        assert _exact_error(got, want) <= 8.0 * (degree + 1) * u * float(np.max(np.abs(ctrl)))

    @pytest.mark.parametrize("dtype", [np.float64, np.float32])
    @pytest.mark.parametrize("degree", range(1, 6))
    @pytest.mark.parametrize("rational", [False, True])
    def test_insertion_preserves_the_curve_at_random_parameters(
        self, degree: int, rational: bool, dtype: type
    ) -> None:
        """The refined curve equals the original at random parameters, exactly evaluated.

        Oracle: :mod:`tests.oracles.bspline_exact` (Cox-de Boor in fractions) on the original and
        on the refined knot vector and control points; the two exact sums differ by the rounding
        of the refined control points only, ``8 (degree + 1) u max|P|``; for a rational spline
        the sums are the homogeneous coordinates (the projected curves are their quotients).
        """
        rng = np.random.default_rng(degree * 17 + int(rational))
        old = np.concatenate(
            [
                np.zeros(degree + 1),
                np.array([0.25, 0.5, 0.5, 0.75][: 4 if degree > 1 else 3]),
                np.ones(degree + 1),
            ]
        )
        n = old.shape[0] - degree - 1
        ctrl: npt.NDArray[Any] = (rng.integers(-64, 65, (n, 3)) / 64.0).astype(dtype)
        if rational:
            ctrl[:, -1] = 1.0 + np.abs(ctrl[:, -1])
        space = BsplineSpace([BsplineSpace1D(old.astype(dtype), degree)])
        before = Bspline(space, ctrl, is_rational=rational)
        after = before.insert_knots(np.array([0.125, 0.375, 0.5, 0.625, 0.875][: degree + 1]))
        u = float(np.finfo(dtype).eps) / 2
        tol = 8.0 * (degree + 1) * u * float(np.max(np.abs(ctrl)))
        k_after = after.space.spaces[0].knots
        for x in rng.integers(0, 64, 12) / 64.0:
            a = bspline_exact.homogeneous([old], [degree], ctrl.astype(np.float64), [x], [0])
            b = bspline_exact.homogeneous(
                [k_after], [degree], after.control_points.astype(np.float64), [x], [0]
            )
            assert all(abs(p - q) <= tol for p, q in zip(a, b, strict=True))
