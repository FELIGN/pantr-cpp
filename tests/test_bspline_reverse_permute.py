"""Tests for reverse and permute_directions methods on Bspline."""

import numpy as np
import numpy.typing as npt
import pytest

from pantr.bspline import Bspline, BsplineSpace, BsplineSpace1D

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_bspline_2d_surface() -> Bspline:
    """Create a 2D Bspline surface with distinct control points.

    Degree (2, 1), rank 2 — a surface in 2D space.
    """
    knots_u = np.array([0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0])
    knots_v = np.array([0.0, 0.0, 1.0, 1.0])
    space_u = BsplineSpace1D(knots_u, 2)
    space_v = BsplineSpace1D(knots_v, 1)
    space = BsplineSpace([space_u, space_v])
    # num_basis = (4, 2), rank = 2 -> shape (4, 2, 2)
    cp = np.arange(16, dtype=np.float64).reshape(4, 2, 2)
    return Bspline(space, cp)


def _make_bspline_3d_volume() -> Bspline:
    """Create a 3D Bspline volume with distinct control points.

    Degree (1, 2, 1), rank 1 — a scalar volume.
    """
    knots_u = np.array([0.0, 0.0, 1.0, 1.0])
    knots_v = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    knots_w = np.array([0.0, 0.0, 0.5, 1.0, 1.0])
    space_u = BsplineSpace1D(knots_u, 1)
    space_v = BsplineSpace1D(knots_v, 2)
    space_w = BsplineSpace1D(knots_w, 1)
    space = BsplineSpace([space_u, space_v, space_w])
    # num_basis = (2, 3, 3), rank = 1 -> shape (2, 3, 3, 1)
    cp = np.arange(18, dtype=np.float64).reshape(2, 3, 3, 1)
    return Bspline(space, cp)


# ===========================================================================
# Bspline — reverse
# ===========================================================================


class TestBsplineReverse:
    """Test Bspline.reverse()."""

    def test_reverse_1d(self) -> None:
        """Reversing a 1D Bspline flips control points and knots."""
        knots = np.array([0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0])
        space = BsplineSpace([BsplineSpace1D(knots, 2)])
        cp = np.array([[1.0], [2.0], [3.0], [4.0]])
        b = Bspline(space, cp)
        rev = b.reverse()

        np.testing.assert_array_equal(rev.control_points, cp[::-1])
        expected_knots = np.array([0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0])
        np.testing.assert_allclose(rev.space.spaces[0].knots, expected_knots, atol=1e-14)
        assert rev is not b

    def test_reverse_2d_direction_0(self) -> None:
        """Reversing direction 0 flips first axis and reverses knots."""
        b = _make_bspline_2d_surface()
        rev = b.reverse(direction=0)

        expected_cp = np.flip(b.control_points, axis=0)
        np.testing.assert_array_equal(rev.control_points, expected_cp)

        # Direction 0 knots reversed, direction 1 unchanged.
        old_knots_u = b.space.spaces[0].knots
        a, c = b.space.spaces[0].domain
        expected_knots_u = (a + c) - old_knots_u[::-1]
        np.testing.assert_allclose(rev.space.spaces[0].knots, expected_knots_u, atol=1e-14)
        np.testing.assert_array_equal(rev.space.spaces[1].knots, b.space.spaces[1].knots)

    def test_reverse_2d_direction_1(self) -> None:
        """Reversing direction 1 flips second axis and reverses knots."""
        b = _make_bspline_2d_surface()
        rev = b.reverse(direction=1)

        expected_cp = np.flip(b.control_points, axis=1)
        np.testing.assert_array_equal(rev.control_points, expected_cp)

        # Direction 0 unchanged, direction 1 knots reversed.
        np.testing.assert_array_equal(rev.space.spaces[0].knots, b.space.spaces[0].knots)

    def test_reverse_preserves_properties(self) -> None:
        """Reversing preserves degree, dim, rank, dtype."""
        b = _make_bspline_2d_surface()
        rev = b.reverse(direction=0)
        assert rev.dim == b.dim
        assert rev.degree == b.degree
        assert rev.rank == b.rank
        assert rev.dtype == b.dtype
        assert rev.is_rational == b.is_rational

    def test_reverse_in_place(self) -> None:
        """in_place=True modifies original and returns None."""
        b = _make_bspline_2d_surface()
        original_cp = b.control_points.copy()
        result = b.reverse(direction=0, in_place=True)
        assert result is None
        expected = np.flip(original_cp, axis=0)
        np.testing.assert_array_equal(b.control_points, expected)

    def test_reverse_double_is_identity(self) -> None:
        """Reversing the same direction twice yields the original."""
        b = _make_bspline_2d_surface()
        original_cp = b.control_points.copy()
        original_knots = b.space.spaces[0].knots.copy()
        rev2 = b.reverse(direction=0).reverse(direction=0)
        np.testing.assert_allclose(rev2.control_points, original_cp, atol=1e-14)
        np.testing.assert_allclose(rev2.space.spaces[0].knots, original_knots, atol=1e-14)

    def test_reverse_invalid_direction(self) -> None:
        """Raises ValueError for out-of-range direction."""
        b = _make_bspline_2d_surface()
        with pytest.raises(ValueError, match="direction must be in"):
            b.reverse(direction=2)
        with pytest.raises(ValueError, match="direction must be in"):
            b.reverse(direction=-1)

    def test_reverse_evaluates_correctly(self) -> None:
        """Reversed Bspline evaluates as b(1-t) in that direction."""
        knots = np.array([0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0])
        space = BsplineSpace([BsplineSpace1D(knots, 2)])
        cp = np.array([[0.0, 0.0], [1.0, 2.0], [2.0, 1.0], [3.0, 3.0]])
        b = Bspline(space, cp)
        rev = b.reverse()

        pts = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
        vals_b = b.evaluate(pts)
        vals_rev = rev.evaluate(1.0 - pts)
        np.testing.assert_allclose(vals_b, vals_rev, atol=1e-14)

    def test_reverse_nonunit_domain(self) -> None:
        """Reversing works on non-[0,1] domain."""
        knots = np.array([2.0, 2.0, 2.0, 3.0, 5.0, 5.0, 5.0])
        space = BsplineSpace([BsplineSpace1D(knots, 2)])
        cp = np.array([[1.0], [2.0], [3.0], [4.0]])
        b = Bspline(space, cp)
        rev = b.reverse()

        # Domain should be preserved.
        assert rev.space.spaces[0].domain == b.space.spaces[0].domain

        # Evaluate: b(t) == rev(a+c-t).
        a, c = b.space.spaces[0].domain
        pts = np.array([2.0, 2.5, 3.0, 4.0, 5.0])
        vals_b = b.evaluate(pts)
        vals_rev = rev.evaluate((a + c) - pts)
        np.testing.assert_allclose(vals_b, vals_rev, atol=1e-14)


def _seam_layout_knots(degree: int, seam: int, start_copy: int) -> list[float]:
    """Build the periodic knot vector of period 1 whose seam knot ``0`` has ``seam`` copies.

    The interior knots are ``1/8 .. 7/8`` and the domain ``[0, 1]`` starts on copy ``start_copy``
    (from 0) of the seam knot and ends on the first copy of ``1``. Knot ``i`` is the knot
    ``i - degree + start_copy`` of the doubly infinite sequence made of the tile
    ``0 (seam times), 1/8, ..., 7/8``, shifted by one per tile. Every knot is dyadic.

    Args:
        degree (int): The degree.
        seam (int): The number of copies of the seam knot, in ``[1, degree]``.
        start_copy (int): The copy of the seam knot the domain starts on, in ``[0, seam)``.

    Returns:
        list[float]: ``2 * degree + 1 + seam + 7 - start_copy`` knots.
    """
    period = seam + 7
    knots = []
    for i in range(2 * degree + 1 + period - start_copy):
        tile, at = divmod(i - degree + start_copy, period)
        knots.append(tile + (0.0 if at < seam else (at - seam + 1) / 8.0))
    return knots


def _rounding_budget(dtype: type[np.floating], degree: int, cp: npt.NDArray[np.floating]) -> float:
    """Return the bound on two evaluations of one spline by de Boor's algorithm, at one point.

    Each evaluation is ``degree`` levels of convex combinations of values bounded by the largest
    control point, each level adding at most one rounding of that magnitude and one more for the
    combination's weights, so ``2 * (degree + 1) * eps * max|cp|`` bounds one, and twice that the
    difference of two.

    Args:
        dtype (type[np.floating]): The storage type.
        degree (int): The degree.
        cp (npt.NDArray[np.floating]): The control points.

    Returns:
        float: The bound.
    """
    return 4.0 * (degree + 1) * float(np.finfo(dtype).eps) * float(np.max(np.abs(cp)))


def _check_reversal(f: Bspline, degree: int) -> None:
    """Check ``f.reverse()`` against ``f(1 - t)``, the reversed opened ``f``, and a second reversal.

    Args:
        f (Bspline): A periodic B-spline on ``[0, 1]``.
        degree (int): Its degree.
    """
    dtype = np.float32 if np.dtype(f.dtype) == np.float32 else np.float64
    tol = _rounding_budget(dtype, degree, f.control_points)
    t: npt.NDArray[np.floating] = np.asarray(np.linspace(0.0, 1.0, 11), dtype=dtype)
    r = f.reverse()
    assert r.space.spaces[0].periodic
    assert r.space.spaces[0].domain == f.space.spaces[0].domain
    want = np.asarray(f.evaluate(np.asarray(1.0 - t, dtype=dtype)))
    np.testing.assert_allclose(np.asarray(r.evaluate(t)), want, atol=tol, rtol=0.0)
    via_open = f.to_open_bspline().reverse()
    np.testing.assert_allclose(
        np.asarray(r.evaluate(t)), np.asarray(via_open.evaluate(t)), atol=tol, rtol=0.0
    )
    rr = r.reverse()
    old = f.space.spaces[0]
    knot_tol = old.tolerance
    np.testing.assert_allclose(rr.space.spaces[0].knots, old.knots, atol=knot_tol, rtol=0.0)
    np.testing.assert_allclose(np.asarray(rr.evaluate(t)), np.asarray(f.evaluate(t)), atol=tol)


class TestBsplineReversePeriodicSeam:
    """A periodic direction with a repeated seam knot reverses, from whichever copy it starts."""

    # The knots of the reported case: degree 2, the seam knot 0 doubled, the domain [0, 1] starting
    # on the first copy of 0 and ending on the first copy of 1.
    _REPORTED_KNOTS = (-0.5, -0.25, 0.0, 0.0, 0.25, 0.5, 0.75, 1.0, 1.0, 1.25)
    _REPORTED_CONTROL_POINTS = (0.625, -0.75, 0.25, -0.125, 0.875)

    def test_the_reported_layout(self) -> None:
        """The doubled seam knot, which ``reverse`` refused, reverses to ``f(1 - t)``."""
        space = BsplineSpace1D(np.array(self._REPORTED_KNOTS), 2, periodic=True)
        cp = np.array(self._REPORTED_CONTROL_POINTS).reshape(-1, 1)
        f = Bspline(BsplineSpace([space]), cp)
        assert space.num_basis == 5
        _check_reversal(f, 2)

    def test_the_control_layout_with_a_simple_seam_knot_still_reverses(self) -> None:
        """The same degree and domain with the seam knot simple."""
        knots = np.array([-0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5])
        space = BsplineSpace1D(knots, 2, periodic=True)
        cp = np.array([0.625, -0.75, 0.25, -0.125]).reshape(-1, 1)
        _check_reversal(Bspline(BsplineSpace([space]), cp), 2)

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    @pytest.mark.parametrize(
        ("degree", "seam", "start_copy"),
        [
            (degree, seam, start_copy)
            for degree in range(1, 5)
            for seam in range(1, degree + 1)
            for start_copy in range(seam)
        ],
    )
    def test_every_seam_layout(
        self, degree: int, seam: int, start_copy: int, dtype: type[np.floating]
    ) -> None:
        """Degrees 1 to 4, seam multiplicities 1 to the degree, every copy the domain starts on."""
        space = BsplineSpace1D(
            np.array(_seam_layout_knots(degree, seam, start_copy), dtype=dtype),
            degree,
            periodic=True,
        )
        assert space.num_basis == seam + 7
        # Dyadic control points of mixed sign: multiples of 1/8 in [-1, 1], all different in a row.
        cp = ((np.arange(space.num_basis) * 5 % 17 - 8) / 8.0).astype(dtype).reshape(-1, 1)
        _check_reversal(Bspline(BsplineSpace([space]), cp), degree)


# ===========================================================================
# Bspline — permute_directions
# ===========================================================================


class TestBsplinePermuteDirections:
    """Test Bspline.permute_directions()."""

    def test_permute_2d_swap(self) -> None:
        """Swapping directions transposes control points and spaces."""
        b = _make_bspline_2d_surface()
        perm = b.permute_directions([1, 0])

        expected_cp = np.transpose(b.control_points, (1, 0, 2))
        np.testing.assert_array_equal(perm.control_points, expected_cp)
        assert perm.degree == (b.degree[1], b.degree[0])

        # Spaces are swapped.
        np.testing.assert_array_equal(perm.space.spaces[0].knots, b.space.spaces[1].knots)
        np.testing.assert_array_equal(perm.space.spaces[1].knots, b.space.spaces[0].knots)

    def test_permute_3d_cyclic(self) -> None:
        """Cyclic permutation [1,2,0] on a 3D volume."""
        b = _make_bspline_3d_volume()
        perm = b.permute_directions([1, 2, 0])

        expected_cp = np.transpose(b.control_points, (1, 2, 0, 3))
        np.testing.assert_array_equal(perm.control_points, expected_cp)
        assert perm.degree == (b.degree[1], b.degree[2], b.degree[0])

    def test_permute_identity(self) -> None:
        """Identity permutation is a no-op."""
        b = _make_bspline_2d_surface()
        perm = b.permute_directions([0, 1])
        np.testing.assert_array_equal(perm.control_points, b.control_points)
        assert perm.degree == b.degree

    def test_permute_preserves_properties(self) -> None:
        """Permutation preserves dim, rank, dtype."""
        b = _make_bspline_2d_surface()
        perm = b.permute_directions([1, 0])
        assert perm.dim == b.dim
        assert perm.rank == b.rank
        assert perm.dtype == b.dtype
        assert perm.is_rational == b.is_rational

    def test_permute_in_place(self) -> None:
        """in_place=True modifies original and returns None."""
        b = _make_bspline_2d_surface()
        original_cp = b.control_points.copy()
        result = b.permute_directions([1, 0], in_place=True)
        assert result is None
        expected = np.transpose(original_cp, (1, 0, 2))
        np.testing.assert_array_equal(b.control_points, expected)

    def test_permute_inverse_is_identity(self) -> None:
        """Applying permutation then its inverse recovers the original."""
        b = _make_bspline_3d_volume()
        original_cp = b.control_points.copy()
        original_knots = [s.knots.copy() for s in b.space.spaces]

        result = b.permute_directions([1, 2, 0]).permute_directions([2, 0, 1])
        np.testing.assert_array_equal(result.control_points, original_cp)
        for i in range(3):
            np.testing.assert_array_equal(result.space.spaces[i].knots, original_knots[i])

    def test_permute_invalid_permutation(self) -> None:
        """Raises ValueError for invalid permutations."""
        b = _make_bspline_2d_surface()
        with pytest.raises(ValueError, match="permutation must be a permutation"):
            b.permute_directions([0, 0])
        with pytest.raises(ValueError, match="permutation must be a permutation"):
            b.permute_directions([0, 1, 2])

    def test_permute_evaluates_correctly(self) -> None:
        """Permuted Bspline evaluates as b(permuted_pts)."""
        b = _make_bspline_2d_surface()
        perm = b.permute_directions([1, 0])

        pts = np.array([[0.2, 0.3], [0.5, 0.7], [0.8, 0.1]])
        pts_swapped = pts[:, [1, 0]]
        vals_b = b.evaluate(pts)
        vals_perm = perm.evaluate(pts_swapped)
        np.testing.assert_allclose(vals_b, vals_perm, atol=1e-14)
