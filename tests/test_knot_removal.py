"""Tests for B-spline knot removal."""

from fractions import Fraction

import numpy as np
import numpy.typing as npt
import pytest

from pantr.bspline import Bspline, BsplineSpace, BsplineSpace1D, get_greville_abscissae

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_curve_p2() -> Bspline:
    """Create a degree-2 B-spline curve with 4 control points in 3D.

    Knots: [0,0,0,0.5,1,1,1] -> 4 basis functions, degree 2.
    """
    knots = np.array([0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0])
    space = BsplineSpace([BsplineSpace1D(knots, 2)])
    cp = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 0.0], [2.0, 1.0, 0.0], [3.0, 0.0, 0.0]])
    return Bspline(space, cp)


def _make_curve_p3() -> Bspline:
    """Create a degree-3 B-spline curve with 5 control points in 2D.

    Knots: [0,0,0,0,0.5,1,1,1,1] -> 5 basis, degree 3.
    """
    knots = np.array([0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0])
    space = BsplineSpace([BsplineSpace1D(knots, 3)])
    cp = np.array([[0.0, 0.0], [1.0, 3.0], [2.0, 2.0], [3.0, 3.0], [4.0, 0.0]])
    return Bspline(space, cp)


def _make_surface() -> Bspline:
    """Create a 2D B-spline surface with an interior knot in the u-direction.

    Degree (2, 1), rank 2.
    """
    knots_u = np.array([0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0])
    knots_v = np.array([0.0, 0.0, 1.0, 1.0])
    space_u = BsplineSpace1D(knots_u, 2)
    space_v = BsplineSpace1D(knots_v, 1)
    space = BsplineSpace([space_u, space_v])
    cp = np.arange(16, dtype=np.float64).reshape(4, 2, 2)
    return Bspline(space, cp)


def _assert_same_geometry(a: Bspline, b: Bspline, atol: float = 1e-12) -> None:
    """Assert two B-splines represent the same geometry via knot insertion.

    Inserts all knots from ``b`` into ``a`` and vice versa to get a common
    representation, then compares control points.
    """
    for i in range(a.dim):
        knots_a = a.space.spaces[i].knots
        knots_b = b.space.spaces[i].knots

        # Knots to insert into a to match b.
        extra_b = _knot_difference(knots_b, knots_a, atol)
        if extra_b.size > 0:
            insert_a: list[npt.NDArray[np.float32 | np.float64] | None] = [None] * a.dim
            insert_a[i] = extra_b
            a = a.insert_knots(insert_a)

        # Knots to insert into b to match a.
        extra_a = _knot_difference(knots_a, knots_b, atol)
        if extra_a.size > 0:
            insert_b: list[npt.NDArray[np.float32 | np.float64] | None] = [None] * b.dim
            insert_b[i] = extra_a
            b = b.insert_knots(insert_b)

    np.testing.assert_allclose(a.control_points, b.control_points, atol=atol)


def _knot_difference(
    knots_a: npt.NDArray[np.float32 | np.float64],
    knots_b: npt.NDArray[np.float32 | np.float64],
    atol: float,
) -> npt.NDArray[np.float32 | np.float64]:
    """Return knots in ``a`` that are not in ``b`` (with multiplicity)."""
    remaining = list(knots_b)
    diff = []
    for val in knots_a:
        found = False
        for j, rem in enumerate(remaining):
            if abs(val - rem) <= atol:
                remaining.pop(j)
                found = True
                break
        if not found:
            diff.append(val)
    return np.array(diff, dtype=knots_a.dtype)


# ===========================================================================
# Round-trip: insert then remove
# ===========================================================================


class TestRoundTrip:
    """Insert knots, then remove them, and verify geometry is preserved."""

    def test_insert_remove_single_knot_p2(self) -> None:
        """Insert then remove a single knot on a degree-2 curve."""
        orig = _make_curve_p2()
        refined = orig.insert_knots(np.array([0.25]))
        reduced = refined.remove_knots(0.25)

        # Knot vectors should match original.
        np.testing.assert_allclose(
            reduced.space.spaces[0].knots, orig.space.spaces[0].knots, atol=1e-14
        )
        # Control points should match original.
        np.testing.assert_allclose(reduced.control_points, orig.control_points, atol=1e-12)

    def test_insert_remove_single_knot_p3(self) -> None:
        """Insert then remove a single knot on a degree-3 curve."""
        orig = _make_curve_p3()
        refined = orig.insert_knots(np.array([0.25]))
        reduced = refined.remove_knots(0.25)

        np.testing.assert_allclose(
            reduced.space.spaces[0].knots, orig.space.spaces[0].knots, atol=1e-14
        )
        np.testing.assert_allclose(reduced.control_points, orig.control_points, atol=1e-12)

    def test_insert_remove_multiple_same_knot(self) -> None:
        """Insert a knot twice, then remove it twice."""
        orig = _make_curve_p3()
        refined = orig.insert_knots(np.array([0.3, 0.3]))
        reduced = refined.remove_knots(0.3, num=2)

        np.testing.assert_allclose(
            reduced.space.spaces[0].knots, orig.space.spaces[0].knots, atol=1e-14
        )
        np.testing.assert_allclose(reduced.control_points, orig.control_points, atol=1e-12)

    def test_insert_remove_multiple_distinct_knots(self) -> None:
        """Insert two different knots, then remove both."""
        orig = _make_curve_p3()
        refined = orig.insert_knots(np.array([0.25, 0.75]))
        reduced = refined.remove_knots(np.array([0.25, 0.75]))

        np.testing.assert_allclose(
            reduced.space.spaces[0].knots, orig.space.spaces[0].knots, atol=1e-14
        )
        np.testing.assert_allclose(reduced.control_points, orig.control_points, atol=1e-12)

    def test_remove_existing_knot_preserves_geometry(self) -> None:
        """Removing an original interior knot still preserves geometry (within tol)."""
        orig = _make_curve_p2()
        reduced = orig.remove_knots(0.5)
        _assert_same_geometry(orig, reduced)


# ===========================================================================
# Partial removal
# ===========================================================================


class TestPartialRemoval:
    """Test removing fewer knots than the full multiplicity."""

    def test_remove_one_of_two(self) -> None:
        """Insert a knot twice, remove only once — multiplicity drops by 1."""
        orig = _make_curve_p3()
        refined = orig.insert_knots(np.array([0.3, 0.3]))

        reduced = refined.remove_knots(0.3, num=1)

        # One copy should remain.
        knots = reduced.space.spaces[0].knots
        count = np.sum(np.isclose(knots, 0.3, atol=1e-12))
        assert count == 1

    def test_num_none_removes_all(self) -> None:
        """num=None should remove as many times as possible."""
        orig = _make_curve_p3()
        refined = orig.insert_knots(np.array([0.3, 0.3]))

        reduced = refined.remove_knots(0.3, num=None)

        knots = reduced.space.spaces[0].knots
        count = np.sum(np.isclose(knots, 0.3, atol=1e-12))
        assert count == 0


# ===========================================================================
# Multi-dimensional
# ===========================================================================


class TestMultiDim:
    """Test knot removal on multi-dimensional B-splines."""

    def test_surface_remove_u_direction(self) -> None:
        """Remove an inserted interior knot from the u-direction of a surface."""
        orig = _make_surface()
        refined = orig.insert_knots([np.array([0.25]), None])
        reduced = refined.remove_knots([np.array([0.25]), None])

        np.testing.assert_allclose(
            reduced.space.spaces[0].knots, orig.space.spaces[0].knots, atol=1e-14
        )
        np.testing.assert_allclose(reduced.control_points, orig.control_points, atol=1e-12)


# ===========================================================================
# Rational (NURBS) support
# ===========================================================================


class TestRational:
    """Test knot removal on rational B-splines (NURBS)."""

    def test_nurbs_round_trip(self) -> None:
        """Insert then remove a knot on a NURBS curve."""
        knots = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
        space = BsplineSpace([BsplineSpace1D(knots, 2)])
        # Homogeneous coords: (w*x, w*y, w) — a rational quadratic.
        cp = np.array([[0.0, 0.0, 1.0], [1.0, 2.0, 0.5], [2.0, 0.0, 1.0]])
        nurbs = Bspline(space, cp, is_rational=True)

        refined = nurbs.insert_knots(np.array([0.5]))
        reduced = refined.remove_knots(0.5)

        np.testing.assert_allclose(
            reduced.space.spaces[0].knots, nurbs.space.spaces[0].knots, atol=1e-14
        )
        np.testing.assert_allclose(reduced.control_points, nurbs.control_points, atol=1e-12)


# ===========================================================================
# Error handling
# ===========================================================================


class TestErrors:
    """Test error conditions for remove_knots."""

    def test_knot_not_found(self) -> None:
        """Requesting removal of a non-existent knot raises ValueError."""
        b = _make_curve_p2()
        with pytest.raises(ValueError, match="not found"):
            b.remove_knots(0.123)

    def test_boundary_knot(self) -> None:
        """Attempting to remove a boundary knot raises ValueError."""
        b = _make_curve_p2()
        with pytest.raises(ValueError, match="boundary knot"):
            b.remove_knots(0.0)

    def test_boundary_knot_end(self) -> None:
        """Attempting to remove the end boundary knot raises ValueError."""
        b = _make_curve_p2()
        with pytest.raises(ValueError, match="boundary knot"):
            b.remove_knots(1.0)

    def test_empty_knot_values(self) -> None:
        """Empty knot_values array raises ValueError."""
        b = _make_curve_p2()
        with pytest.raises(ValueError, match="non-empty"):
            b.remove_knots(np.array([]))

    def test_dim_mismatch(self) -> None:
        """Wrong number of direction arrays raises ValueError."""
        srf = _make_surface()
        with pytest.raises(ValueError, match="must match dim"):
            srf.remove_knots([np.array([0.5])])  # only 1 direction, need 2

    def test_periodic_not_supported(self) -> None:
        """Periodic B-splines raise ValueError."""
        knots = np.array([-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
        space = BsplineSpace([BsplineSpace1D(knots, 2, periodic=True)])
        cp = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]])
        b = Bspline(space, cp)
        with pytest.raises(ValueError, match="periodic"):
            b.remove_knots(0.5)

    def test_num_zero_raises(self) -> None:
        """num=0 raises ValueError."""
        b = _make_curve_p2()
        with pytest.raises(ValueError, match="positive"):
            b.remove_knots(0.5, num=0)

    @pytest.mark.parametrize("ghost", [0.0, 1.0, 7.0, 8.0])
    def test_a_ghost_knot_of_an_unclamped_vector_is_refused(self, ghost: float) -> None:
        """A knot outside the domain is not removable.

        The previous implementation accepted it, read and wrote outside its working arrays
        (Numba wraps negative indices and does not check positive ones) and returned a
        spline of the wrong values, or crashed. The interior knots of the same vector are
        the ordinary case.
        """
        space = BsplineSpace([BsplineSpace1D(np.arange(9.0), 2)])
        spline = Bspline(space, np.arange(space.num_total_basis, dtype=np.float64).reshape(-1, 1))

        with pytest.raises(ValueError, match="is not an interior knot of the domain"):
            spline.remove_knots(ghost, tol=1.0e9)
        for interior in (3.0, 4.0, 5.0):
            assert spline.remove_knots(interior, tol=1.0e9).space.spaces[0].knots.size == 8

    @pytest.mark.parametrize("copies", [2, 3, 4])
    @pytest.mark.parametrize(("num", "tol"), [(None, None), (None, 1.0e9), (1, None)])
    def test_a_knot_repeated_more_than_degree_plus_one_times_is_refused(
        self, copies: int, num: int | None, tol: float | None
    ) -> None:
        """A knot of multiplicity above ``degree + 1`` cannot be removed.

        Only degree 0 builds such a space (a space of positive degree refuses one). The removal
        kernel seeds a scratch row that lies below its buffer from multiplicity ``degree + 3``; the
        previous implementation returned a result there only because a negative index wraps in
        Numba. The refusal covers the default, an explicit tolerance and an explicit ``num`` alike.
        """
        knots = np.array([0.0, *([0.5] * copies), 1.0])
        space = BsplineSpace([BsplineSpace1D(knots, 0)])
        spline = Bspline(space, np.arange(copies + 1, dtype=np.float64).reshape(-1, 1))
        match = (
            rf"Knot removal cannot remove the knot 0\.5, which the knot vector repeats {copies} "
            r"times at degree 0: a knot may repeat at most degree \+ 1 = 1 times\."
        )
        with pytest.raises(ValueError, match=match):
            spline.remove_knots(0.5, num=num, tol=tol)

    @pytest.mark.parametrize("degree", [1, 2, 3])
    def test_a_knot_repeated_degree_plus_one_times_is_served(self, degree: int) -> None:
        """A space refuses a knot past ``degree + 1`` copies; ``degree + 1`` (``C^-1``) is fine."""
        run = np.ones(degree + 1)
        knots = np.concatenate([np.zeros(degree + 1), 0.5 * run, run])
        space = BsplineSpace([BsplineSpace1D(knots, degree)])
        spline = Bspline(space, np.arange(space.num_total_basis, dtype=np.float64).reshape(-1, 1))

        result = spline.remove_knots(0.5, tol=1.0e9)

        assert result.space.spaces[0].knots.size == knots.size - degree

    def test_num_must_be_an_integer(self) -> None:
        """``num`` is an integer like every other count: a float is refused."""
        b = _make_curve_p2()
        with pytest.raises(TypeError):
            b.remove_knots(0.5, num=1.5)  # type: ignore[arg-type]


# ===========================================================================
# Tolerance rejection
# ===========================================================================


class TestToleranceRejection:
    """Test that tight tolerances prevent removals that would distort geometry."""

    def test_tight_tolerance_prevents_removal(self) -> None:
        """A knot that exists in the original cannot be removed with tol=0."""
        b = _make_curve_p2()
        # The knot 0.5 is part of the original spline definition.
        # Removing it changes the geometry, so with tol=0 it should fail to remove.
        result = b.remove_knots(0.5, tol=0.0)
        # With zero tolerance, geometry must be preserved exactly.
        # The knot should still be present (removal was rejected).
        knots = result.space.spaces[0].knots
        count = np.sum(np.isclose(knots, 0.5, atol=1e-14))
        assert count == 1


class TestRemoveKnotKernelPrecondition:
    """The cap on ``num`` is what keeps the kernel's scratch buffer in bounds.

    The compiled removal kernel sizes ``temp`` as ``(2 * degree + 1, rank)`` once, and
    each removal pass writes two rows further out, so it stays in bounds only while
    ``2 * num <= degree + multiplicity``. Nothing inside the kernel enforces that -- the
    kernel validates nothing by contract -- so exceeding it would corrupt memory
    silently rather than raise.

    ``pantr::bspline::remove_knot_1d`` establishes the precondition by clamping ``num``
    to ``min(multiplicity, degree)``, which implies it. These tests pin that clamp
    through the public API: if it were dropped, a caller-supplied ``num`` would reach
    the kernel unbounded (the sanitizer builds of the C++ suite exercise the bound
    itself).
    """

    @staticmethod
    def _curve_with_multiplicity(degree: int, s: int, n_int: int = 6) -> Bspline:
        """Open degree-``p`` curve on ``[0, n_int]`` carrying knot 3.0 at multiplicity ``s``."""
        interior: list[float] = []
        for x in range(1, n_int):
            interior += [float(x)] * (s if x == 3 else 1)
        knots = np.concatenate(
            [
                np.zeros(degree + 1),
                np.array(interior, dtype=float),
                np.full(degree + 1, float(n_int)),
            ]
        )
        space = BsplineSpace([BsplineSpace1D(knots, degree)])
        n_basis = space.spaces[0].num_basis
        ctrl = np.stack(
            [np.linspace(0.0, 1.0, n_basis), np.linspace(0.0, 1.0, n_basis) ** 2], axis=1
        )
        return Bspline(space, ctrl)

    @pytest.mark.parametrize(
        ("degree", "s"),
        [(2, 1), (2, 2), (3, 1), (3, 2), (3, 3), (4, 1), (4, 2), (4, 3)],
    )
    @pytest.mark.parametrize("requested_num", [1, 5, 100])
    def test_public_removal_never_exceeds_the_kernel_bound(
        self, degree: int, s: int, requested_num: int
    ) -> None:
        """However large a ``num`` the caller asks for, the kernel stays in bounds.

        The removals actually performed must satisfy ``2 * removals <= degree + s``.
        This is exactly where the kernel would start writing out of bounds when called
        directly: e.g. degree 2 with ``s == 1`` at ``num == 2``, and degree 4 with
        ``s == 2`` at ``num == 4``.
        """
        curve = self._curve_with_multiplicity(degree, s)
        before = int(np.sum(np.abs(np.asarray(curve.space.spaces[0].knots) - 3.0) <= 1e-14))

        result = curve.remove_knots(3.0, num=requested_num, tol=1e30)

        after = int(np.sum(np.abs(np.asarray(result.space.spaces[0].knots) - 3.0) <= 1e-14))
        removals = before - after
        assert 0 <= removals <= min(s, degree)
        assert 2 * removals <= degree + s

    def test_removal_still_reaches_the_full_multiplicity(self) -> None:
        """The cap must not be so tight that a legitimate full removal is blocked.

        Guards against "fixing" the precondition by clamping ``num`` to something
        smaller: with ``tol`` wide open, all ``s`` copies must still come out.
        """
        curve = self._curve_with_multiplicity(degree=3, s=3)

        result = curve.remove_knots(3.0, tol=1e30)

        knots = np.asarray(result.space.spaces[0].knots)
        assert int(np.sum(np.abs(knots - 3.0) <= 1e-14)) == 0


# ===========================================================================
# The default tolerance
# ===========================================================================


def _random_curve(degree: int, n_el: int, rank: int, scale: float, seed: int) -> Bspline:
    """Build an open curve of the given degree whose control net has size ``scale``."""
    knots = np.concatenate(
        [np.full(degree, 0.0), np.linspace(0.0, 1.0, n_el + 1), np.full(degree, 1.0)]
    )
    space = BsplineSpace([BsplineSpace1D(knots, degree)])
    rng = np.random.default_rng(seed)
    cp = rng.uniform(-1.0, 1.0, size=(space.num_total_basis, rank)) * scale
    return Bspline(space, np.ascontiguousarray(cp))


def _nurbs_curve(  # noqa: PLR0913
    degree: int, n_el: int, rank: int, scale: float, weight_spread: float, seed: int
) -> Bspline:
    """Build a rational curve whose weights and coordinates vary **independently**.

    That independence is the point.  A circle cannot expose a mistake in the
    homogeneous-to-projected conversion, because its weights are structurally tied to
    its coordinates and a rescaling of one is a rescaling of the other.
    """
    knots = np.concatenate(
        [np.full(degree, 0.0), np.linspace(0.0, 1.0, n_el + 1), np.full(degree, 1.0)]
    )
    space = BsplineSpace([BsplineSpace1D(knots, degree)])
    rng = np.random.default_rng(seed)
    n = space.num_total_basis
    pts = rng.uniform(-1.0, 1.0, size=(n, rank)) * scale
    weights = np.exp(rng.uniform(-weight_spread, weight_spread, size=n))
    cp = np.concatenate([pts * weights[:, None], weights[:, None]], axis=1)
    return Bspline(space, np.ascontiguousarray(cp), is_rational=True)


class TestDefaultToleranceIsARoundOffFloor:
    """With no ``tol``, removal is lossless and its verdict is scale covariant.

    Lossless to round-off in the homogeneous form, for a rational spline, and covariant
    under a uniform scaling of the net (the weights included).  Scaling the coordinates of
    a rational spline alone is not: the floor follows the coordinate scale while the weight
    column is graded against the same absolute number, so the weight error the default
    admits grows with it (issue #136).

    The old default was an absolute ``1e-10``, which is a geometric budget wearing no
    units: the same exactly-removable knot came out at geometry scale 1e-6, 1 and 1e3
    and was silently refused at 1e6 and 1e9.  The default is now
    ``8 * (degree + 1) * eps * scale`` with ``scale = max(bbox diagonal, max ||P_i||)``,
    which admits exactly what the reconstruction arithmetic cannot distinguish from an
    exact removal.
    """

    @pytest.mark.parametrize("scale", [1.0e-6, 1.0, 1.0e3, 1.0e6, 1.0e9])
    @pytest.mark.parametrize("degree", [1, 2, 3, 4, 5, 6, 7])
    def test_an_exactly_removable_knot_comes_out_at_every_geometry_scale(
        self, degree: int, scale: float
    ) -> None:
        """A just-inserted knot is redundant by construction, so it must always go.

        This is the case the absolute default lost above scale 1e6, where one ulp of a
        coordinate already exceeds ``1e-10``.
        """
        from pantr._testing import roundoff_deviation_floor  # noqa: PLC0415

        curve = _random_curve(degree, 5, 3, scale, seed=degree)
        inserted = curve.insert_knots(np.array([0.37]))
        before = inserted.space.spaces[0].knots.size

        result = inserted.remove_knots(0.37)

        assert result.space.spaces[0].knots.size == before - 1
        # And the removal delivered what the budget promised.  The control-point
        # distance A5.8 measures is an upper bound on the curve deviation, so the two
        # curves must agree to within the very floor that admitted the removal --
        # a bound derived from the geometry rather than a round number.
        floor = roundoff_deviation_floor(np.asarray(inserted.control_points), degree, 1)
        t = np.linspace(0.0, 1.0, 401)
        deviation = float(
            np.linalg.norm(
                np.asarray(result.evaluate(t)) - np.asarray(inserted.evaluate(t)), axis=1
            ).max()
        )
        assert deviation <= floor

    @pytest.mark.parametrize("scale", [1.0e-6, 1.0, 1.0e3, 1.0e6, 1.0e9])
    def test_a_knot_the_curve_genuinely_needs_stays_at_every_geometry_scale(
        self, scale: float
    ) -> None:
        """The other half of the verdict: the default must not become a licence.

        Scale covariance is only worth having if both answers travel, so this pins the
        rejection at the same five scales as the acceptance above.
        """
        curve = _random_curve(3, 5, 3, scale, seed=99)
        before = curve.space.spaces[0].knots.size

        result = curve.remove_knots(0.4)

        assert result.space.spaces[0].knots.size == before

    def test_the_floor_is_proportional_to_the_control_net(self) -> None:
        """Rescaling the geometry rescales the floor by the same factor."""
        from pantr._testing import roundoff_deviation_floor  # noqa: PLC0415

        cp = _random_curve(3, 5, 3, 1.0, seed=4).control_points
        unit = roundoff_deviation_floor(np.asarray(cp), 3, 1)
        scaled = roundoff_deviation_floor(np.asarray(cp) * 1.0e6, 3, 1)
        assert scaled == pytest.approx(1.0e6 * unit, rel=1.0e-12)

    def test_the_floor_grows_with_degree_and_is_a_multiple_of_eps(self) -> None:
        """Pin the derivation, not the digits: ``8 * (degree + 1) * eps * scale``."""
        from pantr._testing import control_point_scale, roundoff_deviation_floor  # noqa: PLC0415

        cp = np.asarray(_random_curve(3, 5, 3, 1.0, seed=4).control_points)
        eps = float(np.finfo(np.float64).eps)
        for degree in (1, 3, 7):
            expected = 8.0 * (degree + 1) * eps * control_point_scale(cp)
            assert roundoff_deviation_floor(cp, degree, 1) == pytest.approx(expected, rel=1e-14)
        # And the stacking factor is a square root, not a factor of one or of n.
        base = roundoff_deviation_floor(cp, 3, 1)
        assert roundoff_deviation_floor(cp, 3, 10_000) == pytest.approx(100.0 * base, rel=1e-14)

    @pytest.mark.parametrize("rational", [True, False])
    def test_every_inserted_copy_of_a_repeated_knot_comes_out(self, rational: bool) -> None:
        """Three copies of a knot inserted into a degree-5 curve all come out under the default.

        Regression for issue #15.  Each further copy of one knot amplifies the rounding the
        insertion left in the net (about twenty and forty times the first copy's, a
        sixteenth from a clamped end), and a floor that did not grow with it left one or two
        copies in some seeds.  Which seeds depends on the rounding of the insertion, so it
        differs between instruction-set rungs: the whole sweep is asserted.

        Oracle: the original knot vector, and an explicit ``tol=1e-10`` removal on the same
        input (the issue's control), which removes every copy and so shows the copies are
        removable.
        """
        degree, copies, knot = 5, 3, 0.0625
        control_tol = 1e-10  # the issue's control: an explicit budget far above round-off
        knots = np.array([0.0] * (degree + 1) + [0.25, 0.75] + [1.0] * (degree + 1))
        space = BsplineSpace1D(knots, degree)
        left_by_default: list[tuple[int, int]] = []
        for seed in range(128):
            rng = np.random.default_rng(seed)
            cp = rng.uniform(-1.0, 1.0, (space.num_basis, 3))
            if rational:
                cp[:, 2] = 1.5 + cp[:, 2] / 2.0  # a positive weight column
            spline = Bspline(BsplineSpace([space]), cp, is_rational=rational)
            inserted = spline.insert_knots(np.full(copies, knot))

            explicit = inserted.remove_knots(knot, tol=control_tol)
            assert np.array_equal(explicit.space.spaces[0].knots, knots), f"seed {seed}"

            by_default = inserted.remove_knots(knot)
            extra = by_default.space.spaces[0].knots.size - knots.size
            if extra > 0:
                left_by_default.append((seed, extra))
        assert left_by_default == []

    @pytest.mark.parametrize("rational", [True, False])
    def test_a_single_copy_near_a_clamped_end_comes_out(self, rational: bool) -> None:
        """One copy of a knot inserted 1/64 from a clamped end comes out under the default.

        Regression for issue #61.  The deviation A5.8 measures there is the net's rounding
        sent through a map whose norm grows towards a clamped end, so it exceeded the
        first-copy floor in most seeds although removing the copy moves the curve by about
        a twentieth of that floor.  Which seeds depends on the rounding of the insertion, so
        it differs between instruction-set rungs: the whole sweep is asserted.

        Oracle: the original knot vector, and an explicit ``tol=1e-10`` removal on the same
        input (the issue's control), which removes the copy and so shows it is removable.

        The mirror image, a copy at ``63/64``, is pinned by
        ``test_a_single_copy_near_either_clamped_end_gets_the_same_default_verdict``.
        """
        degree, knot = 4, 1.0 / 64.0
        control_tol = 1e-10  # the issue's control: an explicit budget far above round-off
        knots = np.array([0.0] * (degree + 1) + [0.25, 0.75] + [1.0] * (degree + 1))
        space = BsplineSpace1D(knots, degree)
        left_by_default: list[int] = []
        for seed in range(128):
            rng = np.random.default_rng(seed)
            cp = rng.uniform(-1.0, 1.0, (space.num_basis, 3))
            if rational:
                cp[:, 2] = 1.5 + cp[:, 2] / 2.0  # a positive weight column
            spline = Bspline(BsplineSpace([space]), cp, is_rational=rational)
            inserted = spline.insert_knots(np.array([knot]))

            explicit = inserted.remove_knots(knot, tol=control_tol)
            assert np.array_equal(explicit.space.spaces[0].knots, knots), f"seed {seed}"

            by_default = inserted.remove_knots(knot)
            if by_default.space.spaces[0].knots.size != knots.size:
                left_by_default.append(seed)
        assert left_by_default == []

    @pytest.mark.parametrize("rational", [True, False])
    def test_a_single_copy_near_either_clamped_end_gets_the_same_default_verdict(
        self, rational: bool
    ) -> None:
        """A spline and its mirror image get the same default verdict.

        Regression for issue #135.  A5.8's odd case builds two estimates of the control
        point where its two reconstructions meet, and keeps one.  Keeping the right-hand
        one always kept the amplified estimate near the end of the domain (its chain divides
        by the small blending weights) and the accurate one near the start, so the copy at
        ``1/64`` came out in every seed while the copy at ``63/64`` of the same net reflected
        bit for bit stayed in most.  The kept estimate is now the one whose chain divides by
        the larger product of blending weights.

        Oracle: the mirror symmetry itself, a metamorphic relation.  ``u -> 1 - u`` with the
        control rows reversed is the same curve, so the counts of seeds that keep the copy
        at the two ends must agree; at ``1/64`` the count is 0 (issue #61), which is the
        control that the nets are removable at round-off.
        """
        degree = 4
        knots = np.array([0.0] * (degree + 1) + [0.25, 0.75] + [1.0] * (degree + 1))
        space = BsplineSpace1D(knots, degree)

        def kept(spline: Bspline, knot: float) -> bool:
            before = spline.space.spaces[0].knots.size
            return bool(spline.remove_knots(knot).space.spaces[0].knots.size == before)

        kept_at_start: list[int] = []
        kept_at_end: list[int] = []
        for seed in range(128):
            rng = np.random.default_rng(seed)
            cp = rng.uniform(-1.0, 1.0, (space.num_basis, 3))
            if rational:
                cp[:, 2] = 1.5 + cp[:, 2] / 2.0  # a positive weight column
            fine = Bspline(BsplineSpace([space]), cp, is_rational=rational).insert_knots(
                np.array([1.0 / 64.0])
            )
            mirrored_knots = np.ascontiguousarray(
                1.0 - np.asarray(fine.space.spaces[0].knots)[::-1]
            )
            mirrored = Bspline(
                BsplineSpace([BsplineSpace1D(mirrored_knots, degree)]),
                np.ascontiguousarray(np.asarray(fine.control_points)[::-1]),
                is_rational=rational,
            )
            if kept(fine, 1.0 / 64.0):
                kept_at_start.append(seed)
            if kept(mirrored, 63.0 / 64.0):
                kept_at_end.append(seed)
        assert len(kept_at_end) == len(kept_at_start), (
            f"copy kept at 1/64 in {len(kept_at_start)}/128 seeds, at its mirror 63/64 in "
            f"{len(kept_at_end)}/128 (seeds {kept_at_end})"
        )

    @pytest.mark.parametrize(
        ("degree", "knot"), [(4, 1.0 / 64.0), (3, 1.0 / 1024.0), (5, 1.0 / 1024.0)]
    )
    @pytest.mark.parametrize("rational", [True, False])
    def test_a_removed_single_copy_moves_the_curve_within_the_floor(
        self, rational: bool, degree: int, knot: float
    ) -> None:
        """Whatever single copy the default removes moves the curve by at most the floor.

        The other half of issue #61: the default must not accept a copy because its
        deviation is overstated elsewhere.  At degree 5, 1/1024 from a clamped end, removing
        the copy moves the curve by hundreds of floors, so it stays in every seed.

        Oracle: the curve before and after, on a grid of 20001 points.  For a rational
        spline the curve compared is the homogeneous one, which is what the floor is stated
        in.  The grid can only underestimate the change, so the test can miss an
        overstepping removal but never flags a sound one.
        """
        from pantr._testing import roundoff_deviation_floor  # noqa: PLC0415

        knots = np.array([0.0] * (degree + 1) + [0.25, 0.75] + [1.0] * (degree + 1))
        space = BsplineSpace1D(knots, degree)
        t = np.linspace(0.0, 1.0, 20001)
        overstepping: list[tuple[int, float]] = []
        for seed in range(128):
            rng = np.random.default_rng(seed)
            cp = rng.uniform(-1.0, 1.0, (space.num_basis, 3))
            if rational:
                cp[:, 2] = 1.5 + cp[:, 2] / 2.0  # a positive weight column
            spline = Bspline(BsplineSpace([space]), cp, is_rational=rational)
            inserted = spline.insert_knots(np.array([knot]))
            by_default = inserted.remove_knots(knot)
            if by_default.space.spaces[0].knots.size != knots.size:
                continue
            before = Bspline(inserted.space, np.asarray(inserted.control_points))
            after = Bspline(by_default.space, np.asarray(by_default.control_points))
            change = float(
                np.linalg.norm(
                    np.asarray(after.evaluate(t)) - np.asarray(before.evaluate(t)), axis=1
                ).max()
            )
            floor = roundoff_deviation_floor(np.asarray(inserted.control_points), degree, 1)
            if change > floor:
                overstepping.append((seed, change / floor))
        assert overstepping == []


class TestRationalDeviationIsMeasuredInProjectedSpace:
    """A caller's budget is a distance between points, not between homogeneous columns.

    The kernel measures a Euclidean distance over every column of the array it is
    given, which for a rational spline is ``[w x, w y, w z, w]``.  Eq. (5.30) of Piegl
    & Tiller (2nd ed., 1997, p. 185) is the conversion, and without it a deviation
    carried by the weight column is graded as though it were a coordinate.
    """

    @staticmethod
    def _max_projected_deviation(a: Bspline, b: Bspline) -> float:
        """Largest distance between the two curves' projected points over the domain."""
        t = np.linspace(0.0, 1.0, 601)
        pa = np.asarray(a.evaluate(t), dtype=np.float64)
        pb = np.asarray(b.evaluate(t), dtype=np.float64)
        return float(np.linalg.norm(pa - pb, axis=1).max())

    @pytest.mark.parametrize("degree", [2, 3, 4])
    @pytest.mark.parametrize("scale", [1.0, 1.0e3, 1.0e6])
    def test_an_accepted_removal_honours_the_requested_budget(
        self, degree: int, scale: float
    ) -> None:
        """Sweeping the perturbation, every accepted removal must be within budget.

        The perturbation is applied to the **weight** alone, which is the case Eq.
        (5.30) exists for; the sweep over sixteen decades is what finds the largest one
        the kernel is willing to accept.  Without the conversion the worst ratio
        measured over this family is ``7.4e5``; with it, ``0.32``.
        """
        base = _nurbs_curve(degree, 6, 3, scale, 1.5, seed=degree * 7)
        inserted = base.insert_knots(np.array([0.41]))
        before = inserted.space.spaces[0].knots.size
        requested = 1.0e-6 * scale
        accepted_any = False

        for eps_w in np.logspace(-16, 0, 33):
            cp = np.array(inserted.control_points)
            cp[cp.shape[0] // 2, -1] *= 1.0 + eps_w
            perturbed = Bspline(inserted.space, cp, is_rational=True)

            result = perturbed.remove_knots(0.41, tol=requested)
            if result.space.spaces[0].knots.size == before:
                continue
            accepted_any = True
            deviation = self._max_projected_deviation(result, perturbed)
            assert deviation <= requested, (
                f"budget broken by {deviation / requested:.4g}x at eps_w={eps_w:.3g}"
            )

        assert accepted_any, "the sweep never produced an accepted removal, so it proves nothing"

    @pytest.mark.parametrize("scale", [1.0e-6, 1.0, 1.0e6, 1.0e9])
    @pytest.mark.parametrize("degree", [3, 4, 6, 7])
    def test_a_redundant_knot_still_comes_out_of_a_rational_curve(
        self, degree: int, scale: float
    ) -> None:
        """The conversion must not make the default unreachable for a NURBS.

        The round-off floor is deliberately *not* pulled back: it is a statement about
        the arithmetic, and the arithmetic runs in homogeneous coordinates.  Pulling it
        back would divide it by ``1 + |P|_max`` and refuse exact removals on any model
        bigger than a unit.
        """
        base = _nurbs_curve(degree, 5, 3, scale, 1.5, seed=21)
        inserted = base.insert_knots(np.array([0.37]))
        before = inserted.space.spaces[0].knots.size

        result = inserted.remove_knots(0.37)

        assert result.space.spaces[0].knots.size == before - 1

    @pytest.mark.parametrize("scale", [1.0, 1.0e3])
    def test_the_default_floor_bounds_the_homogeneous_move_and_not_the_projected_one(
        self, scale: float
    ) -> None:
        """The default guarantee of a rational B-spline is its homogeneous form's (issue #136).

        A degree-1 curve through ``[0, X/2, X]`` with unit weights, its middle weight off by
        just under the floor taken on the homogeneous net: the default removes the knot, and
        the homogeneous curve moves by at most that floor, as documented.  The projected
        curve moves by about ``X d / 2`` for the weight error ``d``, which at ``X = 1000``
        is far above round-off times the coordinate scale; the docstring says so and this
        test does not pin that number.  With the weight error just above the floor the
        copy stays at both scales, so the floor itself is unchanged.

        Oracle: the exactly removable net ``[w x, w]`` with ``x = 0, X/2, X`` and ``w = 1``,
        perturbed by a known weight error ``d``; the homogeneous move is at most ``d`` (the
        mid-point of the two outer rows against the middle row), so within the floor.
        """
        from pantr._testing import roundoff_deviation_floor  # noqa: PLC0415

        knots = np.array([0.0, 0.0, 0.5, 1.0, 1.0])
        space = BsplineSpace([BsplineSpace1D(knots, 1)])
        base = np.array([[0.0, 1.0], [scale / 2.0, 1.0], [scale, 1.0]])
        floor_h = roundoff_deviation_floor(base, 1, 1)
        t = np.linspace(0.0, 1.0, 1001)

        for factor, removed in ((0.99, True), (1.01, False)):
            cp = base.copy()
            cp[1, 1] += factor * floor_h
            spline = Bspline(space, cp, is_rational=True)

            result = spline.remove_knots(0.5)

            assert (result.space.spaces[0].knots.size < knots.size) is removed
            if removed:
                before = Bspline(space, cp)  # the homogeneous curve, evaluated as a plain one
                after = Bspline(result.space, np.asarray(result.control_points))
                move = float(
                    np.linalg.norm(
                        np.asarray(after.evaluate(t)) - np.asarray(before.evaluate(t)), axis=1
                    ).max()
                )
                assert move <= floor_h

    def test_the_conversion_is_the_published_formula(self) -> None:
        """``TOL = d * w_min / (1 + |P|_max)``, checked against a direct computation."""
        from pantr._testing import homogeneous_deviation_tolerance  # noqa: PLC0415

        curve = _nurbs_curve(3, 5, 3, 100.0, 1.5, seed=13)
        cp = np.asarray(curve.control_points, dtype=np.float64)
        w_min = float(cp[:, -1].min())
        p_max = float(np.linalg.norm(cp[:, :-1] / cp[:, -1:], axis=1).max())

        assert homogeneous_deviation_tolerance(cp, 1.0e-3) == pytest.approx(
            1.0e-3 * w_min / (1.0 + p_max), rel=1.0e-14
        )


class TestTheFloorSpansEveryStackedControlPoint:
    """The kernel grades a whole slice at once, so the floor has to as well.

    ``_flatten_along_axis`` collapses every direction but the one being reduced into the
    trailing axis, so A5.8's single Euclidean distance runs over ``prod(other basis
    counts)`` control points rather than one.  A per-point floor is then too tight by the
    ``sqrt`` of that count, and the symptom is silent: an exactly redundant knot is simply
    not removed, with no error and no warning.
    """

    @staticmethod
    def _volume(degree: int, n_removal: int, n_side: int, rank: int, seed: int) -> Bspline:
        """Build a 3D volume with ``n_side`` elements in each non-removal direction."""

        def kv(n: int) -> npt.NDArray[np.float64]:
            return np.concatenate(
                [np.full(degree, 0.0), np.linspace(0.0, 1.0, n + 1), np.full(degree, 1.0)]
            )

        space = BsplineSpace(
            [BsplineSpace1D(kv(n_removal), degree)]
            + [BsplineSpace1D(kv(n_side), degree) for _ in range(2)]
        )
        rng = np.random.default_rng(seed)
        cp = rng.uniform(-1.0, 1.0, size=(*space.num_basis, rank))
        return Bspline(space, np.ascontiguousarray(cp))

    @pytest.mark.parametrize("n_side", [2, 20, 200, 400])
    def test_a_redundant_knot_comes_out_of_a_volume_however_wide_the_slice(
        self, n_side: int
    ) -> None:
        """Measured: without the sqrt this refused from ``num_stacked = 124609`` upward.

        ``n_side = 400`` puts ``num_stacked`` at 162409, comfortably past that threshold,
        while ``n_side = 2`` keeps the curve-like regime the per-point floor was derived
        and measured in.  Both must remove the knot.
        """
        vol = self._volume(3, 5, n_side, 3, seed=n_side)
        inserted = vol.insert_knots([np.array([0.37]), None, None])
        before = inserted.space.spaces[0].knots.size

        result = inserted.remove_knots([np.array([0.37]), None, None])

        assert result.space.spaces[0].knots.size == before - 1

    def test_a_knot_a_volume_genuinely_needs_still_stays(self) -> None:
        """The sqrt must widen the floor, not turn it into a licence.

        Its whole job is to track what the aggregate distance of an *exact* removal
        reaches; a knot carrying real geometry is orders above that at any slice width.
        """
        vol = self._volume(3, 5, 20, 3, seed=5)
        before = vol.space.spaces[0].knots.size

        result = vol.remove_knots([np.array([0.4]), None, None])

        assert result.space.spaces[0].knots.size == before

    def test_the_stacking_count_is_the_other_directions_and_not_this_one(self) -> None:
        """Asserted on the count itself, because no behavioural test can catch this.

        Taking the reduced axis instead of the others is the natural way to get this
        wrong.  It is not caught through ``remove_knots`` by the tests here: the exactly
        redundant knots they remove sit inside the floor under either count, so *any*
        positive multiplier still admits them.  Mutating the production line to
        ``ctrl.shape[axis]`` was confirmed to leave a round-trip test passing at 4-vs-4000
        and at 4-vs-400000.  So the count is asserted directly, on a deliberately lopsided
        control net where the two candidate answers differ by three orders of magnitude.
        """
        from pantr._testing import num_stacked_control_points  # noqa: PLC0415

        ctrl = np.zeros((7, 4003, 3))  # 7 basis functions along axis 0, 4003 along axis 1
        assert num_stacked_control_points(ctrl.shape, 0) == 4003
        assert num_stacked_control_points(ctrl.shape, 1) == 7
        # A curve stacks nothing, so the floor is exactly the per-point one.
        assert num_stacked_control_points((9, 3), 0) == 1
        # And a volume stacks the product of the two it is not reducing.
        vol = np.zeros((5, 6, 7, 3))
        assert num_stacked_control_points(vol.shape, 0) == 42
        assert num_stacked_control_points(vol.shape, 1) == 35
        assert num_stacked_control_points(vol.shape, 2) == 30

    @pytest.mark.parametrize(
        "name",
        ["control_point_scale", "roundoff_deviation_floor", "homogeneous_deviation_tolerance"],
    )
    def test_a_net_of_no_columns_is_refused_not_divided_by(self, name: str) -> None:
        """The compiled helpers divide the flat length by the column count.

        A net of zero columns used to reach that division, which is a hardware trap (SIGFPE,
        no exception) and ended the process. The compiled hooks are called directly, since the
        wrappers in ``pantr._testing`` reshape first and fail earlier on this shape.
        """
        from pantr._testing import _by_dtype  # noqa: PLC0415

        helper = _by_dtype(name, np.float64)
        args = {
            "control_point_scale": (),
            "roundoff_deviation_floor": (3, 1),
            "homogeneous_deviation_tolerance": (1.0e-3,),
        }[name]

        with pytest.raises(ValueError, match="needs at least one column per control point"):
            helper(np.zeros((3, 0)), *args)

    def test_a_lopsided_surface_stays_lossless_along_either_axis(self) -> None:
        """The behavioural half: whichever axis is reduced, the redundant knot goes."""

        def kv(n: int, degree: int = 3) -> npt.NDArray[np.float64]:
            return np.concatenate(
                [np.full(degree, 0.0), np.linspace(0.0, 1.0, n + 1), np.full(degree, 1.0)]
            )

        space = BsplineSpace([BsplineSpace1D(kv(4), 3), BsplineSpace1D(kv(4000), 3)])
        rng = np.random.default_rng(31)
        srf = Bspline(
            space, np.ascontiguousarray(rng.uniform(-1.0, 1.0, size=(*space.num_basis, 3)))
        )
        for axis in (0, 1):
            values: list[npt.NDArray[np.float64] | None] = [None, None]
            values[axis] = np.array([0.37])
            inserted = srf.insert_knots(values)
            before = inserted.space.spaces[axis].knots.size
            result = inserted.remove_knots(values)
            assert result.space.spaces[axis].knots.size == before - 1, f"failed on axis {axis}"


class TestRationalRemovalRejectsDegenerateWeights:
    """A zero weight has no projected point, so the conversion cannot be done at all.

    Left unguarded it divided by zero, raised a `RuntimeWarning` and returned a
    tolerance of exactly 0.0, which silently blocks every removal in the direction.
    """

    def test_a_zero_weight_raises_rather_than_silently_blocking(self) -> None:
        curve = _nurbs_curve(3, 5, 3, 1.0, 1.0, seed=17)
        cp = np.array(curve.control_points)
        cp[2, -1] = 0.0
        degenerate = Bspline(curve.space, cp, is_rational=True)

        with pytest.raises(ValueError, match="strictly positive weights"):
            degenerate.remove_knots(0.4, tol=1.0e-6)


def _identity_curve(degree: int, dtype: type[np.float32] | type[np.float64]) -> Bspline:
    """Build ``x`` on the clamped knots with one interior knot at 0.5, stored in ``dtype``."""
    knots = np.concatenate([np.zeros(degree + 1), [0.5], np.ones(degree + 1)]).astype(dtype)
    space = BsplineSpace1D(knots, degree)
    ctrl = np.asarray(get_greville_abscissae(space), dtype=dtype).reshape(-1, 1)
    return Bspline(BsplineSpace([space]), ctrl)


def _insertion_weights(knots: npt.NDArray[np.floating], degree: int, r: int) -> list[Fraction]:
    """Get the exact weights that insert ``knots[r]`` into ``knots`` without it.

    Row ``k`` of the net over ``knots`` is ``a[k] Q[k] + (1 - a[k]) Q[k - 1]``, ``Q`` the net over
    the shorter vector: Boehm's insertion, in rationals, from the stored knots.
    """
    u = [Fraction(float(k)) for k in knots]
    weights = []
    for k in range(len(u) - degree - 1):
        if k < r - degree:
            weights.append(Fraction(1))
        elif k >= r:
            weights.append(Fraction(0))
        else:
            weights.append((u[r] - u[k]) / (u[k + degree + 1] - u[k]))
    return weights


def _exact_net_change(fine: Bspline, coarse: Bspline, r: int) -> float:
    """Get the largest control-point change of a removal of ``knots[r]`` from a scalar curve.

    The coarse net is inserted back in rationals, so the number has no rounding of its own; the
    basis is non-negative and sums to one, so the curve moves by at most it.
    """
    a = _insertion_weights(np.asarray(fine.space.spaces[0].knots), fine.degree[0], r)
    before = [Fraction(float(x)) for x in np.asarray(fine.control_points).ravel()]
    after = [Fraction(float(x)) for x in np.asarray(coarse.control_points).ravel()]
    after = [*after, Fraction(0)]  # row n of the coarse net does not exist: its weight is 0
    changes = [abs(x - a[k] * after[k] - (1 - a[k]) * after[k - 1]) for k, x in enumerate(before)]
    return float(max(changes))


def _smallest_one_row_change(fine: Bspline, r: int) -> tuple[float, float]:
    """Get the least change any removal of the simple knot ``knots[r]`` makes at one control row.

    The rows the removal rewrites give one equation more than unknowns, so the equations hold only
    if one linear combination of the rows, with coefficients ``c``, vanishes. A net that satisfies
    all the equations but row ``m``'s misses that one by ``|sum| / |c[m]|``.

    Returns:
        tuple[float, float]: That change at its smallest over ``m``, and the largest value in the
        coarse net attaining it.
    """
    degree = fine.degree[0]
    a = _insertion_weights(np.asarray(fine.space.spaces[0].knots), degree, r)
    x = [Fraction(float(v)) for v in np.asarray(fine.control_points).ravel()]
    first, last = r - degree, r - 1
    c = {first: Fraction(1)}
    for i in range(first, last):
        c[i + 1] = -c[i] * a[i] / (1 - a[i + 1])
    total = sum((c[i] * x[i] for i in c), Fraction(0))
    total -= c[first] * (1 - a[first]) * x[first - 1] + c[last] * a[last] * x[last + 1]
    m = max(c, key=lambda i: abs(c[i]))
    left, right = [x[first - 1]], [x[last + 1]]
    for i in range(first, m):
        left.append((x[i] - (1 - a[i]) * left[-1]) / a[i])
    for j in range(last, m, -1):
        right.append((x[j] - a[j] * right[-1]) / (1 - a[j]))
    return float(abs(total / c[m])), float(max(abs(v) for v in left + right))


class TestExplicitToleranceIsHonoredDownToItsFloor:
    """An explicit ``tol`` removes a first copy whose removal moves the net by less than it.

    Regression for issue #213: the deviation A5.8 measures is the net's rounding amplified by its
    reconstruction, by about ``3**(degree / 2)`` for a knot at 1/4 of a clamped domain, so in
    float32 at degree 70 an exactly removable copy stayed for every ``tol`` up to 1000.
    """

    @pytest.mark.parametrize("tol", [1.0e-2, 1.0, 1000.0])
    def test_float32_at_degree_70_removes_an_inserted_knot(self, tol: float) -> None:
        """The issue's reproduction. Oracle: the knots before the insertion, and the identity."""
        original = _identity_curve(70, np.float32)
        removed = original.insert_knots([0.25]).remove_knots(0.25, tol=tol)

        np.testing.assert_array_equal(removed.space.spaces[0].knots, original.space.spaces[0].knots)
        t = np.linspace(0.0, 1.0, 101, dtype=np.float32)
        values = np.asarray(removed.evaluate(t)).ravel()
        assert float(np.max(np.abs(values.astype(np.float64) - t))) <= tol

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    @pytest.mark.parametrize("degree", [1, 2, 5, 10, 30, 50, 60, 70])
    def test_an_inserted_knot_comes_out_just_above_the_floor(
        self, degree: int, dtype: type[np.float32] | type[np.float64]
    ) -> None:
        """At ``tol`` just above ``8 (degree + 1) eps scale`` every inserted copy comes out.

        Oracle: the knots before the insertion; the copy is redundant by construction, to the
        rounding of the insertion. That the floor covers that rounding is observed, not proved.
        The scale is the larger of those of the nets with and without the copy, as the docstring
        states it.
        """
        from pantr._testing import roundoff_deviation_floor  # noqa: PLC0415

        knots = np.concatenate([np.zeros(degree + 1), [0.5], np.ones(degree + 1)]).astype(dtype)
        space = BsplineSpace([BsplineSpace1D(knots, degree)])
        for seed in range(8):
            ctrl = np.random.default_rng(seed).uniform(-1.0, 1.0, (degree + 2, 2)).astype(dtype)
            original = Bspline(space, ctrl)
            for knot in (1.0 / 1024.0, 0.1, 0.25, 0.4375, 0.75, 1023.0 / 1024.0):
                inserted = original.insert_knots([knot])
                floor = max(
                    roundoff_deviation_floor(np.asarray(b.control_points), degree, 1)
                    for b in (original, inserted)
                )
                removed = inserted.remove_knots(knot, tol=1.001 * floor)
                np.testing.assert_array_equal(
                    removed.space.spaces[0].knots, knots, err_msg=f"seed {seed}, knot {knot}"
                )

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    @pytest.mark.parametrize("knot", [1.0 / 64.0, 0.25, 0.75])
    @pytest.mark.parametrize("degree", [3, 4, 9, 20])
    def test_the_verdict_turns_at_the_change_the_removal_makes(
        self, degree: int, knot: float, dtype: type[np.float32] | type[np.float64]
    ) -> None:
        """A copy the curve needs goes above the change its removal makes, and stays below it.

        Oracle: that change in rational arithmetic, the least one over the control rows a removal
        can leave unsatisfied. The verdict is asked 5% on either side of it, and the premise that
        5% exceeds the rounding floor is checked. The accepted removal's own change, from the
        result as stored, must be within the ``tol`` that accepted it.
        """
        from pantr._testing import roundoff_deviation_floor  # noqa: PLC0415

        knots = np.concatenate([np.zeros(degree + 1), [0.5], np.ones(degree + 1)]).astype(dtype)
        space = BsplineSpace([BsplineSpace1D(knots, degree)])
        rng = np.random.default_rng(degree)
        ctrl = rng.uniform(-1.0, 1.0, (degree + 2, 1)).astype(dtype)
        inserted = Bspline(space, ctrl).insert_knots([knot])
        bent = np.array(inserted.control_points)
        bent += rng.uniform(-0.1, 0.1, bent.shape).astype(dtype)
        fine = Bspline(inserted.space, bent)
        r = int(np.searchsorted(np.asarray(fine.space.spaces[0].knots), knot, side="right")) - 1

        change, coarse_size = _smallest_one_row_change(fine, r)
        floor = roundoff_deviation_floor(bent, degree, 1) * max(1.0, coarse_size)
        assert floor <= 0.05 * change, "the premise: the margin is above rounding"

        above = fine.remove_knots(knot, tol=1.05 * change)
        below = fine.remove_knots(knot, tol=0.95 * change)
        assert above.space.spaces[0].knots.size == knots.size
        assert below.space.spaces[0].knots.size == knots.size + 1
        assert _exact_net_change(fine, above, r) <= 1.05 * change

    @pytest.mark.parametrize("copies", [1, 2])
    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_an_accepted_removal_never_exceeds_its_tolerance(
        self, dtype: type[np.float32] | type[np.float64], copies: int
    ) -> None:
        """Whatever ``tol`` accepts one copy, the net moves by at most ``tol``.

        Oracle: the result, as stored, inserted back in rational arithmetic. The tolerances span
        the rounding floor (where the rounding of the stored result is most of the change) to
        where every copy goes; the net is off the coarse space by about ``1e-4``.
        """
        degree = 40
        original = _identity_curve(degree, dtype)
        inserted = original.insert_knots([0.25] * copies)
        rng = np.random.default_rng(213)
        bent = np.array(inserted.control_points)
        bent += rng.uniform(-1.0e-4, 1.0e-4, bent.shape).astype(dtype)
        accepted = 0
        for ctrl in (np.asarray(inserted.control_points), bent):
            fine = Bspline(inserted.space, ctrl)
            r = degree + copies
            for tol in np.logspace(-18, 0, 73):
                result = fine.remove_knots(0.25, num=1, tol=float(tol))
                if result.space.spaces[0].knots.size < fine.space.spaces[0].knots.size:
                    accepted += 1
                    assert _exact_net_change(fine, result, r) <= tol, f"tol {tol}"
        assert accepted > 0

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    @pytest.mark.parametrize("degree", [30, 41, 70])
    def test_every_inserted_copy_comes_out_in_one_call(
        self, degree: int, dtype: type[np.float32] | type[np.float64]
    ) -> None:
        """Three copies inserted on a curve, a rational curve and a surface leave in one call.

        Oracle: the knots and the values before the insertion. Each of the three removals moves the
        spline by at most ``tol``, and the insertion and the evaluation round by far less than a
        fourth ``tol``. The factor 100 in ``tol``, above the floor's 8, is a heuristic margin.
        """
        eps = float(np.finfo(dtype).eps)
        curve = _identity_curve(degree, dtype)
        line = BsplineSpace1D(np.array([0.0, 0.0, 1.0, 1.0], dtype=dtype), 1)
        ctrl = np.asarray(curve.control_points)
        surface = Bspline(
            BsplineSpace([curve.space.spaces[0], line]), np.stack([ctrl, 1.0 - ctrl], axis=1)
        )
        weights = np.random.default_rng(degree).uniform(0.5, 1.0, ctrl.shape).astype(dtype)
        homogeneous = np.hstack([np.multiply(ctrl, weights), weights]).astype(dtype)
        rational = Bspline(curve.space, homogeneous, is_rational=True)
        tol = 100.0 * (degree + 1) * eps
        for original, bare in (
            (curve, [0.25] * 3),
            (rational, [0.25] * 3),
            (surface, [[0.25] * 3, None]),
        ):
            inserted = original.insert_knots(bare)
            at = 0.25 if original.dim == 1 else [0.25, None]
            removed = inserted.remove_knots(at, tol=tol)
            np.testing.assert_array_equal(
                removed.space.spaces[0].knots, original.space.spaces[0].knots
            )
            t = np.linspace(0.0, 1.0, 33, dtype=dtype)
            points = t if original.dim == 1 else np.stack([t, t[::-1]], axis=1)
            np.testing.assert_allclose(
                np.asarray(removed.evaluate(points), dtype=np.float64),
                np.asarray(original.evaluate(points), dtype=np.float64),
                rtol=0.0,
                atol=4.0 * tol,
            )

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    @pytest.mark.parametrize("degree", [30, 41])
    def test_each_copy_of_one_call_moves_the_net_within_the_tolerance(
        self, degree: int, dtype: type[np.float32] | type[np.float64]
    ) -> None:
        """Where the first copy is graded on its change, so is each later one, and it keeps to it.

        Oracle: each step of the call, as stored, inserted back in rational arithmetic. The net is
        off the coarse space, so a tolerance may stop the call after any number of copies.
        """
        copies = 3
        inserted = _identity_curve(degree, dtype).insert_knots([0.25] * copies)
        rng = np.random.default_rng(213)
        bent = np.array(inserted.control_points)
        bent += rng.uniform(-1.0e-4, 1.0e-4, bent.shape).astype(dtype)
        fine = Bspline(inserted.space, bent)
        size = fine.space.spaces[0].knots.size
        counts = set()
        for tol in np.logspace(-5, -2, 31):
            before = fine
            for num in range(1, copies + 1):
                after = fine.remove_knots(0.25, num=num, tol=float(tol))
                if after.space.spaces[0].knots.size != size - num:
                    break
                assert _exact_net_change(before, after, degree + copies - num + 1) <= tol
                before = after
            counts.add(size - before.space.spaces[0].knots.size)
        assert counts == {0, 1, 2, 3}, "the premise: the call stops after every count"

    @pytest.mark.parametrize("degree", [3, 5, 9])
    def test_a_larger_tolerance_never_removes_fewer_copies(self, degree: int) -> None:
        """The number of copies one call removes does not fall as ``tol`` grows.

        Oracle: the metamorphic relation itself. Between the tolerances where the change removes
        both copies and the one where their deviations do, the deviation accepts the first copy
        and refuses the second, and must not settle the call alone.
        """
        knots = np.concatenate([np.zeros(degree + 1), [0.5], np.ones(degree + 1)])
        space = BsplineSpace([BsplineSpace1D(knots.astype(np.float32), degree)])
        seen: set[int] = set()
        for seed in range(4):
            ctrl = np.random.default_rng(seed).uniform(-1.0, 1.0, (degree + 2, 2))
            fine = Bspline(space, ctrl.astype(np.float32)).insert_knots([0.25, 0.25])
            size = fine.space.spaces[0].knots.size
            counts = [
                size - fine.remove_knots(0.25, tol=float(tol)).space.spaces[0].knots.size
                for tol in np.logspace(-8, 0, 65)
            ]
            assert counts == sorted(counts), f"seed {seed}: {counts}"
            seen.update(counts)
        assert seen == {0, 1, 2}, "the premise: the sweeps meet every count"

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_an_infinite_tolerance_does_not_accept_an_overflowing_change(
        self, dtype: type[np.float32] | type[np.float64]
    ) -> None:
        """Control points at the dtype's maximum stay finite under ``tol=inf``.

        The deviation overflows to NaN, which refuses the copy, and the bound on the change to
        infinity, which an infinite ``tol`` would accept with an infinite control point.
        """
        big = np.finfo(dtype).max
        knots = np.array([0.0, 0.0, 0.0, 0.25, 1.0, 1.0, 1.0], dtype=dtype)
        ctrl = (np.array([0.25, -0.25, -1.0, -0.5]) * float(big)).astype(dtype).reshape(-1, 1)
        fine = Bspline(BsplineSpace([BsplineSpace1D(knots, 2)]), ctrl)
        kept = fine.remove_knots(0.25, tol=np.inf)
        np.testing.assert_array_equal(kept.control_points, ctrl)

    def test_a_change_whose_square_underflows_is_not_accepted(self) -> None:
        """A copy a tiny net needs stays at a ``tol`` a millionth of the change.

        Oracle: scale invariance, with the premise that the same net at unit scale keeps the copy.
        The squares of the change are below the smallest ``float64`` at the small scale.
        """
        inserted = _identity_curve(30, np.float64).insert_knots([0.25])
        shape = np.asarray(inserted.control_points).shape
        ctrl = np.random.default_rng(213).uniform(-1.0, 1.0, shape)
        change, _ = _smallest_one_row_change(Bspline(inserted.space, ctrl), 31)
        for scale in (1.0, 1.0e-162):
            fine = Bspline(inserted.space, scale * ctrl)
            kept = fine.remove_knots(0.25, tol=1.0e-6 * change * scale)
            np.testing.assert_array_equal(kept.space.spaces[0].knots, fine.space.spaces[0].knots)

    def test_near_equal_copies_are_graded_at_the_stored_knot(self) -> None:
        """Two stored knots a few ulps apart: the row only the stored knots move is counted.

        The knot removed is the later of the class, and the earlier one then has a small non-zero
        weight in the re-insertion; the row it moves is past those the removal solves for. The net
        jumps there, so that row carries the largest change, twice its weight. Oracle: that weight,
        and the exact change of an accepted removal. The tolerances are below the documented
        floor, a worst case; the other rows' changes are the rounding of the stored net, far
        below that row's.
        """
        degree = 70
        near = 0.25 + 2.0**-21
        coarse_knots = np.concatenate([np.zeros(degree + 1), [0.25, 0.5], np.ones(degree + 1)])
        knots = np.sort(np.append(coarse_knots, near)).astype(np.float32)
        space = BsplineSpace1D(knots, degree, snap_knots=False)
        np.testing.assert_array_equal(space.knots, knots)
        r = degree + 2
        a = _insertion_weights(knots, degree, r)
        values = np.random.default_rng(213).uniform(-1.0, 1.0, degree + 3)
        values[r - 2 : r] = -1.0, 1.0
        coarse = [*(Fraction(float(x)) for x in values), Fraction(0)]
        net = [a[k] * coarse[k] + (1 - a[k]) * coarse[k - 1] for k in range(len(a))]
        ctrl = np.array([float(x) for x in net], dtype=np.float32).reshape(-1, 1)
        fine = Bspline(BsplineSpace([space]), ctrl)

        jump_row = 2.0 * float(a[r - 1])  # what the net moves at the row past those solved for
        loose = fine.remove_knots(0.25, num=1, tol=1.01 * jump_row)
        assert loose.space.spaces[0].knots.size == knots.size - 1
        assert 0.99 * jump_row <= _exact_net_change(fine, loose, r) <= 1.01 * jump_row
        kept = fine.remove_knots(0.25, num=1, tol=0.9 * jump_row)
        assert kept.space.spaces[0].knots.size == knots.size


def _values_naming(knot: np.float32 | np.float64, tol: float) -> list[float]:
    """Return values of ``knot``'s dtype, other than it, that lie within ``tol`` of it.

    They are its two neighbors in the dtype and, on each side, the values at about half the
    tolerance and at the tolerance.
    """
    dtype = type(knot)
    values: list[float] = []
    for side in (-1.0, 1.0):
        values.append(float(np.nextafter(knot, dtype(side * np.inf))))
        for fraction in (0.5, 1.0):
            value = dtype(float(knot) + side * fraction * tol)
            if abs(value - knot) > dtype(tol):  # rounded past the tolerance
                value = np.nextafter(value, knot)
            values.append(float(value))
    assert all(v != float(knot) and abs(dtype(v) - knot) <= dtype(tol) for v in values)
    return values


def _curve_about_a_knot(
    degree: int,
    copies: int,
    dtype: type[np.float32] | type[np.float64],
    seed: int,
    *,
    redundant: bool,
) -> Bspline:
    """Build a curve with a random net and ``copies`` of the knot 0.4.

    A redundant knot is inserted into a curve without it; otherwise the net is drawn over the
    vector that holds it, and the curve needs it.
    """
    ends = [0.0] * (degree + 1), [1.0] * (degree + 1)
    held = [] if redundant else [0.4] * copies
    knots = np.array([*ends[0], 0.15, *held, 0.7, *ends[1]], dtype=dtype)
    space = BsplineSpace1D(knots, degree)
    rng = np.random.default_rng(seed)
    ctrl = rng.uniform(-1.0, 1.0, (space.num_basis, 3)).astype(dtype)
    spline = Bspline(BsplineSpace([space]), ctrl)
    return spline.insert_knots(np.full(copies, 0.4, dtype=dtype)) if redundant else spline


class TestRemovalUsesTheStoredKnot:
    """A removal is computed with the stored knot a value matched, not with the value.

    Regression for issue #226: the blending weights were formed from the requested value, so a
    value a few ulps from the knot tested the removal of a knot the spline does not have.
    """

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_a_value_a_few_ulps_off_keeps_a_knot_the_curve_needs(
        self, dtype: type[np.float32] | type[np.float64]
    ) -> None:
        """The issue's reproduction. Oracle: the call that passes the stored value."""
        knots = np.array([1, 1, 1.005, 1.01, 1.01], dtype)
        stored = knots[2]
        off = stored
        for _ in range(8):
            off = np.nextafter(off, dtype(2))
        middle = (float(off) - float(knots[1])) / (float(knots[3]) - float(knots[1]))
        ctrl = np.array([0, middle, 1], dtype)[:, None]
        spline = Bspline(BsplineSpace([BsplineSpace1D(knots, 1)]), ctrl)

        by_stored = spline.remove_knots(float(stored))
        by_off = spline.remove_knots(float(off))

        assert by_stored.space.spaces[0].num_basis == 3
        assert by_off.space.spaces[0].num_basis == 3
        np.testing.assert_array_equal(by_off.control_points, by_stored.control_points)

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    @pytest.mark.parametrize(
        ("degree", "copies"),
        [(1, 1), (1, 2), (2, 1), (2, 2), (3, 1), (3, 3), (5, 1), (5, 3), (5, 5)],
    )
    @pytest.mark.parametrize("tol", [None, 10.0])
    @pytest.mark.parametrize("redundant", [True, False])
    def test_every_value_naming_a_knot_removes_as_the_stored_value_does(
        self,
        dtype: type[np.float32] | type[np.float64],
        degree: int,
        copies: int,
        tol: float | None,
        redundant: bool,
    ) -> None:
        """Every value within the space's tolerance of a knot gives one result, exactly.

        Oracle: the call that passes the stored value. Equality is exact because both calls run
        the same arithmetic on the same inputs. A redundant knot goes under either ``tol``, and
        a needed one under the explicit ``tol``, which exceeds what removing it moves.
        """
        for seed in range(4):
            spline = _curve_about_a_knot(degree, copies, dtype, seed, redundant=redundant)
            space = spline.space.spaces[0]
            knot = dtype(0.4)
            assert np.count_nonzero(space.knots == knot) == copies
            expected = spline.remove_knots(float(knot), tol=tol)
            if redundant or tol is not None:
                assert expected.space.spaces[0].knots.size < space.knots.size, f"seed {seed}"

            for value in _values_naming(knot, space.tolerance):
                result = spline.remove_knots(value, tol=tol)

                message = f"seed {seed}, value {value!r}, stored knot {float(knot)!r}"
                np.testing.assert_array_equal(
                    result.space.spaces[0].knots, expected.space.spaces[0].knots, err_msg=message
                )
                np.testing.assert_array_equal(
                    result.control_points, expected.control_points, err_msg=message
                )

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_unequal_copies_of_a_knot_give_one_result(
        self, dtype: type[np.float32] | type[np.float64]
    ) -> None:
        """With ``snap_knots=False`` the copies can differ; every value naming them still agrees.

        Oracle: the call that passes the first copy, the one the class is matched by. The other
        values include the last copy.
        """
        first = dtype(0.4)
        last = np.nextafter(np.nextafter(first, dtype(1)), dtype(1))
        knots = np.array([0, 0, 0, 0, 0.15, first, last, 0.7, 1, 1, 1, 1], dtype=dtype)
        space = BsplineSpace1D(knots, 3, snap_knots=False)
        assert space.knots[5] != space.knots[6]
        for seed in range(4):
            rng = np.random.default_rng(seed)
            ctrl = rng.uniform(-1.0, 1.0, (space.num_basis, 3)).astype(dtype)
            spline = Bspline(BsplineSpace([space]), ctrl)
            expected = spline.remove_knots(float(first), tol=10.0)
            assert expected.space.spaces[0].knots.size == knots.size - 2, f"seed {seed}"

            for value in [float(last), *_values_naming(first, space.tolerance)]:
                result = spline.remove_knots(value, tol=10.0)

                message = f"seed {seed}, value {value!r}"
                np.testing.assert_array_equal(
                    result.space.spaces[0].knots, expected.space.spaces[0].knots, err_msg=message
                )
                np.testing.assert_array_equal(
                    result.control_points, expected.control_points, err_msg=message
                )

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_unequal_copies_of_a_knot_are_removed_as_the_last_one(
        self, dtype: type[np.float32] | type[np.float64]
    ) -> None:
        """With ``snap_knots=False`` the first copy removed is the last one stored.

        Oracle: the same net over the vector whose two copies both equal the last one. The weights
        of one removal read the knot removed and no other copy, so both calls run the same
        arithmetic, and the control points are compared exactly.
        """
        ends = [0.0] * 4, [1.0] * 4
        first = dtype(0.4)
        plain = BsplineSpace1D(np.array([*ends[0], 0.15, 0.7, *ends[1]], dtype=dtype), 3)
        last = dtype(float(first) + 0.9 * plain.tolerance)
        unequal, equal = (
            BsplineSpace1D(
                np.array([*ends[0], 0.15, copy, last, 0.7, *ends[1]], dtype=dtype),
                3,
                snap_knots=False,
            )
            for copy in (first, last)
        )
        assert unequal.knots[5] == first
        assert unequal.knots[6] == last
        ctrl = np.random.default_rng(226).uniform(-1.0, 1.0, (unequal.num_basis, 3)).astype(dtype)

        result = Bspline(BsplineSpace([unequal]), ctrl).remove_knots(float(first), num=1, tol=10.0)
        expected = Bspline(BsplineSpace([equal]), ctrl).remove_knots(float(last), num=1, tol=10.0)

        assert result.space.spaces[0].knots[5] == first
        assert result.space.spaces[0].knots.size == unequal.knots.size - 1
        np.testing.assert_array_equal(result.control_points, expected.control_points)

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    @pytest.mark.parametrize("degree", [1, 2, 3, 5])
    @pytest.mark.parametrize("repeated", [False, True])
    @pytest.mark.parametrize("tol", [None, 10.0])
    def test_a_knot_next_to_the_domain_end_is_not_refused_for_the_value(
        self,
        dtype: type[np.float32] | type[np.float64],
        degree: int,
        repeated: bool,
        tol: float | None,
    ) -> None:
        """A value that matches an interior knot is not refused for lying near the domain end too.

        The knot is one and a half tolerances below the end, so some values are within the
        tolerance of both, and match the knot. Oracle: the call that passes the stored value.
        """
        ends = [0.0] * (degree + 1), [1.0] * (degree + 1)
        plain = BsplineSpace1D(np.array([*ends[0], 0.5, *ends[1]], dtype=dtype), degree)
        knot = dtype(1.0 - 1.5 * plain.tolerance)
        copies = max(2, degree) if repeated else 1
        knots = np.array([*ends[0], 0.5, *([knot] * copies), *ends[1]], dtype=dtype)
        space = BsplineSpace1D(knots, degree)
        assert np.count_nonzero(space.knots == knot) == copies
        rng = np.random.default_rng(226)
        ctrl = rng.uniform(-1.0, 1.0, (space.num_basis, 3)).astype(dtype)
        spline = Bspline(BsplineSpace([space]), ctrl)
        values = _values_naming(knot, space.tolerance)
        assert any(1.0 - value <= space.tolerance for value in values)

        expected = spline.remove_knots(float(knot), tol=tol)
        for value in values:
            result = spline.remove_knots(value, tol=tol)
            np.testing.assert_array_equal(
                result.space.spaces[0].knots, expected.space.spaces[0].knots, err_msg=repr(value)
            )
            np.testing.assert_array_equal(
                result.control_points, expected.control_points, err_msg=repr(value)
            )
        with pytest.raises(ValueError, match=r"Cannot remove boundary knot 1\.0 \(domain end\)"):
            spline.remove_knots(1.0, tol=tol)
