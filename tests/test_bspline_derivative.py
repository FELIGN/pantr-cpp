"""Tests for B-spline derivative (hodograph) computation."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from pantr._ext import ext
from pantr.bspline import (
    Bspline,
    BsplineSpace,
    BsplineSpace1D,
    create_uniform_open_knots,
    create_uniform_periodic_knots,
    create_uniform_space,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_bspline_1d(
    knots: list[float],
    degree: int,
    ctrl: list[float] | list[list[float]],
    is_rational: bool = False,
    dtype: type = np.float64,
) -> Bspline:
    """Create a 1D B-spline from plain Python lists."""
    space_1d = BsplineSpace1D(np.array(knots, dtype=dtype), degree)
    space = BsplineSpace([space_1d])
    cp: npt.NDArray[np.float32 | np.float64] = np.array(ctrl, dtype=dtype)
    return Bspline(space, cp, is_rational=is_rational)


def eval_pts(a: float = 0.0, b: float = 1.0, n: int = 201) -> npt.NDArray[np.float64]:
    """Return n evenly-spaced evaluation points in [a, b]."""
    return np.linspace(a, b, n, dtype=np.float64)


def _make_open(
    num_intervals: int, degree: int, domain: tuple[float, float] = (0.0, 1.0)
) -> Bspline:
    """Create an open 1D B-spline with random-ish CPs."""
    knots = create_uniform_open_knots(num_intervals, degree, domain=domain)
    space_1d = BsplineSpace1D(knots, degree)
    space = BsplineSpace([space_1d])
    n = space.num_total_basis
    rng = np.random.default_rng(42 + degree + num_intervals)
    ctrl = rng.standard_normal(n)
    return Bspline(space, ctrl)


def _make_periodic(
    num_intervals: int, degree: int, domain: tuple[float, float] = (0.0, 1.0)
) -> Bspline:
    """Create a periodic 1D B-spline."""
    knots = create_uniform_periodic_knots(num_intervals, degree, domain=domain)
    space_1d = BsplineSpace1D(knots, degree, periodic=True)
    space = BsplineSpace([space_1d])
    n = space.num_total_basis
    rng = np.random.default_rng(17 + degree + num_intervals)
    ctrl = rng.standard_normal(n)
    return Bspline(space, ctrl)


def _make_nonopen(
    num_intervals: int, degree: int, domain: tuple[float, float] = (0.0, 1.0)
) -> Bspline:
    """Create a non-open, non-periodic B-spline (unclamped boundary knots)."""
    knots = create_uniform_periodic_knots(num_intervals, degree, domain=domain)
    space_1d = BsplineSpace1D(knots, degree, periodic=False)
    space = BsplineSpace([space_1d])
    n = space.num_total_basis
    rng = np.random.default_rng(31 + degree + num_intervals)
    ctrl = rng.standard_normal(n)
    return Bspline(space, ctrl)


def _assert_derivative_matches_evaluate(
    f: Bspline,
    direction: int = 0,
    atol: float = 1e-9,
) -> Bspline:
    """Assert that f.derivative() matches f.evaluate_derivatives() pointwise.

    Returns the derivative B-spline for further checks.
    """
    space_d = f.space.spaces[direction]
    a, b = float(space_d.domain[0]), float(space_d.domain[1])

    f_prime = f.derivative(direction=direction)

    if f.dim == 1:
        pts = eval_pts(a, b, 201)
        expected = f.evaluate_derivatives(pts, 1)
        actual = f_prime.evaluate(pts)
    else:
        # Build pts array for nD: use linspace in each direction.
        n_pts = 51
        dim = f.dim
        coords = np.empty((n_pts, dim), dtype=np.float64)
        rng = np.random.default_rng(99)
        for d in range(dim):
            ad, bd = float(f.space.spaces[d].domain[0]), float(f.space.spaces[d].domain[1])
            coords[:, d] = rng.uniform(ad, bd, n_pts)
        orders = [0] * dim
        orders[direction] = 1
        expected = f.evaluate_derivatives(coords, orders)
        actual = f_prime.evaluate(coords)

    np.testing.assert_allclose(actual, expected, atol=atol)
    return f_prime


# ---------------------------------------------------------------------------
# Non-rational 1D open tests
# ---------------------------------------------------------------------------


class TestNonRationalOpen1D:
    """Derivative of non-rational, open (clamped) 1D B-splines."""

    def test_linear(self) -> None:
        """Derivative of a linear B-spline (line) is a constant."""
        f = make_bspline_1d([0.0, 0.0, 1.0, 1.0], 1, [2.0, 5.0])
        f_prime = f.derivative()

        assert f_prime.space.spaces[0].degree == 0
        pts = eval_pts()
        vals = f_prime.evaluate(pts)
        np.testing.assert_allclose(vals, 3.0, atol=1e-14)

    def test_quadratic(self) -> None:
        """Derivative of a quadratic B-spline matches evaluate_derivatives."""
        f = _make_open(3, 2)
        _assert_derivative_matches_evaluate(f)

    def test_cubic(self) -> None:
        """Derivative of a cubic B-spline matches evaluate_derivatives."""
        f = _make_open(4, 3)
        _assert_derivative_matches_evaluate(f)

    def test_high_degree(self) -> None:
        """Derivative of degree-5 B-spline."""
        f = _make_open(3, 5)
        _assert_derivative_matches_evaluate(f)

    def test_single_element_bezier(self) -> None:
        """Derivative of a single-element Bezier."""
        f = make_bspline_1d([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], 2, [1.0, 3.0, 2.0])
        f_prime = _assert_derivative_matches_evaluate(f)
        assert f_prime.space.spaces[0].has_Bezier_like_knots()

    def test_vector_valued(self) -> None:
        """Derivative of a vector-valued B-spline (2D curve)."""
        knots = [0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0]
        ctrl = [[0.0, 0.0], [1.0, 2.0], [2.0, 1.0], [3.0, 3.0]]
        f = make_bspline_1d(knots, 2, ctrl)
        f_prime = f.derivative()

        pts = eval_pts()
        expected = f.evaluate_derivatives(pts, 1)
        actual = f_prime.evaluate(pts)
        np.testing.assert_allclose(actual, expected, atol=1e-10)

    def test_second_derivative_composable(self) -> None:
        """f.derivative().derivative() matches second derivative."""
        f = _make_open(4, 3)
        f_pp = f.derivative().derivative()
        a, b = float(f.space.spaces[0].domain[0]), float(f.space.spaces[0].domain[1])
        pts = eval_pts(a, b, 201)
        expected = f.evaluate_derivatives(pts, 2)
        actual = f_pp.evaluate(pts)
        np.testing.assert_allclose(actual, expected, atol=1e-9)


# ---------------------------------------------------------------------------
# Non-rational 1D non-open tests
# ---------------------------------------------------------------------------


class TestNonRationalNonOpen1D:
    """Derivative of non-rational, non-open (unclamped) 1D B-splines."""

    def test_nonopen_stays_nonopen(self) -> None:
        """Derivative of a non-open B-spline is still non-open."""
        f = _make_nonopen(4, 2)
        f_prime = f.derivative()
        space_d = f_prime.space.spaces[0]
        assert not space_d.has_open_knots()
        assert not space_d.periodic

    def test_nonopen_matches_evaluate_derivatives(self) -> None:
        """Derivative evaluation matches evaluate_derivatives for non-open."""
        f = _make_nonopen(4, 3)
        f_open = f.to_open_bspline()
        f_prime = f.derivative()
        f_prime_open = f_prime.to_open_bspline()

        a, b = float(f_open.space.spaces[0].domain[0]), float(f_open.space.spaces[0].domain[1])
        pts = eval_pts(a, b, 201)
        expected = f_open.evaluate_derivatives(pts, 1)
        actual = f_prime_open.evaluate(pts)
        np.testing.assert_allclose(actual, expected, atol=1e-9)

    def test_nonopen_degree_reduced(self) -> None:
        """Degree decreases by 1."""
        f = _make_nonopen(5, 3)
        f_prime = f.derivative()
        assert f_prime.space.spaces[0].degree == 2

    def test_the_unclamped_degree_preserving_derivative_is_refused(self) -> None:
        """``keep_degree=True`` refuses an unclamped direction; ``False`` still serves it.

        ``keep_degree=True`` re-elevates through Piegl and Tiller A5.9, which assumes a
        clamped knot vector, and the differentiated vector ``knots[1:-1]`` of an
        unclamped one is unclamped too.  What that used to return was a *different
        function*: no exception, no warning, a well-formed :class:`~pantr.bspline.Bspline`
        whose disagreement with the finite difference was of order one where the
        difference's own floor is around ``1e-10``.

        The **clamped row is the control**, and it is what isolates the cause from its
        confound.  Same degree, same coefficient draw, same probe layout: there both
        settings agree with the finite difference, so what separates them is the
        unclamped vector and not ``keep_degree``.

        ``keep_degree=False`` on a **non-rational** field is the other half of the rule
        and the one an over-broad condition would break.  The difference quotient is
        elementwise and assumes nothing about the ends, so it serves an unclamped
        direction correctly and must keep doing so.  A *rational* field is the exception,
        refused under either setting because its quotient rule re-elevates regardless;
        :class:`TestKeepDegreeRational` pins that separately.
        """
        rng = np.random.default_rng(7)
        degree = 2
        for knots, clamped in (
            (np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]), False),
            (np.array([0.2, 0.2, 0.2, 0.3, 0.4, 0.4, 0.4]), True),
        ):
            space_1d = BsplineSpace1D(knots, degree)
            space = BsplineSpace([space_1d])
            f = Bspline(space, rng.uniform(-1.0, 1.0, size=space.num_total_basis))
            assert space_1d.has_open_knots() == clamped
            assert not space_1d.periodic

            a, b = (float(x) for x in space_1d.domain)
            pts = np.linspace(a + 0.02, b - 0.02, 50)
            # Inside the domain, and clear of every breakpoint by far more than the
            # difference's own step, for the reason `_interior_probe_points` gives.
            # Checked rather than argued: a probe landing on the interior knot would make
            # the difference quotient an invalid oracle there, not the code wrong.
            assert np.min(np.abs(pts[:, None] - knots[None, :])) > 1e-6

            # `atol` is the finite difference's floor rather than the hodograph's: at
            # h = 1e-6 the cancellation in `(f(x+h) - f(x-h)) / 2h` costs eps/(2h), about
            # 1e-10 times the coefficient scale, and this file's usual 1e-8 sits two
            # decades above it.
            _assert_derivative_matches_central_difference(f, 0, pts, keep_degree=False, atol=1e-8)

            if clamped:
                _assert_derivative_matches_central_difference(
                    f, 0, pts, keep_degree=True, atol=1e-8
                )
            else:
                with pytest.raises(ValueError, match="needs a clamped knot vector"):
                    f.derivative(keep_degree=True)

    def test_an_unclamped_degree_1_direction_is_still_served(self) -> None:
        """``keep_degree=True`` on an unclamped **degree-1** direction is not refused.

        The precondition is checked on the vector A5.9 actually receives, which is the
        hodograph's -- ``knots[1:-1]`` at degree ``p - 1``.  At ``p == 1`` that is a
        degree-0 vector, whose domain is the whole vector, so A5.9 asks nothing of its
        ends and re-elevating it is right whatever the original's ends were.  The check
        therefore passes, and it should: this is the one unclamped shape of the
        degree-preserving derivative that was never wrong in the first place.

        Testing the *original* direction's ends instead would have refused this call, so
        this is the case that pins the check against being written one level too high.
        """
        knots = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
        space_1d = BsplineSpace1D(knots, 1)
        space = BsplineSpace([space_1d])
        assert not space_1d.has_open_knots()
        rng = np.random.default_rng(3)
        f = Bspline(space, rng.uniform(-1.0, 1.0, size=space.num_total_basis))

        a, b = (float(x) for x in space_1d.domain)
        pts = np.linspace(a + 0.02, b - 0.02, 41)
        # A degree-1 spline is only C^0 at a breakpoint, so its second derivative jumps
        # there and a central difference is no oracle within `h` of one.  Drop those.
        pts = pts[np.min(np.abs(pts[:, None] - knots[None, :]), axis=1) > 1e-3]
        assert pts.size > 10

        f_prime = _assert_derivative_matches_central_difference(
            f, 0, pts, keep_degree=True, atol=1e-8
        )
        assert f_prime.space.spaces[0].degree == 1


# ---------------------------------------------------------------------------
# Non-rational 1D periodic tests
# ---------------------------------------------------------------------------


class TestNonRationalPeriodic1D:
    """Derivative of non-rational, periodic 1D B-splines."""

    def test_periodic_stays_periodic(self) -> None:
        """Derivative of a periodic B-spline is still periodic."""
        f = _make_periodic(4, 2)
        f_prime = f.derivative()
        assert f_prime.space.spaces[0].periodic

    def test_periodic_matches_evaluate_derivatives(self) -> None:
        """Derivative evaluation matches evaluate_derivatives for periodic."""
        f = _make_periodic(4, 3)
        f_prime = f.derivative()

        a, b = float(f.space.spaces[0].domain[0]), float(f.space.spaces[0].domain[1])
        pts = eval_pts(a, b, 201)
        expected = f.evaluate_derivatives(pts, 1)
        actual = f_prime.evaluate(pts)
        np.testing.assert_allclose(actual, expected, atol=1e-9)

    def test_periodic_degree_reduced(self) -> None:
        """Degree decreases by 1."""
        f = _make_periodic(5, 3)
        f_prime = f.derivative()
        assert f_prime.space.spaces[0].degree == 2

    def test_periodic_second_derivative(self) -> None:
        """Composable second derivative of periodic B-spline."""
        f = _make_periodic(5, 3)
        f_pp = f.derivative().derivative()
        assert f_pp.space.spaces[0].periodic
        assert f_pp.space.spaces[0].degree == 1  # p=3 -> p=2 -> p=1


class TestNonRationalPeriodicC0Seam:
    """Issue #103: the non-rational derivative of a periodic C^0 seam is refused by name.

    A periodic direction of degree ``p >= 2`` whose seam repeats ``p`` times (a C^0 seam) has a
    derivative of degree ``p - 1`` that keeps those ``p`` copies, one more than its degree. The
    derivative refuses it before it builds the space, naming the operation, the direction, the seam
    multiplicity and the degree, and the open form as the remedy; it used to fail inside the
    construction of its own result, with a message about a space of degree ``p - 1`` the caller
    never built.
    """

    _C0_QUADRATIC = (-0.5, -0.25, 0.0, 0.0, 0.25, 0.5, 0.75, 1.0, 1.0, 1.25)
    """The periodic quadratic knot vector of the issue's reproduction: seam twice, three cells."""

    @staticmethod
    def _spline(knots: tuple[float, ...], degree: int) -> Bspline:
        """Build a periodic scalar B-spline over ``knots``, control points ``0, 1, ...``."""
        space = BsplineSpace1D(np.array(knots), degree, periodic=True)
        return Bspline(
            BsplineSpace([space]), np.arange(space.num_basis, dtype=np.float64).reshape(-1, 1)
        )

    def test_the_reproduction_is_refused_by_name(self) -> None:
        """The issue's degree-2 curve: the message names the derivative, not a degree-1 space."""
        f = self._spline(self._C0_QUADRATIC, 2)
        with pytest.raises(ValueError) as info:
            f.derivative()
        message = str(info.value)
        assert message == (
            "Cannot differentiate a periodic B-spline in direction 0 whose seam is not C^1 (seam "
            "multiplicity 2 >= degree 2): its derivative is discontinuous at the seam and has no "
            "periodic representation. Differentiate the open form instead: to_open_bspline, then "
            "derivative."
        )
        assert "a periodic space of degree" not in message

    @pytest.mark.parametrize(("degree", "num_intervals"), [(2, 5), (3, 5)], ids=["p=2", "p=3"])
    def test_the_uniform_c0_factory_is_refused_by_name(
        self, degree: int, num_intervals: int
    ) -> None:
        """A uniform periodic space with ``continuity=0`` has a seam of ``p`` copies."""
        knots = create_uniform_periodic_knots(num_intervals, degree, continuity=0)
        space = BsplineSpace([BsplineSpace1D(knots, degree, periodic=True)])
        f = Bspline(space, np.arange(space.num_total_basis, dtype=np.float64).reshape(-1, 1))
        prefix = (
            "Cannot differentiate a periodic B-spline in direction 0 whose seam is not C^1 "
            f"(seam multiplicity {degree} >= degree {degree})"
        )
        with pytest.raises(ValueError, match=re.escape(prefix)) as info:
            f.derivative()
        assert "a periodic space of degree" not in str(info.value)

    def test_the_open_form_is_the_remedy_the_message_names(self) -> None:
        """Control: ``to_open_bspline()`` then ``derivative()`` serves the same curve."""
        f = self._spline(self._C0_QUADRATIC, 2)
        got = f.to_open_bspline().derivative()
        assert not got.space.spaces[0].periodic
        assert got.degree == (1,)

    def test_only_the_differentiated_direction_is_refused(self) -> None:
        """A surface with a periodic C^0 direction 1 is differentiated in direction 0 only."""
        knots_open = create_uniform_open_knots(3, 2)
        space = BsplineSpace(
            [
                BsplineSpace1D(knots_open, 2),
                BsplineSpace1D(np.array(self._C0_QUADRATIC), 2, periodic=True),
            ]
        )
        f = Bspline(space, np.arange(space.num_total_basis, dtype=np.float64).reshape(-1, 1))
        assert f.derivative(0).degree == (1, 2)
        with pytest.raises(ValueError, match="in direction 1 whose seam is not C\\^1"):
            f.derivative(1)

    def test_a_c1_seam_still_differentiates(self) -> None:
        """Control: the issue's C^1 seam, multiplicity 1, differentiates as before."""
        knots = (-0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5)
        f = self._spline(knots, 2)
        got = f.derivative()
        assert got.degree == (1,)
        assert got.space.spaces[0].periodic

    @staticmethod
    def _unsnapped_seam_pair(degree: int, fraction: float) -> Bspline:
        """Build a periodic curve, unsnapped, whose seam is ``{0, d}``, ``d = fraction * tol``.

        The domain knots are ``0, d, 1/6, ..., 5/6`` of period 1; control points from seed 1072020.
        """

        def periodic(domain: list[float]) -> npt.NDArray[np.float64]:
            """Build the periodic knot vector over ``domain``."""
            return np.array(
                [x - 1.0 for x in domain[len(domain) - degree :]]
                + domain
                + [x + 1.0 for x in domain[: degree + 1]]
            )

        base = [i / 6 for i in range(1, 6)]
        probe = BsplineSpace1D(periodic([0.0, 1e-16, *base]), degree, True, False)
        d = fraction * probe.tolerance
        space = BsplineSpace1D(periodic([0.0, d, *base]), degree, True, False)
        assert space.tolerance == probe.tolerance
        assert space.knots[degree + 1] == d
        cps = np.random.default_rng(1072020).uniform(-1, 1, (space.num_basis, 1))
        return Bspline(BsplineSpace([space]), cps)

    @pytest.mark.parametrize("fraction", [0.3, 0.9])
    def test_an_unsnapped_seam_pair_within_the_tolerance_is_refused_by_name(
        self, fraction: float
    ) -> None:
        """#107: a seam pair stored apart but within the tolerance is a C^0 seam at degree 2.

        The space reads its stored knots as two knots, but the seam check reads them at the
        tolerance, as the refusals do, so the message is the derivative's for every such ``d``.
        """
        f = self._unsnapped_seam_pair(2, fraction)
        with pytest.raises(ValueError) as info:
            f.derivative()
        assert str(info.value) == (
            "Cannot differentiate a periodic B-spline in direction 0 whose seam is not C^1 (seam "
            "multiplicity 2 >= degree 2): its derivative is discontinuous at the seam and has no "
            "periodic representation. Differentiate the open form instead: to_open_bspline, then "
            "derivative."
        )

    @pytest.mark.parametrize("fraction", [0.3, 0.9])
    @pytest.mark.parametrize("degree", [3, 4])
    def test_an_unsnapped_seam_pair_within_the_tolerance_is_c1_above_degree_two(
        self, degree: int, fraction: float
    ) -> None:
        """Control: at degree 3 and 4 the pair is a C^1 seam, and the derivative is served."""
        f = self._unsnapped_seam_pair(degree, fraction)
        got = _assert_derivative_matches_evaluate(f)
        assert got.space.spaces[0].periodic

    def test_a_degree_one_seam_is_not_refused(self) -> None:
        """Control: a degree-1 direction has a degree-0 derivative, which holds any seam."""
        knots = create_uniform_periodic_knots(4, 1)
        space = BsplineSpace([BsplineSpace1D(knots, 1, periodic=True)])
        f = Bspline(space, np.arange(space.num_total_basis, dtype=np.float64).reshape(-1, 1))
        got = f.derivative()
        assert got.degree == (0,)
        assert got.space.spaces[0].periodic


# ---------------------------------------------------------------------------
# Non-rational nD tests
# ---------------------------------------------------------------------------


class TestNonRationalND:
    """Derivative of non-rational tensor-product B-splines (nD)."""

    def _make_2d_surface(self) -> Bspline:
        """Create a 2D B-spline surface."""
        knots0 = create_uniform_open_knots(3, 2, domain=(0.0, 1.0))
        knots1 = create_uniform_open_knots(2, 3, domain=(0.0, 1.0))
        s0 = BsplineSpace1D(knots0, 2)
        s1 = BsplineSpace1D(knots1, 3)
        space = BsplineSpace([s0, s1])
        rng = np.random.default_rng(55)
        ctrl = rng.standard_normal((*space.num_basis, 2))
        return Bspline(space, ctrl)

    def test_partial_direction_0(self) -> None:
        """Partial derivative in direction 0 matches evaluate_derivatives."""
        f = self._make_2d_surface()
        _assert_derivative_matches_evaluate(f, direction=0, atol=1e-8)

    def test_partial_direction_1(self) -> None:
        """Partial derivative in direction 1 matches evaluate_derivatives."""
        f = self._make_2d_surface()
        _assert_derivative_matches_evaluate(f, direction=1, atol=1e-8)

    def test_degree_reduced_only_in_direction(self) -> None:
        """Only the differentiated direction's degree is reduced."""
        f = self._make_2d_surface()
        f_prime = f.derivative(direction=0)
        assert f_prime.space.spaces[0].degree == 1  # was 2
        assert f_prime.space.spaces[1].degree == 3  # unchanged

    def test_periodic_direction(self) -> None:
        """Periodic in one direction, open in another."""
        knots0 = create_uniform_open_knots(3, 2, domain=(0.0, 1.0))
        knots1 = create_uniform_periodic_knots(4, 2, domain=(0.0, 1.0))
        s0 = BsplineSpace1D(knots0, 2)
        s1 = BsplineSpace1D(knots1, 2, periodic=True)
        space = BsplineSpace([s0, s1])
        rng = np.random.default_rng(77)
        ctrl = rng.standard_normal((*space.num_basis, 1))
        f = Bspline(space, ctrl)

        # Derivative in periodic direction.
        f_prime = f.derivative(direction=1)
        assert f_prime.space.spaces[1].periodic
        assert f_prime.space.spaces[1].degree == 1  # p=2 -> p=1
        assert f_prime.space.spaces[0].degree == 2  # unchanged


# ---------------------------------------------------------------------------
# Rational 1D tests
# ---------------------------------------------------------------------------


class TestRational1D:
    """Derivative of rational (NURBS) 1D B-splines."""

    def test_rational_matches_evaluate_derivatives(self) -> None:
        """Rational derivative matches evaluate_derivatives pointwise."""
        knots = [0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0]
        # CPs store [w*x, w*y, w]: a weighted 2D curve.
        ctrl = [[1.0, 0.0, 1.0], [2.0, 4.0, 2.0], [1.5, 3.0, 1.0], [3.0, 1.5, 1.5]]
        f = make_bspline_1d(knots, 2, ctrl, is_rational=True)
        f_prime = _assert_derivative_matches_evaluate(f, atol=1e-8)
        assert f_prime.is_rational

    def test_rational_unit_weights_matches_nonrational(self) -> None:
        """Rational with unit weights should match non-rational derivative."""
        knots = [0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0]
        ctrl_nr = [1.0, 2.0, 0.5, 3.0]
        f_nr = make_bspline_1d(knots, 2, ctrl_nr)
        # Same curve, rational with w=1: CPs store [w*P, w] = [P, 1].
        ctrl_r = [[1.0, 1.0], [2.0, 1.0], [0.5, 1.0], [3.0, 1.0]]
        f_r = make_bspline_1d(knots, 2, ctrl_r, is_rational=True)

        pts = eval_pts()
        deriv_nr = f_nr.derivative().evaluate(pts)
        deriv_r = f_r.derivative().evaluate(pts)
        np.testing.assert_allclose(deriv_r, deriv_nr, atol=1e-9)

    def test_rational_circle_arc(self) -> None:
        """Derivative of a quarter circle NURBS arc."""
        # Quarter circle: P0=(1,0), P1=(1,1) w=1/sqrt(2), P2=(0,1)
        w = 1.0 / np.sqrt(2.0)
        knots = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
        # Homogeneous CPs: [w*x, w*y, w]
        ctrl = [[1.0, 0.0, 1.0], [w * 1.0, w * 1.0, w], [0.0, 1.0, 1.0]]
        f = make_bspline_1d(knots, 2, ctrl, is_rational=True)

        f_prime = f.derivative()
        pts = eval_pts()
        expected = f.evaluate_derivatives(pts, 1)
        actual = f_prime.evaluate(pts)
        np.testing.assert_allclose(actual, expected, atol=1e-9)

    def test_rational_degree(self) -> None:
        """Rational derivative has degree 2p in the given direction."""
        knots = [0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0]
        ctrl = [[1.0, 0.0, 1.0], [2.0, 4.0, 2.0], [1.5, 3.0, 1.0], [3.0, 1.5, 1.5]]
        f = make_bspline_1d(knots, 2, ctrl, is_rational=True)
        f_prime = f.derivative()
        assert f_prime.space.spaces[0].degree == 4  # 2 * 2 = 4


# ---------------------------------------------------------------------------
# Rational nD tests
# ---------------------------------------------------------------------------


class TestRationalND:
    """Derivative of rational (NURBS) nD B-splines."""

    def test_rational_2d_surface(self) -> None:
        """Rational 2D surface derivative matches evaluate_derivatives."""
        knots0 = create_uniform_open_knots(2, 2, domain=(0.0, 1.0))
        knots1 = create_uniform_open_knots(2, 2, domain=(0.0, 1.0))
        s0 = BsplineSpace1D(knots0, 2)
        s1 = BsplineSpace1D(knots1, 2)
        space = BsplineSpace([s0, s1])
        rng = np.random.default_rng(88)
        n0, n1 = space.num_basis
        # [w*x, w*y, w] — rank-2 rational surface
        ctrl = np.empty((n0, n1, 3), dtype=np.float64)
        ctrl[..., :2] = rng.standard_normal((n0, n1, 2))
        ctrl[..., 2] = rng.uniform(0.5, 2.0, (n0, n1))
        # Weight coords: multiply x,y by w.
        ctrl[..., 0] *= ctrl[..., 2]
        ctrl[..., 1] *= ctrl[..., 2]
        f = Bspline(space, ctrl, is_rational=True)

        _assert_derivative_matches_evaluate(f, direction=0, atol=1e-7)
        _assert_derivative_matches_evaluate(f, direction=1, atol=1e-7)


# ---------------------------------------------------------------------------
# keep_degree tests
# ---------------------------------------------------------------------------


def _assert_keep_degree_matches_evaluate(
    f: Bspline,
    direction: int = 0,
    atol: float = 1e-9,
) -> Bspline:
    """Assert that derivative(keep_degree=True) matches evaluate_derivatives.

    Returns the derivative B-spline for further checks.
    """
    space_d = f.space.spaces[direction]
    a, b = float(space_d.domain[0]), float(space_d.domain[1])

    f_prime = f.derivative(direction=direction, keep_degree=True)

    # Degree must be preserved.
    assert f_prime.space.spaces[direction].degree == space_d.degree

    if f.dim == 1:
        pts = eval_pts(a, b, 201)
        expected = f.evaluate_derivatives(pts, 1)
        actual = f_prime.evaluate(pts)
    else:
        n_pts = 51
        dim = f.dim
        coords = np.empty((n_pts, dim), dtype=np.float64)
        rng = np.random.default_rng(99)
        for d in range(dim):
            ad, bd = float(f.space.spaces[d].domain[0]), float(f.space.spaces[d].domain[1])
            coords[:, d] = rng.uniform(ad, bd, n_pts)
        orders = [0] * dim
        orders[direction] = 1
        expected = f.evaluate_derivatives(coords, orders)
        actual = f_prime.evaluate(coords)

    np.testing.assert_allclose(actual, expected, atol=atol)
    return f_prime


class TestKeepDegreeNonRational:
    """Derivative with keep_degree=True for non-rational B-splines."""

    def test_1d_degree_preserved(self) -> None:
        """Degree is preserved in 1D case."""
        f = _make_open(3, 2)
        f_prime = f.derivative(keep_degree=True)
        assert f_prime.space.spaces[0].degree == 2

    def test_1d_matches_evaluate_derivatives(self) -> None:
        """Values match evaluate_derivatives for 1D open B-spline."""
        f = _make_open(4, 3)
        _assert_keep_degree_matches_evaluate(f)

    def test_1d_cubic(self) -> None:
        """Cubic keep_degree derivative."""
        f = _make_open(3, 3)
        _assert_keep_degree_matches_evaluate(f)

    def test_1d_high_degree(self) -> None:
        """Degree-5 keep_degree derivative."""
        f = _make_open(3, 5)
        _assert_keep_degree_matches_evaluate(f)

    def test_1d_matches_derivative_then_elevate(self) -> None:
        """Result matches derivative() followed by elevate_degree()."""
        f = _make_open(4, 3)
        d_keep = f.derivative(keep_degree=True)
        d_ref = f.derivative().elevate_degree(1)
        pts = eval_pts()
        np.testing.assert_allclose(d_keep.evaluate(pts), d_ref.evaluate(pts), atol=1e-12)

    @pytest.mark.parametrize("degree", [1, 2, 3, 4])
    def test_1d_with_a_c0_interior_knot(self, degree: int) -> None:
        """A C^0 interior knot is the ordinary case, and it used to raise.

        ``keep_degree=True`` differentiates to ``degree - 1`` and elevates back,
        so a knot of multiplicity ``degree`` in the original space is a knot of
        multiplicity ``(degree - 1) + 1`` in the space handed to the elevation
        kernel: exactly the discontinuous case that kernel mishandled, which made
        this raise for every C^0-knotted spline. The derivative of a C^0 function
        jumps, so the result must carry multiplicity ``degree + 1`` there.
        """
        knots = [0.0] * (degree + 1) + [0.5] * degree + [1.0] * (degree + 1)
        rng = np.random.default_rng(degree)
        n_basis = len(knots) - degree - 1
        f = make_bspline_1d(knots, degree, rng.standard_normal((n_basis, 2)).tolist())

        f_prime = f.derivative(keep_degree=True)

        space_d = f_prime.space.spaces[0]
        assert space_d.degree == degree
        assert f_prime.control_points.shape[0] == space_d.num_basis
        assert int(np.count_nonzero(np.abs(np.asarray(space_d.knots) - 0.5) <= 1e-12)) == degree + 1

        # Off the jump, it is still the derivative.
        pts = np.array([0.07, 0.23, 0.4999, 0.5001, 0.71, 0.93])
        np.testing.assert_allclose(
            f_prime.evaluate(pts), f.evaluate_derivatives(pts, 1), atol=1e-11
        )

    def test_vector_valued(self) -> None:
        """Vector-valued B-spline with keep_degree."""
        knots = [0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0]
        ctrl = [[0.0, 0.0], [1.0, 2.0], [2.0, 1.0], [3.0, 3.0]]
        f = make_bspline_1d(knots, 2, ctrl)
        f_prime = f.derivative(keep_degree=True)
        assert f_prime.space.spaces[0].degree == 2
        pts = eval_pts()
        expected = f.evaluate_derivatives(pts, 1)
        actual = f_prime.evaluate(pts)
        np.testing.assert_allclose(actual, expected, atol=1e-10)

    def test_periodic(self) -> None:
        """Periodic B-spline with keep_degree (converts to open)."""
        f = _make_periodic(4, 3)
        f_prime = f.derivative(keep_degree=True)
        # Degree elevation doesn't support periodic, so result is open.
        assert f_prime.space.spaces[0].degree == 3
        assert not f_prime.space.spaces[0].periodic

        # Values must still match.
        a, b = float(f.space.spaces[0].domain[0]), float(f.space.spaces[0].domain[1])
        pts = eval_pts(a, b, 201)
        expected = f.evaluate_derivatives(pts, 1)
        actual = f_prime.evaluate(pts)
        np.testing.assert_allclose(actual, expected, atol=1e-9)

    def test_2d_direction0(self) -> None:
        """2D surface keep_degree in direction 0."""
        knots0 = create_uniform_open_knots(3, 2, domain=(0.0, 1.0))
        knots1 = create_uniform_open_knots(2, 3, domain=(0.0, 1.0))
        s0 = BsplineSpace1D(knots0, 2)
        s1 = BsplineSpace1D(knots1, 3)
        space = BsplineSpace([s0, s1])
        rng = np.random.default_rng(55)
        ctrl = rng.standard_normal((*space.num_basis, 2))
        f = Bspline(space, ctrl)
        _assert_keep_degree_matches_evaluate(f, direction=0, atol=1e-8)

    def test_2d_direction1(self) -> None:
        """2D surface keep_degree in direction 1."""
        knots0 = create_uniform_open_knots(3, 2, domain=(0.0, 1.0))
        knots1 = create_uniform_open_knots(2, 3, domain=(0.0, 1.0))
        s0 = BsplineSpace1D(knots0, 2)
        s1 = BsplineSpace1D(knots1, 3)
        space = BsplineSpace([s0, s1])
        rng = np.random.default_rng(55)
        ctrl = rng.standard_normal((*space.num_basis, 2))
        f = Bspline(space, ctrl)
        _assert_keep_degree_matches_evaluate(f, direction=1, atol=1e-8)

    def test_2d_other_directions_unchanged(self) -> None:
        """Degrees in non-differentiated directions remain unchanged."""
        knots0 = create_uniform_open_knots(3, 2, domain=(0.0, 1.0))
        knots1 = create_uniform_open_knots(2, 3, domain=(0.0, 1.0))
        s0 = BsplineSpace1D(knots0, 2)
        s1 = BsplineSpace1D(knots1, 3)
        space = BsplineSpace([s0, s1])
        rng = np.random.default_rng(55)
        ctrl = rng.standard_normal((*space.num_basis, 2))
        f = Bspline(space, ctrl)

        f_prime = f.derivative(direction=0, keep_degree=True)
        assert f_prime.space.spaces[0].degree == 2
        assert f_prime.space.spaces[1].degree == 3  # unchanged

    def test_2d_periodic_keeps_other_direction_periodic(self) -> None:
        """Differentiating direction 0 leaves direction 1 periodic."""
        knots0 = create_uniform_periodic_knots(4, 2, domain=(0.0, 1.0))
        knots1 = create_uniform_periodic_knots(5, 2, domain=(0.0, 1.0))
        s0 = BsplineSpace1D(knots0, 2, periodic=True)
        s1 = BsplineSpace1D(knots1, 2, periodic=True)
        space = BsplineSpace([s0, s1])
        rng = np.random.default_rng(7)
        ctrl = rng.standard_normal((*space.num_basis, 2))
        f = Bspline(space, ctrl)

        f_prime = _assert_keep_degree_matches_evaluate(f, direction=0, atol=1e-8)

        # Direction 1 is untouched: same knot vector, still periodic.
        assert f_prime.space.spaces[1].periodic
        np.testing.assert_array_equal(f_prime.space.spaces[1].knots, knots1)
        # Direction 0 is the one that degree elevation needs open.
        assert not f_prime.space.spaces[0].periodic
        assert f_prime.space.spaces[1].degree == 2

    def test_2d_periodic_keeps_other_direction_unclamped(self) -> None:
        """Differentiating a periodic direction 0 leaves an unclamped direction 1 alone."""
        knots0 = create_uniform_periodic_knots(4, 2, domain=(0.0, 1.0))
        knots1 = create_uniform_periodic_knots(5, 2, domain=(0.0, 1.0))
        s0 = BsplineSpace1D(knots0, 2, periodic=True)
        s1 = BsplineSpace1D(knots1, 2, periodic=False)
        space = BsplineSpace([s0, s1])
        rng = np.random.default_rng(11)
        ctrl = rng.standard_normal((*space.num_basis, 1))
        f = Bspline(space, ctrl)

        f_prime = _assert_keep_degree_matches_evaluate(f, direction=0, atol=1e-8)

        # Direction 1 is untouched: still unclamped, same knot vector.
        assert not f_prime.space.spaces[1].has_open_knots()
        assert not f_prime.space.spaces[1].periodic
        np.testing.assert_array_equal(f_prime.space.spaces[1].knots, knots1)


class TestKeepDegreeRational:
    """Derivative with keep_degree=True for rational (NURBS) B-splines.

    For rational B-splines of degree ``p``, the derivative has degree ``2p``,
    which is already higher than the original degree. In this case,
    ``keep_degree`` does not further elevate the result.
    """

    def test_rational_1d_same_as_without_keep_degree(self) -> None:
        """Rational derivative with keep_degree matches without it."""
        knots = [0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0]
        ctrl = [[1.0, 0.0, 1.0], [2.0, 4.0, 2.0], [1.5, 3.0, 1.0], [3.0, 1.5, 1.5]]
        f = make_bspline_1d(knots, 2, ctrl, is_rational=True)
        d_normal = f.derivative()
        d_keep = f.derivative(keep_degree=True)
        pts = eval_pts()
        np.testing.assert_allclose(d_keep.evaluate(pts), d_normal.evaluate(pts), atol=1e-14)

    def test_an_unclamped_rational_direction_is_refused_either_way(self) -> None:
        """An unclamped rational direction is refused for both values of ``keep_degree``.

        This is the one place where ``keep_degree=False`` does **not** stay available on
        an unclamped direction, and it is worth pinning because the reason is invisible
        at the call site: the quotient rule differentiates the numerator and the weight
        with ``derivative_keep_degree_nonrational``
        (``include/pantr/bspline/derivative_rational.hpp``) whatever ``keep_degree`` says, so a
        rational field re-elevates through A5.9 either way and inherits its precondition either
        way.

        Before the precondition landed this call did not return a wrong answer -- it
        raised a parametric-domain mismatch from further downstream, because the elevation
        had quietly widened one operand's domain.  So what moves here is the diagnosis,
        from an internal-looking symptom to the precondition that actually failed.
        """
        knots = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
        space = BsplineSpace([BsplineSpace1D(knots, 2)])
        rng = np.random.default_rng(19)
        ctrl = rng.random((space.num_total_basis, 2))
        ctrl[:, -1] += 1.0  # positive, distinct weights
        f = Bspline(space, ctrl, is_rational=True)
        assert f.is_rational

        for keep_degree in (False, True):
            with pytest.raises(ValueError, match="needs a clamped knot vector"):
                f.derivative(keep_degree=keep_degree)


# ---------------------------------------------------------------------------
# Periodic rational derivative (round-trip through open form)
# ---------------------------------------------------------------------------


def _make_periodic_rational(
    num_intervals: int, degree: int, weight_amplitude: float = 0.3
) -> Bspline:
    """Build a periodic NURBS whose homogeneous CPs sample a weighted unit circle.

    Args:
        num_intervals (int): Number of elements of the periodic knot vector.
        degree (int): B-spline degree.
        weight_amplitude (float): Modulation of the weight column, so the weights are
            non-constant and the quotient rule's product terms are non-trivial.
            Defaults to 0.3.

    Returns:
        Bspline: A periodic rational (NURBS) 1D B-spline of rank 2.
    """
    knots = create_uniform_periodic_knots(num_intervals, degree)
    space = BsplineSpace([BsplineSpace1D(knots, degree, periodic=True)])
    n = space.num_total_basis
    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    w = 1.0 + weight_amplitude * np.cos(t)
    xyw = np.column_stack([np.cos(t) * w, np.sin(t) * w, w])
    return Bspline(space, xyw, is_rational=True)


def _interior_probe_points(
    num_intervals: int, h: float, frac: float = 0.37
) -> npt.NDArray[np.float64]:
    """Get one point per element, offset from every breakpoint by at least ``h``.

    A central finite difference evaluated exactly *at* a spline knot is not a valid
    oracle: below the spline's continuity order, higher derivatives can jump there, so
    the O(h^2) truncation term is unbounded even though the code under test is correct.
    Placing points at a fixed interior fraction of each element keeps them at least
    ``frac`` (here 0.37) of an element width from the nearest knot, which for the
    ``num_intervals`` and ``h`` used in this file is comfortably more than ``h``.

    Args:
        num_intervals (int): Number of elements over the unit domain ``[0, 1]``.
        h (float): The finite-difference step that will be used at these points.
        frac (float): Fractional offset into each element. Defaults to 0.37.

    Returns:
        npt.NDArray[np.float64]: One probe point per element, shape ``(num_intervals,)``.
    """
    width = 1.0 / num_intervals
    assert frac * width > h and (1 - frac) * width > h
    return np.linspace(0.0, 1.0, num_intervals, endpoint=False) + frac * width


def _assert_derivative_matches_central_difference(
    f: Bspline, direction: int, pts: npt.NDArray[np.float64], *, keep_degree: bool, atol: float
) -> Bspline:
    """Assert ``f.derivative()`` matches a central finite difference of ``f.evaluate``.

    The finite difference is an oracle independent of the hodograph construction under
    test: it never builds a derivative B-spline, only evaluates ``f`` itself at ``pts
    +/- h``.

    Returns:
        Bspline: The derivative B-spline, for further checks by the caller.
    """
    h = 1e-6
    f_prime = f.derivative(direction=direction, keep_degree=keep_degree)
    analytic = f_prime.evaluate(pts)
    fd = (f.evaluate(pts + h) - f.evaluate(pts - h)) / (2 * h)
    np.testing.assert_allclose(analytic, fd, atol=atol, rtol=0)
    return f_prime


class TestRationalPeriodic1D:
    """Derivative of a periodic rational (NURBS) B-spline.

    Regression for a defect where differentiating a periodic rational raised
    ``ValueError: Inserting these knots would exceed the maximum multiplicity of 7.
    Maximum multiplicity found: 10.`` four frames down, for both values of
    ``keep_degree`` (the dispatcher routes both to the same rational path). The fix
    routes the differentiated direction through open form and closes the seam again
    afterwards; these tests exercise that round trip.

    The finite-difference tolerance is dominated by the oracle's own round-off floor
    (``eps / h`` with ``h = 1e-6``, about ``2.2e-10``), not by the derivative's error --
    that is deliberate: making ``h`` much smaller would trade truncation error for
    round-off noise in the *oracle*, which would make the bound meaningless as a check
    on the code under test.
    """

    @pytest.mark.parametrize("degree", [2, 3, 4])
    @pytest.mark.parametrize(
        "keep_degree", [False, True], ids=["keep_degree=False", "keep_degree=True"]
    )
    def test_matches_central_difference_and_stays_periodic(
        self, degree: int, keep_degree: bool
    ) -> None:
        """The rational round trip is correct and periodic for both ``keep_degree`` values."""
        num_intervals = 6
        f = _make_periodic_rational(num_intervals, degree)
        pts = _interior_probe_points(num_intervals, h=1e-6)

        f_prime = _assert_derivative_matches_central_difference(
            f, direction=0, pts=pts, keep_degree=keep_degree, atol=1e-8
        )

        assert f_prime.is_rational
        assert f_prime.space.spaces[0].periodic

    @pytest.mark.parametrize(
        ("degree", "num_intervals"),
        [(6, 64), (4, 256), (3, 128)],
        ids=["degree=6,64 elements", "degree=4,256 elements", "degree=3,128 elements"],
    )
    def test_a_finely_resolved_periodic_nurbs_is_not_called_aperiodic(
        self, degree: int, num_intervals: int
    ) -> None:
        """A spline with a differentiable seam must never be refused as "not periodic".

        Its periodicity is structural, not approximate, so this failure mode is
        definitionally a false refusal however large the round trip's round-off grows.
        The seam budget has to be as loose as the closure budget grading the same defect
        downstream: a tighter one refuses a spline the residual check that follows would
        accept, with ``Function values do not match at the domain endpoints``.

        The sizes matter and small ones do not exercise it: the endpoint deviation grows
        with both the degree and the element count, so a six-element curve stays far
        inside even a tight budget. The weight amplitude is large for the same reason,
        to make the quotient rule's product terms carry weight.
        """
        knots = create_uniform_periodic_knots(num_intervals, degree)
        space = BsplineSpace([BsplineSpace1D(knots, degree, periodic=True)])
        n = space.num_total_basis
        t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
        w = 1.0 + 0.9 * np.cos(t)
        f = Bspline(space, np.column_stack([np.cos(t) * w, np.sin(t) * w, w]), is_rational=True)

        f_prime = f.derivative()

        assert f_prime.is_rational
        assert f_prime.space.spaces[0].periodic

    @pytest.mark.parametrize(
        ("degree", "num_intervals"), [(1, 5), (2, 5), (3, 6)], ids=["p=1", "p=2", "p=3"]
    )
    def test_a_c0_seam_is_refused_as_discontinuous(self, degree: int, num_intervals: int) -> None:
        """A C^0 seam (multiplicity equal to the degree) has a discontinuous derivative.

        The derivative of such a curve jumps across the seam, so it has no periodic
        representation. The refusal must say that, not report the input as "not periodic".
        """
        knots = create_uniform_periodic_knots(num_intervals, degree, continuity=0)
        space = BsplineSpace([BsplineSpace1D(knots, degree, periodic=True)])
        n = space.num_total_basis
        t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
        w = 1.0 + 0.3 * np.cos(t)
        f = Bspline(space, np.column_stack([np.cos(t) * w, np.sin(t) * w, w]), is_rational=True)

        with pytest.raises(ValueError, match="discontinuous at the seam"):
            f.derivative()

    @pytest.mark.parametrize(("degree", "num_intervals"), [(2, 5), (3, 5)], ids=["p=2", "p=3"])
    def test_a_discontinuous_seam_is_refused_before_the_derivative(
        self, degree: int, num_intervals: int
    ) -> None:
        """A C^-1 seam (multiplicity ``degree + 1``) never reaches the derivative (issue #95).

        The periodic factory refuses ``continuity=-1`` at degree >= 1, and the space refuses the
        vector it used to return, every knot repeated ``degree + 1`` times with no ghost knot,
        which is the open one. The derivative's refusal of a seam that is not C^1 therefore meets
        only a C^0 seam, multiplicity equal to the degree.
        """
        with pytest.raises(ValueError, match="for a periodic knot vector of degree"):
            create_uniform_periodic_knots(num_intervals, degree, continuity=-1)
        knots = create_uniform_open_knots(num_intervals, degree, continuity=-1)
        with pytest.raises(ValueError, match=f"repeats its seam knot 0.0 {degree + 1} times"):
            BsplineSpace1D(knots, degree, periodic=True)

    def test_nonrational_periodic_control_is_unaffected(self) -> None:
        """Control: a non-rational periodic derivative was never on the fixed path.

        Pins that the round-trip added for the rational case did not change this
        (already-working) path.
        """
        num_intervals = 6
        degree = 3
        f = _make_periodic(num_intervals, degree)
        pts = _interior_probe_points(num_intervals, h=1e-6)

        f_prime = _assert_derivative_matches_central_difference(
            f, direction=0, pts=pts, keep_degree=False, atol=1e-8
        )

        assert f_prime.space.spaces[0].periodic

    def test_open_rational_control_is_unaffected(self) -> None:
        """Control: an open (non-periodic) rational derivative never took the round trip.

        Pins the ``if (!s.periodic())`` early exit of ``derivative_rational``
        (``include/pantr/bspline/derivative_rational.hpp``) -- the code path every pre-existing
        rational test in this file already covers -- stays untouched by the periodic round trip
        added for the fix.
        """
        num_intervals = 6
        degree = 3
        knots = create_uniform_open_knots(num_intervals, degree)
        space = BsplineSpace([BsplineSpace1D(knots, degree)])
        n = space.num_total_basis
        t = np.linspace(0.0, 2.0 * np.pi / 3.0, n)  # open arc, not a full period
        w = 1.0 + 0.3 * np.cos(t)
        xyw = np.column_stack([np.cos(t) * w, np.sin(t) * w, w])
        f = Bspline(space, xyw, is_rational=True)
        pts = _interior_probe_points(num_intervals, h=1e-6)

        f_prime = _assert_derivative_matches_central_difference(
            f, direction=0, pts=pts, keep_degree=False, atol=1e-8
        )

        assert f_prime.is_rational
        assert not f_prime.space.spaces[0].periodic


class TestRationalPeriodicND:
    """A rational surface with one periodic and one open direction.

    The 1D class above covers the round trip; this covers the part of it that is
    written in terms of ``direction`` and that a 1D case cannot exercise at all --
    flattening and unflattening about an axis that is not the first, and leaving the
    *other* direction's space and periodicity untouched. The defect this whole change
    fixes was found in exactly the gap one dimension below: before it, the only periodic
    multi-dimensional case in the suite was non-rational.
    """

    @staticmethod
    def _surface() -> Bspline:
        """Build a rational surface, open in direction 0 and periodic in direction 1.

        Returns:
            Bspline: A degree ``(2, 3)`` rational surface: a circle of ``u``-dependent
            radius, with a ``v``-dependent weight so the quotient rule's product terms
            are non-trivial.
        """
        degrees = (2, 3)
        space = BsplineSpace(
            [
                BsplineSpace1D(create_uniform_open_knots(4, degrees[0]), degrees[0]),
                BsplineSpace1D(
                    create_uniform_periodic_knots(6, degrees[1]), degrees[1], periodic=True
                ),
            ]
        )
        n_u, n_v = (sp.num_basis for sp in space.spaces)
        u = np.linspace(0.0, 1.0, n_u)[:, None]
        v = np.linspace(0.0, 2.0 * np.pi, n_v, endpoint=False)[None, :]
        w = (1.0 + 0.3 * np.cos(v)) * np.ones_like(u)
        radius = 1.0 + 0.5 * u
        xyw = np.stack([np.cos(v) * radius * w, np.sin(v) * radius * w, w], axis=-1)
        return Bspline(space, xyw, is_rational=True)

    @pytest.mark.parametrize("direction", [0, 1], ids=["open direction", "periodic direction"])
    @pytest.mark.parametrize(
        "keep_degree", [False, True], ids=["keep_degree=False", "keep_degree=True"]
    )
    def test_matches_central_difference_and_keeps_each_direction(
        self, direction: int, keep_degree: bool
    ) -> None:
        """Differentiating either direction is correct and disturbs neither space.

        ``direction=0`` is the control that matters most here: the periodic direction is
        not the one being differentiated, so the round trip must not run at all and must
        leave direction 1 periodic. ``direction=1`` is the case the round trip exists
        for. Both are checked against central finite differences of the surface itself,
        an oracle that never builds a derivative B-spline.
        """
        f = self._surface()
        rng = np.random.default_rng(99)
        coords = np.empty((40, 2), dtype=np.float64)
        for d, space_1d in enumerate(f.space.spaces):
            lo, hi = (float(x) for x in space_1d.domain)
            coords[:, d] = rng.uniform(lo + 0.05, hi - 0.05, coords.shape[0])

        f_prime = f.derivative(direction=direction, keep_degree=keep_degree)

        h = 1e-6
        plus = coords.copy()
        plus[:, direction] += h
        minus = coords.copy()
        minus[:, direction] -= h
        fd = (f.evaluate(plus) - f.evaluate(minus)) / (2.0 * h)
        # 1e-8 sits above the oracle's own round-off floor (eps / h), which is what
        # limits the comparison, not the derivative's error.
        np.testing.assert_allclose(f_prime.evaluate(coords), fd, atol=1e-8, rtol=0)

        assert f_prime.is_rational
        assert [sp.periodic for sp in f_prime.space.spaces] == [False, True]


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Edge cases and error handling."""

    def test_degree_0_raises(self) -> None:
        """Derivative of a degree-0 B-spline raises ValueError."""
        f = make_bspline_1d([0.0, 0.5, 1.0], 0, [1.0, 2.0])
        with pytest.raises(ValueError, match="degree-0"):
            f.derivative()

    def test_direction_out_of_range_raises(self) -> None:
        """Out-of-range direction raises ValueError."""
        f = _make_open(3, 2)
        with pytest.raises(ValueError, match="direction"):
            f.derivative(direction=1)
        with pytest.raises(ValueError, match="direction"):
            f.derivative(direction=-1)

    @pytest.mark.parametrize(
        ("knots", "degree", "derivative_knots"),
        [
            ([0, 0, 0, 0.5, 0.5, 0.5, 1, 1, 1], 2, [0, 0, 0.5, 0.5, 1, 1]),
            ([0, 0, 0, 0, 0.5, 0.5, 0.5, 0.5, 1, 1, 1, 1], 3, [0, 0, 0, 0.5, 0.5, 0.5, 1, 1, 1]),
            ([0, 0, 0, 0.5, 1, 1, 1, 1.5], 2, [0, 0, 0.5, 1, 1]),
        ],
        ids=["interior-p2", "interior-p3", "end-with-external-knot"],
    )
    def test_a_knot_of_multiplicity_degree_plus_1_loses_one_copy(
        self,
        knots: list[float],
        degree: int,
        derivative_knots: list[float],
    ) -> None:
        """Issue #60: the hodograph drops the copy a degree ``p - 1`` space cannot hold.

        Its function is identically zero and its control point the masked zero, so the
        values are those of ``evaluate_derivatives`` on the original, which shares no code
        with the hodograph. Float64 only, at the file's tolerance; the C++ suite holds both
        dtypes to a derived bound.
        """
        n_basis = len(knots) - degree - 1
        f = make_bspline_1d(knots, degree, [float((i * 7) % 5 - 2) for i in range(n_basis)])
        f_prime = _assert_derivative_matches_evaluate(f)
        np.testing.assert_array_equal(f_prime.space.spaces[0].knots, derivative_knots)
        assert f_prime.space.spaces[0].num_basis == n_basis - 2

    def test_a_c_minus_1_class_with_a_sub_tolerance_copy_loses_one_copy(self) -> None:
        """The extra copy is found by class, at the tolerance, not by exact equality.

        An unsnapped space holds the triple knot as ``0.5, 0.5, 0.5 + t/2`` (``t`` its
        tolerance): one class of ``p + 1``. Grouping by equality would drop nothing, and the
        degree-1 space of the hodograph would then refuse a class of 3. Oracle:
        ``evaluate_derivatives`` of the same spline with the class snapped, a route that shares
        no code with the hodograph, at the file's tolerance; the knot moves by ``t/2``, far
        below it.
        """
        knots = [0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0]
        ctrl = [1.0, -2.0, 3.0, 0.5, -1.0, 2.0]
        clean = make_bspline_1d(knots, 2, ctrl)
        t = float(clean.space.spaces[0].tolerance)
        dust_knots = np.array([*knots[:5], 0.5 + 0.5 * t, *knots[6:]])
        assert 0.0 < dust_knots[5] - dust_knots[4] <= t  # a distinct knot, inside the class
        dust = Bspline(
            BsplineSpace([BsplineSpace1D(dust_knots, 2, snap_knots=False)]),
            np.array(ctrl).reshape(-1, 1),
        )
        f_prime = dust.derivative()
        assert f_prime.space.spaces[0].num_basis == 4
        pts = eval_pts(0.0, 1.0, 201)
        np.testing.assert_allclose(
            f_prime.evaluate(pts), clean.evaluate_derivatives(pts, 1), rtol=0.0, atol=1e-9
        )

    def test_a_c_minus_1_knot_of_the_second_direction_loses_one_copy_there(self) -> None:
        """Issue #60: the copy is dropped along the direction differentiated, not the first.

        Direction 1 is quadratic with the interior knot 0.5 three times (``p + 1``) and direction
        0 a plain quadratic. Differentiated along direction 1, the knot loses one copy and its
        identically zero function, so along that axis alone the net loses that row beside the one
        every derivative loses (6 rows become 4), and the values
        are those of ``evaluate_derivatives`` with orders ``[0, 1]``, which shares no code with
        the hodograph, at the file's tolerance.
        """
        s0 = BsplineSpace1D(np.array([0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0]), 2)
        s1 = BsplineSpace1D(np.array([0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0]), 2)
        ctrl = (np.arange(24.0) * 7 % 5 - 2).reshape(4, 6, 1)
        f = Bspline(BsplineSpace([s0, s1]), ctrl)
        f_prime = _assert_derivative_matches_evaluate(f, direction=1)
        np.testing.assert_array_equal(f_prime.space.spaces[0].knots, s0.knots)
        np.testing.assert_array_equal(f_prime.space.spaces[1].knots, [0.0, 0.0, 0.5, 0.5, 1.0, 1.0])
        assert f_prime.control_points.shape == (4, 4, 1)

    @pytest.mark.parametrize("degree", [1, 2, 3])
    def test_a_c_minus_1_knot_cannot_be_reelevated(self, degree: int) -> None:
        """``keep_degree=True`` on a discontinuous spline is refused, naming the knot.

        A knot of multiplicity ``degree + 1`` makes the hodograph repeat it more than the
        hodograph's own degree allows, so the degree elevation (A5.9) cannot walk it; the
        previous kernel wrote outside its arrays there, and crashed the process at degree 1.
        The plain derivative of the same spline is fine (the masked control point is zero).
        """
        knots = [0.0] * (degree + 1) + [0.5] * (degree + 1) + [1.0] * (degree + 1)
        n_basis = len(knots) - degree - 1
        f = make_bspline_1d(knots, degree, [float(i + 1) for i in range(n_basis)])

        assert f.derivative().degree == (degree - 1,)
        with pytest.raises(ValueError, match="cannot walk a knot vector that repeats the knot 0.5"):
            f.derivative(keep_degree=True)

    def test_float32_dtype(self) -> None:
        """Float32 B-spline produces float32 derivative."""
        knots = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
        ctrl = [1.0, 2.0, 3.0]
        f = make_bspline_1d(knots, 2, ctrl, dtype=np.float32)
        f_prime = f.derivative()
        assert f_prime.dtype == np.float32

    def test_degree_1_produces_degree_0(self) -> None:
        """Derivative of degree 1 produces degree 0."""
        f = _make_open(3, 1)
        f_prime = f.derivative()
        assert f_prime.space.spaces[0].degree == 0

    def test_knot_structure_preserved(self) -> None:
        """Interior knot multiplicities are preserved in derivative."""
        # Degree 3 with an interior knot of multiplicity 2 (C^1).
        knots = [0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0]
        ctrl = [1.0, 2.0, 0.5, 3.0, 1.0, 2.5]
        f = make_bspline_1d(knots, 3, ctrl)
        f_prime = f.derivative()

        # Derivative has degree 2, same interior knot at 0.5 with mult 2.
        space_d = f_prime.space.spaces[0]
        assert space_d.degree == 2
        unique, mults = space_d.get_unique_knots_and_multiplicity(in_domain=True)
        # Interior knots (exclude boundaries).
        interior_mask = (unique > 0.0 + 1e-10) & (unique < 1.0 - 1e-10)
        assert np.sum(interior_mask) == 1
        assert mults[interior_mask][0] == 2


# ---------------------------------------------------------------------------
# Rational derivative over every boundary type of the differentiated direction
# ---------------------------------------------------------------------------

_BOUNDARY_KINDS = ("open", "clamp_left", "clamp_right", "unclamped", "periodic")


def _boundary_space(kind: str, degree: int, n_int: int, rng: np.random.Generator) -> BsplineSpace1D:
    """Build a space on ``[0, 1]`` with random interior breakpoints and the given boundary type.

    ``clamp_left`` / ``clamp_right`` repeat the domain end ``degree + 1`` times on that side only;
    ``unclamped`` puts random ghost knots on both sides; ``periodic`` continues the interior spacing
    across the seam with period 1 (a ``C^(degree - 1)`` seam).
    """
    br = np.concatenate([[0.0], np.sort(rng.uniform(0.05, 0.95, n_int - 1)), [1.0]])
    if kind == "periodic":
        d = np.diff(br)
        left = [-float(d[::-1][: i + 1].sum()) for i in range(degree)][::-1]
        right = [1.0 + float(d[: i + 1].sum()) for i in range(degree)]
        return BsplineSpace1D(np.concatenate([left, br, right]), degree, periodic=True)
    ghost_left = kind in ("clamp_right", "unclamped")
    ghost_right = kind in ("clamp_left", "unclamped")
    lg = np.sort(-rng.uniform(0.05, 0.5, degree)) if ghost_left else np.zeros(degree)
    rg = np.sort(1.0 + rng.uniform(0.05, 0.5, degree)) if ghost_right else np.ones(degree)
    return BsplineSpace1D(np.concatenate([lg, br, rg]), degree)


class TestRationalBoundaryTypes:
    """The rational derivative on every boundary type of the differentiated direction.

    The quotient rule is formed from ``A'``, ``w'`` (both re-elevated, hence clamped in the
    direction), ``A``, ``w`` and ``w^2``; the numerator and ``w^2`` must be expressed over one
    boundary structure before they are joined. A degree-1 unclamped direction is the case where
    the re-elevation accepts an unclamped original, so ``w^2`` stayed unclamped while the numerator
    was open, and the joined control points meant nothing.

    Oracle: ``evaluate_derivatives`` of the original (a different route: the rational basis
    derivative pointwise). Tolerance: the ``1e-8`` the suite already asserts for this quantity
    (``test_rational_matches_evaluate_derivatives``); the defect was off by O(1).

    Refused, as documented in ``Bspline.derivative``: a non-open, non-periodic direction of degree
    at least 2 (the re-elevation needs a clamped knot vector), and a periodic direction of degree 1
    (its seam is ``C^0``).
    """

    @staticmethod
    def _refused(kind: str, degree: int) -> bool:
        if kind == "periodic":
            return degree == 1
        return kind != "open" and degree >= 2

    @pytest.mark.parametrize("other", [None, *_BOUNDARY_KINDS])
    @pytest.mark.parametrize("degree", [1, 2, 3])
    @pytest.mark.parametrize("kind", _BOUNDARY_KINDS)
    def test_matches_evaluate_derivatives_or_is_refused(
        self, kind: str, degree: int, other: str | None
    ) -> None:
        """Every case either matches ``evaluate_derivatives`` or is a documented refusal."""
        other_index = 0 if other is None else 1 + _BOUNDARY_KINDS.index(other)
        rng = np.random.default_rng((_BOUNDARY_KINDS.index(kind), degree, other_index))
        for rep in range(4):
            spaces = [_boundary_space(kind, degree, int(rng.integers(degree + 1, 6)), rng)]
            if other is not None:
                spaces.append(_boundary_space(other, 2, int(rng.integers(3, 5)), rng))
            # With a second direction, every other repetition differentiates direction 1.
            direction = rep % 2 if other is not None else 0
            if direction == 1:
                spaces.reverse()
            space = BsplineSpace(spaces)
            nb = tuple(int(n) for n in space.num_basis)
            ctrl = rng.standard_normal((*nb, 3))
            ctrl[..., -1] = rng.uniform(0.5, 2.0, nb)
            f = Bspline(space, ctrl, is_rational=True)
            pts = rng.uniform(0.0, 1.0, (64, f.dim))
            orders = [0] * f.dim
            orders[direction] = 1
            expected = f.evaluate_derivatives(pts, orders)
            for keep_degree in (False, True):
                if self._refused(kind, degree):
                    with pytest.raises(ValueError):
                        f.derivative(direction, keep_degree=keep_degree)
                    continue
                f_prime = f.derivative(direction, keep_degree=keep_degree)
                assert f_prime.is_rational
                result = f_prime.space.spaces[direction]
                if kind == "periodic":
                    assert result.periodic
                else:
                    assert result.has_open_knots() and not result.periodic
                np.testing.assert_allclose(f_prime.evaluate(pts), expected, rtol=0, atol=1e-8)

    def test_degree_1_unclamped_by_hand(self) -> None:
        """A three-point degree-1 rational curve, unclamped, differentiated by hand.

        On ``[0, 0.5]`` the curve is ``A / w`` with ``A = 1 + 2t``, ``w = 1 + 4t``, so
        ``f'(t) = (2 w - 4 A) / w^2`` and ``f'(0.25) = (4 - 6) / 4 = -0.5``.
        """
        f = make_bspline_1d(
            [-0.25, 0.0, 0.5, 1.0, 1.25], 1, [[1.0, 1.0], [2.0, 3.0], [0.5, 1.0]], is_rational=True
        )
        for keep_degree in (False, True):
            got = f.derivative(keep_degree=keep_degree).evaluate(np.array([[0.25]]))
            np.testing.assert_allclose(got, [[-0.5]], rtol=0, atol=1e-14)


class TestRefineToCommonSpaceArguments:
    """The private binding ``refine_to_common_space_1d`` refuses what it cannot index.

    No public route reaches it unchecked (``Bspline.derivative`` checks the direction first). For a
    direct caller, a direction outside the dimension, or operands of different dimension, would
    index past the end of a space's per-direction vector, so the library refuses both.
    """

    @staticmethod
    def _spline(dim: int, dtype: type) -> Bspline:
        """A degree-1 B-spline of one interval per direction, of the given dimension and dtype."""
        space = create_uniform_space(1, [1] * dim, dtype=dtype)
        return Bspline(space, np.ones((*space.num_basis, 1), dtype=dtype))

    @staticmethod
    def _binding(dtype: type) -> Callable[[Any, Any, int], tuple[Any, Any]]:
        """The binding for ``dtype``."""
        if dtype == np.float32:
            return ext.bspline.refine_to_common_space_1d_f32
        return ext.bspline.refine_to_common_space_1d

    @pytest.mark.parametrize("dtype", [np.float64, np.float32])
    @pytest.mark.parametrize("dim", [1, 2, 3])
    @pytest.mark.parametrize(
        "direction_of",
        [lambda d: d, lambda d: d + 3, lambda d: 2**40, lambda d: 2**62 + 1],
        ids=["dim", "dim+3", "2**40", "2**62+1"],
    )
    def test_a_direction_outside_the_dimension_is_refused(
        self, dim: int, dtype: type, direction_of: Callable[[int], int]
    ) -> None:
        """Each direction at or past ``dim`` raises, in-process, with the library's message.

        ``2**62 + 1`` still fits the binding's unsigned argument, so it reaches the check rather
        than nanobind's conversion.
        """
        s = self._spline(dim, dtype)
        direction = direction_of(dim)
        message = rf"direction must be in \[0, {dim}\), got {direction}\."
        with pytest.raises(ValueError, match=message):
            self._binding(dtype)(s._h, s._h, direction)

    @pytest.mark.parametrize("dtype", [np.float64, np.float32])
    @pytest.mark.parametrize(
        ("dim_a", "dim_b", "direction"), [(2, 1, 1), (2, 1, 0), (1, 3, 0), (1, 2, 5)]
    )
    def test_operands_of_different_dimension_are_refused(
        self, dim_a: int, dim_b: int, direction: int, dtype: type
    ) -> None:
        """Different dimensions raise, whether or not the direction is inside either.

        The dimensions are checked first, so a direction outside both still gives this message.
        """
        a, b = self._spline(dim_a, dtype), self._spline(dim_b, dtype)
        with pytest.raises(ValueError, match=rf"same dimension\. Got {dim_a} and {dim_b}\."):
            self._binding(dtype)(a._h, b._h, direction)

    @pytest.mark.parametrize("dtype", [np.float64, np.float32])
    @pytest.mark.parametrize("dim", [1, 2, 3])
    def test_a_valid_direction_still_refines(self, dim: int, dtype: type) -> None:
        """The last direction of each dimension is accepted, and the result keeps the operands."""
        s = self._spline(dim, dtype)
        ra, rb = self._binding(dtype)(s._h, s._h, dim - 1)
        assert ra.same_rep(s._h)
        assert rb.same_rep(s._h)
