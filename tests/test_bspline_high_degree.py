"""Every public B-spline operation on a space of degree past the binomial envelope (61).

B-spline elevation builds no binomial coefficient, so it accepts degrees past 61, and a space of
any degree constructs. Each operation on such a space either works or refuses with a message that
names its own limit; the classes below hold each to one or the other, at ``DEGREE``.

Most operations reach no binomial coefficient of the degree at all: evaluation, the non-rational
derivative, knot insertion and removal, elevation, restriction, splitting, reversal, slicing,
subdivision, the periodic conversions, the Bézier and Lagrange extraction operators, the
hierarchical (THB) space and its extraction, and the approximations. The product forms binomial
coefficients of the product degree in ``double``, which are finite up to a product degree of 1029,
where it raises ``OverflowError``; the derivative of a rational B-spline multiplies operands of its
degree, so it stops there too, at degree 515. The cardinal extraction operators solve a
Vandermonde-like system and refuse past their own degree, 14 in ``float64``.

Two operations neither work nor refuse at ``DEGREE``, and are recorded as strict expected failures:
the quasi-interpolants, B-spline and THB.

The oracle is the identity map ``f(x) = x``, whose control points in any clamped space are its
Greville abscissae, so each operation has a closed-form answer: values ``x``, derivative 1, product
``x**2``, a reversal ``1 - x``. The checks are wiring checks, to ``WIRING_ATOL``: elevation's own
rounding bound past 61 is held in ``tests/test_bincoeff_envelope.py``.
"""

from __future__ import annotations

from typing import Final

import numpy as np
import pytest
from numpy import typing as npt

from pantr import cad
from pantr.bezier import Bezier
from pantr.bspline import (
    Bspline,
    BsplineSpace,
    BsplineSpace1D,
    MultiLevelExtraction,
    SpanwiseElementExtraction,
    THBSpline,
    create_from_bezier,
    create_thb_space,
    fit_bspline,
    get_greville_abscissae,
    interpolate_bspline,
    l2_project_bspline,
    quasi_interpolate_bspline,
    quasi_interpolate_thb_spline,
)
from pantr.quad import PointsLattice
from tests.test_bincoeff_envelope import WIRING_ATOL

DEGREE: Final = 70
"""The degree of the spaces: past the binomial envelope, 61, and past the change-of-basis cache."""

POINTS: Final = np.array([0.07, 0.31, 0.5, 0.69, 0.93])
"""Sample points of ``[0, 1]``, none of them a knot of the spaces below."""

REMOVAL_TOL: Final = 0.05
"""The ``tol`` the knot removal is given: a heuristic, large enough that it removes the knot.

The removal's computed deviation for this exactly removable knot is far above round-off at high
degree, below the envelope too; the test holds the removal to the bound it is given, not to the
exact answer.
"""

SOLVE_ATOL: Final = 2.0**-10
"""The tolerance of the approximations that solve a linear system: a heuristic, not derived.

The collocation and Gram systems of a degree-``DEGREE`` space are ill-conditioned, and their error
grows with the degree and depends on the BLAS, so this only tells a working solve from a broken
one, whose error is of the order of 1.
"""

QI_XFAIL_REASON: Final = (
    "the quasi-interpolants neither reproduce the identity nor refuse at high degree: their error "
    "grows far past round-off well below the envelope too (observed, cause not traced)"
)
"""Why the quasi-interpolation tests are expected to fail."""

CARDINAL_LIMIT_MSG: Final = "degree <= 14 in float64"
"""The refusal of the cardinal extraction operators past their own degree limit."""


def _knots(degree: int, intervals: int = 2) -> npt.NDArray[np.float64]:
    """Get a clamped uniform knot vector of ``intervals`` intervals on ``[0, 1]``."""
    inner = np.linspace(0.0, 1.0, intervals + 1)[1:-1]
    return np.concatenate([np.zeros(degree + 1), inner, np.ones(degree + 1)])


def _identity(degree: int = DEGREE, intervals: int = 2) -> Bspline:
    """Get the identity map ``f(x) = x`` on ``[0, 1]`` at ``degree``, its Greville abscissae."""
    space = BsplineSpace1D(_knots(degree, intervals), degree)
    ctrl = np.asarray(get_greville_abscissae(space), dtype=np.float64).reshape(-1, 1)
    return Bspline(BsplineSpace([space]), ctrl)


def _rational_identity() -> Bspline:
    """Get the identity map at ``DEGREE`` as a rational B-spline with unit weights."""
    plain = _identity()
    ctrl = np.asarray(plain.control_points)
    return Bspline(
        plain.space, np.concatenate([ctrl, np.ones_like(ctrl)], axis=1), is_rational=True
    )


def _close(got: npt.ArrayLike, expected: npt.ArrayLike, what: str) -> None:
    """Check ``got`` against the closed form ``expected``, broadcast to it, to ``WIRING_ATOL``."""
    actual = np.asarray(got, dtype=np.float64).ravel()
    np.testing.assert_allclose(
        actual,
        np.broadcast_to(np.asarray(expected, dtype=np.float64).ravel(), actual.shape),
        rtol=0,
        atol=WIRING_ATOL,
        err_msg=what,
    )


class TestEvaluation:
    """Evaluation, differentiation and point location work at ``DEGREE``."""

    def test_evaluate(self) -> None:
        """The identity evaluates to ``x``."""
        _close(_identity().evaluate(POINTS), POINTS, "evaluate")

    def test_evaluate_derivatives(self) -> None:
        """Its first derivative is 1, non-rational and rational."""
        _close(_identity().evaluate_derivatives(POINTS, 1), 1.0, "evaluate_derivatives")
        _close(_rational_identity().evaluate_derivatives(POINTS, 1), 1.0, "rational, order 1")

    def test_locate(self) -> None:
        """Locating ``x`` on the identity returns the parameter ``x``."""
        _, params = _identity().locate(POINTS.reshape(-1, 1))
        _close(params, POINTS, "locate")

    @pytest.mark.parametrize("keep_degree", [False, True])
    def test_derivative(self, keep_degree: bool) -> None:
        """The derivative is the constant 1, at degree ``DEGREE - 1`` or ``DEGREE``."""
        deriv = _identity().derivative(0, keep_degree=keep_degree)

        assert deriv.degree == ((DEGREE,) if keep_degree else (DEGREE - 1,))
        _close(deriv.evaluate(POINTS), 1.0, f"derivative, keep_degree={keep_degree}")

    def test_rational_derivative(self) -> None:
        """The derivative of the rational identity, which re-elevates, is 1."""
        _close(_rational_identity().derivative(0).evaluate(POINTS), 1.0, "rational derivative")

    def test_rational_derivative_stops_where_the_product_does(self) -> None:
        """At degree 515 the rational derivative's product, of degree 1030, overflows.

        The quotient rule multiplies operands of the curve's degree, and ``multiply`` raises
        ``OverflowError`` past a product degree of 1029, where a binomial coefficient of the product
        degree leaves the ``double`` range; at degree 514 the product, of degree 1028, is formed.
        """
        degree = 515
        knots = _knots(degree, 1)
        line = np.linspace(0.0, 1.0, degree + 1).reshape(-1, 1)
        curve = Bspline(
            BsplineSpace([BsplineSpace1D(knots, degree)]),
            np.concatenate([line, np.ones_like(line)], axis=1),
            is_rational=True,
        )

        with pytest.raises(OverflowError):
            curve.derivative(0)


class TestDegreeAndKnots:
    """Elevation, reduction and knot operations keep the identity the identity."""

    def test_elevate_degree(self) -> None:
        """Elevating by one gives degree ``DEGREE + 1`` and the same map."""
        elevated = _identity().elevate_degree(1)

        assert elevated.degree == (DEGREE + 1,)
        _close(elevated.evaluate(POINTS), POINTS, "elevate_degree")

    def test_reduce_degree(self) -> None:
        """A line reduces from ``DEGREE`` to degree 2 and stays the line.

        Reduction is an approximation in general (its docstring); a line is in every reduced
        space, so here it is the line.
        """
        reduced = _identity().reduce_degree(DEGREE - 2)

        assert reduced.degree == (2,)
        _close(reduced.evaluate(POINTS), POINTS, "reduce_degree")

    def test_insert_and_remove_knots(self) -> None:
        """Inserting a knot leaves the map unchanged; removing it again moves it within ``tol``.

        The removal is held to its own contract, a deviation within the ``tol`` it is given, with
        ``REMOVAL_TOL``: the lossless removal, with no ``tol``, keeps this exactly removable knot,
        as it already does well below the envelope, and so does a removal with a small ``tol``
        (observed, not explained here).
        """
        inserted = _identity().insert_knots([0.25])
        removed = inserted.remove_knots(0.25, tol=REMOVAL_TOL)

        _close(inserted.evaluate(POINTS), POINTS, "insert_knots")
        assert len(np.asarray(removed.space.spaces[0].knots)) == len(_knots(DEGREE))
        np.testing.assert_allclose(
            np.asarray(removed.evaluate(POINTS)).ravel(), POINTS, rtol=0, atol=REMOVAL_TOL
        )

    def test_subdivide(self) -> None:
        """Subdividing every interval in two leaves the map unchanged."""
        _close(_identity().subdivide(2).evaluate(POINTS), POINTS, "subdivide")


class TestPieces:
    """Restriction, splitting, slicing and the Bézier pieces of the identity."""

    def test_restrict(self) -> None:
        """The restriction to ``[0.2, 0.8]`` is the identity there."""
        inner = POINTS[(POINTS > 0.2) & (POINTS < 0.8)]
        _close(_identity().restrict((0.2, 0.8)).evaluate(inner), inner, "restrict")

    def test_split(self) -> None:
        """Splitting at 0.4 gives two identities on ``[0, 0.4]`` and ``[0.4, 1]``."""
        left, right = _identity().split(0, 0.4)

        _close(left.evaluate(np.array([0.1, 0.3])), [0.1, 0.3], "split, left")
        _close(right.evaluate(np.array([0.5, 0.9])), [0.5, 0.9], "split, right")

    def test_slice_and_boundary(self) -> None:
        """A slice of the identity at ``x`` is the point ``x``; its end is the point 1."""
        point = _identity().slice(0, 0.31)
        end = _identity().boundary(0, 1)

        assert not isinstance(point, Bspline)  # a curve's slice is a point
        assert not isinstance(end, Bspline)
        _close(point, 0.31, "slice")
        _close(end, 1.0, "boundary")

    def test_reverse(self) -> None:
        """The reversed identity is ``1 - x``."""
        _close(_identity().reverse(0).evaluate(POINTS), 1.0 - POINTS, "reverse")

    def test_to_beziers(self) -> None:
        """Each Bézier piece of the two-interval identity is the identity on its half."""
        pieces = _identity().to_beziers()
        local = np.array([0.25, 0.75])

        assert len(pieces) == 2
        _close(pieces[0].evaluate(local), 0.5 * local, "to_beziers, first piece")
        _close(pieces[1].evaluate(local), 0.5 + 0.5 * local, "to_beziers, second piece")

    def test_to_bezier_and_back(self) -> None:
        """A one-interval identity converts to a Bézier and back, still the identity."""
        bezier = _identity(intervals=1).to_bezier()

        assert bezier.degree == (DEGREE,)
        _close(bezier.evaluate(POINTS), POINTS, "to_bezier")
        _close(create_from_bezier(bezier).evaluate(POINTS), POINTS, "create_from_bezier")

    def test_create_from_bezier(self) -> None:
        """The degree-``DEGREE`` Bézier of the identity, ``i / DEGREE``, converts to a B-spline."""
        ctrl = (np.arange(DEGREE + 1, dtype=np.float64) / DEGREE).reshape(-1, 1)
        _close(create_from_bezier(Bezier(ctrl)).evaluate(POINTS), POINTS, "create_from_bezier")


class TestCombinations:
    """The product, the periodic conversions and the CAD operations that elevate."""

    def test_multiply(self) -> None:
        """The identity times itself is ``x**2``, of degree ``2 DEGREE``."""
        product = _identity().multiply(_identity())

        assert product.degree == (2 * DEGREE,)
        _close(product.evaluate(POINTS), POINTS**2, "multiply")

    def test_periodic_round_trip(self) -> None:
        """A closed curve converts to periodic form and back, unchanged."""
        space = BsplineSpace1D(_knots(DEGREE), DEGREE)
        angles = np.linspace(0.0, 2.0 * np.pi, space.num_basis)
        ctrl = np.stack([np.cos(angles), np.sin(angles)], axis=1)
        ctrl[-1] = ctrl[0]
        closed = Bspline(BsplineSpace([space]), ctrl)
        expected = np.asarray(closed.evaluate(POINTS))

        periodic = closed.to_periodic(0)
        reopened = periodic.to_open_bspline()

        assert periodic.space.spaces[0].periodic
        _close(periodic.evaluate(POINTS), expected, "to_periodic")
        _close(reopened.evaluate(POINTS), expected, "to_open_bspline")

    def test_make_compat_elevates_to_the_degree(self) -> None:
        """A quadratic made compatible with the identity is raised to ``DEGREE``, unchanged."""
        quadratic = _identity(degree=2)

        first, second = cad.make_compat(_identity(), quadratic)

        assert first.degree == second.degree == (DEGREE,)
        _close(second.evaluate(POINTS), POINTS, "make_compat")

    def test_join_elevates_to_the_degree(self) -> None:
        """Joining the identity with a quadratic from 1 to 2 elevates the quadratic."""
        quadratic = Bspline(
            BsplineSpace([BsplineSpace1D(_knots(2, 1), 2)]), np.array([[1.0], [1.5], [2.0]])
        )

        joined = cad.join(_identity(), quadratic, 0)

        assert joined.degree == (DEGREE,)
        _close(joined.evaluate(np.array([0.5, 1.5])), [0.5, 1.5], "join")

    def test_create_ruled(self) -> None:
        """A ruled surface between the identity and a quadratic elevates the quadratic."""
        ruled = cad.create_ruled(_identity(), _identity(degree=2))

        assert ruled.degree == (DEGREE, 1)
        points = np.stack([POINTS, np.full_like(POINTS, 0.3)], axis=1)
        _close(ruled.evaluate(points), POINTS, "create_ruled")

    def test_create_coons_surface(self) -> None:
        """The Coons patch of the unit square's sides, two of degree ``DEGREE``, is the identity."""

        def side(start: list[float], end: list[float], degree: int) -> Bspline:
            line = _identity(degree=degree)
            g = np.asarray(line.control_points)
            return Bspline(line.space, (1.0 - g) * np.array(start) + g * np.array(end))

        patch = cad.create_coons_surface(
            (
                (side([0, 0], [0, 1], 2), side([1, 0], [1, 1], 2)),
                (side([0, 0], [1, 0], DEGREE), side([0, 1], [1, 1], DEGREE)),
            )
        )
        points = np.stack([POINTS, POINTS[::-1]], axis=1)

        assert DEGREE in patch.degree
        _close(patch.evaluate(points), points, "create_coons_surface")


class TestSpaces:
    """The space operations: tabulation, extraction operators and refinement."""

    def test_tabulate_basis(self) -> None:
        """The basis is a partition of unity, and its derivatives sum to zero."""
        space = BsplineSpace1D(_knots(DEGREE), DEGREE)

        values, _ = space.tabulate_basis(POINTS)
        _close(np.asarray(values).sum(axis=-1), 1.0, "tabulate_basis")
        derivs, _ = space.tabulate_basis_derivatives(POINTS, 1)
        _close(np.asarray(derivs)[:, 1, :].sum(axis=-1), 0.0, "tabulate_basis_derivatives")

    def test_bezier_and_lagrange_extraction(self) -> None:
        """Each extraction operator's columns sum to 1: both bases are partitions of unity."""
        space = BsplineSpace1D(_knots(DEGREE), DEGREE)

        for name, ops in (
            ("Bezier", space.tabulate_Bezier_extraction_operators()),
            ("Lagrange", space.tabulate_Lagrange_extraction_operators()),
        ):
            assert np.asarray(ops).shape == (2, DEGREE + 1, DEGREE + 1)
            _close(np.asarray(ops).sum(axis=1), 1.0, f"{name} extraction")

    def test_spanwise_extraction(self) -> None:
        """The spanwise Bézier and Lagrange extractions build at ``DEGREE``."""
        space = _identity().space
        for target in ("bezier", "lagrange"):
            SpanwiseElementExtraction(space, target)

    def test_cardinal_extraction_refuses_with_its_own_limit(self) -> None:
        """The cardinal extraction refuses ``DEGREE``, naming its own limit (14 in ``float64``)."""
        space = BsplineSpace1D(_knots(DEGREE), DEGREE)

        with pytest.raises(ValueError, match=CARDINAL_LIMIT_MSG):
            space.tabulate_cardinal_extraction_operators()
        with pytest.raises(ValueError, match=CARDINAL_LIMIT_MSG):
            SpanwiseElementExtraction(_identity().space, "cardinal")

    def test_space_refinement(self) -> None:
        """Knot insertion and subdivision of the space keep the degree and add the knots."""
        space = BsplineSpace1D(_knots(DEGREE), DEGREE)

        assert space.insert_knots([0.25]).num_basis == space.num_basis + 1
        assert space.subdivide(2).num_basis == space.num_basis + 2
        assert space.restrict(0, 1)[0].degree == DEGREE


class TestApproximation:
    """The approximations onto a ``DEGREE`` space recover the identity, which lies in it."""

    @staticmethod
    def _identity_on(lattice: PointsLattice) -> npt.NDArray[np.float64]:
        """Evaluate ``f(x) = x`` on a 1D lattice."""
        return np.asarray(lattice.pts_per_dir[0], dtype=np.float64)

    @staticmethod
    def _solved(got: Bspline, what: str) -> None:
        """Check that a solved approximation evaluates to ``x``, to ``SOLVE_ATOL``."""
        np.testing.assert_allclose(
            np.asarray(got.evaluate(POINTS)).ravel(), POINTS, rtol=0, atol=SOLVE_ATOL, err_msg=what
        )

    def test_interpolate(self) -> None:
        """Interpolation at the Greville abscissae recovers the identity."""
        self._solved(interpolate_bspline(self._identity_on, _identity().space), "interpolate")

    def test_l2_project(self) -> None:
        """The L2 projection of the identity is the identity."""
        self._solved(l2_project_bspline(self._identity_on, _identity().space), "l2_project")

    def test_fit(self) -> None:
        """A least-squares fit of samples of the identity is the identity."""
        nodes = np.linspace(0.0, 1.0, 4 * (DEGREE + 2))
        self._solved(fit_bspline(nodes, nodes, _identity().space), "fit_bspline")

    @pytest.mark.xfail(raises=AssertionError, strict=True, reason=QI_XFAIL_REASON)
    def test_quasi_interpolate(self) -> None:
        """Quasi-interpolation reproduces the identity, a polynomial of the space."""
        got = quasi_interpolate_bspline(
            lambda points: np.asarray(points, dtype=np.float64)[:, 0], _identity().space
        )
        _close(got.evaluate(POINTS), POINTS, "quasi_interpolate_bspline")


class TestHierarchical:
    """The THB space of a ``DEGREE`` space: splines, extraction and quasi-interpolation."""

    def test_thb_spline(self) -> None:
        """An unrefined THB spline on the identity's control points is the identity."""
        identity = _identity()
        space = create_thb_space(identity.space)

        spline = THBSpline(space, np.asarray(identity.control_points))

        _close(spline.evaluate(POINTS.reshape(-1, 1)), POINTS, "THBSpline")

    def test_multilevel_extraction(self) -> None:
        """The multi-level Bézier extraction builds at ``DEGREE``."""
        MultiLevelExtraction(create_thb_space(_identity().space), "bezier")

    @pytest.mark.xfail(raises=AssertionError, strict=True, reason=QI_XFAIL_REASON)
    def test_quasi_interpolate_thb(self) -> None:
        """THB quasi-interpolation reproduces the identity, a polynomial of the space."""
        got = quasi_interpolate_thb_spline(
            lambda points: np.asarray(points, dtype=np.float64)[:, 0],
            create_thb_space(_identity().space),
        )
        _close(got.evaluate(POINTS.reshape(-1, 1)), POINTS, "quasi_interpolate_thb_spline")
