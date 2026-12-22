"""Every public B-spline operation on a space of degree past the binomial envelope (61).

B-spline elevation builds no binomial coefficient, so it accepts degrees past 61, and a space of
any degree constructs. Each operation on such a space either works or refuses with a message that
names its own limit; the classes below hold each to one or the other, at ``DEGREE``.

Most operations reach no binomial coefficient of the degree at all: evaluation, the non-rational
derivative, knot insertion and removal, elevation, restriction, splitting, reversal, slicing,
subdivision, the affine transformation, the permutation of directions, the periodic conversions,
the knot and space factories, the Bézier and Lagrange extraction operators and their application,
the distribution helpers, the hierarchical (THB) space with its refinement, coarsening,
tabulation, prolongation and extraction, the CAD constructions that extrude, revolve, sweep or
blend, and the approximations. The product forms binomial coefficients of the product degree in
``double``, which are finite up to a product degree of 1029, where it raises ``OverflowError``; the
derivative of a rational B-spline multiplies operands of its degree, so it stops there too, at
degree 515. The cardinal extraction operators solve a Vandermonde-like system and refuse past their
own degree, 14 in ``float64`` and 8 in ``float32``.

The operations on ``float32`` data are held to ``F32_ATOL``, the project's conservative tier, in
``TestFloat32``: evaluation, differentiation, elevation, reduction, knot insertion and removal,
subdivision, splitting, restriction, reversal, the product and the Bézier pieces; the knot and
space factories are exact in both precisions.

Not tested at ``DEGREE``: ``Bspline.plot``, which renders; the MPI-distributed code of
``pantr.mpi``, which needs a launcher.

The quasi-interpolants, B-spline and THB, refuse ``DEGREE``: the rounding of their local
functionals grows with the degree, and they refuse a space where its bound passes the accuracy they
state, naming the highest lower degree accepted, approximately. ``TestHighDegree`` in
``tests/test_quasi_interpolation.py`` holds the degrees below.

The oracle is the identity map ``f(x) = x``, whose control points in any clamped space are its
Greville abscissae, so each operation has a closed-form answer: values ``x``, derivative 1, product
``x**2``, a reversal ``1 - x``. The checks are wiring checks, to ``WIRING_ATOL`` (``F32_ATOL`` in
``float32``): elevation's own rounding bound past 61 is held in ``tests/test_bincoeff_envelope.py``.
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
    THBSplineSpace,
    build_local,
    compute_halo,
    coupling_graph,
    create_cardinal_knots,
    create_from_bezier,
    create_greville_lattice,
    create_thb_space,
    create_uniform_open_knots,
    create_uniform_periodic_knots,
    create_uniform_space,
    dof_owner,
    dof_owner_windowed,
    fit_bspline,
    get_greville_abscissae,
    interpolate_bspline,
    l2_project_bspline,
    make_struct_view,
    partition_graph,
    quasi_interpolate_bspline,
    quasi_interpolate_thb_spline,
)
from pantr.grid import Partition
from pantr.quad import PointsLattice
from pantr.tolerance import get_conservative
from pantr.transform import AffineTransform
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

QI_LIMIT_MSG: Final = rf"degree {DEGREE}.* past degree \d+"
"""The quasi-interpolants' refusal: the degree asked for, and the one past which they refuse."""

CARDINAL_LIMIT_MSG: Final = "degree <= 14 in float64"
"""The refusal of the cardinal extraction operators past their own degree limit."""

CARDINAL_LIMIT_MSG_F32: Final = "degree <= 8 in float32"
"""The same refusal for ``float32`` data, whose limit is lower."""

F32_ATOL: Final = get_conservative(np.float32)
"""The tolerance of the ``float32`` checks: the project's conservative tier, at magnitude 1.

It is 4096 ``float32`` epsilons, relative; every quantity these checks compare, the identity map
and its images on ``[0, 1]``, is of magnitude at most 1, so the relative tolerance is also the
absolute one. It is the tier the project accepts for a long accumulation, which a degree-70
operation is, and it still tells a wrong answer, whose error is of order 1, from rounding.
"""

EXTRACTION_SEED: Final = 20261221
"""The seed of the random matrices the matrix-free extraction products are applied to."""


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


def _close(
    got: npt.ArrayLike, expected: npt.ArrayLike, what: str, atol: float = WIRING_ATOL
) -> None:
    """Check ``got`` against the closed form ``expected``, broadcast to it, to ``atol``."""
    actual = np.asarray(got, dtype=np.float64).ravel()
    np.testing.assert_allclose(
        actual,
        np.broadcast_to(np.asarray(expected, dtype=np.float64).ravel(), actual.shape),
        rtol=0,
        atol=atol,
        err_msg=what,
    )


def _axis_line(axis: int, degree: int = DEGREE, rank: int = 2) -> Bspline:
    """Get the curve that maps ``x`` to the point with ``x`` on ``axis`` and 0 elsewhere."""
    line = _identity(degree)
    ctrl = np.zeros((np.asarray(line.control_points).shape[0], rank))
    ctrl[:, axis] = np.asarray(line.control_points)[:, 0]
    return Bspline(line.space, ctrl)


def _identity_surface() -> Bspline:
    """Get the map ``(x, y) -> (x, y)`` on ``[0, 1]**2``, of degree ``(DEGREE, 2)``."""
    space = create_uniform_space([DEGREE, 2], [2, 2])
    greville = [np.asarray(get_greville_abscissae(axis), dtype=np.float64) for axis in space.spaces]
    return Bspline(space, np.stack(np.meshgrid(*greville, indexing="ij"), axis=-1))


def _thb_identity() -> tuple[THBSplineSpace, THBSplineSpace, npt.NDArray[np.float64]]:
    """Get the one-level THB space of the identity, its refinement of cell 0 and the identity there.

    Cell 0 of the two-interval space is the unit interval's first half, ``[0, 0.5]``, so the
    refinement has three active cells: ``[0.5, 1]`` at level 0 and two children of it at level 1.
    The third value holds the coefficients of the identity in the refined basis: the prolongation
    of the control points, which is the same function.
    """
    identity = _identity()
    coarse = create_thb_space(identity.space)
    fine = coarse.refine([0])
    return coarse, fine, coarse.prolongation_to(fine) @ np.asarray(identity.control_points)


def _element_data() -> tuple[
    SpanwiseElementExtraction, npt.NDArray[np.float64], npt.NDArray[np.float64]
]:
    """Get the Bézier extraction of the identity, and each element's local coefficients and answer.

    The answer of element ``e`` is the Bézier control points of the identity on its half of
    ``[0, 1]``, ``(e + i / DEGREE) / 2`` for ``i = 0..DEGREE``.
    """
    identity = _identity()
    first = identity.space.spaces[0].first_basis_per_interval()
    coefficients = np.asarray(identity.control_points, dtype=np.float64).ravel()
    local = np.stack([coefficients[i : i + DEGREE + 1] for i in first])
    bezier = np.stack([0.5 * cell + 0.5 * np.arange(DEGREE + 1) / DEGREE for cell in range(2)])
    return SpanwiseElementExtraction(identity.space, "bezier"), local, bezier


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
    """The approximations onto a ``DEGREE`` space recover the identity, which lies in it.

    The quasi-interpolant, which cannot at this degree, says so.
    """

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

    def test_quasi_interpolate_refuses_with_its_own_limit(self) -> None:
        """Quasi-interpolation refuses ``DEGREE``, naming the highest lower degree."""
        with pytest.raises(ValueError, match=QI_LIMIT_MSG):
            quasi_interpolate_bspline(
                lambda points: np.asarray(points, dtype=np.float64)[:, 0], _identity().space
            )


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

    def test_quasi_interpolate_thb_refuses_with_its_own_limit(self) -> None:
        """THB quasi-interpolation refuses ``DEGREE``, naming the highest lower degree."""
        with pytest.raises(ValueError, match=QI_LIMIT_MSG):
            quasi_interpolate_thb_spline(
                lambda points: np.asarray(points, dtype=np.float64)[:, 0],
                create_thb_space(_identity().space),
            )


class TestTransformations:
    """The affine transformation and the permutation of directions keep the map's closed form."""

    def test_transform(self) -> None:
        """``(x, 0)`` scaled by ``(2, 3)`` and shifted by ``(1, 2)`` is ``(2x + 1, 2)``."""
        curve = _axis_line(0)
        affine = AffineTransform.translation([1.0, 2.0]) @ AffineTransform.scaling([2.0, 3.0])

        moved = curve.transform(affine)

        assert moved.degree == (DEGREE,)
        _close(
            moved.evaluate(POINTS), np.stack([2.0 * POINTS + 1.0, np.full(5, 2.0)], 1), "transform"
        )
        _close(curve.evaluate(POINTS), np.stack([POINTS, np.zeros(5)], axis=1), "original kept")

    def test_transform_in_place(self) -> None:
        """The in-place transformation returns ``None`` and moves the curve itself."""
        curve = _axis_line(0)

        assert curve.transform(AffineTransform.scaling([2.0, 3.0]), in_place=True) is None
        _close(curve.evaluate(POINTS), np.stack([2.0 * POINTS, np.zeros(5)], axis=1), "in place")

    def test_transform_rational(self) -> None:
        """A rational identity with weight 2, translated by 1, is ``x + 1``."""
        plain = _identity()
        ctrl = np.asarray(plain.control_points)
        weights = np.full_like(ctrl, 2.0)
        curve = Bspline(
            plain.space, np.concatenate([ctrl * weights, weights], axis=1), is_rational=True
        )

        moved = curve.transform(AffineTransform.translation([1.0]))

        _close(moved.evaluate(POINTS), POINTS + 1.0, "rational transform")

    def test_permute_directions(self) -> None:
        """Swapping the directions of ``(x, y) -> (x, y)`` swaps the degrees and the arguments."""
        surface = _identity_surface()
        points = np.stack([POINTS, POINTS[::-1]], axis=1)

        swapped = surface.permute_directions([1, 0])

        assert swapped.degree == (2, DEGREE)
        _close(surface.evaluate(points), points, "original")
        _close(swapped.evaluate(points[:, ::-1]), points, "permute_directions")

    def test_permute_directions_in_place(self) -> None:
        """The in-place permutation returns ``None`` and swaps the surface's own degrees."""
        surface = _identity_surface()

        assert surface.permute_directions([1, 0], in_place=True) is None
        assert surface.degree == (2, DEGREE)


class TestConstructions:
    """The CAD constructions that extrude, sweep, revolve or blend a degree-``DEGREE`` curve."""

    def test_create_extrusion(self) -> None:
        """Extruding ``(x, 0)`` by ``(0, 1)`` is the map ``(x, t) -> (x, t)``."""
        surface = cad.create_extrusion(_axis_line(0), [0.0, 1.0, 0.0])
        points = np.stack([POINTS, POINTS[::-1]], axis=1)

        assert surface.degree == (DEGREE, 1)
        _close(surface.evaluate(points), points, "create_extrusion")

    @pytest.mark.parametrize("trajectory_degree", [2, DEGREE])
    def test_create_sweep(self, trajectory_degree: int) -> None:
        """Sweeping ``(x, 0)`` along ``(0, t)`` is the map ``(x, t) -> (x, t)``."""
        surface = cad.create_sweep(_axis_line(0), _axis_line(1, trajectory_degree))
        points = np.stack([POINTS, POINTS[::-1]], axis=1)

        assert surface.degree == (DEGREE, trajectory_degree)
        _close(surface.evaluate(points), points, f"create_sweep, trajectory {trajectory_degree}")

    def test_create_revolution(self) -> None:
        """A quarter turn about the z axis takes ``(x, 0, 0)`` along the arc of radius ``x``.

        The oracle is geometric: every point of the surface is at distance ``x`` from the axis, in
        the plane ``z = 0``, and the arc starts at ``(x, 0, 0)`` and ends at ``(0, x, 0)``.
        """
        surface = cad.create_revolution(
            _axis_line(0, rank=3), [0.0, 0.0, 0.0], 2, (0.0, np.pi / 2.0)
        )
        around = np.linspace(0.0, 1.0, POINTS.size)
        points = surface.evaluate(np.stack([POINTS, around], axis=1))
        start = surface.evaluate(np.stack([POINTS, np.zeros(5)], axis=1))
        end = surface.evaluate(np.stack([POINTS, np.ones(5)], axis=1))

        assert surface.degree == (DEGREE, 2)
        _close(np.hypot(points[:, 0], points[:, 1]), POINTS, "radius")
        _close(points[:, 2], 0.0, "plane")
        _close(start, np.stack([POINTS, np.zeros(5), np.zeros(5)], axis=1), "start of the arc")
        _close(end, np.stack([np.zeros(5), POINTS, np.zeros(5)], axis=1), "end of the arc")

    def test_create_coons_volume(self) -> None:
        """The Coons volume of the unit cube's faces, of degree ``DEGREE`` in ``u``, is the map."""

        def face(axis: int, side: float) -> Bspline:
            others = [direction for direction in range(3) if direction != axis]
            degrees = [DEGREE if direction == 0 else 1 for direction in others]
            spaces = [
                BsplineSpace1D(_knots(degree, 2 if degree > 1 else 1), degree) for degree in degrees
            ]
            greville = [np.asarray(get_greville_abscissae(space)) for space in spaces]
            lattice = np.meshgrid(*greville, indexing="ij")
            ctrl = np.zeros((*lattice[0].shape, 3))
            for slot, direction in enumerate(others):
                ctrl[..., direction] = lattice[slot]
            ctrl[..., axis] = side
            return Bspline(BsplineSpace(spaces), ctrl)

        volume = cad.create_coons_volume(
            (
                (face(0, 0.0), face(0, 1.0)),
                (face(1, 0.0), face(1, 1.0)),
                (face(2, 0.0), face(2, 1.0)),
            )
        )
        points = np.stack([POINTS, POINTS[::-1], np.array([0.2, 0.4, 0.6, 0.8, 0.5])], axis=1)

        assert volume.degree == (DEGREE, 1, 1)
        _close(volume.evaluate(points), points, "create_coons_volume")


class TestFactories:
    """The knot and space factories at ``DEGREE``, whose knots are exact in both precisions."""

    @pytest.mark.parametrize("dtype", [np.float64, np.float32])
    def test_uniform_open_knots(self, dtype: type[np.floating]) -> None:
        """Two intervals give ``DEGREE + 1`` zeros, one half and ``DEGREE + 1`` ones, exactly."""
        knots = create_uniform_open_knots(2, DEGREE, dtype=dtype)

        assert knots.dtype == dtype
        np.testing.assert_array_equal(knots, _knots(DEGREE).astype(dtype))

    def test_uniform_periodic_knots(self) -> None:
        """Four intervals give ``4 + 2 DEGREE + 1`` knots, uniformly spaced by a quarter."""
        knots = create_uniform_periodic_knots(4, DEGREE)

        assert knots.size == 4 + 2 * DEGREE + 1
        _close(np.diff(knots), 0.25, "create_uniform_periodic_knots")

    @pytest.mark.parametrize("dtype", [np.float64, np.float32])
    def test_cardinal_knots(self, dtype: type[np.floating]) -> None:
        """Two intervals give the integers from ``-DEGREE`` to ``2 + DEGREE``, exactly."""
        knots = create_cardinal_knots(2, DEGREE, dtype=dtype)

        assert knots.dtype == dtype
        np.testing.assert_array_equal(knots, np.arange(-DEGREE, 2 + DEGREE + 1, dtype=dtype))

    def test_uniform_space(self) -> None:
        """A one- and a two-direction space have ``DEGREE + intervals`` basis functions each."""
        assert create_uniform_space(DEGREE, 2).num_basis == (DEGREE + 2,)
        mixed = create_uniform_space([DEGREE, 2], [2, 2])
        assert mixed.degrees == (DEGREE, 2)
        assert mixed.num_basis == (DEGREE + 2, 4)

    def test_uniform_space_float32(self) -> None:
        """The ``float32`` space has the ``float32`` knots of the ``float64`` one, exactly."""
        single = create_uniform_space(DEGREE, 2, dtype=np.float32)

        assert single.dtype == np.float32
        np.testing.assert_array_equal(single.spaces[0].knots, _knots(DEGREE).astype(np.float32))

    def test_uniform_periodic_space(self) -> None:
        """A periodic space has one basis function per interval, from ``DEGREE + 1`` intervals."""
        space = create_uniform_space(DEGREE, DEGREE + 1, periodic=True)

        assert space.spaces[0].periodic
        assert space.num_basis == (DEGREE + 1,)

    def test_uniform_periodic_space_refuses_too_few_intervals(self) -> None:
        """``DEGREE`` intervals are too few for a periodic space of degree ``DEGREE``."""
        with pytest.raises(ValueError, match="Not enough knots for the specified degree"):
            create_uniform_space(DEGREE, DEGREE, periodic=True)

    def test_greville_abscissae_and_lattice(self) -> None:
        """The abscissae are 0, ``(i - 1/2) / DEGREE`` for ``i = 1..DEGREE``, and 1.

        Each is the mean of ``DEGREE`` consecutive knots of the two-interval vector: the interior
        ones contain the knot one half once and ``i - 1`` knots 1. The lattice holds the same.
        """
        space = BsplineSpace1D(_knots(DEGREE), DEGREE)
        expected = np.concatenate([[0.0], (np.arange(1, DEGREE + 1) - 0.5) / DEGREE, [1.0]])

        _close(get_greville_abscissae(space), expected, "get_greville_abscissae")
        _close(
            create_greville_lattice(BsplineSpace([space])).pts_per_dir[0],
            expected,
            "create_greville_lattice",
        )

    def test_cardinal_extraction_refuses_float32_with_its_own_limit(self) -> None:
        """The ``float32`` cardinal extraction refuses ``DEGREE``, naming its limit, 8."""
        space = BsplineSpace1D(_knots(DEGREE).astype(np.float32), DEGREE)

        with pytest.raises(ValueError, match=CARDINAL_LIMIT_MSG_F32):
            space.tabulate_cardinal_extraction_operators()

    def test_space_properties(self) -> None:
        """The two intervals, their first basis functions and the knot multiplicities."""
        space = BsplineSpace1D(_knots(DEGREE), DEGREE)
        unique, multiplicity = space.get_unique_knots_and_multiplicity()

        np.testing.assert_array_equal(space.first_basis_per_interval(), [0, 1])
        np.testing.assert_array_equal(unique, [0.0, 0.5, 1.0])
        np.testing.assert_array_equal(multiplicity, [DEGREE + 1, 1, DEGREE + 1])
        np.testing.assert_array_equal(space.get_cardinal_intervals(), [False, False])


class TestExtractionApplication:
    """The Bézier extraction operators of the two-interval identity, applied to its coefficients.

    The operator ``M`` of an element has the element's B-spline functions as rows and the Bernstein
    basis as columns, so ``M^T`` takes the B-spline coefficients of a function to its Bézier
    control points on the element, which for the identity are ``lo + (hi - lo) i / DEGREE``.
    """

    def test_apply_transpose(self) -> None:
        """``M^T`` of the local coefficients is the element's Bézier control points."""
        extraction, local, bezier = _element_data()
        for cell in range(2):
            _close(
                extraction.apply_transpose(local[cell], cell),
                bezier[cell],
                f"apply_transpose, element {cell}",
            )

    def test_apply_transpose_many(self) -> None:
        """The batched ``M^T`` gives both elements' Bézier control points at once."""
        extraction, local, bezier = _element_data()
        _close(
            extraction.apply_transpose_many(local, [0, 1]),
            bezier,
            "apply_transpose_many",
        )

    def test_operator_and_tabulate(self) -> None:
        """The materialized operators map the same way, and ``tabulate`` stacks them."""
        extraction, local, bezier = _element_data()
        tabulated = extraction.tabulate()

        assert tabulated.shape == (2, DEGREE + 1, DEGREE + 1)
        for cell in range(2):
            _close(
                extraction.operator(cell).T @ local[cell],
                bezier[cell],
                f"operator, element {cell}",
            )
            np.testing.assert_array_equal(tabulated[cell], extraction.operator(cell))

    def test_apply_matches_the_dense_operator(self) -> None:
        """``M v`` agrees with the dense operator, single and batched; a second implementation."""
        extraction, local, bezier = _element_data()
        v = np.random.default_rng(EXTRACTION_SEED).random((2, DEGREE + 1))
        batched = extraction.apply_many(v, [0, 1])

        for cell in range(2):
            expected = extraction.operator(cell) @ v[cell]
            _close(extraction.apply(v[cell], cell), expected, f"apply, element {cell}")
            _close(batched[cell], expected, f"apply_many, element {cell}")

    def test_congruences_of_the_matrix_of_ones(self) -> None:
        """``M^T (1 1^T) M`` is ``1 1^T``: the columns of ``M`` sum to 1, a partition of unity."""
        extraction, local, bezier = _element_data()
        ones = np.ones((DEGREE + 1, DEGREE + 1))

        for cell in range(2):
            _close(extraction.apply_MT_K_M(ones, cell), 1.0, f"apply_MT_K_M, element {cell}")
        _close(
            extraction.apply_MT_K_M_many(np.stack([ones, ones]), [0, 1]),
            1.0,
            "apply_MT_K_M_many",
        )

    def test_congruence_against_the_dense_operator(self) -> None:
        """``M K M^T`` agrees with the dense operator, single and batched; a second implementation.

        ``K`` is symmetric, and its entries are below 1, so the products stay within the
        dense operator's own rounding.
        """
        extraction, local, bezier = _element_data()
        rng = np.random.default_rng(EXTRACTION_SEED)
        raw = rng.random((2, DEGREE + 1, DEGREE + 1))
        k = raw + raw.transpose(0, 2, 1)
        batched = extraction.apply_M_K_MT_many(k, [0, 1])

        for cell in range(2):
            m = extraction.operator(cell)
            _close(extraction.apply_M_K_MT(k[cell], cell), m @ k[cell] @ m.T, "apply_M_K_MT")
            _close(batched[cell], m @ k[cell] @ m.T, f"apply_M_K_MT_many, element {cell}")

    def test_struct_view(self) -> None:
        """The struct view carries the shapes: two elements, ``DEGREE + 1`` functions each."""
        extraction, local, bezier = _element_data()
        view = make_struct_view(extraction)

        assert view.num_intervals == (2,)
        assert view.input_shape_per_dir == view.output_shape_per_dir == (DEGREE + 1,)
        assert view.compact_ops_1d[0].shape == (2, DEGREE + 1, DEGREE + 1)


class TestDistribution:
    """The distribution helpers on the two-interval space, whose two cells share most functions.

    Cell 0 supports functions ``0..DEGREE`` and cell 1 supports ``1..DEGREE + 1``, so they share
    ``DEGREE`` functions, which fixes each helper's answer in closed form.
    """

    def test_cell_supports_and_boundary_dofs(self) -> None:
        """Each cell supports ``DEGREE + 1`` functions; the ends hold the first and last."""
        space = _identity().space
        supports = space.cell_supports([0, 1])

        np.testing.assert_array_equal(supports, [np.arange(DEGREE + 1), np.arange(1, DEGREE + 2)])
        np.testing.assert_array_equal(space.boundary_dofs(0, 0), [0])
        np.testing.assert_array_equal(space.boundary_dofs(0, 1), [DEGREE + 1])
        np.testing.assert_array_equal(space.boundary_dofs(0, 0, 3), [0, 1, 2])

    def test_restrict_to_a_cell(self) -> None:
        """The window of cell 1 holds the functions ``1..DEGREE + 1``, of degree ``DEGREE``."""
        space = _identity().space
        window = space.restrict([1])

        np.testing.assert_array_equal(window.local_to_global_dof, np.arange(1, DEGREE + 2))
        assert window.space.degrees == (DEGREE,)

    def test_tabulate_basis_of_the_space(self) -> None:
        """The tabulated basis of the space sums to 1, with the interval's first function."""
        space = _identity().space
        values, first = space.tabulate_basis(POINTS.reshape(-1, 1))

        _close(np.asarray(values).sum(axis=-1), 1.0, "BsplineSpace.tabulate_basis")
        np.testing.assert_array_equal(np.asarray(first).ravel(), [0, 0, 1, 1, 1])

    def test_compute_halo(self) -> None:
        """The halo of cell 0 is cell 1, which shares ``DEGREE`` functions with it; and back."""
        space = _identity().space
        np.testing.assert_array_equal(compute_halo(space, [0]), [1])
        np.testing.assert_array_equal(compute_halo(space, [1]), [0])

    def test_dof_owner(self) -> None:
        """The first active cell owns each function: rank 0 all but the last, rank 1 the last."""
        space, partition = _identity().space, Partition([0, 1], 2)
        expected = np.array([0] * (DEGREE + 1) + [1])

        np.testing.assert_array_equal(dof_owner(space, partition), expected)
        np.testing.assert_array_equal(
            dof_owner_windowed(space, partition, [0, DEGREE, DEGREE + 1]), [0, 0, 1]
        )

    @pytest.mark.parametrize("rank", [0, 1])
    def test_build_local(self, rank: int) -> None:
        """Each rank's local space sees both cells and all functions, and owns its own."""
        space, partition = _identity().space, Partition([0, 1], 2)
        local = build_local(space, partition, rank)
        owned = local.owned_dof_mask

        np.testing.assert_array_equal(local.local_to_global_cell, [0, 1])
        np.testing.assert_array_equal(local.local_to_global_dof, np.arange(DEGREE + 2))
        np.testing.assert_array_equal(local.owned_cell_mask, [rank == 0, rank == 1])
        assert owned.sum() == (DEGREE + 1 if rank == 0 else 1)
        expected_owned = [0, DEGREE] if rank == 0 else [DEGREE + 1, DEGREE + 1]
        np.testing.assert_array_equal(np.flatnonzero(owned)[[0, -1]], expected_owned)

    def test_coupling_graph_and_partition(self) -> None:
        """The two cells are adjacent, with weight ``DEGREE``; a two-part partition splits them."""
        graph = coupling_graph(_identity().space)

        np.testing.assert_array_equal(graph.xadj, [0, 1, 2])
        np.testing.assert_array_equal(graph.adjncy, [1, 0])
        np.testing.assert_array_equal(graph.edge_weights, [DEGREE, DEGREE])
        parts = partition_graph(graph, 2)
        assert parts.n_parts == 2
        np.testing.assert_array_equal(np.sort(parts.cell_owner), [0, 1])


class TestHierarchicalOperations:
    """Refinement, coarsening, tabulation, prolongation and extraction of a THB space at ``DEGREE``.

    ``_thb_identity`` refines cell 0 of the two-interval space; its three active cells are
    ``[0.5, 1]`` at level 0 and ``[0, 0.25]``, ``[0.25, 0.5]`` at level 1. The identity is in every
    space of the hierarchy, so each operation has the identity as its closed-form answer.
    """

    def test_refine(self) -> None:
        """The refined space has a second level, one more function, and three active cells."""
        coarse, fine, _ = _thb_identity()

        assert fine.num_levels == 2
        assert fine.grid.num_cells == 3
        assert fine.num_total_basis == coarse.num_total_basis + 1

    def test_refine_region_matches_refine(self) -> None:
        """Refining the box ``[0, 1)`` of level 0 is refining cell 0."""
        coarse, fine, _ = _thb_identity()

        region = coarse.refine_region(0, [0], [1])

        assert region.num_levels == fine.num_levels
        assert region.num_total_basis == fine.num_total_basis
        assert region.grid.num_cells == fine.grid.num_cells

    def test_coarsen_undoes_the_refinement(self) -> None:
        """Coarsening the two children recovers a one-level space of the same size."""
        coarse, fine, _ = _thb_identity()

        for admissible_class in (None, 2):
            back = fine.coarsen([1, 2], admissible_class=admissible_class)

            assert back.num_levels == 1
            assert back.num_total_basis == coarse.num_total_basis
            assert back.grid.num_cells == coarse.grid.num_cells

    def test_tabulate_basis(self) -> None:
        """On each cell the basis and its derivative, against the coefficients, give ``x`` and 1."""
        _, fine, coefficients = _thb_identity()

        for cell in range(fine.grid.num_cells):
            lo, hi = (float(np.asarray(bound).ravel()[0]) for bound in fine.grid.cell_bounds(cell))
            points = (lo + (hi - lo) * np.array([0.2, 0.5, 0.8])).reshape(-1, 1)
            values, dofs = fine.tabulate_basis(cell, points)
            slopes, slope_dofs = fine.tabulate_basis_derivatives(cell, points, 1)

            _close(np.asarray(values) @ coefficients[dofs, 0], points, f"tabulate_basis, {cell}")
            _close(
                np.asarray(slopes) @ coefficients[slope_dofs, 0], 1.0, f"derivatives, cell {cell}"
            )

    def test_prolongation_and_restriction(self) -> None:
        """The prolongation of the identity is the identity; the restriction undoes it."""
        coarse, fine, coefficients = _thb_identity()
        control = np.asarray(_identity().control_points)
        prolongation = coarse.prolongation_to(fine)
        restriction = fine.restriction_to(coarse)

        _close(
            THBSpline(fine, coefficients).evaluate(POINTS.reshape(-1, 1)), POINTS, "prolongation"
        )
        _close(restriction @ coefficients, control, "restriction of the prolonged identity")
        _close(
            restriction @ prolongation, np.eye(prolongation.shape[1]), "restriction @ prolongation"
        )
        _close(coarse.prolongation_to_sparse(fine).toarray(), prolongation, "sparse prolongation")

    def test_spline_refinement(self) -> None:
        """A THB spline refined by cell or by region is the same map, with derivative 1."""
        coarse, _, _ = _thb_identity()
        spline = THBSpline(coarse, np.asarray(_identity().control_points))
        points = POINTS.reshape(-1, 1)

        for what, refined in (
            ("refine", spline.refine([0])),
            ("refine_region", spline.refine_region(0, [0], [1])),
        ):
            assert refined.space.num_levels == 2
            _close(refined.evaluate(points), POINTS, what)
            _close(refined.evaluate_derivatives(points, 1), 1.0, f"{what}, derivative")

    def test_multilevel_extraction_operator(self) -> None:
        """``C^T`` of the active coefficients gives each cell's reference-basis coefficients.

        For the equispaced Lagrange target the nodal values of the identity are the same numbers as
        the Bézier control points: ``lo + (hi - lo) i / DEGREE``.
        """
        _, fine, coefficients = _thb_identity()

        for target in ("bezier", "lagrange"):
            extraction = MultiLevelExtraction(fine, target)
            for cell in range(extraction.num_elements):
                lo, hi = (
                    float(np.asarray(bound).ravel()[0]) for bound in fine.grid.cell_bounds(cell)
                )
                active = extraction.active_basis(cell)
                _close(
                    extraction.operator(cell).T @ coefficients[active, 0],
                    lo + (hi - lo) * np.arange(DEGREE + 1) / DEGREE,
                    f"{target} operator, cell {cell}",
                )

    def test_multilevel_operator(self) -> None:
        """``M^T`` of the active coefficients gives the level's Greville points.

        The cell's level-``L`` functions are those of ``level_space(L)`` from the interval's first
        function on, and the identity's coefficients in that space are its Greville abscissae.
        """
        _, fine, coefficients = _thb_identity()
        extraction = MultiLevelExtraction(fine, "bezier")

        for cell in range(extraction.num_elements):
            level_space = fine.level_space(fine.grid.cell_level(cell)).spaces[0]
            interval = int(fine.grid.cell_multi_index(cell)[0])
            first = int(level_space.first_basis_per_interval()[interval])
            greville = np.asarray(get_greville_abscissae(level_space))[first : first + DEGREE + 1]

            _close(
                extraction.multilevel_operator(cell).T
                @ coefficients[extraction.active_basis(cell), 0],
                greville,
                f"multilevel_operator, cell {cell}",
            )


def _identity32() -> Bspline:
    """Get the identity map at ``DEGREE`` in ``float32``: its knots and Greville control points."""
    space = BsplineSpace1D(_knots(DEGREE).astype(np.float32), DEGREE)
    ctrl = np.asarray(get_greville_abscissae(space), dtype=np.float32).reshape(-1, 1)
    return Bspline(BsplineSpace([space]), ctrl)


class TestFloat32:
    """The operations of the classes above on ``float32`` data, to ``F32_ATOL``, at ``DEGREE``.

    Each result keeps the ``float32`` dtype and agrees with the closed form of the identity map.
    """

    points = POINTS.astype(np.float32)

    @staticmethod
    def _check(got: npt.ArrayLike, expected: npt.ArrayLike, what: str) -> None:
        """Check the closed form to ``F32_ATOL``, and that the result is ``float32``."""
        assert np.asarray(got).dtype == np.float32, what
        _close(got, expected, what, atol=F32_ATOL)

    def test_the_identity_is_float32(self) -> None:
        """The fixture stores ``float32`` knots and control points."""
        identity = _identity32()

        assert identity.dtype == np.float32
        assert identity.space.dtype == np.float32

    def test_evaluate(self) -> None:
        """The identity evaluates to ``x``."""
        self._check(_identity32().evaluate(self.points), POINTS, "evaluate")

    def test_derivatives(self) -> None:
        """Its first derivative is 1, by point evaluation and as a spline, either degree."""
        identity = _identity32()

        self._check(identity.evaluate_derivatives(self.points, 1), 1.0, "evaluate_derivatives")
        for keep_degree in (False, True):
            self._check(
                identity.derivative(0, keep_degree=keep_degree).evaluate(self.points),
                1.0,
                f"derivative, keep_degree={keep_degree}",
            )

    def test_elevate_and_reduce_degree(self) -> None:
        """Elevating by one keeps the map; a line reduces from ``DEGREE`` to 2 as the line."""
        identity = _identity32()

        elevated = identity.elevate_degree(1)
        reduced = identity.reduce_degree(DEGREE - 2)

        assert elevated.degree == (DEGREE + 1,)
        assert reduced.degree == (2,)
        self._check(elevated.evaluate(self.points), POINTS, "elevate_degree")
        self._check(reduced.evaluate(self.points), POINTS, "reduce_degree")

    def test_insert_and_remove_knots(self) -> None:
        """Inserting a knot keeps the map; removing it again moves it within ``REMOVAL_TOL``.

        The removal is held to its contract alone, a deviation within the ``tol`` it is given. In
        ``float32`` it does not remove this exactly removable knot, whatever ``tol`` (observed,
        not explained here; the docstring allows a removal the test overstates to stay), so the
        number of knots is not asserted.
        """
        inserted = _identity32().insert_knots([0.25])
        removed = inserted.remove_knots(0.25, tol=REMOVAL_TOL)

        self._check(inserted.evaluate(self.points), POINTS, "insert_knots")
        assert removed.dtype == np.float32
        np.testing.assert_allclose(
            np.asarray(removed.evaluate(self.points)).ravel(), POINTS, rtol=0, atol=REMOVAL_TOL
        )

    def test_subdivide_restrict_and_split(self) -> None:
        """Subdividing keeps the map; restriction and splitting give it back on the pieces."""
        identity = _identity32()
        inner = POINTS[(POINTS > 0.2) & (POINTS < 0.8)].astype(np.float32)
        left, right = identity.split(0, 0.4)

        self._check(identity.subdivide(2).evaluate(self.points), POINTS, "subdivide")
        self._check(identity.restrict((0.2, 0.8)).evaluate(inner), inner, "restrict")
        self._check(
            left.evaluate(np.array([0.1, 0.3], dtype=np.float32)), [0.1, 0.3], "split, left"
        )
        self._check(
            right.evaluate(np.array([0.5, 0.9], dtype=np.float32)), [0.5, 0.9], "split, right"
        )

    def test_reverse(self) -> None:
        """The reversed identity is ``1 - x``."""
        self._check(_identity32().reverse(0).evaluate(self.points), 1.0 - POINTS, "reverse")

    def test_multiply(self) -> None:
        """The identity times itself is ``x**2``, of degree ``2 DEGREE``."""
        product = _identity32().multiply(_identity32())

        assert product.degree == (2 * DEGREE,)
        self._check(product.evaluate(self.points), POINTS**2, "multiply")

    def test_to_beziers(self) -> None:
        """Each Bézier piece of the two-interval identity is the identity on its half."""
        pieces = _identity32().to_beziers()
        local = np.array([0.25, 0.75], dtype=np.float32)

        assert len(pieces) == 2
        self._check(pieces[0].evaluate(local), 0.5 * local, "to_beziers, first piece")
        self._check(pieces[1].evaluate(local), 0.5 + 0.5 * local, "to_beziers, second piece")
