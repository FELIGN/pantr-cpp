"""An operation that rebuilds a non-periodic space from computed knots keeps its tolerance.

``insert_knots``, ``elevate_degree``, ``reduce_degree``, ``remove_knots`` and ``reverse`` compute
the result's knots from the space's, insertion, reduction and removal grouping them at its
tolerance. Rebuilt by the constructor, the result space takes the tolerance its knots give
(``8 eps`` times their scale) instead, which can be larger than the space's own: two knots the
space keeps apart then form one class, and the rebuild refuses a valid result or snaps one knot
onto the other (#202, from #199).

The space here is rebuilt from a stored state at ``4 eps``, below the ``8 eps`` its knots on
``[0, 1]`` give, with knots ``0.3`` and ``0.3 + 6 eps``: two classes at ``4 eps``, one at ``8 eps``.
Where the operation leaves the curve unchanged (insertion, elevation) the oracle is the input spline
itself, compared at 2001 points and at points inside the ``6 eps`` gap against ``1e-11``, the
ticket's bound, far above the rounding of the refinement and of evaluation on values of order one.
The tolerances are compared exactly: they are carried from the input, not computed.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest

from pantr.bspline import Bspline, BsplineSpace, BsplineSpace1D

_EPS = float(np.finfo(np.float64).eps)
_TOL = 4 * _EPS
"""The stored tolerance, below the ``8 eps`` the knots on ``[0, 1]`` give."""
_NEAR = 0.3 + 6 * _EPS
"""A knot between the two tolerances from ``0.3``."""
_DOUBLE = [0.3, 0.3, _NEAR, _NEAR]
"""Two double knots, one class of four at ``8 eps``: more than ``degree + 1`` at degree 2."""


def _space(interior: list[float], degree: int) -> BsplineSpace1D:
    """Build a clamped space on ``[0, 1]`` at the stored tolerance ``4 eps``.

    Args:
        interior (list[float]): The interior knots.
        degree (int): The degree.

    Returns:
        BsplineSpace1D: The space, rebuilt from its state at ``4 eps``.
    """
    ends = [0.0] * (degree + 1), [1.0] * (degree + 1)
    knots = np.array([*ends[0], *interior, *ends[1]])
    return BsplineSpace1D._from_state(knots, degree, False, _TOL)


def _spline(space: BsplineSpace1D) -> Bspline:
    """Draw a scalar spline over ``space`` (seed 0).

    Args:
        space (BsplineSpace1D): The space.

    Returns:
        Bspline: The spline.
    """
    rng = np.random.default_rng(0)
    return Bspline(BsplineSpace([space]), rng.standard_normal((space.num_basis, 1)))


def _sample_points() -> npt.NDArray[np.float64]:
    """Get 2001 points of ``[0, 1]`` and points inside the gap from ``0.3`` to ``0.3 + 6 eps``.

    No grid point falls strictly inside the gap, where the curve moves by order one.

    Returns:
        npt.NDArray[np.float64]: The points, sorted.
    """
    gap = [0.3 + k * _EPS for k in (1, 3, 5)] + [float(np.nextafter(_NEAR, 1.0))]
    return np.sort(np.concatenate([np.linspace(0.0, 1.0, 2001), gap]))


def _max_change(before: Bspline, after: Bspline) -> float:
    """Get the largest change of the spline over 2001 points of ``[0, 1]`` and the gap.

    Args:
        before (Bspline): The input spline.
        after (Bspline): The result.

    Returns:
        float: ``max |after(t) - before(t)|``.
    """
    t = _sample_points()
    return float(np.max(np.abs(after.evaluate(t) - before.evaluate(t))))


def test_the_default_tolerance_merges_the_two_knots() -> None:
    """The control: the constructor, at its own tolerance, refuses the knots the space holds."""
    with pytest.raises(ValueError, match="repeats 4 times"):
        BsplineSpace1D(np.array([0.0, 0.0, 0.0, *_DOUBLE, 1.0, 1.0, 1.0]), 2)


def test_insert_knots_keeps_the_tolerance_and_the_values() -> None:
    """``Bspline.insert_knots`` succeeds, keeps ``4 eps`` and leaves the spline unchanged."""
    bsp = _spline(_space(_DOUBLE, 2))
    refined = bsp.insert_knots(np.array([0.35]))
    assert refined.space.spaces[0].num_basis == bsp.space.spaces[0].num_basis + 1
    assert refined.space.spaces[0].tolerance == _TOL
    assert _max_change(bsp, refined) <= 1e-11


def test_space_insert_knots_keeps_the_tolerance() -> None:
    """``BsplineSpace1D.insert_knots`` succeeds, keeps ``4 eps`` and gives the spline's knots."""
    space = _space(_DOUBLE, 2)
    refined = space.insert_knots(np.array([0.35]))
    assert refined.tolerance == _TOL
    np.testing.assert_array_equal(
        refined.knots, _spline(space).insert_knots(np.array([0.35])).space.spaces[0].knots
    )
    np.testing.assert_array_equal(refined.knots, [0, 0, 0, *_DOUBLE, 0.35, 1, 1, 1])


def test_elevate_degree_keeps_the_tolerance_and_the_values() -> None:
    """Elevation raises each double knot to a triple, six knots in one class at ``8 eps``."""
    bsp = _spline(_space(_DOUBLE, 2))
    elevated = bsp.elevate_degree(1)
    assert elevated.space.spaces[0].tolerance == _TOL
    assert _max_change(bsp, elevated) <= 1e-11


def test_reduce_degree_keeps_the_tolerance_and_the_knots() -> None:
    """Reduction from degree 3 keeps ``0.3`` and ``0.3 + 6 eps`` apart, at ``4 eps``.

    The reduced multiplicities (two and one) form one class of three at ``8 eps``, which the
    constructor accepts at degree 2 but snaps onto ``0.3``. The reduction is approximate, so the
    values are not compared.
    """
    bsp = _spline(_space([0.3, 0.3, 0.3, _NEAR, _NEAR], 3))
    reduced = bsp.reduce_degree(1)
    space = reduced.space.spaces[0]
    assert space.tolerance == _TOL
    np.testing.assert_array_equal(space.knots, [0, 0, 0, 0.3, 0.3, _NEAR, 1, 1, 1])


def test_remove_knots_keeps_the_tolerance_and_the_values() -> None:
    """Removing an inserted ``0.5`` gives back the knots, apart at ``4 eps``, and the values."""
    bsp = _spline(_space(_DOUBLE, 2))
    removed = bsp.insert_knots(np.array([0.5])).remove_knots([0.5])
    space = removed.space.spaces[0]
    assert space.tolerance == _TOL
    np.testing.assert_array_equal(space.knots, bsp.space.spaces[0].knots)
    assert _max_change(bsp, removed) <= 1e-11


def test_reverse_keeps_the_tolerance_and_the_values() -> None:
    """``reverse`` keeps ``4 eps``, and the reversed spline at ``t`` is the input at ``1 - t``."""
    bsp = _spline(_space(_DOUBLE, 2))
    rev = bsp.reverse(0)
    assert rev.space.spaces[0].tolerance == _TOL
    t = _sample_points()
    assert float(np.max(np.abs(rev.evaluate(1.0 - t) - bsp.evaluate(t)))) <= 1e-11


def test_insert_knots_into_a_product_keeps_its_tolerance() -> None:
    """The public route of #199: an unclamped product carries a tolerance below its knots' default.

    The product's converted direction holds ``0.3`` and ``0.3 + 10 eps`` as two knots at its
    stored ``8 eps``, one class at the ``14.4 eps`` its ghost knots give; inserting ``0.35`` keeps
    the stored tolerance and the product's values.
    """
    sf = BsplineSpace1D(np.array([-0.05, 0.0, 0.3, 0.3 + 10 * _EPS, 1.0, 1.05]), 1)
    sg = BsplineSpace1D(np.array([-0.05, 0.0, 0.5, 1.0, 1.05]), 1)
    h = _spline(sf).multiply(_spline(sg))
    with pytest.raises(ValueError, match="repeats 4 times"):
        BsplineSpace1D(h.space.spaces[0].knots, 2)
    refined = h.insert_knots(np.array([0.35]))
    assert refined.space.spaces[0].tolerance == h.space.spaces[0].tolerance
    assert _max_change(h, refined) <= 1e-11


@pytest.mark.parametrize("operation", ["insert_knots", "elevate_degree", "reverse"])
def test_an_unsnapped_space_keeps_its_knots_and_the_values(operation: str) -> None:
    """A space built with ``snap_knots=False`` is not snapped by the rebuild.

    A double ``0.5`` and a single ``0.5 + 3 eps`` are stored apart (closer than the ``8 eps``
    tolerance; one class of three, which elevation raises to five, at most ``degree + 1``), and
    the control points are those of the unsnapped knots, so the result keeps the two values
    apart. The oracle for the values is the input spline (at ``1 - t`` for ``reverse``).
    """
    near = 0.5 + 3 * _EPS
    space = BsplineSpace1D(np.array([0.0] * 4 + [0.5, 0.5, near] + [1.0] * 4), 3, False, False)
    bsp = _spline(space)
    t = np.sort(np.concatenate([np.linspace(0.0, 1.0, 2001), [0.5 + _EPS, 0.5 + 2 * _EPS]]))
    if operation == "insert_knots":
        result = bsp.insert_knots(np.array([0.25]))
        change = np.abs(result.evaluate(t) - bsp.evaluate(t))
    elif operation == "elevate_degree":
        result = bsp.elevate_degree(1)
        change = np.abs(result.evaluate(t) - bsp.evaluate(t))
    else:
        result = bsp.reverse(0)
        change = np.abs(result.evaluate(1.0 - t) - bsp.evaluate(t))
    assert result.space.spaces[0].tolerance == space.tolerance
    assert float(np.max(change)) <= 1e-11
    knots = result.space.spaces[0].knots
    assert len(np.unique(knots[(knots > 0.4) & (knots < 0.6)])) == 2
