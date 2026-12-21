"""An operation that rebuilds a non-periodic space from computed knots keeps its tolerance.

``insert_knots``, ``elevate_degree``, ``reduce_degree``, ``remove_knots`` and ``reverse`` compute
the result's knots at the tolerance of the space they act on. Rebuilt by the constructor, the
result space takes the tolerance its knots give (``8 eps`` times their scale) instead, which can be
larger than the space's own: two knots the space keeps apart then form one class, and the rebuild
refuses a valid result or snaps one knot onto the other (#202, from #199).

The space here is rebuilt from a stored state at ``4 eps``, below the ``8 eps`` its knots on
``[0, 1]`` give, with knots ``0.3`` and ``0.3 + 6 eps``: two classes at ``4 eps``, one at ``8 eps``.
Where the operation leaves the curve unchanged (insertion, elevation) the oracle is the input spline
itself, compared at 2001 points against ``1e-11``, the ticket's bound, far above the rounding of the
refinement and of evaluation on values of order one.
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


def _max_change(before: Bspline, after: Bspline) -> float:
    """Get the largest change of the spline over 2001 points of ``[0, 1]``.

    Args:
        before (Bspline): The input spline.
        after (Bspline): The result.

    Returns:
        float: ``max |after(t) - before(t)|``.
    """
    t: npt.NDArray[np.float64] = np.linspace(0.0, 1.0, 2001)
    return float(np.max(np.abs(after.evaluate(t) - before.evaluate(t))))


def test_the_default_tolerance_merges_the_two_knots() -> None:
    """The control: the constructor, at its own tolerance, refuses the knots the space holds."""
    with pytest.raises(ValueError, match="repeats 4 times"):
        BsplineSpace1D(np.array([0.0, 0.0, 0.0, *_DOUBLE, 1.0, 1.0, 1.0]), 2)


def test_insert_knots_keeps_the_tolerance_and_the_values() -> None:
    """``Bspline.insert_knots`` succeeds, keeps ``4 eps`` and leaves the spline unchanged."""
    bsp = _spline(_space(_DOUBLE, 2))
    refined = bsp.insert_knots(np.array([0.35]))
    assert refined.space.spaces[0].tolerance == _TOL
    assert _max_change(bsp, refined) <= 1e-11


def test_space_insert_knots_keeps_the_tolerance() -> None:
    """``BsplineSpace1D.insert_knots`` succeeds and keeps ``4 eps``."""
    space = _space(_DOUBLE, 2)
    refined = space.insert_knots(np.array([0.35]))
    assert refined.tolerance == _TOL
    assert refined.num_basis == space.num_basis + 1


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
    assert _NEAR in space.knots


def test_remove_knots_keeps_the_tolerance() -> None:
    """Removing ``0.5`` leaves the two double knots, which the space keeps apart at ``4 eps``."""
    bsp = _spline(_space([*_DOUBLE, 0.5], 2))
    removed = bsp.remove_knots([0.5], tol=1e6)
    space = removed.space.spaces[0]
    assert space.tolerance == _TOL
    assert space.num_basis == bsp.space.spaces[0].num_basis - 1


def test_reverse_keeps_the_tolerance_and_the_values() -> None:
    """``reverse`` keeps ``4 eps``, and the reversed spline at ``t`` is the input at ``1 - t``."""
    bsp = _spline(_space(_DOUBLE, 2))
    rev = bsp.reverse(0)
    assert rev.space.spaces[0].tolerance == _TOL
    t: npt.NDArray[np.float64] = np.linspace(0.0, 1.0, 2001)
    assert float(np.max(np.abs(rev.evaluate(t) - bsp.evaluate(1.0 - t)))) <= 1e-11
