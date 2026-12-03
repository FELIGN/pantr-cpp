"""Tests for refining a periodic B-spline whose domain lies far from the origin.

``insert_knots`` and ``elevate_degree`` take a periodic direction to open form, refine it and
convert it back, and the conversion back refuses a net whose end control points differ by more
than a budget. The stored knots of a periodic space are periodic only up to the rounding of their
absolute coordinates (the constructor accepts a defect of its own knot tolerance), so the spline
over them is not exactly periodic: its two end values differ by about the knot defect over the
knot spacing times the control-point magnitude, which grows with the offset of the domain from
the origin. The conversion owes that term to a spline it was handed periodic.

Oracle: :mod:`tests.oracles.bspline_exact`, the Cox-de Boor recursion over the stored knots in
exact rational arithmetic. It gives the two end values of the input exactly, so the size of the
input's own seam defect is a measurement of the input, not of the code under test. A refined or
elevated result is exactly periodic, so it cannot agree with the input at both ends better than
that defect; the agreement asserted is the ``atol=1e-12`` the existing refinement and elevation
tests assert, plus that defect.
"""

import numpy as np
import numpy.typing as npt
import pytest

from pantr.bspline import Bspline, BsplineSpace, BsplineSpace1D, create_uniform_periodic_knots
from tests.oracles import bspline_exact

_ATOL = 1e-12
"""The tolerance of the existing periodic refinement and elevation tests."""

_INTERVALS = 11
_DEGREE = 2
_LENGTH = 0.015914817195152864
"""The domain length of the reported case: 11 intervals, whose knot spacing is not dyadic."""

_FAR_START = 99999.98545362042
"""The domain start of the reported case of ``elevate_degree``, near ``1e5``."""

_NET = (
    -2.645487450979539,
    -1.8692509416647929,
    0.6080829130314829,
    1.4067418536557301,
    0.81913899529762,
    0.8817397837044753,
    0.02424519493729997,
    -0.6639941433448656,
    -0.1447436490984641,
    0.903088589276971,
    -0.5947862241469354,
)
"""The first control net of ``numpy.random.default_rng(424242).standard_normal``: refused at both
offsets ``1e3`` and ``1e5``."""

_SWEEP_SEED = 424242
_SWEEP_COUNT = 60


def _periodic(start: float, cp: npt.NDArray[np.float64]) -> Bspline:
    """Build the periodic spline over 11 intervals of length ``_LENGTH`` from ``start``.

    Args:
        start (float): The domain start.
        cp (npt.NDArray[np.float64]): The ``11`` control points.

    Returns:
        Bspline: A degree 2, ``C^1`` periodic scalar spline.
    """
    knots = create_uniform_periodic_knots(
        _INTERVALS, _DEGREE, 1, (start, start + _LENGTH), np.float64
    )
    space = BsplineSpace1D(knots, _DEGREE, periodic=True)
    return Bspline(BsplineSpace([space]), cp.reshape(-1, 1))


def _seam_defect(f: Bspline) -> float:
    """Return how far the two end values of ``f`` differ, from the exact evaluation.

    Args:
        f (Bspline): A 1D periodic B-spline.

    Returns:
        float: ``|f(a) - f(b)|``, ``[a, b]`` its domain.
    """
    space = f.space.spaces[0]
    a, b = (float(v) for v in space.domain)
    at_a, at_b = (
        bspline_exact.derivative([space.knots], [space.degree], f.control_points, [x])[0]
        for x in (a, b)
    )
    return abs(float(at_a - at_b))


def _check_agrees(f: Bspline, g: Bspline) -> None:
    """Check that ``g`` is periodic and agrees with ``f`` at 101 points of its domain.

    Args:
        f (Bspline): The periodic input.
        g (Bspline): The refined or elevated result.
    """
    assert g.space.spaces[0].periodic
    lo, hi = (float(v) for v in f.space.spaces[0].domain)
    pts = np.linspace(lo, hi, 101)
    got = np.asarray(g.evaluate(pts), dtype=np.float64)
    want = np.asarray(f.evaluate(pts), dtype=np.float64)
    np.testing.assert_allclose(got, want, atol=_ATOL + _seam_defect(f), rtol=0.0)


class TestFarFromTheOrigin:
    """The reported cases, as hardcoded."""

    def test_elevate_degree_near_1e5(self) -> None:
        """``elevate_degree(1)`` at the domain start ``99999.98545362042``."""
        f = _periodic(_FAR_START, np.array(_NET))
        _check_agrees(f, f.elevate_degree(1))

    def test_insert_knots_at_1e3(self) -> None:
        """``insert_knots`` at the domain start ``1e3``."""
        f = _periodic(1e3, np.array(_NET))
        lo, hi = (float(v) for v in f.space.spaces[0].domain)
        _check_agrees(f, f.insert_knots([0.5 * (lo + hi)]))

    def test_the_defect_is_the_inputs_and_exceeds_the_old_budget(self) -> None:
        """The premise: the input is non-periodic beyond the former budget, in the stored knots."""
        f = _periodic(_FAR_START, np.array(_NET))
        # The former budget, 4096 eps max|ctrl|, which does not depend on the knots.
        old_budget = 4096.0 * float(np.finfo(np.float64).eps) * float(np.max(np.abs(_NET)))
        assert _seam_defect(f) > 100.0 * old_budget


class TestSweep:
    """Over 60 random nets per offset, nothing is refused and each result agrees."""

    @pytest.mark.parametrize("start", [0.0, 1e3, _FAR_START])
    def test_insert_knots_and_elevate_degree(self, start: float) -> None:
        """``insert_knots`` and ``elevate_degree(1)`` refuse none, and agree with the input."""
        rng = np.random.default_rng(_SWEEP_SEED)
        for _ in range(_SWEEP_COUNT):
            f = _periodic(start, rng.standard_normal(_INTERVALS))
            lo, hi = (float(v) for v in f.space.spaces[0].domain)
            _check_agrees(f, f.insert_knots([0.5 * (lo + hi)]))
            _check_agrees(f, f.elevate_degree(1))


# The knots and control points of an open spline of degree 2 on 8 equal intervals of ``[s, s + 1]``.
_OPEN_INTERIOR = np.linspace(0.0, 1.0, 9)[1:-1]
_OPEN_NET = np.array([0.5, 1.0, -0.5, 0.25, 0.75, -1.0, 0.5, 0.0, 0.25, 0.5])


def _open(start: float, last: float) -> Bspline:
    """Build the open spline over ``[start, start + 1]`` whose first control point is ``0.5``.

    Args:
        start (float): The domain start.
        last (float): The last control point.

    Returns:
        Bspline: A clamped degree 2 scalar spline with 10 control points.
    """
    knots = np.concatenate(([start] * 3, start + _OPEN_INTERIOR, [start + 1.0] * 3))
    cp = _OPEN_NET.copy()
    cp[-1] = last
    return Bspline(BsplineSpace([BsplineSpace1D(knots, 2)]), cp.reshape(-1, 1))


class TestAnOpenSeamStaysRefused:
    """An open spline whose end values differ by ``1e-6 max|ctrl|`` is not periodic anywhere."""

    @pytest.mark.parametrize("start", [0.0, 1e5])
    def test_a_closed_net_converts(self, start: float) -> None:
        """The control: with equal end control points the conversion at ``C^0`` succeeds."""
        g = _open(start, float(_OPEN_NET[0])).to_periodic(continuity=0)
        assert g.space.spaces[0].periodic

    @pytest.mark.parametrize("start", [0.0, 1e5])
    def test_an_open_net_is_refused(self, start: float) -> None:
        """The ends differ by ``1e-6 max|ctrl|``: refused as not periodic."""
        last = float(_OPEN_NET[0]) + 1e-6 * float(np.max(np.abs(_OPEN_NET)))
        with pytest.raises(ValueError, match="The B-spline is not periodic"):
            _open(start, last).to_periodic(continuity=0)
