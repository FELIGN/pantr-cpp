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

``reduce_degree`` and the derivative of a rational spline convert back the same way and are held
to the same statement. A reduction is an approximation, so its oracle is a metamorphic relation:
reducing the spline translated to the origin gives the same function translated back, to the
effect of the knot defect. The derivative's oracle is the exact quotient rule over the stored
knots, and the scale of its tolerance is the derivative's own, the conservative tier times its
magnitude.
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

_RAT_NET = (
    0.1257302210933933,
    -0.1321048632913019,
    0.6404226504432821,
    0.10490011715303971,
    -0.535669373161111,
    0.36159505490948474,
    1.3040000451301372,
    0.9470809631292422,
    -0.7037352358069926,
    -1.2654214710460525,
    -0.6232744625373522,
)
_RAT_WEIGHTS = (
    1.002738500170148,
    1.8574042765875693,
    1.0335855753054644,
    1.729655446429944,
    1.175655620602559,
    1.8631789223498867,
    1.5414612202490918,
    1.2997118905373848,
    1.4226872211976584,
    1.028319671145463,
    1.1242832764995638,
)
"""The first control net and weights of ``numpy.random.default_rng(0)`` (net ``standard_normal``,
weights ``1 + random``): the derivative of the rational spline they define at the domain start
``_FAR_START`` was refused."""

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


class TestReduceDegree:
    """``reduce_degree`` of a periodic spline far from the origin is not refused."""

    @pytest.mark.parametrize("start", [1e3, _FAR_START])
    def test_not_refused(self, start: float) -> None:
        """The reproduction spline reduces to a periodic spline of degree 1."""
        g = _periodic(start, np.array(_NET)).reduce_degree(1)
        assert g.space.spaces[0].periodic
        assert g.space.spaces[0].degree == 1

    @pytest.mark.parametrize("start", [1e3, _FAR_START])
    def test_commutes_with_translation(self, start: float) -> None:
        """The reduction at ``start`` is the reduction at the origin, translated.

        Observed, not proved: the two differ by the effect of the knot defect, taken here as the
        exact end-value gap of the input plus the ``atol`` of the refinement tests.
        """
        f = _periodic(start, np.array(_NET))
        f0 = _periodic(0.0, np.array(_NET))
        lo = float(f.space.spaces[0].domain[0])
        x = lo + np.linspace(0.0, _LENGTH, 101)[:-1]
        x0 = x - lo  # exact: the two are within a factor 2
        got = np.asarray(f.reduce_degree(1).evaluate(x), dtype=np.float64)
        want = np.asarray(f0.reduce_degree(1).evaluate(x0), dtype=np.float64)
        np.testing.assert_allclose(got, want, atol=_ATOL + _seam_defect(f), rtol=0.0)


def _rational(start: float) -> Bspline:
    """Build the rational periodic spline of ``_RAT_NET`` and ``_RAT_WEIGHTS`` from ``start``.

    Args:
        start (float): The domain start.

    Returns:
        Bspline: A degree 2, ``C^1`` periodic scalar rational spline, homogeneous control points.
    """
    knots = create_uniform_periodic_knots(
        _INTERVALS, _DEGREE, 1, (start, start + _LENGTH), np.float64
    )
    space = BsplineSpace1D(knots, _DEGREE, periodic=True)
    w = np.array(_RAT_WEIGHTS)
    ctrl = np.stack([np.array(_RAT_NET) * w, w], axis=1)
    return Bspline(BsplineSpace([space]), ctrl, is_rational=True)


def _exact_derivative(f: Bspline, x: float) -> float:
    """Evaluate the first derivative of the rational spline ``f`` at ``x``, exactly.

    Args:
        f (Bspline): A 1D rational periodic B-spline.
        x (float): The point.

    Returns:
        float: ``f'(x)`` over the stored knots, rounded.
    """
    space = f.space.spaces[0]
    value = bspline_exact.derivative(
        [space.knots], [space.degree], f.control_points, [x], [1], rational=True
    )[0]
    return float(value)


class TestRationalDerivative:
    """The derivative of a rational periodic spline far from the origin is not refused."""

    @pytest.mark.parametrize("start", [1e3, _FAR_START])
    def test_agrees_with_the_exact_quotient_rule(self, start: float) -> None:
        """Periodic result, equal to ``f'`` over the stored knots within its own scale."""
        f = _rational(start)
        d = f.derivative(0)
        assert d.space.spaces[0].periodic
        lo, hi = (float(v) for v in f.space.spaces[0].domain)
        pts = np.linspace(lo, hi, 101)
        want = np.array([_exact_derivative(f, float(x)) for x in pts])
        got = np.asarray(d.evaluate(pts), dtype=np.float64).reshape(-1)
        tier = 4096.0 * float(np.finfo(np.float64).eps)
        atol = tier * float(np.max(np.abs(want))) + abs(want[0] - want[-1])
        np.testing.assert_allclose(got, want, atol=atol, rtol=0.0)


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
