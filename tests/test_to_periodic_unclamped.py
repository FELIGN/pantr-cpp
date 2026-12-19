"""Conversion to periodic form of a spline whose knot vector is not clamped.

An open knot vector without ``degree + 1`` equal knots at an end defines its spline on the domain
``[knots[degree], knots[-degree - 1]]`` like any other, and ``to_periodic`` owes it the same verdict
as for its clamped form: a periodic spline converts to the same function, a spline that is not
periodic is refused.

Oracle: the spline's own values, from ``evaluate``, which no conversion takes part in. A periodic
spline is built as one (a wrapped net on uniform knots, or a constant); a spline that is not
periodic is shown to be so by its values at the two ends of its domain.
"""

from collections.abc import Callable
from functools import partial

import numpy as np
import numpy.typing as npt
import pytest

from pantr.bspline import Bspline, BsplineSpace, BsplineSpace1D

_INTERVALS = 8
_SAMPLES = np.linspace(0.0, 1.0, 401)
_TIER = 4096 * np.finfo(np.float64).eps
"""The conservative tier the conversion grades its closure with, relative to the net's magnitude:
a heuristic bar for the values here, far below the error of the wrong verdicts these tests pin."""


def _spline(knots: npt.ArrayLike, degree: int, net: npt.ArrayLike) -> Bspline:
    """Return the curve of one coordinate over ``knots`` with control points ``net``.

    Args:
        knots (npt.ArrayLike): Non-periodic knot vector.
        degree (int): Degree.
        net (npt.ArrayLike): Control points, one per basis function.

    Returns:
        Bspline: The curve.
    """
    space = BsplineSpace([BsplineSpace1D(np.asarray(knots, dtype=np.float64), degree)])
    return Bspline(space, np.asarray(net, dtype=np.float64).reshape(-1, 1))


def _uniform_unclamped(degree: int) -> npt.NDArray[np.float64]:
    """Return the uniform knots ``(i - degree) / 8``: domain ``[0, 1]``, one copy of each end.

    Args:
        degree (int): Degree.

    Returns:
        npt.NDArray[np.float64]: ``_INTERVALS + 2 degree + 1`` knots.
    """
    return (np.arange(_INTERVALS + 2 * degree + 1) - degree) / _INTERVALS


def _periodic_cases() -> list[tuple[str, Callable[[], Bspline]]]:
    """Return periodic splines on knot vectors that are not clamped, each built on call.

    Returns:
        list[tuple[str, Callable[[], Bspline]]]: A label and the spline's factory.
    """
    y = np.random.default_rng(1).normal(size=_INTERVALS)
    cases: list[tuple[str, Callable[[], Bspline]]] = [
        # The net wrapped on uniform knots: each function's translate by the period has the same
        # coefficient, so the spline is periodic of every order.
        (f"wrapped p={p}", partial(_spline, _uniform_unclamped(p), p, np.r_[y, y[:p]]))
        for p in (2, 3)
    ]
    inner = np.arange(1, _INTERVALS) / _INTERVALS
    # The constant 1, periodic whatever the knots: knots far outside the domain on the right, and
    # extra knots outside it on the left.
    far_right = np.r_[[0.0] * 4, inner, 1, 1, 101, 201, 301]
    extra_left = np.r_[-0.6, -0.3, [0.0] * 4, inner, [1.0] * 4]
    cases += [
        ("constant, far right knots", partial(_spline, far_right, 3, np.ones(far_right.size - 4))),
        (
            "constant, extra left knots",
            partial(_spline, extra_left, 3, np.ones(extra_left.size - 4)),
        ),
    ]
    return cases


@pytest.mark.parametrize(
    ("label", "make"), [pytest.param(label, make, id=label) for label, make in _periodic_cases()]
)
def test_periodic_spline_on_unclamped_knots_converts_to_itself(
    label: str, make: Callable[[], Bspline]
) -> None:
    """A periodic spline converts, and its periodic form has the same values."""
    spline = make()
    periodic = spline.to_periodic()
    magnitude = np.abs(np.asarray(spline.control_points)).max()
    off = np.abs(np.ravel(periodic.evaluate(_SAMPLES)) - np.ravel(spline.evaluate(_SAMPLES))).max()
    assert off <= _TIER * magnitude, f"{label}: periodic form off by {off:.2e}"


@pytest.mark.parametrize("degree", [2, 3])
def test_spline_not_periodic_on_unclamped_knots_is_refused(degree: int) -> None:
    """The net of a clamped spline, put on unclamped knots, is a spline whose ends differ."""
    y = np.random.default_rng(1).normal(size=_INTERVALS)
    knots = _uniform_unclamped(degree)
    clamped_net = np.asarray(
        _spline(knots, degree, np.r_[y, y[:degree]]).to_open_bspline().control_points
    ).ravel()
    spline = _spline(knots, degree, clamped_net)
    ends = np.ravel(spline.evaluate(np.array([0.0, 1.0])))
    assert abs(ends[1] - ends[0]) > 1e-3, "the case has lost its point: its ends now agree"
    with pytest.raises(ValueError, match="is not periodic"):
        spline.to_periodic()
