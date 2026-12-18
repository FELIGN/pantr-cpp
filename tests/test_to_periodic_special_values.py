"""The special-value policy of ``Bspline.to_periodic``, through the Python API.

A NaN or an infinity among a coordinate's open control points makes that coordinate NaN throughout
and leaves the others as they convert alone; a finite net whose periodic control points would pass
the largest finite value raises ``ValueError``; and a net next to that value converts where its
periodic points are finite. A float32 spline whose periodic knot vector would hold a ghost knot
rounded into the class of a domain end is refused too, through the same call.

Oracles: the coordinate converted alone, without the special value; the pseudo-inverse of the
change of basis, assembled column by column from ``to_open_bspline`` of the periodic basis (no
conversion to periodic form takes part); and a constant net, which every space reproduces.
"""

import numpy as np
import numpy.typing as npt
import pytest

from pantr.bspline import Bspline, BsplineSpace, BsplineSpace1D

_DEGREE = 3

_TIER = 4096 * np.finfo(np.float64).eps
"""The conservative tier the conversion grades its closure with, relative to the net's magnitude:
two conversions of one coordinate agree to it."""


def _graded_knots(degree: int, count: int) -> npt.NDArray[np.float64]:
    """Return a clamped knot vector on ``[0, 1]`` with breakpoints ``(i / (count + 1))^1.5``.

    Args:
        degree (int): Degree.
        count (int): Interior breakpoints, each simple.

    Returns:
        npt.NDArray[np.float64]: ``count + 2 degree + 2`` knots, not dyadic.
    """
    inner = (np.arange(1, count + 1) / (count + 1)) ** 1.5
    return np.concatenate([np.zeros(degree + 1), inner, np.ones(degree + 1)])


def _open_space() -> BsplineSpace:
    """Return the cubic open space the tests convert from.

    Returns:
        BsplineSpace: One direction, clamped, on graded knots.
    """
    return BsplineSpace([BsplineSpace1D(_graded_knots(_DEGREE, 2 * _DEGREE + 1), _DEGREE)])


@pytest.mark.parametrize("bad", [0, 1], ids=["first-coordinate", "second-coordinate"])
@pytest.mark.parametrize("special", [np.nan, np.inf, -np.inf], ids=["nan", "inf", "-inf"])
def test_a_non_finite_point_makes_its_coordinate_nan(special: float, bad: int) -> None:
    """A NaN or an infinity anywhere in one coordinate makes it NaN; the other converts as alone."""
    open_space = _open_space()
    n_open = open_space.num_basis[0]
    periodic = Bspline(open_space, np.ones((n_open, 1))).to_periodic().space
    n_per = periodic.num_basis[0]
    rng = np.random.default_rng(3)
    net = Bspline(periodic, rng.random((n_per, 2))).to_open_bspline().control_points
    clean = Bspline(open_space, net).to_periodic().control_points
    broken = net.copy()
    broken[4, bad] = special
    got = Bspline(open_space, broken).to_periodic().control_points
    assert np.isnan(got[:, bad]).all()
    other = 1 - bad
    np.testing.assert_allclose(got[:, other], clean[:, other], rtol=0.0, atol=_TIER)


def test_a_periodic_point_past_the_largest_finite_value_is_refused() -> None:
    """A finite net the change of basis amplifies past the largest double raises ``ValueError``.

    Of the block's rows other than the two ends, the signs of the row of the pseudo-inverse with the
    largest absolute sum ``a`` over them give a net the conversion amplifies by ``a``; at 0.99 of
    the largest double, its periodic points pass it when ``0.99 a > 1``. The same net scaled down,
    not periodic, is refused by the closure test instead: the overflow is what refuses the first.
    """
    open_space = _open_space()
    n_open = open_space.num_basis[0]
    periodic = Bspline(open_space, np.ones((n_open, 1))).to_periodic().space
    n_per = periodic.num_basis[0]
    columns = [
        Bspline(periodic, np.eye(n_per)[:, [i]]).to_open_bspline().control_points[:, 0]
        for i in range(n_per)
    ]
    change = np.stack(columns, axis=1)
    # The block is the first and the last `degree` open rows, at maximal continuity.
    rows = [*range(1, _DEGREE), *(n_open - 1 - k for k in range(1, _DEGREE))]
    pinv = np.linalg.pinv(change)[:, rows]
    sums = np.abs(pinv).sum(axis=1)
    best = int(np.argmax(sums))
    assert 0.99 * sums[best] > 1.01
    net = np.zeros((n_open, 1))
    net[rows, 0] = np.where(pinv[best] < 0.0, -1.0, 1.0) * 0.99 * np.finfo(np.float64).max
    with pytest.raises(ValueError, match="amplifies them past the largest finite value"):
        Bspline(open_space, net).to_periodic()
    with pytest.raises(ValueError, match="exceeds tolerance"):
        Bspline(open_space, net / (2.0 * sums[best])).to_periodic()


def test_a_constant_net_next_to_the_largest_finite_value_converts() -> None:
    """A constant net at ``2^1023`` converts to itself.

    The solve's sums add terms of one sign, which overflowed a solve in the net's own units.
    """
    knots = np.concatenate([np.zeros(3), np.arange(1, 8) / 8, np.ones(3)])
    space = BsplineSpace([BsplineSpace1D(knots, 2)])
    top = 2.0**1023
    got = Bspline(space, np.full((space.num_basis[0], 1), top)).to_periodic().control_points
    np.testing.assert_allclose(got, top, rtol=_TIER, atol=0.0)


def test_a_ghost_knot_rounded_into_the_start_class_is_refused() -> None:
    """A float32 ghost knot that rounds to within the tolerance of the domain start raises.

    The breakpoint ``999.99902`` shifted by the period ``1000 - 1.2727379`` lands within the
    tolerance of the domain start once the period is rounded to float32, so the start's class would
    hold two knots for a seam multiplicity of one, and no periodic space holds that knot vector.
    """
    knots = np.array([1.2727379, 1.2727379, 400.00162, 999.99902, 1000.0, 1000.0], dtype=np.float32)
    space = BsplineSpace([BsplineSpace1D(knots, 1)])
    net = np.ones((space.num_basis[0], 1), dtype=np.float32)
    with pytest.raises(ValueError, match=r"ghost knot .* of the domain start"):
        Bspline(space, net).to_periodic(continuity=0)
