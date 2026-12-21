"""Elevation at the ends of the floating-point range: power-of-two scaling and underflow.

``elevate(2**s c) == 2**s elevate(c)``, bit for bit, at the top of the range and at a bottom
derived from the knot gaps; and the derived bound at the documented underflow threshold.
"""

from __future__ import annotations

import math
from typing import Final

import numpy as np
import numpy.typing as npt
import pytest

from pantr.bspline import Bspline, BsplineSpace
from tests._degree_elevation_support import (
    CTRL_SEED,
    FAMILIES,
    KNOT_SEED,
    _check_against_exact,
    _family,
    _space,
)

RANGE_DEGREES: Final = (7, 8, 10, 15, 16, 31, 32, 60)
"""The degrees of the range tests.

``p + 1`` is a power of 2 at 7, 15 and 31, one past a power of 2 at 8, 16 and 32, and lies between
two at 10; 60 is the largest degree sampled. One past a power of 2 is where the prescale
``2**-k`` needs its last bit: one bit short there, the weighted sum reaches
``(p + 1) 2**-(k - 1) M > M`` and overflows at the top of the range.
"""


TOP_BACKOFF: Final = 2.0**-20
"""How far below the largest finite number the top-of-range data sit.

``M = (1 - 2**-20) max_finite`` keeps ``(1 + gamma_K) M`` finite at every degree of
``RANGE_DEGREES`` (``K = 6 p + 2 <= 362``, so ``gamma_K < 2**-20``), the condition on which the
documented bound promises a finite result.
"""


COLUMN_SPREAD: Final = (0, 37, 101)
"""The binades below the first column at which the other columns of a range test sit.

The columns differ so that a kernel letting one coordinate's magnitude decide another's (a shared
scale, a shared branch) would break the relation in some column; any distinct values serve.
"""


THRESHOLD_FAMILIES: Final = ("uniform", "graded_2", "random", "tiny", "c0")
"""The families the documented underflow threshold is held on."""

THRESHOLD_DEGREES: Final = (3, 7, 15, 31)
"""The degrees the documented underflow threshold is held at."""


def _top_of_range(dtype: type[np.floating]) -> float:
    """Get ``(1 - TOP_BACKOFF)`` times the largest finite number of ``dtype``, a ``dtype`` value.

    Args:
        dtype (type[np.floating]): The storage type.

    Returns:
        float: The magnitude, exactly representable in ``dtype``.
    """
    return float(dtype(float(np.finfo(dtype).max) * (1 - TOP_BACKOFF)))


def _bottom_exponent(knots: npt.NDArray[np.float64], degree: int, dtype: type[np.floating]) -> int:
    """Get ``e``, with ``M = 2**e`` the least magnitude of positive data that keeps all normal.

    ``e = max(minexp64 + j, minexp(dtype)) + 1``, ``j = max(k, ceil(log2(s / h)))``, ``k`` the least
    integer with ``2**k >= p + 1``, ``s`` the span of the stored knots and ``h`` the shortest gap
    between distinct ones; derived in
    ``test_elevation_commutes_with_power_of_two_scaling_at_the_bottom_of_the_range``.

    Args:
        knots (npt.NDArray[np.float64]): The knot vector.
        degree (int): The degree ``p``.
        dtype (type[np.floating]): The storage type.

    Returns:
        int: ``e``.
    """
    stored = np.unique(knots.astype(dtype).astype(np.float64))
    span = float(stored[-1] - stored[0])
    narrowest = float(np.diff(stored).min())
    j = max(degree.bit_length(), math.ceil(math.log2(span / narrowest)))
    return max(int(np.finfo(np.float64).minexp) + j, int(np.finfo(dtype).minexp)) + 1


def _scaled(
    values: npt.NDArray[np.floating], shifts: npt.NDArray[np.int64], dtype: type[np.floating]
) -> npt.NDArray[np.floating]:
    """Get ``values * 2**shifts`` (one shift per column) in ``dtype``, asserting no bit is lost.

    Args:
        values (npt.NDArray[np.floating]): The values, ``(n, columns)``.
        shifts (npt.NDArray[np.int64]): The binary exponent per column.
        dtype (type[np.floating]): The storage type.

    Returns:
        npt.NDArray[np.floating]: The scaled values.
    """
    scaled = np.ldexp(values.astype(np.float64), shifts).astype(dtype)
    back = np.ldexp(scaled.astype(np.float64), -shifts)
    assert np.array_equal(back, values.astype(np.float64)), "the power-of-two scaling lost bits"
    return scaled


def _assert_elevation_commutes_with_scaling(
    space: BsplineSpace, net: npt.NDArray[np.floating], shifts: npt.NDArray[np.int64], what: str
) -> None:
    """Assert ``elevate(net) == 2**shifts * elevate(net * 2**-shifts)``, finite, bit for bit.

    Args:
        space (BsplineSpace): The one-direction space.
        net (npt.NDArray[np.floating]): The control points, at an edge of the range.
        shifts (npt.NDArray[np.int64]): The exponent per column that brings ``net`` to about 1.
        what (str): The case, for the failure message.
    """
    dtype = net.dtype.type

    def elevated(ctrl: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
        return np.asarray(Bspline(space, ctrl).elevate_degree(1).control_points)

    got = elevated(net)
    want = _scaled(elevated(_scaled(net, -shifts, dtype)), shifts, dtype)

    assert np.isfinite(got).all(), f"{what}: a coefficient of the elevation is not finite"
    differ = np.argwhere(got.view(f"u{got.itemsize}") != want.view(f"u{want.itemsize}"))
    first = tuple(differ[0]) if len(differ) else None
    assert not len(differ), (
        f"{what}: {len(differ)} of {got.size} coefficients differ from the scaled elevation "
        f"(knot seed {KNOT_SEED}, control seed {CTRL_SEED}); first at {first}: {got[first]!r} "
        f"against {want[first]!r}"
    )


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("degree", RANGE_DEGREES)
def test_elevation_commutes_with_power_of_two_scaling_at_the_top_of_the_range(
    family: str, dtype: type[np.floating], degree: int
) -> None:
    """Elevating data of magnitude near ``max_finite`` is the scaled elevation of moderate data.

    The relation ``elevate(2**s c) == 2**s elevate(c)``, compared bit for bit, with ``c`` of
    magnitude about 1 and ``2**s c`` of magnitude ``(1 - 2**-20)`` times the largest finite number
    of ``dtype``. The first column has that magnitude and one sign throughout. The weights of a new
    control point sum to ``p + 1``, so a weighted sum formed before the division reaches ``(p + 1)
    M`` there and overflows where the result, within ``M``, is representable; the kernel's prescale
    by ``2**-k`` (``2**k >= p + 1``) keeps it below ``M``, and one bit short of that overflows at
    every degree here. The other columns have mixed signs and magnitudes ``2**-37`` and ``2**-101``
    of the first, so a coordinate whose handling depended on another's, or a branch on the size of
    the data, would break the relation in some column.

    Why bits. Rounding to nearest commutes with multiplication by a power of 2 in every operation
    whose operands and result stay normal and finite, and the weights depend on the knots alone,
    which are not scaled; so the two runs are the same operations on operands scaled by ``2**s``.
    One binary fixes the path (contraction, vector width, order of a sum) at build time and no
    value chooses a branch. That is an exact property of one implementation, not the bit-identity
    between implementations or builds that ``ST-bit-identity-is-not-a-criterion`` refuses, which
    the rest of this file holds to derived tolerances. ``p + 1`` is a power of 2 at 7, 15 and 31,
    where the prescaled sum reaches ``M`` exactly; 60 is the largest degree sampled.

    Args:
        family (str): The knot family.
        dtype (type[np.floating]): The storage type.
        degree (int): The degree.
    """
    space = _space(degree, _family(family, degree, dtype), dtype)
    shape = (space.spaces[0].num_basis, len(COLUMN_SPREAD))
    rng = np.random.default_rng(CTRL_SEED)
    amplitudes = np.array([math.ldexp(_top_of_range(dtype), -s) for s in COLUMN_SPREAD])
    signs = rng.choice([-1.0, 1.0], size=shape)
    magnitudes = rng.uniform(0.5, 1.0, shape)
    signs[:, 0] = 1.0
    magnitudes[:, 0] = 1.0
    net = (signs * magnitudes * amplitudes).astype(dtype)
    shifts = np.array([math.frexp(a)[1] for a in amplitudes], dtype=np.int64)

    _assert_elevation_commutes_with_scaling(
        space, net, shifts, f"{np.dtype(dtype).name} {family} p={degree}, top of the range"
    )


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("degree", RANGE_DEGREES)
def test_elevation_commutes_with_power_of_two_scaling_at_the_bottom_of_the_range(
    family: str, dtype: type[np.floating], degree: int
) -> None:
    """Elevating positive data at the least magnitude that keeps every intermediate normal.

    The relation of the top of the range, at ``M = 2**e`` with ``e`` derived below, so that both
    runs sit where the relation is exact and a kernel that scales by more than it needs (a prescale
    longer than ``2**-k``) turns an intermediate subnormal and breaks it. The columns sit at ``M``,
    ``2**37 M`` and ``2**101 M``, the data uniform in ``[M/2, M]``.

    The derivation, for ``float64``. With positive data in ``[M/2, M]`` every Boehm combination is
    a convex combination of values in ``[M/2 (1 - eps), M (1 + eps)]``, ``eps`` a few roundings:
    nothing cancels, and every blossom value ``F`` is at least ``M/2 (1 - eps)``. A weight is 0,
    whose product is the exact 0, or at least ``h / s (1 - 2 u)``, since its numerator is at least
    the shortest gap ``h`` between distinct stored knots and its denominator at most their span
    ``s``; so a product of a weight and a value is at least ``(h / s) M/2 (1 - eps)**2``. The
    prescaled values ``2**-k F`` are at least ``2**-k M/2 (1 - eps)``, and the weighted sum and
    the division only grow them. Every intermediate is therefore at least ``2**-j M/2 (1 -
    eps)**2``, with ``j = max(k, ceil(log2(s / h)))``. At ``M = 2**(j - 1021)`` that is
    ``2**-1022 (1 - eps)**2``, the smallest normal ``double`` less the factor ``(1 - eps)**2``,
    which a value is below only where the narrowest weight meets data at the very bottom of
    ``[M/2, M]`` and every rounding goes down; the seeded data does not do that (observed, not
    derived). The floor sits at that exponent and no higher because a kernel whose prescale is one
    bit longer than ``2**-k`` puts every intermediate one binade lower, subnormal at it, and breaks
    the relation there, which a floor one binade higher would not show. For a ``float32`` net the
    kernel still works in ``double``, 896 binades lower, and the floor that binds is the final
    rounding to ``float32``: results at least ``M/2 (1 - eps)`` are normal there for
    ``M = 2**(-126 + 1)``, with the same factor. ``h`` and ``s`` are read from the stored knots
    (``_bottom_exponent``).

    Args:
        family (str): The knot family.
        dtype (type[np.floating]): The storage type.
        degree (int): The degree.
    """
    knots = _family(family, degree, dtype)
    space = _space(degree, knots, dtype)
    floor = _bottom_exponent(knots, degree, dtype)
    shape = (space.spaces[0].num_basis, len(COLUMN_SPREAD))
    amplitudes = np.array([math.ldexp(1.0, floor + s) for s in COLUMN_SPREAD])
    net = (np.random.default_rng(CTRL_SEED).uniform(0.5, 1.0, shape) * amplitudes).astype(dtype)
    shifts = np.array([math.frexp(a)[1] for a in amplitudes], dtype=np.int64)

    _assert_elevation_commutes_with_scaling(
        space,
        net,
        shifts,
        f"{np.dtype(dtype).name} {family} p={degree}, bottom of the range (M = 2**{floor})",
    )


@pytest.mark.parametrize("family", THRESHOLD_FAMILIES)
@pytest.mark.parametrize("degree", THRESHOLD_DEGREES)
def test_the_bound_holds_at_the_documented_underflow_threshold(family: str, degree: int) -> None:
    """At ``M = 2**(k - 1022)``, ``k`` the least integer with ``2**k >= p + 1``, the bound holds.

    The documented condition for ``float64`` with gradual underflow (``Bspline.elevate_degree``):
    at it the error against the exact elevation stays within ``gamma_K M``. Subnormal intermediates
    occur here (a product of a weight and ``M`` is subnormal whenever the weight is small enough,
    at any ``M``), so this holds the claim that they do not break the bound: each adds at most
    ``2**-1075`` absolutely, absorbed by the slack of ``gamma_K``'s count over the roundings
    reached. The data are uniform in ``[-1, 1]``, scaled so the largest magnitude is ``M`` exactly.

    Args:
        family (str): The knot family.
        degree (int): The degree.
    """
    threshold = math.ldexp(1.0, degree.bit_length() - 1022)
    space = _space(degree, _family(family, degree, np.float64), np.float64)
    data = np.random.default_rng(CTRL_SEED).uniform(-1.0, 1.0, (space.spaces[0].num_basis, 1))
    curve = Bspline(space, data / np.abs(data).max() * threshold)
    assert np.abs(np.asarray(curve.control_points)).max() == threshold

    _check_against_exact(curve, 1, np.float64)
