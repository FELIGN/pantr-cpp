"""The rounding error of ``Bspline.elevate_degree`` against an exact elevation, per knot family.

Oracle: :func:`tests.oracles.degree_elevation_exact.elevate`, Piegl and Tiller's algorithm A5.9 run
in exact rationals on the stored knots and control points, which gives the exact elevated control
points ``R c``. pantr reaches them by another route (averages of blossom values formed by knot
insertion), so the oracle is no mirror. That the oracle is the elevation at all is checked here
too: its curve equals the original at points off the knots, both evaluated exactly.

The bound, derived (``u = 2**-53``, the unit roundoff of the working precision, ``double`` for both
storage types; ``gamma_k = k u / (1 - k u)``; Higham, *Accuracy and Stability of Numerical
Algorithms*, 2nd ed., Lemma 3.1 and Lemma 3.3). For an increment of 1 from degree ``p``, each new
control point is ``sum_v r_v F_v / (p + 1)``, with integer weights ``r_v`` summing to ``p + 1``,
each ``F_v`` a blossom value of one polynomial piece. ``F_v`` comes from the piece's ``p + 1``
control points by at most ``p`` knot insertions, each replacing a value by
``beta a + alpha b`` with ``alpha = (x - w0) / (w1 - w0)`` and ``beta = (w1 - x) / (w1 - w0)``
both in ``[0, 1]`` and summing to 1 in exact arithmetic:

- each weight is two subtractions of stored knots and a division, so carries a factor
  ``1 + theta_3``; the two products and the sum add two roundings, so one combination is within
  ``gamma_5 (beta |a| + alpha |b|) <= gamma_5 max(|a|, |b|)`` of ``beta a + alpha b`` computed from
  the same, possibly perturbed, ``a`` and ``b``;
- the exact weights are convex, so an error ``eps`` in the inputs passes through as at most
  ``eps``, and with ``M`` the largest magnitude of the coordinate among the input control points
  ``s`` insertions leave ``eps_s <= (1 + gamma_5) eps_{s-1} + gamma_5 M``, that is
  ``eps_s <= ((1 + gamma_5)**s - 1) M <= gamma_{5s} M <= gamma_{5p} M``;
- the weighted sum of at most ``p + 1`` terms and the division by ``p + 1`` cost each term at most
  ``p + 2`` roundings, so the new control point is within
  ``((1 + gamma_{5p}) (1 + gamma_{p+2}) - 1) M <= gamma_{6p+2} M`` of the exact one.

So ``c(p) eps = gamma_{6p+2}`` with ``eps = 2 u``: ``c(p) = (3p + 1) / (1 - (6p + 2) u)``, linear in
``p`` up to a factor within ``1e-13`` of 1. An increment ``t`` is ``t`` passes, the exact operator
of each nonnegative with unit row sums, so the errors add up to ``gamma_K``,
``K = sum_{k<t} (6 (p + k) + 2) = 6 p t + 3 t**2 - t``. ``float32`` storage rounds the result once
more, adding ``u32 (1 + gamma_K) M`` with ``u32 = 2**-24``.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Final

import numpy as np
import numpy.typing as npt
import pytest

from pantr.bspline import Bspline, BsplineSpace, BsplineSpace1D
from tests.oracles.bspline_exact import exact, homogeneous
from tests.oracles.degree_elevation_exact import elevate

U64: Final = Fraction(1, 2**53)
"""The unit roundoff of ``double``, the kernel's working precision for both storage types."""

U32: Final = Fraction(1, 2**24)
"""The unit roundoff of ``float``, the rounding of a ``float32`` result when stored."""

SEED: Final = 20261211
"""The seed of the random knot family and of every control net here."""

TINY: Final = {np.float64: 1e-9, np.float32: 1e-3}
"""The relative length of the one short interval of the ``tiny`` family, per storage type."""


def _gamma(k: int) -> Fraction:
    """Get ``gamma_k = k u / (1 - k u)`` for ``double``.

    Args:
        k (int): The number of roundings.

    Returns:
        Fraction: ``gamma_k``.
    """
    return k * U64 / (1 - k * U64)


def _bound(degree: int, increment: int, dtype: type[np.floating]) -> Fraction:
    """Get the derived bound on ``|computed - exact| / M`` for one coordinate (module docstring).

    Args:
        degree (int): The original degree ``p``.
        increment (int): The increment ``t``.
        dtype (type[np.floating]): The storage type.

    Returns:
        Fraction: ``gamma_K``, plus ``u32 (1 + gamma_K)`` for ``float32``.
    """
    g = _gamma(6 * degree * increment + 3 * increment**2 - increment)
    return g + U32 * (1 + g) if dtype is np.float32 else g


def _family(name: str, degree: int, dtype: type[np.floating]) -> npt.NDArray[np.float64]:
    """Get a clamped knot vector of one of the knot families issue #163 lists.

    Args:
        name (str): The family.
        degree (int): The degree.
        dtype (type[np.floating]): The storage type (sets the short interval of ``tiny``).

    Returns:
        npt.NDArray[np.float64]: The knot vector.
    """
    p = degree
    ends = ([0.0] * (p + 1), [1.0] * (p + 1))
    if name == "uniform":
        breaks = list(np.linspace(0.0, 1.0, 5))
        return np.array([0.0] * p + breaks + [1.0] * p)
    if name in {"graded_2", "graded_half"}:
        ratio = 2.0 if name == "graded_2" else 0.5
        cumulative = np.cumsum([0.0] + [ratio**k for k in range(8)])
        return np.array([0.0] * p + list(cumulative / cumulative[-1]) + [1.0] * p)
    if name == "simple_knot":
        return np.array([*ends[0], 0.5, *ends[1]])
    if name == "half_multiplicity":
        # One knot of multiplicity floor(p / 2), and at least 1 so that degree 1 has a knot.
        return np.array([*ends[0], *[0.5] * max(1, p // 2), *ends[1]])
    if name == "random":
        interior = np.sort(np.random.default_rng(SEED).uniform(0.0, 1.0, 11))
        return np.array([*ends[0], *interior, *ends[1]])
    assert name == "tiny"
    return np.array([*ends[0], 0.5, 0.5 + TINY[dtype], *ends[1]])


FAMILIES: Final = (
    "uniform",
    "graded_2",
    "graded_half",
    "simple_knot",
    "half_multiplicity",
    "random",
    "tiny",
)
"""The knot families issue #163 lists, by name (see :func:`_family`)."""


def _curve(degree: int, knots: npt.NDArray[np.float64], dtype: type[np.floating]) -> Bspline:
    """Build a curve of random control points in ``[-1, 1]`` on the given knots.

    Args:
        degree (int): The degree.
        knots (npt.NDArray[np.float64]): The knot vector.
        dtype (type[np.floating]): The storage type.

    Returns:
        Bspline: The curve, one coordinate per control point.
    """
    space = BsplineSpace([BsplineSpace1D(knots.astype(dtype), degree)])
    n = space.spaces[0].num_basis
    ctrl = np.random.default_rng(SEED).uniform(-1.0, 1.0, (n, 1)).astype(dtype)
    return Bspline(space, ctrl)


def _check_against_exact(curve: Bspline, increment: int, dtype: type[np.floating]) -> None:
    """Elevate ``curve`` and hold every coefficient to the derived bound against the exact ``R c``.

    Args:
        curve (Bspline): A 1D curve.
        increment (int): The increment.
        dtype (type[np.floating]): The storage type.
    """
    degree = curve.degree[0]
    knots = [exact(k) for k in np.asarray(curve.space.spaces[0].knots).tolist()]
    ctrl = np.asarray(curve.control_points)
    rows = [[exact(v) for v in row] for row in ctrl.tolist()]
    want_knots, want = elevate(knots, degree, rows, increment)

    got = curve.elevate_degree(increment)
    got_knots = [exact(k) for k in np.asarray(got.space.spaces[0].knots).tolist()]
    assert got_knots == want_knots  # bit for bit: copies of the stored knots
    got_ctrl = np.asarray(got.control_points)
    assert got_ctrl.dtype == dtype
    assert got_ctrl.shape == (len(want), ctrl.shape[1])

    scale = max(abs(exact(v)) for v in ctrl.ravel().tolist())
    allowed = _bound(degree, increment, dtype) * scale
    err = max(
        abs(exact(g) - w)
        for g_row, w_row in zip(got_ctrl.tolist(), want, strict=True)
        for g, w in zip(g_row, w_row, strict=True)
    )
    assert err <= allowed, (
        f"degree {degree} +{increment}: error {float(err / scale):.3e} M exceeds the derived "
        f"{float(allowed / scale):.3e} M"
    )


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize(
    ("dtype", "degree"),
    [(np.float64, p) for p in range(1, 31)] + [(np.float32, p) for p in range(1, 21)],
)
def test_elevation_error_is_within_the_derived_bound(
    family: str, dtype: type[np.floating], degree: int
) -> None:
    """Elevating by 1 stays within ``gamma_{6p+2} M`` of the exact elevation (#163)."""
    curve = _curve(degree, _family(family, degree, dtype), dtype)
    _check_against_exact(curve, 1, dtype)


@pytest.mark.parametrize("family", ["uniform", "graded_2", "half_multiplicity", "tiny"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize(("degree", "increment"), [(0, 3), (2, 2), (6, 3), (12, 2)])
def test_elevation_by_more_than_one_stays_within_the_summed_bound(
    family: str, dtype: type[np.floating], degree: int, increment: int
) -> None:
    """An increment ``t`` stays within ``gamma_K M``, ``K = 6 p t + 3 t**2 - t``."""
    knots = _family(family, max(degree, 1), dtype)
    if degree == 0:
        knots = knots[1:-1]  # one end knot per side at degree 0
    curve = _curve(degree, knots, dtype)
    _check_against_exact(curve, increment, dtype)


@pytest.mark.parametrize("family", ["graded_half", "half_multiplicity", "tiny"])
@pytest.mark.parametrize("degree", [1, 3, 5])
def test_the_exact_oracle_is_the_elevation(family: str, degree: int) -> None:
    """The oracle's elevated curve equals the original, both evaluated exactly off the knots."""
    knots = _family(family, degree, np.float64)
    curve = _curve(degree, knots, np.float64)
    ctrl = np.asarray(curve.control_points)
    want_knots, want = elevate(
        [exact(k) for k in knots.tolist()],
        degree,
        [[exact(v) for v in row] for row in ctrl.tolist()],
        1,
    )
    # The oracle's knots and points are exact rationals; the knots are floats (copies), the points
    # need not be, so the elevated curve is summed from the exact rows directly.
    elevated_knots = np.array([float(k) for k in want_knots])
    for x in (0.1, 0.37, 0.5 + 0.25 * TINY[np.float64], 0.61, 0.9):
        want_value = homogeneous([knots], [degree], ctrl, [x], [0])
        basis = homogeneous([elevated_knots], [degree + 1], np.eye(len(want)), [x], [0])
        got_value = sum((b * row[0] for b, row in zip(basis, want, strict=True)), start=Fraction(0))
        assert got_value == want_value[0]


def test_degree_15_reproduction_of_issue_163() -> None:
    """The degree-15 curve of #163 elevates to within the sweep's pointwise bound.

    The bound is ``8 (p + 1) eps max(max|ctrl|, 1)``, the adversarial sweep's evaluation tolerance
    (``_eval_tolerance`` in ``tools/adversarial_sweep/_probes_bspline.py``) at conditioning 1: two
    evaluations of one map by de Boor's recurrence. Before the fix the error was about 3e3 eps in
    ``float64`` and 5e3 eps in ``float32``.
    """
    p = 15
    pts = np.array([0, 0.13, 0.37, 0.5, 0.61, 0.87, 1.0]) * 5.0
    for dtype in (np.float64, np.float32):
        knots = np.concatenate([[0.0] * p, np.linspace(0.0, 5.0, 5), [5.0] * p]).astype(dtype)
        space = BsplineSpace([BsplineSpace1D(knots, p)])
        rng = np.random.default_rng(20260814)
        ctrl = rng.uniform(-1, 1, (space.spaces[0].num_basis, 2)).astype(dtype)
        b = Bspline(space, ctrl)
        e = b.elevate_degree(1)
        x = pts.astype(dtype)
        err = float(np.abs(e.evaluate(x) - b.evaluate(x)).max())
        eps = float(np.finfo(dtype).eps)
        allowed = 8 * (p + 1) * eps * max(float(np.abs(ctrl).max()), 1.0)
        assert err <= allowed, f"{np.dtype(dtype).name}: {err:.3e} > {allowed:.3e}"
