"""The rounding error of ``Bspline.elevate_degree`` against an exact elevation, per knot family.

Oracle: :func:`tests.oracles.degree_elevation_exact.elevate`, Piegl and Tiller's algorithm A5.9 run
in exact rationals on the stored knots and control points, which gives the exact elevated control
points ``R c`` wherever the algorithm is right. pantr reaches them by another route (averages of
blossom values formed by knot insertion), so the oracle is no mirror. That the oracle is the
elevation is checked here too (``curve_defect``: its curve equals the original, evaluated exactly
in every nonempty interval), and on every disagreement with the kernel before the kernel is
blamed; the oracle's docstring lists the vectors where it is not, which no test here uses.

The bound, derived (``u = 2**-53``, the unit roundoff of the working precision, ``double`` for both
storage types; ``gamma_k = k u / (1 - k u)``; Higham, *Accuracy and Stability of Numerical
Algorithms*, 2nd ed., Lemma 3.1 and Lemma 3.3). For an increment of 1 from degree ``p``, each new
control point is ``sum_v r_v F_v / (p + 1)``, with integer weights ``r_v`` summing to ``p + 1``,
each ``F_v`` a blossom value of one polynomial piece. ``F_v`` comes from the piece's ``p + 1``
control points by at most ``p`` knot insertions, each replacing a value by
``beta a + alpha b`` with ``alpha = (x - w0) / (w1 - w0)`` and ``beta = (w1 - x) / (w1 - w0)``
both in ``[0, 1]`` and summing to 1 in exact arithmetic. The kernel shares insertions among the
``F_v`` (``SharedRefinements``, ``include/pantr/bspline/degree.hpp``): a window that has received
the insertions several ``F_v`` have in common is copied, and each copy goes on with its own. A copy
is exact, so the operations that produce one ``F_v`` are those of one sequence of at most ``p``
insertions applied to the piece's control points, in the order the sharing gives; the steps below
hold for any such sequence. They use only that each insertion combines two current values with
weights computed from stored knots, and that every value in the window, in exact arithmetic, is a
convex combination of the piece's control points. The second holds because every knot the kernel
inserts lies in ``[w[p], w[2p-1])`` of the window at its turn, or is the left end ``w[p-1]``, so
every insertion's exact weights are convex, whatever the order:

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

The rounding model ``fl(x op y) = (x op y)(1 + delta)`` holds for results in the normal range.
The weights ``r_v`` sum to ``p + 1``, so the weighted sum would reach ``(p + 1) M``; the kernel
multiplies each ``F_v`` by ``2**-k``, with ``2**k >= p + 1`` (``2**k >= p + t`` at the last step of
an increment ``t``), before weighting and divides the sum by ``(p + 1) 2**-k``. Both are exact for
normal values (a power of 2, and an integer times one), so the count of roundings above is
unchanged, and the sum stays within ``M``: no ``M`` overflows it where ``(1 + gamma_K) M`` is
representable. At the other end the scaled values leave the normal range for ``M`` below
``2**(k - 1022)``, where the bound is not claimed. Products can underflow above that too; with
gradual underflow a product that does is still rounded to the nearest subnormal, and the tests
hold the bound at ``M = 2**(k - 1022)`` itself, but that it holds there for every input is
observed, not derived. Under flush-to-zero or denormals-are-zero such a product becomes zero
instead, and the bound fails at small ``M``: gradual underflow is a hypothesis of the bound, which
nothing checks. The relation ``elevate(2**s c) == 2**s elevate(c)``, exact while every
intermediate is normal, is tested bit for bit at the top of the range and at a bottom derived from
the knot gaps.

So ``c(p) eps = gamma_{6p+2}`` with ``eps = 2 u``: ``c(p) = (3p + 1) / (1 - (6p + 2) u)``, linear in
``p`` up to a factor within ``1e-13`` of 1. An increment ``t`` is ``t`` passes, the exact operator
of each nonnegative with unit row sums, so the errors add up to ``gamma_K``,
``K = sum_{k<t} (6 (p + k) + 2) = 6 p t + 3 t**2 - t``. ``float32`` storage rounds the result
``c`` once more, to nearest with ``u32 = 2**-24``: ``|fl(c) - c| <= u32 |c| + 2**-150`` (the
second term for a subnormal result), ``|c - w| <= gamma_K M`` and ``|c| <= |w| + gamma_K M``, so a
coefficient of exact value ``w`` is within ``gamma_K M (1 + u32) + u32 |w| + 2**-150``.

``M`` is per coordinate, so the nets of rank 3 here scale their columns apart. Scaling the knots
by a power of 2 changes no weight, so the bound holds at every such scale, as it must; shifting
them changes the weights' rounding, and a shifted family holds the bound too.
"""

from __future__ import annotations

from typing import Final

import numpy as np
import pytest

from pantr.bspline import Bspline, BsplineSpace, BsplineSpace1D
from tests._degree_elevation_support import (
    F32_HALF_SUBNORMAL_SPACING,
    FAMILIES,
    MIXED_DEGREES,
    MIXED_FAMILIES,
    _allowed,
    _check_against_exact,
    _curve,
    _deviations,
    _family,
    _space,
)
from tests.oracles.degree_elevation_exact import elevate

REPRODUCTION_SEED: Final = 20260814
"""The seed of the control net of the degree-15 curve of issue #163."""


MAX_FLOAT32_DEGREE: Final = 20
"""The highest degree run in ``float32``; ``float64`` runs to 30 (issue #163)."""


HIGH_DEGREES: Final = (45, 60)
"""The degrees above the grid's 30 that ``HIGH_DEGREE_FAMILIES`` run at."""

HIGH_DEGREE_FAMILIES: Final = ("uniform", "c0", "jump", "half_multiplicity", "mixed_wide")
"""The knot families run at ``HIGH_DEGREES``: smooth, one heavy knot, and two runs side by side."""


FURTHER_CASES: Final = [
    (dtype, family, p)
    for dtype in (np.float64, np.float32)
    for family, degrees in (
        ("random_full", (5, 13, 30)),
        ("tiny_edge", (3, 9, 15, 20)),
        *((f, MIXED_DEGREES) for f in MIXED_FAMILIES),
        *((f, HIGH_DEGREES) for f in HIGH_DEGREE_FAMILIES),
    )
    for p in degrees
    if dtype is np.float64 or p <= MAX_FLOAT32_DEGREE
]
"""``(dtype, family, degree)`` of the cases beyond the grid: full-mantissa random knots, the stress
edge, the mixed multiplicities, and the high degrees (``float64``, past ``MAX_FLOAT32_DEGREE``).
"""


SHIFTS: Final = {np.float64: (2.0**20, 1e6 + 0.1), np.float32: (2.0**6, 64.1)}
"""The offsets added to the knots of the shifted families, per storage type.

A shift ``S`` puts the merge tolerance at ``8 eps (S + 1)``, which the shortest interval of a
shifted family (``2**-12``) must clear, or the space merges it and the family silently becomes
another (``_space`` refuses that). ``float64``: ``2**20`` and ``1e6 + 0.1`` (tolerance under
``1e-8``). ``float32``, whose spacing at ``S`` is ``S 2**-23``: ``2**6`` and ``64.1`` (tolerance
about ``6e-5``, spacing about ``8e-6``). One of each pair is a power of 2, which keeps every knot
exact, and one is not.
"""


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


@pytest.mark.parametrize(("dtype", "family", "degree"), FURTHER_CASES)
def test_elevation_error_is_within_the_derived_bound_on_further_families(
    dtype: type[np.floating], family: str, degree: int
) -> None:
    """The bound holds on full-mantissa random knots, the stress-edge interval, mixed runs, high p.

    ``random_full`` keeps the knot subtractions inexact where the ``random`` grid makes them exact;
    ``tiny_edge`` puts the short interval at ``TINY_EDGE_FACTOR`` merge tolerances; the mixed
    families put two knots of unequal multiplicity above 1 side by side, so that a wrong run count
    or window bookkeeping where two runs meet shows. ``HIGH_DEGREES`` carry five of the families
    to degrees 45 and 60, above the grid's 30, where an
    index or a size that holds up to 30 could still be wrong.

    Args:
        dtype (type[np.floating]): The storage type.
        family (str): The knot family.
        degree (int): The degree.
    """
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


@pytest.mark.parametrize("family", ["uniform", "random", "c0", "jump"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("knot_scale", [2.0**-40, 2.0**40])
@pytest.mark.parametrize("degree", [3, 9, 15])
def test_the_bound_holds_at_any_knot_scale_and_per_coordinate(
    family: str, dtype: type[np.floating], knot_scale: float, degree: int
) -> None:
    """Knots scaled by a power of 2 and coordinates of unequal magnitude keep the bound.

    A kernel comparing knots with an absolute tolerance, or mixing coordinates, fails here and not
    on ``[0, 1]`` with one coordinate.

    Args:
        family (str): The knot family.
        dtype (type[np.floating]): The storage type.
        knot_scale (float): The power of 2 the knots are scaled by.
        degree (int): The degree.
    """
    knots = _family(family, degree, dtype) * knot_scale
    curve = _curve(degree, knots, dtype, columns=(1.0, 2.0**-20, 2.0**20))
    _check_against_exact(curve, 1, dtype)


@pytest.mark.parametrize(
    ("dtype", "shift"),
    [
        pytest.param(dtype, shift, id=f"{np.dtype(dtype).name}-{shift!r}")
        for dtype, shifts in SHIFTS.items()
        for shift in shifts
    ],
)
@pytest.mark.parametrize("family", ["uniform", "graded_2", "half_multiplicity", "random", "c0"])
@pytest.mark.parametrize("degree", [3, 9, 15])
def test_the_bound_holds_when_every_knot_is_shifted(
    family: str, dtype: type[np.floating], shift: float, degree: int
) -> None:
    """Knots offset by a constant keep the bound: every weight is a difference of stored knots.

    Scaling the knots by a power of 2 changes no weight, so it cannot tell a kernel that forms a
    weight from absolute knot values (``x / den - lo / den``) from one that subtracts first. A
    shift can: the absolute values grow while the differences stay, and the first form loses the
    difference to cancellation.

    Args:
        family (str): The knot family.
        dtype (type[np.floating]): The storage type.
        shift (float): The offset added to every knot.
        degree (int): The degree.
    """
    knots = _family(family, degree, dtype) + shift
    curve = _curve(degree, knots, dtype)
    _check_against_exact(curve, 1, dtype)


def test_the_float32_allowance_covers_a_result_rounded_to_a_subnormal() -> None:
    """A result halfway between two ``float32`` subnormals errs by ``2**-150``, which is allowed.

    Degree 1, knots ``[0, 0, 0.5, 1, 1]``, control points ``[2**-149, 0, 2**-110]``: the second new
    control point is exactly ``2**-150``, halfway between ``0`` and the smallest subnormal, so a
    correctly rounded result is off by ``2**-150``. Without the absolute term the allowance
    ``gamma_K M (1 + u32) + u32 |w|`` is about a thousand times smaller, since ``u32 |w|`` is
    relative where ``float32`` has no normal numbers: the correct kernel would fail it. Catches the
    allowance losing the term.
    """
    space = _space(1, np.array([0.0, 0.0, 0.5, 1.0, 1.0]), np.float32)
    curve = Bspline(space, np.array([[2.0**-149], [0.0], [2.0**-110]], dtype=np.float32))

    found, _, _ = _deviations(curve, 1, np.float32, elevate)
    worst = max(found, key=lambda d: d.error)
    allowed = _allowed(1, 1, np.float32, worst.scale, worst.want)

    assert worst.want == F32_HALF_SUBNORMAL_SPACING
    assert worst.error > allowed - F32_HALF_SUBNORMAL_SPACING, "the case no longer needs the term"
    _check_against_exact(curve, 1, np.float32)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_degree_15_reproduction_of_issue_163(dtype: type[np.floating]) -> None:
    """The degree-15 curve of #163 elevates to within the sweep's pointwise bound.

    The bound is ``8 (p + 1) eps max(max|ctrl|, 1)``, the adversarial sweep's evaluation tolerance
    (``_eval_tolerance`` in ``tools/adversarial_sweep/_probes_bspline.py``) at conditioning 1. Its
    factor 8 is the sweep's admitted heuristic (``_ERROR_SAFETY_FACTOR``), not a derived bound. The
    derived worst case of what is asserted, ``e(x) - b(x)``, is larger: the elevation's own error
    plus two evaluations by the Cox-de Boor recurrence, ``gamma_{20 p + 11} M``, which at
    ``p = 15`` is more than the ``128 eps`` allowed here. The test passes because every rounding
    does not go the worst way at once, not because that is excluded; the derived check of the
    elevation is the grid, ``test_elevation_error_is_within_the_derived_bound``. This test keeps
    the reproduction as the issue states it, end to end through evaluation.

    Args:
        dtype (type[np.floating]): The storage type.
    """
    p = 15
    pts = np.array([0, 0.13, 0.37, 0.5, 0.61, 0.87, 1.0]) * 5.0
    knots = np.concatenate([[0.0] * p, np.linspace(0.0, 5.0, 5), [5.0] * p]).astype(dtype)
    space = BsplineSpace([BsplineSpace1D(knots, p)])
    rng = np.random.default_rng(REPRODUCTION_SEED)
    ctrl = rng.uniform(-1, 1, (space.spaces[0].num_basis, 2)).astype(dtype)
    b = Bspline(space, ctrl)
    e = b.elevate_degree(1)
    assert e.degree == (p + 1,)
    assert np.asarray(e.control_points).shape == (len(ctrl) + 4, 2)  # 4 intervals, 1 copy each
    x = pts.astype(dtype)
    err = float(np.abs(e.evaluate(x) - b.evaluate(x)).max())
    eps = float(np.finfo(dtype).eps)
    allowed = 8 * (p + 1) * eps * max(float(np.abs(ctrl).max()), 1.0)
    assert err <= allowed, (
        f"{np.dtype(dtype).name}: {err:.3e} > {allowed:.3e} (seed {REPRODUCTION_SEED})"
    )
