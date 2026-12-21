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
hold for any such sequence, since they use only that each insertion combines two current values
with weights computed from stored knots, and that in exact arithmetic, after the insertions the
kernel makes, each of a knot ``x`` in ``[w[p], w[2p-1])`` of the window at its turn (the left end
``w[p-1]`` for the missing copy of the smallest value), so with convex weights, every value in the
window is a blossom value of the piece, a convex combination of its control points:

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

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Final

import numpy as np
import numpy.typing as npt
import pytest

from pantr.bspline import Bspline, BsplineSpace, BsplineSpace1D
from tests.oracles.bspline_exact import exact
from tests.oracles.degree_elevation_exact import curve_defect, elevate

type OracleFn = Callable[
    [Sequence[Fraction], int, Sequence[Sequence[Fraction]], int],
    tuple[list[Fraction], list[list[Fraction]]],
]
"""An exact elevation: ``(knots, degree, control point rows, increment)`` to ``(knots, rows)``."""

U64: Final = Fraction(1, 2**53)
"""The unit roundoff of ``double``, the kernel's working precision for both storage types."""

U32: Final = Fraction(1, 2**24)
"""The unit roundoff of ``float``, the rounding of a ``float32`` result when stored."""

F32_HALF_SUBNORMAL_SPACING: Final = Fraction(1, 2**150)
"""Half the spacing of the ``float32`` subnormals, ``2**-149``.

Below its smallest normal number a correctly rounded ``float32`` errs by at most this, an absolute
amount, where above it the error is relative to the value (``U32``).
"""

KNOT_SEED: Final = 20261211
"""The seed of the knot draws of the ``random`` and ``random_full`` families."""

CTRL_SEED: Final = 20261214
"""The seed of every control net and sign pattern here.

It differs from ``KNOT_SEED`` so that the first draws of a net are not the knots.
"""

REPRODUCTION_SEED: Final = 20260814
"""The seed of the control net of the degree-15 curve of issue #163."""

RANDOM_GRID_BITS: Final = 12
"""The ``random`` family's knots are multiples of ``2**-RANDOM_GRID_BITS``.

Their subtractions are exact and the rationals of the exact oracle stay small, which is most of the
cost of the grid at degree 30. ``random_full``, ``graded_2``, ``graded_half`` and ``tiny`` keep
full-mantissa knots, so the subtraction roundings the bound counts stay exercised.
"""

TINY: Final = {np.float64: 1e-9, np.float32: 1e-3}
"""The relative length of the one short interval of the ``tiny`` family, per storage type."""

KNOT_MERGE_SAFETY: Final = 2
"""``knot_merge_safety`` of ``include/pantr/bspline/knots.hpp``."""

STRICT_EPS_FACTOR: Final = 4
"""``strict_eps_factor`` of ``include/pantr/tolerance.hpp``: ``get_strict`` is this many ``eps``."""

TINY_EDGE_FACTOR: Final = 16
"""The short interval of ``tiny_edge``, in merge tolerances.

A space keeps two knots apart from 1.5 merge tolerances and merges them at 1 or less (measured at
degree 9, in both storage types); 16 is a margin above that edge, and leaves room for the knots' own
rounding. The weights of an insertion are small there, which the ``tiny`` family's interval (far
above the tolerance) does not reach.
"""

MAX_FLOAT32_DEGREE: Final = 20
"""The highest degree run in ``float32``; ``float64`` runs to 30 (issue #163)."""

FAMILIES: Final = (
    "uniform",
    "graded_2",
    "graded_half",
    "simple_knot",
    "half_multiplicity",
    "random",
    "tiny",
    "c0",
    "jump",
)
"""The knot families issue #163 lists, and two at multiplicity ``p`` and ``p + 1``, by name."""

MIXED_FAMILIES: Final = ("mixed_low", "mixed_descending", "mixed_wide")
"""Two interior knots ``0.25^m1`` and ``0.5^m2`` of different multiplicities above 1.

``(m1, m2)`` is ``(2, 3)``, ``(3, 2)`` and ``(p // 2, p // 2 + 1)`` (at least ``(2, 3)``). They hold
the kernel's bookkeeping where two runs of equal knots meet in one new control point's knots, which
none of the nine does. The exact oracle must be the elevation on each. It is not on some vectors
where a knot is followed by one of at least two more copies, from degree 10 (measured;
``tests/oracles/degree_elevation_exact.py`` lists them): no pair here has ``m2 >= m1 + 2``, and
``test_the_exact_oracle_is_the_elevation`` holds the oracle exact on each of them.
"""

MIXED_DEGREES: Final = (2, 3, 4, 5, 6, 8, 11, 14, 17, 20, 25, 30)
"""The degrees of the mixed families: below and above degree 10, where the wrong region begins."""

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

ORACLE_CASES: Final = [(f, p) for f in FAMILIES for p in (1, 2, 3, 5, 8, 13, 21)] + [
    (f, p) for f in MIXED_FAMILIES for p in MIXED_DEGREES
]
"""``(family, degree)`` at which the exact oracle is held to be the elevation."""

SHIFTS: Final = {np.float64: (2.0**20, 1e6 + 0.1), np.float32: (2.0**6, 64.1)}
"""The offsets added to the knots of the shifted families, per storage type.

A shift ``S`` puts the merge tolerance at ``8 eps (S + 1)``, which the shortest interval of a
shifted family (``2**-12``) must clear, or the space merges it and the family silently becomes
another (``_space`` refuses that). ``float64``: ``2**20`` and ``1e6 + 0.1`` (tolerance under
``1e-8``). ``float32``, whose spacing at ``S`` is ``S 2**-23``: ``2**6`` and ``64.1`` (tolerance
about ``6e-5``, spacing about ``8e-6``). One of each pair is a power of 2, which keeps every knot
exact, and one is not.
"""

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

PERTURBATION: Final = Fraction(1, 2**30)
"""The error, in units of ``M``, put into a row on purpose to test the oracle guard.

Far above ``gamma_K`` for the degree used (``K = 20`` at degree 3, so about ``2e-15``), so the
disagreement is beyond the bound.
"""


def _roundings(degree: int, increment: int) -> int:
    """Get ``K = 6 p t + 3 t**2 - t``, the roundings counted for an increment ``t`` from ``p``.

    Args:
        degree (int): The original degree ``p``.
        increment (int): The increment ``t``.

    Returns:
        int: ``K``.
    """
    return 6 * degree * increment + 3 * increment**2 - increment


def _gamma(k: int) -> Fraction:
    """Get ``gamma_k = k u / (1 - k u)`` for ``double``.

    Args:
        k (int): The number of roundings.

    Returns:
        Fraction: ``gamma_k``.
    """
    return k * U64 / (1 - k * U64)


def _allowed(
    degree: int, increment: int, dtype: type[np.floating], scale: Fraction, want: Fraction
) -> Fraction:
    """Get the derived bound on ``|computed - exact|`` for one coefficient (module docstring).

    Args:
        degree (int): The original degree ``p``.
        increment (int): The increment ``t``.
        dtype (type[np.floating]): The storage type.
        scale (Fraction): ``M``, the largest magnitude of the coordinate among the control points.
        want (Fraction): The exact coefficient ``w``.

    Returns:
        Fraction: ``gamma_K M``; for ``float32``, ``gamma_K M (1 + u32) + u32 |w| + 2**-150``. The
        last term is half a subnormal spacing: below its smallest normal number a correctly rounded
        ``float32`` errs by an absolute ``2**-150`` at most, not by ``u32 |value|``.
    """
    g = _gamma(_roundings(degree, increment)) * scale
    if dtype is np.float32:
        return g * (1 + U32) + U32 * abs(want) + F32_HALF_SUBNORMAL_SPACING
    return g


def _merge_tolerance(dtype: type[np.floating]) -> float:
    """Get the tolerance a space merges the knots of ``[0, 1]`` within, ``8 eps``.

    The factor is ``knot_merge_safety * strict_eps_factor`` (``include/pantr/bspline/knots.hpp``),
    times the knot scale, 1 on ``[0, 1]``.

    Args:
        dtype (type[np.floating]): The storage type.

    Returns:
        float: The tolerance.
    """
    return KNOT_MERGE_SAFETY * STRICT_EPS_FACTOR * float(np.finfo(dtype).eps)


def _family(name: str, degree: int, dtype: type[np.floating]) -> npt.NDArray[np.float64]:
    """Get a clamped knot vector of one of the families (the nine, or a further one) by name.

    Args:
        name (str): The family.
        degree (int): The degree.
        dtype (type[np.floating]): The storage type (sets the short interval of ``tiny`` and
            ``tiny_edge``).

    Returns:
        npt.NDArray[np.float64]: The knot vector.
    """
    p = degree
    if name == "uniform":
        interior = list(np.linspace(0.0, 1.0, 5)[1:-1])
    elif name in {"graded_2", "graded_half"}:
        ratio = 2.0 if name == "graded_2" else 0.5
        cumulative = np.cumsum([0.0] + [ratio**k for k in range(8)])
        interior = list(cumulative[1:-1] / cumulative[-1])
    elif name == "simple_knot":
        interior = [0.5]
    elif name == "half_multiplicity":
        # One knot of multiplicity floor(p / 2), and at least 1 so that degree 1 has a knot.
        interior = [0.5] * max(1, p // 2)
    elif name in {"c0", "jump"}:
        # One knot of multiplicity p (continuous) or p + 1 (discontinuous), beside a simple one.
        interior = [0.25] + [0.5] * (p if name == "c0" else p + 1)
    elif name == "random":
        # Twelve intervals: eleven distinct multiples of the grid, strictly inside (0, 1).
        grid = np.random.default_rng(KNOT_SEED).choice(
            np.arange(1, 2**RANDOM_GRID_BITS), size=11, replace=False
        )
        interior = list(np.sort(grid) / 2**RANDOM_GRID_BITS)
    elif name == "random_full":
        # Eleven interior knots, five from degree 30: the exact oracle's rationals grow with both,
        # and five still separate a kernel that amplifies rounding from the bound.
        count = 5 if p >= 30 else 11
        interior = list(np.sort(np.random.default_rng(KNOT_SEED).uniform(0.0, 1.0, count)))
    elif name == "tiny":
        interior = [0.5, 0.5 + TINY[dtype]]
    elif name == "tiny_edge":
        interior = [0.5, 0.5 + TINY_EDGE_FACTOR * _merge_tolerance(dtype)]
    elif name == "mixed_low":
        interior = [0.25] * 2 + [0.5] * 3
    elif name == "mixed_descending":
        interior = [0.25] * 3 + [0.5] * 2
    else:
        assert name == "mixed_wide"
        m1 = max(2, p // 2)
        interior = [0.25] * m1 + [0.5] * (m1 + 1)
    return np.array([0.0] * (p + 1) + interior + [1.0] * (p + 1))


def _space(degree: int, knots: npt.NDArray[np.float64], dtype: type[np.floating]) -> BsplineSpace:
    """Build the one-direction space of a knot vector stored in ``dtype``.

    Args:
        degree (int): The degree.
        knots (npt.NDArray[np.float64]): The knot vector.
        dtype (type[np.floating]): The storage type.

    Returns:
        BsplineSpace: The space.
    """
    stored = knots.astype(dtype)
    space = BsplineSpace([BsplineSpace1D(stored, degree)])
    # A merged knot would turn a family into another one with nothing failing.
    assert np.array_equal(np.asarray(space.spaces[0].knots), stored)
    return space


def _curve(
    degree: int,
    knots: npt.NDArray[np.float64],
    dtype: type[np.floating],
    columns: tuple[float, ...] = (1.0,),
) -> Bspline:
    """Build a curve of random control points on the given knots, column ``j`` in ``[-s_j, s_j]``.

    Args:
        degree (int): The degree.
        knots (npt.NDArray[np.float64]): The knot vector.
        dtype (type[np.floating]): The storage type.
        columns (tuple[float, ...]): The scale ``s_j`` of each coordinate. Defaults to one of 1.

    Returns:
        Bspline: The curve, its control points drawn from ``CTRL_SEED``.
    """
    space = _space(degree, knots, dtype)
    n = space.spaces[0].num_basis
    rng = np.random.default_rng(CTRL_SEED)
    ctrl = (rng.uniform(-1.0, 1.0, (n, len(columns))) * np.array(columns)).astype(dtype)
    return Bspline(space, ctrl)


def _exact_inputs(curve: Bspline) -> tuple[list[Fraction], list[list[Fraction]]]:
    """Get the stored knots and control points of a 1D curve as exact fractions.

    Args:
        curve (Bspline): A 1D curve.

    Returns:
        tuple[list[Fraction], list[list[Fraction]]]: The knots and the control point rows.
    """
    knots = [exact(k) for k in np.asarray(curve.space.spaces[0].knots).tolist()]
    rows = [[exact(v) for v in row] for row in np.asarray(curve.control_points).tolist()]
    return knots, rows


@dataclass(frozen=True, kw_only=True)
class _Deviation:
    """How far one computed coefficient is from its exact value.

    Attributes:
        coefficient (int): The index of the new control point.
        column (int): The coordinate.
        error (Fraction): ``|computed - exact|``, in exact arithmetic.
        scale (Fraction): ``M`` of the coordinate: its largest magnitude among the old points.
        want (Fraction): The exact coefficient.
    """

    coefficient: int
    column: int
    error: Fraction
    scale: Fraction
    want: Fraction


def _deviations(
    curve: Bspline, increment: int, dtype: type[np.floating], oracle: OracleFn
) -> tuple[list[_Deviation], list[Fraction], list[list[Fraction]]]:
    """Elevate ``curve`` and measure every coefficient against the oracle's exact ``R c``.

    The knots of the result (bit for bit: copies of the stored ones), its shape and its dtype are
    asserted on the way.

    Args:
        curve (Bspline): A 1D curve.
        increment (int): The increment.
        dtype (type[np.floating]): The storage type.
        oracle (OracleFn): The exact elevation.

    Returns:
        tuple[list[_Deviation], list[Fraction], list[list[Fraction]]]: The deviations, and the
        oracle's knots and rows.
    """
    knots, rows = _exact_inputs(curve)
    want_knots, want = oracle(knots, curve.degree[0], rows, increment)

    got = curve.elevate_degree(increment)
    got_knots = [exact(k) for k in np.asarray(got.space.spaces[0].knots).tolist()]
    assert got_knots == want_knots
    got_ctrl = np.asarray(got.control_points)
    assert got_ctrl.dtype == dtype
    assert got_ctrl.shape == (len(want), len(rows[0]))

    found = []
    for j in range(len(rows[0])):
        scale = max(abs(row[j]) for row in rows)
        for i, (g_row, w_row) in enumerate(zip(got_ctrl.tolist(), want, strict=True)):
            err = abs(exact(g_row[j]) - w_row[j])
            found.append(_Deviation(coefficient=i, column=j, error=err, scale=scale, want=w_row[j]))
    return found, want_knots, want


def _check_against_exact(
    curve: Bspline, increment: int, dtype: type[np.floating], *, oracle: OracleFn = elevate
) -> None:
    """Elevate ``curve`` and hold every coefficient to the derived bound against the exact ``R c``.

    On a coefficient beyond the bound the oracle is checked before the kernel is blamed: an
    elevated curve that differs from the original, both evaluated exactly, is no elevation
    whatever the kernel did (``ORD-check-the-oracle-when-a-test-fails``). Free on a passing run.

    Args:
        curve (Bspline): A 1D curve.
        increment (int): The increment.
        dtype (type[np.floating]): The storage type.
        oracle (OracleFn): The exact elevation. Defaults to Piegl and Tiller's A5.9, exactly.

    Raises:
        AssertionError: If a coefficient is beyond its derived bound; the message says whether the
            oracle is the elevation at the sampled points.
    """
    degree = curve.degree[0]
    found, want_knots, want = _deviations(curve, increment, dtype, oracle)
    for dev in found:
        allowed = _allowed(degree, increment, dtype, dev.scale, dev.want)
        if dev.error <= allowed:
            continue
        where = (
            f"{np.dtype(dtype).name} degree {degree} +{increment}, coefficient {dev.coefficient} "
            f"of column {dev.column} (knot seed {KNOT_SEED}, control seed {CTRL_SEED})"
        )
        knots, rows = _exact_inputs(curve)
        defect = curve_defect(knots, rows, want_knots, want)
        if defect != 0:
            raise AssertionError(
                f"{where}: the oracle is not the elevation here: its elevated curve differs from "
                f"the original by {float(defect / dev.scale):.3e} M, exactly, so the disagreement "
                f"of {float(dev.error / dev.scale):.3e} M with the kernel is not round-off. Do not "
                "change the kernel to match it."
            )
        raise AssertionError(
            f"{where}: error {float(dev.error / dev.scale):.3e} M exceeds the derived "
            f"{float(allowed / dev.scale):.3e} M (gamma_K M, K = {_roundings(degree, increment)}; "
            "float32 adds its own rounding)"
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


@pytest.mark.parametrize(("family", "degree"), ORACLE_CASES)
def test_the_exact_oracle_is_the_elevation(family: str, degree: int) -> None:
    """The oracle's elevated curve equals the original, both evaluated exactly off the knots.

    An equality in exact rationals, not a tolerance. It is what lets a family stand on the oracle,
    the mixed ones above all, which sit near the region where the oracle is not the elevation.
    Costs one exact evaluation per knot interval and curve, beside the oracle's own run.

    Args:
        family (str): The knot family.
        degree (int): The degree.
    """
    curve = _curve(degree, _family(family, degree, np.float64), np.float64)
    knots, rows = _exact_inputs(curve)
    want_knots, want = elevate(knots, degree, rows, 1)

    assert curve_defect(knots, rows, want_knots, want) == 0


@pytest.mark.parametrize(
    ("degree", "m1", "m2"), [(10, 1, 3), (11, 1, 4), (12, 1, 5), (14, 2, 5), (20, 3, 9)]
)
def test_the_oracle_is_not_the_elevation_where_its_docstring_says(
    degree: int, m1: int, m2: int
) -> None:
    """``curve_defect`` sees a real wrong oracle, not only a perturbed row.

    Interior knots ``0.25^m1, 0.5^m2``: vectors of the region the oracle's docstring records
    (``tests/oracles/degree_elevation_exact.py``). A family placed there would test round-off
    against a wrong value. If the oracle is ever repaired this fails, and that docstring and the
    mixed families here are to be revisited.

    Args:
        degree (int): The degree.
        m1 (int): The multiplicity of the knot at 0.25.
        m2 (int): The multiplicity of the knot at 0.5.
    """
    knots = np.array([0.0] * (degree + 1) + [0.25] * m1 + [0.5] * m2 + [1.0] * (degree + 1))
    exact_knots, rows = _exact_inputs(_curve(degree, knots, np.float64))
    want_knots, want = elevate(exact_knots, degree, rows, 1)

    assert curve_defect(exact_knots, rows, want_knots, want) != 0


def test_an_oracle_that_is_not_the_elevation_is_named_as_the_fault() -> None:
    """An oracle row perturbed on purpose is reported as the oracle's fault, not the kernel's.

    Catches the check that, on a disagreement, blames the kernel for an error that is the
    oracle's: the failure that has a maintainer change a correct kernel to match a wrong oracle.
    """
    degree = 3
    curve = _curve(degree, _family("uniform", degree, np.float64), np.float64)

    def perturbed(
        knots: Sequence[Fraction],
        degree: int,
        rows: Sequence[Sequence[Fraction]],
        increment: int,
    ) -> tuple[list[Fraction], list[list[Fraction]]]:
        new_knots, new_rows = elevate(knots, degree, rows, increment)
        new_rows[3] = [v + PERTURBATION for v in new_rows[3]]
        return new_knots, new_rows

    with pytest.raises(AssertionError, match="the oracle is not the elevation"):
        _check_against_exact(curve, 1, np.float64, oracle=perturbed)


def test_a_kernel_error_is_not_blamed_on_a_correct_oracle(monkeypatch: pytest.MonkeyPatch) -> None:
    """A kernel result perturbed on purpose is reported as the kernel's, with the oracle correct.

    The other half of the guard: it must not hand every failure to the oracle. The kernel is what
    is replaced, at the boundary of the check; the oracle is the real one.

    Args:
        monkeypatch (pytest.MonkeyPatch): Replaces ``Bspline.elevate_degree`` for the test.
    """
    degree = 3
    curve = _curve(degree, _family("uniform", degree, np.float64), np.float64)
    real = Bspline.elevate_degree

    def perturbed(self: Bspline, degree_increments: int | Sequence[int]) -> Bspline:
        elevated = real(self, degree_increments)
        ctrl = np.array(elevated.control_points)
        ctrl[3] += float(PERTURBATION)
        return Bspline(elevated.space, ctrl)

    monkeypatch.setattr(Bspline, "elevate_degree", perturbed)

    with pytest.raises(AssertionError, match="exceeds the derived") as caught:
        _check_against_exact(curve, 1, np.float64)
    assert "oracle" not in str(caught.value)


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
