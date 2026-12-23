"""The exact-elevation machinery shared by the degree elevation accuracy tests.

Not collected (no ``test_`` prefix). The knot families, the control nets, the exact oracle and the
check that holds a computed elevation to its derived bound against it, used by
``tests/test_degree_elevation_accuracy.py`` (the bound per knot family),
``tests/test_degree_elevation_oracle_guard.py`` (the oracle is the elevation, and a disagreement is
blamed on the right side) and ``tests/test_degree_elevation_range.py`` (the ends of the floating
point range); ``tests/test_degree_elevation.py`` takes from it the bound's count and the bound of a
periodic direction. The names keep the leading underscore they had as one module's helpers.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Final

import numpy as np
import numpy.typing as npt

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


SEAM_S_SQUARED: Final = {1: Fraction(1, 2), 2: Fraction(3, 4), 3: Fraction(3, 2)}
"""``S**2`` of the seam block of a uniform periodic vector, per ``g = p + 1 - m``.

The table of "The seam block of a uniform vector" in ``design/degree_elevation_error_bound.md``.
"""


KNOT_SEED: Final = 20261211
"""The seed of the knot draws of the ``random`` and ``random_full`` families."""

CTRL_SEED: Final = 20261214
"""The seed of every control net and sign pattern here.

It differs from ``KNOT_SEED`` so that the first draws of a net are not the knots.
"""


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


def _roundings(degree: int, increment: int) -> int:
    """Get ``K = 6 p t + 3 t**2 - t``, the roundings counted for an increment ``t`` from ``p``.

    Args:
        degree (int): The original degree ``p``.
        increment (int): The increment ``t``.

    Returns:
        int: ``K``.
    """
    return 6 * degree * increment + 3 * increment**2 - increment


def _gamma(k: int, unit: Fraction = U64) -> Fraction:
    """Get ``gamma_k = k u / (1 - k u)``.

    Args:
        k (int): The number of roundings.
        unit (Fraction): The unit roundoff ``u``. Defaults to that of ``double``.

    Returns:
        Fraction: ``gamma_k``.
    """
    return k * unit / (1 - k * unit)


def _sqrt_up(x: Fraction) -> Fraction:
    """Get a rational above ``sqrt(x)``, within ``2**-63`` of it.

    Args:
        x (Fraction): A nonnegative number.

    Returns:
        Fraction: The rounded-up square root.
    """
    return Fraction(math.isqrt(math.ceil(x * 4**64)) + 1, 2**64)


def _periodic_bound(
    degree: int, multiplicity: int, increment: int, dtype: type[np.floating]
) -> Fraction:
    """Get ``B``: a periodic direction's elevation is within ``B M`` of the exact one.

    The Statement of "Periodic directions" in ``design/degree_elevation_error_bound.md``, the
    square roots rounded up. The caller must meet its hypotheses, which nothing here checks: among
    them, the stored knots of the space and of the result repeat exactly, and the breakpoints are
    uniform, every one of multiplicity ``m``.

    Args:
        degree (int): The original degree ``p``, at least 1.
        multiplicity (int): The multiplicity ``m`` of every breakpoint, in ``[1, p]``.
        increment (int): The increment ``t``, at least 1.
        dtype (type[np.floating]): The storage type.

    Returns:
        Fraction: ``B``.

    Raises:
        ValueError: If ``g = p + 1 - m`` is not 1, 2 or 3, or ``t < p - 2 m``: the document's table
            of the seam block is stated for the others only.
    """
    p, m, t = degree, multiplicity, increment
    g = p + 1 - m
    if g not in SEAM_S_SQUARED or t < p - 2 * m:
        raise ValueError(f"no S**2 in the table of the seam block for p={p}, m={m}, t={t} (g={g})")
    single = dtype is np.float32
    f, u_t = (1, U32) if single else (0, U64)
    a1 = _gamma(6 * p + 1 + f, u_t)
    a2 = _gamma(_roundings(p, t))
    if single:
        a2 = a2 * (1 + u_t) + u_t
    a = a1 + a2 + a1 * a2
    alpha = _gamma(5 * (p + t) + f, u_t)
    q = g * (15 * g + 55) // 2
    solve = _gamma(q + g + 1) * (1 + alpha)
    s_row = g * _sqrt_up(2 * SEAM_S_SQUARED[g])  # S sqrt(2) g
    s_col = _sqrt_up(2 * g * SEAM_S_SQUARED[g])  # S sqrt(2 g)
    d = s_row * (alpha + solve)
    b0 = (s_col * (a + alpha + _gamma(q) * (1 + a)) + s_row * solve) / (1 - d)
    return b0 * (1 + u_t) + u_t if single else b0


def _allowed(
    degree: int, increment: int, dtype: type[np.floating], scale: Fraction, want: Fraction
) -> Fraction:
    """Get the derived bound on ``|computed - exact|`` (design/degree_elevation_error_bound.md).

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
