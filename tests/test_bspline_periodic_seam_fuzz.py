"""Seeded fuzz of the seam check that closes a refined periodic B-spline again.

``elevate_degree``, ``reduce_degree`` and ``insert_knots`` take a periodic direction to open form,
work on it and convert it back with ``to_periodic_1d``, which refuses a net whose two end control
points differ by more than a round-off floor plus an allowance for stored knots that are periodic
only to rounding ("Function values do not match at the domain endpoints"). For a periodic spline
the space accepted, those two points are the spline's end values over its stored knots, so the
question is whether any accepted spline has end values further apart than that budget.

One does. The space accepts knots that are periodic to its tolerance, and the allowance measures
their periodicity defect ``knots[i + n] - knots[i] - L`` as a difference of rounded doubles, which
can read a defect of up to about one unit in the last place of the period as zero (seen up to
0.75 of one, not bounded). Narrow intervals next to the seam amplify such a defect by the
reciprocal of their width, so the stored spline's seam is open far beyond the floor while the
allowance is zero. Every such refusal the fuzz has met is in ``float64``; none in ``float32``,
whose knots differ exactly in double in the cases tried (not shown in general).
``test_narrow_seam_intervals_with_a_sub_ulp_defect_close_again`` pins a minimal such input, in
``xfail(strict=True)`` as the known-bug regressions are: when the allowance sees the defect, the
three operations return and the marker goes. The fuzz should then meet no seam refusal at all,
and `_explained`, its tests, the per-operation pin of the seam message and the slow sweep's
assertion that it meets the defect should go with the bug: kept, `_explained` would class a
regression of the fix as explained. The counts print with their seed: run with ``-rP`` to see
them on a pass.

The fuzz draws periodic spaces over random cycles of breakpoints (degrees 1 to 6, ``float32`` and
``float64``, ``snap_knots`` either way, domains at the origin or offset by up to ``1e6``, seam
knots within a few units in the last place or within a narrow interval of the seam, interior
knots a few units in the last place apart), random control nets scaled from the square root of
the dtype's smallest normal to that of its largest (about ``1e-150`` to ``1e150`` for ``float64``,
``1e-19`` to ``1e19`` for ``float32``, whose range stops short of the wider one), unit scale
included, rational or not, and runs the three operations on each. It counts each operation's
outcome by its error message, numbers removed, and reports the counts with the seed.

A seam refusal is accepted only where the input explains it (`_explained`): its exact seam gap,
from the oracle, exceeds the budget the check refused it against and accounts for the deviation
the check measured, and lies within the allowance's own bound ``32 degree E M / h`` with the
defect ``E`` taken exactly. Any other seam refusal fails the test. That is a refusal the known
bug does not account for.

Oracle: :mod:`tests.oracles.bspline_exact`, the Cox-de Boor recursion over the stored knots in
exact rational arithmetic, for the two end values of the input; the defect ``E`` in
:class:`fractions.Fraction`. Neither shares code with the library's conversion.

Re-run with another seed or more trials through ``_fuzz``; the default suite runs one seed briefly
and the ``slow`` sweep four seeds at length.
"""

from __future__ import annotations

import collections
import re
import sys
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from pantr.bspline import Bspline, BsplineSpace, BsplineSpace1D
from tests.oracles import bspline_exact

_SEAM_MESSAGE = "Function values do not match at the domain endpoints"
"""The seam check's refusal, as ``to_periodic_1d`` words it."""

_QUICK_SEED = 20261221
_QUICK_TRIALS = 2000
_SLOW_SEEDS = (1, 2, 3, 4)
_SLOW_TRIALS = 10000

_FloatType = type[np.float32] | type[np.float64]


@dataclass(frozen=True)
class _Refusal:
    """A seam refusal the fuzz met, with what reproduces it.

    Attributes:
        trial (int): The trial's index under its seed.
        operation (str): ``elevate``, ``reduce`` or ``insert``.
        knots (npt.NDArray[Any]): The periodic space's stored knots.
        degree (int): Its degree.
        tolerance (float): Its tolerance.
        control_points (npt.NDArray[Any]): The net, homogeneous where rational.
        rational (bool): Whether the spline is rational.
        message (str): The error.
    """

    trial: int
    operation: str
    knots: npt.NDArray[Any]
    degree: int
    tolerance: float
    control_points: npt.NDArray[Any]
    rational: bool
    message: str


def _nudge(x: np.floating, steps: int, up: bool) -> np.floating:
    """Move ``x`` by ``steps`` units in the last place, up or down.

    Args:
        x (np.floating): The start.
        steps (int): How many representable values to move.
        up (bool): Towards ``+inf`` when set, else towards ``-inf``.

    Returns:
        np.floating: The value ``steps`` representable numbers away, in the dtype of ``x``.
    """
    target = x.dtype.type(np.inf if up else -np.inf)
    for _ in range(steps):
        x = np.nextafter(x, target)
    return x


def _random_knots(
    rng: np.random.Generator, dtype: _FloatType, degree: int
) -> tuple[npt.NDArray[Any], str]:
    """Draw a periodic knot vector over a random cycle of breakpoints.

    The domain starts at the origin or at a random offset up to ``1e6`` in modulus, and is at least
    16 units in the last place of its start per breakpoint wide. The cycle holds the seam,
    repeated up to ``degree`` times, and interior breakpoints of multiplicity up to ``degree``,
    drawn in one of four ways: uniformly; some a few units in the last place from either seam end;
    some within a narrow interval of either end; or some a few units in the last place above the
    previous one. The ghost knots are the cycle's images, computed in double and rounded to the
    dtype or computed in the dtype, so they are periodic only to rounding.

    Args:
        rng (np.random.Generator): The source of randomness.
        dtype (_FloatType): The storage type.
        degree (int): The degree.

    Returns:
        tuple[npt.NDArray[Any], str]: The knots, and the way the cycle was drawn.
    """
    count = int(rng.integers(degree + 1, degree + 7))
    start = 0.0 if rng.random() < 1 / 3 else float(rng.choice([-1, 1]) * 10.0 ** rng.uniform(-3, 6))
    ulp = float(np.spacing(dtype(abs(start))))
    length = max(1e-3, 16 * count * ulp) * 10.0 ** rng.uniform(0, 3)
    a = dtype(start)
    b = dtype(a + dtype(length))
    length = float(b) - float(a)
    eps = float(np.finfo(dtype).eps)
    kind = ("uniform", "ulp-near-seam", "narrow-at-seam", "ulp-clusters")[int(rng.integers(4))]
    seam_copies = int(rng.integers(1, degree + 1))
    interior: list[float] = []
    while len(interior) < count - seam_copies:
        special = rng.random() < 0.4
        if kind == "ulp-near-seam" and special:
            from_start = bool(rng.integers(2))
            x = float(_nudge(a if from_start else b, int(rng.integers(1, 9)), from_start)) - float(
                a
            )
        elif kind == "narrow-at-seam" and special:
            width = length * 10.0 ** rng.uniform(np.log10(eps), -2)
            x = width if rng.random() < 0.5 else length - width
        elif kind == "ulp-clusters" and special and interior:
            x = float(
                _nudge(dtype(float(a) + interior[-1]), int(rng.integers(1, 17)), True)
            ) - float(a)
        else:
            x = rng.random() * length
        interior += [x] * int(rng.integers(1, degree + 1))
    cycle = [0.0] * seam_copies + sorted(interior[: count - seam_copies])
    size = count + 2 * degree + 1
    if rng.random() < 0.5:
        knots = np.array(
            [
                float(a) + cycle[(i - degree) % count] + ((i - degree) // count) * length
                for i in range(size)
            ],
            dtype=np.float64,
        ).astype(dtype)
    else:
        base = np.array([dtype(float(a) + c) for c in cycle], dtype=dtype)
        knots = np.array(
            [
                base[(i - degree) % count] + dtype((i - degree) // count) * dtype(length)
                for i in range(size)
            ],
            dtype=dtype,
        )
    return knots, kind


def _random_scale(rng: np.random.Generator, dtype: _FloatType) -> float:
    """Draw a control-net scale: unit, an end of the dtype's safe range, or log-uniform within it.

    The range runs from about the square root of the dtype's smallest normal to that of its
    largest, where a product of two magnitudes neither overflows nor underflows.

    Args:
        rng (np.random.Generator): The source of randomness.
        dtype (_FloatType): The storage type.

    Returns:
        float: The scale.
    """
    exponent = 150 if dtype is np.float64 else 19
    kind = int(rng.integers(3))
    if kind == 0:
        return 1.0
    if kind == 1:
        return float(10.0 ** (exponent * rng.choice([-1, 1])))
    return float(10.0 ** rng.uniform(-exponent, exponent))


def _outcome(message: str) -> str:
    """Name an error by its message with every number removed, cut to 60 characters.

    Args:
        message (str): The error message.

    Returns:
        str: ``seam`` for the seam check, else the normalised message.
    """
    if _SEAM_MESSAGE in message:
        return "seam"
    return re.sub(r"[-+]?\d[\d.e+-]*", "#", message)[:60]


_OPERATIONS = ("elevate", "reduce", "insert")
"""The three operations that close a periodic direction again through the seam check."""


def _apply(f: Bspline, operation: str, increment: int, new_knots: npt.NDArray[Any]) -> Bspline:
    """Run one of `_OPERATIONS` on ``f``.

    Args:
        f (Bspline): The spline.
        operation (str): ``elevate`` (by ``increment``), ``reduce`` (by one) or ``insert``
            (``new_knots``).
        increment (int): The degree increment of ``elevate``.
        new_knots (npt.NDArray[Any]): The knots ``insert`` inserts.

    Returns:
        Bspline: The result.

    Raises:
        ValueError: If ``operation`` is not one of `_OPERATIONS`.
    """
    if operation == "elevate":
        return f.elevate_degree(increment)
    if operation == "reduce":
        return f.reduce_degree(1)
    if operation == "insert":
        return f.insert_knots(new_knots)
    raise ValueError(f"unknown operation {operation!r}")


def _fuzz(seed: int, trials: int) -> tuple[collections.Counter[str], list[_Refusal]]:
    """Run the three operations on ``trials`` random periodic splines drawn from ``seed``.

    Args:
        seed (int): The seed of :func:`numpy.random.default_rng`.
        trials (int): How many splines to draw; those the space refuses are counted and
            skipped.

    Returns:
        tuple[collections.Counter[str], list[_Refusal]]: The outcome counts, keyed
        ``"valid"``, ``"valid:<dtype>:<kind>"``, ``"space refused"``, and
        ``"<operation>: <outcome>"``; and every seam refusal.
    """
    rng = np.random.default_rng(seed)
    tally: collections.Counter[str] = collections.Counter()
    refusals: list[_Refusal] = []
    for trial in range(trials):
        dtype: _FloatType = np.float32 if rng.random() < 0.5 else np.float64
        degree = int(rng.integers(1, 7))
        knots, kind = _random_knots(rng, dtype, degree)
        snap = bool(rng.random() < 0.3)
        try:
            space = BsplineSpace1D(knots, degree, periodic=True, snap_knots=snap)
        except ValueError:
            tally["space refused"] += 1
            continue
        rational = bool(rng.random() < 0.25)
        scale = _random_scale(rng, dtype)
        net = rng.standard_normal((space.num_basis, int(rng.integers(1, 4)))) * scale
        if rational:
            weights = rng.uniform(0.5, 2.0, (space.num_basis, 1))
            net = np.hstack([net * weights, weights])
        ctrl = net.astype(dtype)
        f = Bspline(BsplineSpace([space]), ctrl, is_rational=rational)
        tally["valid"] += 1
        tally[f"valid:{dtype.__name__}:{kind}"] += 1
        lo, hi = space.domain
        unique = space.get_unique_knots_and_multiplicity(in_domain=True)[0]
        candidates = (
            _nudge(dtype(lo), 1, True),
            _nudge(dtype(hi), 1, False),
            dtype(lo + (hi - lo) * rng.random()),
            dtype(unique[int(rng.integers(len(unique)))]),
        )
        picks = rng.choice(len(candidates), size=int(rng.integers(1, 4)))
        new_knots = np.array([candidates[i] for i in picks], dtype=dtype)
        increment = int(rng.integers(1, 3))
        for name in _OPERATIONS:
            try:
                _apply(f, name, increment, new_knots)
            except ValueError as error:
                outcome = _outcome(str(error))
                if outcome == "seam":
                    refusals.append(
                        _Refusal(
                            trial,
                            name,
                            space.knots,
                            degree,
                            space.tolerance,
                            ctrl,
                            rational,
                            str(error),
                        )
                    )
                    outcome = f"seam {dtype.__name__}"
            else:
                outcome = "ok"
            tally[f"{name}: {outcome}"] += 1
    return tally, refusals


def _explained(refusal: _Refusal) -> bool:
    """Whether the known defect accounts for a seam refusal.

    The allowance (``periodic_knot_allowance``) bounds the gap the stored knots open at the seam
    by ``32 degree E M / h``: ``E`` the periodicity defect ``max |knots[i + n] - knots[i] - L|``,
    ``M`` the control-point magnitude and ``h`` the smallest gap between knots further apart
    than the space's tolerance. It computes ``E`` in rounded doubles. A refusal is the known
    defect's where, with ``E`` and the seam gap exact:

    - the exact gap alone exceeds the tolerance the check refused against, so the stored knots
      crossed the budget whatever the conversion did;
    - it is at least half the deviation measured, so the conversion's own error is not most of
      what was refused (the half a margin admitted as one);
    - the gap exceeds the bound with the allowance's rounded ``E``, so the allowance as computed
      cannot cover it (a refusal it would cover, were it applied, is another fault);
    - and the gap is within the bound with the exact ``E``, so an allowance reading it exactly
      would have admitted the refusal.

    The deviation and the tolerance are read from the message, at its three significant digits.

    Args:
        refusal (_Refusal): A seam refusal.

    Returns:
        bool: Whether the known defect accounts for it.
    """
    knots, degree = refusal.knots, refusal.degree
    n = len(knots) - 2 * degree - 1
    lo, hi = float(knots[degree]), float(knots[-degree - 1])
    exact = [Fraction(float(k)) for k in knots]
    length = Fraction(hi) - Fraction(lo)
    defect = max(abs(exact[i + n] - exact[i] - length) for i in range(len(knots) - n))
    rounded = max(
        abs((float(knots[i + n]) - float(knots[i])) - (hi - lo)) for i in range(len(knots) - n)
    )
    gaps = [exact[i + 1] - exact[i] for i in range(len(knots) - 1)]
    h = min(g for g in gaps if g > Fraction(refusal.tolerance))
    magnitude = Fraction(float(np.max(np.abs(refusal.control_points))))
    at_lo, at_hi = (
        bspline_exact.homogeneous([knots], [degree], refusal.control_points, [x], [0])
        for x in (lo, hi)
    )
    gap = max(abs(u - v) for u, v in zip(at_lo, at_hi, strict=True))
    found = re.search(r"max deviation ([0-9.e+-]+), tolerance ([0-9.e+-]+)\)", refusal.message)
    assert found is not None, refusal.message
    deviation, budget = (Fraction(float(v)) for v in found.groups())
    bound = 32 * degree * defect * magnitude / h
    as_read = 32 * degree * Fraction(rounded) * magnitude / h
    return gap > budget and deviation <= 2 * gap and as_read < gap <= bound


def _check(seed: int, trials: int) -> list[_Refusal]:
    """Run the fuzz and fail on a seam refusal the known defect does not explain.

    Args:
        seed (int): The seed.
        trials (int): The number of draws.

    Returns:
        list[_Refusal]: The seam refusals met, all explained.
    """
    tally, refusals = _fuzz(seed, trials)
    report = f"seed {seed}, {trials} trials: " + ", ".join(
        f"{key} {count}" for key, count in sorted(tally.items())
    )
    print(report)  # the counts are the experiment's result, kept with their seed
    assert tally["valid"] > 0, report
    unexplained = [r for r in refusals if not _explained(r)]
    assert not unexplained, (
        f"{report}\nseam refusals the knot defect does not explain: "
        + "; ".join(
            f"trial {r.trial} {r.operation} {r.knots.dtype} degree {r.degree} "
            f"tolerance {r.tolerance} rational {r.rational} knots {r.knots.tolist()}: {r.message}"
            for r in unexplained
        )
    )
    return refusals


def test_seam_refusals_are_explained_by_the_knot_defect() -> None:
    """A short run of the fuzz meets no seam refusal its input's knots do not explain."""
    _check(_QUICK_SEED, _QUICK_TRIALS)


def test_an_unexplained_refusal_fails_the_fuzz(monkeypatch: pytest.MonkeyPatch) -> None:
    """The fuzz fails, naming its seed, on a refusal `_explained` rejects.

    The quick run meets seam refusals while the known defect stands, so rejecting each one must
    fail it.
    """
    monkeypatch.setattr(sys.modules[__name__], "_explained", lambda _refusal: False)
    with pytest.raises(AssertionError, match=f"(?s)seed {_QUICK_SEED}.*does not explain"):
        _check(_QUICK_SEED, _QUICK_TRIALS)


@pytest.mark.slow
@pytest.mark.parametrize("seed", _SLOW_SEEDS)
def test_seam_refusals_are_explained_by_the_knot_defect_at_length(seed: int) -> None:
    """The long run of the fuzz meets the known defect, and no seam refusal it does not explain.

    That it meets the defect shows the generator reaches it; remove that assertion with
    `_explained` once the allowance reads the defect.
    """
    assert _check(seed, _SLOW_TRIALS), f"seed {seed}: the known defect was not reached"


def _narrow_seam_spline() -> Bspline:
    """Build a minimal accepted periodic spline the seam check refuses.

    Degree 2 over ``[0, 1]`` with breakpoints ``0``, ``1e-10``, ``0.5`` and ``1 - 1e-10``. The
    ghost knot ``1 + 1e-10`` rounds to ``1 + 1.0000000827e-10``, so the interval after the seam
    is ``8.3e-18`` wider at the end than at the start, a defect below half a unit in the last
    place of the period ``1``; over the intervals of width ``1e-10`` at the seam it opens the
    spline's seam by about ``2e-8``.

    Returns:
        Bspline: A scalar periodic spline with control points ``1, 0, 0, 0``.
    """
    knots = np.array(
        [-0.5, 0.9999999999 - 1.0, 0.0, 1e-10, 0.5, 0.9999999999, 1.0, 1.0 + 1e-10, 1.5]
    )
    space = BsplineSpace1D(knots, 2, periodic=True, snap_knots=False)
    return Bspline(BsplineSpace([space]), np.array([[1.0], [0.0], [0.0], [0.0]]))


def test_the_narrow_seam_spline_is_open_by_its_knots() -> None:
    """The reproduction's seam gap is the stored knots' own, and the open form reproduces it.

    So the refusal below is the budget's, not an error of the conversion to open form.
    """
    f = _narrow_seam_spline()
    space = f.space.spaces[0]
    at_lo, at_hi = (
        bspline_exact.homogeneous([space.knots], [2], f.control_points, [x], [0])[0]
        for x in (0.0, 1.0)
    )
    gap = float(at_lo - at_hi)
    assert 1e-8 < abs(gap) < 1e-7
    opened = f.to_open_bspline().control_points
    # The premise is that the conversion's error is negligible beside the gap: each open end point
    # is a convex combination of unit control points, a few roundings (about 1e-16) from exact.
    np.testing.assert_allclose(float(opened[0, 0] - opened[-1, 0]), gap, rtol=1e-6, atol=0)


_INSERTED = np.array([0.25])
"""The knot inserted into the narrow-seam spline."""


def _narrow_seam_refusal(message: str) -> _Refusal:
    """Build a refusal of the narrow-seam spline carrying ``message``.

    Args:
        message (str): The refusal's message.

    Returns:
        _Refusal: The refusal, its space's stored knots and tolerance included.
    """
    f = _narrow_seam_spline()
    space = f.space.spaces[0]
    return _Refusal(0, "elevate", space.knots, 2, space.tolerance, f.control_points, False, message)


def test_a_refusal_the_knots_do_not_open_is_unexplained() -> None:
    """A refusal over exactly periodic knots is not put down to the knot defect.

    Dyadic breakpoints make the stored knots exactly periodic, so the spline's seam is closed and
    a refusal of it would be the conversion's error: ``_explained`` must reject it.
    """
    knots = np.array([-0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5])
    refusal = _Refusal(
        trial=0,
        operation="elevate",
        knots=knots,
        degree=2,
        tolerance=3.6e-15,
        control_points=np.array([[1.0], [0.0], [0.0], [0.0]]),
        rational=False,
        message=f"{_SEAM_MESSAGE} (max deviation 1.00e-08, tolerance 9.09e-13).",
    )
    assert not _explained(refusal)


@pytest.mark.parametrize(
    ("deviation", "budget", "explained"),
    [
        ("4.10e-08", "1.00e-12", True),
        ("4.30e-08", "1.00e-12", False),
        ("1.00e-06", "1.00e-12", False),
        ("3.00e-08", "1.00e-07", False),
    ],
)
def test_each_clause_of_explained_decides_alone(
    deviation: str, budget: str, explained: bool
) -> None:
    """Each message clause of `_explained` rejects on its own, at its stated boundary.

    The narrow-seam spline's exact gap is ``2.0685e-8``: a deviation up to twice it is accepted
    (``4.10e-08``) and one past it is not (``4.30e-08``, and ``1e-6``); a refused tolerance above
    the gap (``1e-7``) means the conversion, not the knots, crossed it.
    """
    message = f"{_SEAM_MESSAGE} (max deviation {deviation}, tolerance {budget})."
    assert _explained(_narrow_seam_refusal(message)) is explained


def test_a_defect_the_allowance_reads_is_unexplained() -> None:
    """A refusal over knots whose defect the allowance's rounded arithmetic sees is not the bug's.

    The ghost knot after the seam end sits two units in the last place above ``1 + 1e-10``, a
    defect the rounded difference reads (``4.44e-16`` of ``4.52e-16``), so the allowance as
    computed covers the seam gap: a refusal there is another fault. The message passes the other
    clauses.
    """
    ghost = np.nextafter(np.nextafter(1.0 + 1e-10, 2.0), 2.0)
    knots = np.array([1e-10 - 1.0, -0.5, 0.0, 1e-10, 0.5, 1.0, ghost, 1.5])
    rounded = max(abs((knots[i + 3] - knots[i]) - 1.0) for i in range(len(knots) - 3))
    assert rounded > 0
    space = BsplineSpace1D(knots, 2, periodic=True, snap_knots=False)
    refusal = _Refusal(
        0,
        "elevate",
        space.knots,
        2,
        space.tolerance,
        np.array([[1.0], [0.0], [0.0]]),
        False,
        f"{_SEAM_MESSAGE} (max deviation 1.00e-30, tolerance 1.00e-31).",
    )
    assert not _explained(refusal)


@pytest.mark.parametrize("operation", _OPERATIONS)
def test_the_narrow_seam_refusal_is_explained(operation: str) -> None:
    """Each operation refuses the reproduction at the seam, and the refusal is its knots'.

    This pins the error the strict ``xfail`` below expects, which accepts any ``ValueError``.
    """
    f = _narrow_seam_spline()
    with pytest.raises(ValueError, match=_SEAM_MESSAGE) as caught:
        _apply(f, operation, 1, _INSERTED)
    assert _explained(_narrow_seam_refusal(str(caught.value)))


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason="periodic_knot_allowance reads a sub-ulp periodicity defect as zero",
)
@pytest.mark.parametrize("operation", _OPERATIONS)
def test_narrow_seam_intervals_with_a_sub_ulp_defect_close_again(operation: str) -> None:
    """Elevating, reducing or refining the narrow-seam spline returns a periodic spline."""
    f = _narrow_seam_spline()
    g = _apply(f, operation, 1, _INSERTED)
    assert g.space.spaces[0].periodic
