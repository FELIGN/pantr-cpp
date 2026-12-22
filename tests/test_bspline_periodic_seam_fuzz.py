"""Seeded fuzz of the seam check that closes a refined periodic B-spline again.

``elevate_degree``, ``reduce_degree`` and ``insert_knots`` take a periodic direction to open form,
work on it and convert it back with ``to_periodic_1d``, which refuses a net whose two end control
points differ by more than a round-off floor plus an allowance for stored knots that are periodic
only to rounding ("Function values do not match at the domain endpoints"). For a periodic spline
the space accepted, those two points are the spline's end values over its stored knots, so the
question is whether any accepted spline has end values further apart than that budget. None should.

The hard case is a periodicity defect ``knots[i + n] - knots[i] - L`` of the stored knots below one
unit in the last place of the period, which a difference of rounded doubles can read as zero. Narrow
intervals next to the seam amplify it by the reciprocal of their width, so the stored spline's seam
is open far beyond the floor, and an allowance that misses the defect refuses the spline.
``test_narrow_seam_intervals_with_a_sub_ulp_defect_close_again`` pins a minimal such input.

The fuzz draws periodic spaces over random cycles of breakpoints (degrees 1 to 6, ``float32`` and
``float64``, ``snap_knots`` either way, domains at the origin or offset by up to ``1e6``, seam
knots within a few units in the last place or within a narrow interval of the seam, interior
knots a few units in the last place apart), random control nets scaled from the square root of
the dtype's smallest normal to that of its largest (about ``1e-150`` to ``1e150`` for ``float64``,
``1e-19`` to ``1e19`` for ``float32``, whose range stops short of the wider one), unit scale
included, rational or not, and runs the three operations on each. It counts each operation's
outcome by its error message, numbers removed, and reports the counts with the seed.

Any seam refusal fails the test. The other refusals are counted, not judged.

Oracle for the pinned input: :mod:`tests.oracles.bspline_exact`, the Cox-de Boor recursion over the
stored knots in exact rational arithmetic, which shares no code with the library's conversion.

Re-run with another seed or more trials through ``_fuzz``; the default suite runs one seed briefly
and the ``slow`` sweep four seeds at length.
"""

from __future__ import annotations

import collections
import re
import sys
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


def _fuzz(seed: int, trials: int) -> tuple[collections.Counter[str], list[str]]:
    """Run the three operations on ``trials`` random periodic splines drawn from ``seed``.

    Args:
        seed (int): The seed of :func:`numpy.random.default_rng`.
        trials (int): How many splines to draw; those the space refuses are counted and
            skipped.

    Returns:
        tuple[collections.Counter[str], list[str]]: The outcome counts, keyed
        ``"valid"``, ``"valid:<dtype>:<kind>"``, ``"space refused"``, and
        ``"<operation>: <outcome>"``; and a description of every seam refusal.
    """
    rng = np.random.default_rng(seed)
    tally: collections.Counter[str] = collections.Counter()
    refusals: list[str] = []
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
                        f"trial {trial} {name} {dtype.__name__} degree {degree} "
                        f"tolerance {space.tolerance} rational {rational} "
                        f"knots {space.knots.tolist()}: {error}"
                    )
                    outcome = f"seam {dtype.__name__}"
            else:
                outcome = "ok"
            tally[f"{name}: {outcome}"] += 1
    return tally, refusals


def _check(seed: int, trials: int) -> None:
    """Run the fuzz and fail on any seam refusal.

    Args:
        seed (int): The seed.
        trials (int): The number of draws.
    """
    tally, refusals = _fuzz(seed, trials)
    report = f"seed {seed}, {trials} trials: " + ", ".join(
        f"{key} {count}" for key, count in sorted(tally.items())
    )
    print(report)  # the counts are the experiment's result, kept with their seed
    assert tally["valid"] > 0, report
    assert not refusals, f"{report}\nseam refusals of valid splines: " + "; ".join(refusals)


def test_no_valid_periodic_spline_is_refused_at_the_seam() -> None:
    """A short run of the fuzz meets no seam refusal."""
    _check(_QUICK_SEED, _QUICK_TRIALS)


@pytest.mark.slow
@pytest.mark.parametrize("seed", _SLOW_SEEDS)
def test_no_valid_periodic_spline_is_refused_at_the_seam_at_length(seed: int) -> None:
    """The long run of the fuzz meets no seam refusal."""
    _check(seed, _SLOW_TRIALS)


def test_the_fuzz_fails_on_a_seam_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    """The fuzz reports a refusal of the seam check, which it knows by its message.

    Every operation is replaced by closing an open spline whose end values are 0 and 1, so the
    refusal comes from the library and a change of its wording fails here, instead of filing the
    fuzz's refusals under another outcome.
    """
    space = BsplineSpace1D(np.array([0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0]), 2)
    opened = Bspline(BsplineSpace([space]), np.array([[0.0], [0.0], [0.0], [1.0]]))

    def refuse(*_args: object) -> Bspline:
        return opened.to_periodic()

    monkeypatch.setattr(sys.modules[__name__], "_apply", refuse)
    with pytest.raises(AssertionError, match="seam refusals of valid splines"):
        _check(_QUICK_SEED, 20)


def _narrow_seam_spline() -> Bspline:
    """Build a minimal periodic spline whose narrow seam amplifies a sub-ulp knot defect.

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


def _exact_values(f: Bspline, pts: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Evaluate a scalar non-rational spline over its stored knots, exactly, rounded once.

    Args:
        f (Bspline): A 1D scalar B-spline.
        pts (npt.NDArray[np.float64]): Points of its domain.

    Returns:
        npt.NDArray[np.float64]: The values, ``(len(pts),)``.
    """
    space = f.space.spaces[0]
    return np.array(
        [
            float(
                bspline_exact.homogeneous(
                    [space.knots], [space.degree], f.control_points, [float(x)], [0]
                )[0]
            )
            for x in pts
        ]
    )


def _seam_gap(f: Bspline) -> float:
    """Get ``f(a) - f(b)`` over the stored knots, ``[a, b]`` the domain of ``f``.

    Args:
        f (Bspline): A 1D scalar periodic B-spline.

    Returns:
        float: The gap, from `_exact_values`.
    """
    at_lo, at_hi = _exact_values(f, np.array(f.space.spaces[0].domain, dtype=np.float64))
    return float(at_lo - at_hi)


def test_the_narrow_seam_spline_is_open_by_its_knots() -> None:
    """The pinned spline's seam gap is the stored knots' own, and the open form reproduces it.

    So what the seam check has to allow is the knots' gap, not an error of the conversion to open
    form.
    """
    f = _narrow_seam_spline()
    gap = _seam_gap(f)
    assert 1e-8 < abs(gap) < 1e-7
    opened = f.to_open_bspline().control_points
    # The premise is that the conversion's error is negligible beside the gap: each open end point
    # is a convex combination of unit control points, a few roundings (about 1e-16) from exact.
    np.testing.assert_allclose(float(opened[0, 0] - opened[-1, 0]), gap, rtol=1e-6, atol=0)


_INSERTED = np.array([0.25])
"""The knot inserted into the narrow-seam spline."""

_POINTS = np.linspace(0.0, 1.0, 101)
"""Where a result over the narrow-seam spline's domain is compared with it, both ends included."""


@pytest.mark.parametrize("operation", _OPERATIONS)
def test_narrow_seam_intervals_with_a_sub_ulp_defect_close_again(operation: str) -> None:
    """Elevating, reducing or refining the narrow-seam spline returns a periodic spline."""
    f = _narrow_seam_spline()
    g = _apply(f, operation, 1, _INSERTED)
    assert g.space.spaces[0].periodic


@pytest.mark.parametrize("operation", ["elevate", "insert"])
def test_the_closed_narrow_seam_spline_keeps_its_values(operation: str) -> None:
    """Elevation and insertion give the input's function, up to its own seam gap at the ends.

    Tolerance: the ``atol=1e-12`` of the periodic refinement and elevation tests, plus, at the two
    ends, the exact seam gap of the input, which a result closed at the seam need not reproduce.
    Closing the seam moves the function only over the intervals of width ``1e-10`` beside it, which
    hold none of the other points.
    """
    f = _narrow_seam_spline()
    g = _apply(f, operation, 1, _INSERTED)
    error = np.abs(
        np.asarray(g.evaluate(_POINTS), dtype=np.float64).reshape(-1) - _exact_values(f, _POINTS)
    )
    assert float(np.max(error[1:-1])) <= 1e-12
    assert float(np.max(error[[0, -1]])) <= 1e-12 + abs(_seam_gap(f))


def test_the_derivative_of_a_rational_narrow_seam_spline_closes_again() -> None:
    """A rational spline over the narrow-seam knots has a periodic derivative.

    The quotient rule's net is closed through the same seam check with the same allowance, so the
    knots' sub-ulp defect must not refuse it either.
    """
    scalar = _narrow_seam_spline()
    weights = np.array([[1.0], [1.5], [0.75], [1.25]])
    net = np.hstack([scalar.control_points * weights, weights])
    f = Bspline(scalar.space, net, is_rational=True)
    assert f.derivative(0).space.spaces[0].periodic


def test_reducing_the_narrow_seam_spline_stays_near_it() -> None:
    """The reduction to degree 1 is an approximation within the bar the suite holds it to.

    Half the spline's magnitude, as ``test_maximally_smooth_periodic_spline_reduces``
    (``tests/test_degree_reduction.py``) asserts for the same degrees: an observed envelope, not a
    derived bound. The round trip below is the sharp statement.
    """
    f = _narrow_seam_spline()
    want = _exact_values(f, _POINTS)
    got = np.asarray(f.reduce_degree(1).evaluate(_POINTS), dtype=np.float64).reshape(-1)
    assert float(np.max(np.abs(got - want))) < 0.5 * float(np.max(np.abs(want)))


def test_reducing_the_elevated_narrow_seam_spline_recovers_it() -> None:
    """Elevating and then reducing gives the narrow-seam spline back.

    Tolerance: the ``atol=1e-11`` of ``TestBsplineReduceDegreePeriodic``'s round trips, plus the
    input's exact seam gap as above: closing the seam moves the control points next to it by a part
    of that gap, which the splines of those tests do not have.
    """
    f = _narrow_seam_spline()
    g = f.elevate_degree(1).reduce_degree(1)
    assert g.degree == f.degree
    assert g.space.spaces[0].periodic
    np.testing.assert_allclose(
        np.asarray(g.evaluate(_POINTS), dtype=np.float64).reshape(-1),
        _exact_values(f, _POINTS),
        rtol=0.0,
        atol=1e-11 + abs(_seam_gap(f)),
    )
