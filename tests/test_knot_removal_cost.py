"""Removing many knots costs time linear in the number of intervals (issues #195 and #208).

``reduce_degree`` on a C^2 spline removes one knot copy per breakpoint after the Bezier-form
reduction, and ``remove_knots`` removes one value per call of the single-knot removal. Each removal
is local, ``O(degree^2)`` per coordinate, so the whole is linear in the intervals at fixed degree;
it was quadratic while every removal classified, copied and shifted the whole knot vector and net.
"""

import os
import time
from collections.abc import Callable

import numpy as np
import pytest

import pantr
from pantr.bspline import (
    Bspline,
    BsplineSpace,
    BsplineSpace1D,
    create_uniform_open_knots,
    create_uniform_periodic_knots,
)
from tests.test_periodic_projection_memory import _TIME_RATIO_LIMIT

_SPAN_SECONDS = 16.0 / 64.0
"""The CPU time one timing spans: 16 ticks of Windows' process clock (about 1/64 s).

A timing is off by less than one tick, so over 16 ticks by under 1/16 of itself, and a ratio of two
by under 1/8: inside the gap between ``_TIME_RATIO_LIMIT`` and the linear ratio 2."""

_MAX_CALLS = 100_000
"""Calls one timing may run before a clock that does not advance is reported."""

_ROUNDS = 5
"""Rounds of timings, each timing both sizes in turn; the fastest per size counts, what a shared
host adds being never negative."""

_SMALL = 4000
"""Intervals of the smaller spline. At this size the quadratic removal took far longer than the rest
of each call, so its share ``q`` in ``_TIME_RATIO_LIMIT``'s terms was well above 1."""


def _seconds_per_call(call: Callable[[], object]) -> float:
    """Return one timing of ``call``, in CPU seconds per call.

    CPU time of this process, so a busy host that delays the call does not add to it. The timing
    runs ``call`` until ``_SPAN_SECONDS`` of CPU time have passed and divides by the number of
    calls, so a call shorter than the clock's tick does not read as 0 s.

    Raises:
        RuntimeError: If the clock has not passed the span after ``_MAX_CALLS`` calls.
    """
    start = time.process_time()
    calls = 0
    elapsed = 0.0
    while elapsed < _SPAN_SECONDS:
        if calls == _MAX_CALLS:
            msg = f"the CPU clock passed {elapsed} s in {calls} calls"
            raise RuntimeError(msg)
        call()
        calls += 1
        elapsed = time.process_time() - start
    return elapsed / calls


def _fastest_seconds(calls: list[Callable[[], object]]) -> list[float]:
    """Return the fastest timing of each of ``calls`` over ``_ROUNDS`` rounds, on one thread.

    Each round times every call in turn, so a change of the host's load, which inflates CPU time
    too (a process on the core's other hardware thread slows every instruction), reaches each of
    them rather than one call's block of timings alone.

    Raises:
        RuntimeError: As ``_seconds_per_call``.
    """
    best = [float("inf")] * len(calls)
    with pantr.num_threads(1):
        for _ in range(_ROUNDS):
            for i, call in enumerate(calls):
                best[i] = min(best[i], _seconds_per_call(call))
    return best


def _c2_cubic(n: int, *, periodic: bool) -> Bspline:
    """Return the issue's C^2 cubic of ``n`` intervals, open or periodic, in the plane.

    The control points are uniform draws from the fixed seed 7, as in the issue's reproduction.
    """
    if periodic:
        knots = create_uniform_periodic_knots(n, 3, continuity=2)
    else:
        knots = create_uniform_open_knots(n, 3, continuity=2)
    space_1d = BsplineSpace1D(knots, 3, periodic=periodic)
    ctrl = np.random.default_rng(7).random((space_1d.num_basis, 2))
    return Bspline(BsplineSpace([space_1d]), ctrl)


def _remove_every_interior_knot(f: Bspline, tol: float | None = None) -> Callable[[], object]:
    """Return a call removing each interior knot value of ``f`` once, by default at ``tol=None``.

    The random control points make no knot removable, so every value runs the whole test of its
    first copy, the change bound included, and the spline comes back unchanged.
    """
    unique, _ = f.space.spaces[0].get_unique_knots_and_multiplicity(in_domain=True)
    interior = unique[1:-1]
    return lambda: f.remove_knots(interior, num=1, tol=tol)


def _remove_inserted_paired_knots(n: int) -> Callable[[], object]:
    """Return a call removing, by default, one copy of each knot of a net of close pairs.

    An open cubic of about ``n`` intervals whose interior knots come in pairs ``1e-4`` of a cell
    apart, each inserted once more. About half the inserted copies are decided at the scale of the
    whole net (issue #208), which was read again for each. ``snap_knots=False`` keeps the knots as
    built.
    """
    degree = 3
    pairs = n // 2
    h = 1.0 / (pairs + 1)
    left = np.arange(1, pairs + 1) * h
    interior = np.sort(np.concatenate([left, left + 1.0e-4 * h]))
    knots = np.concatenate([np.zeros(degree + 1), interior, np.ones(degree + 1)])
    num_basis = knots.size - degree - 1
    greville = np.array([knots[i + 1 : i + degree + 1].mean() for i in range(num_basis)])
    ctrl = np.stack(
        [np.cos(3.0 * greville + k) + 0.5 * greville * (k + 1) for k in range(3)], axis=1
    )
    space = BsplineSpace([BsplineSpace1D(knots, degree, snap_knots=False)])
    f = Bspline(space, ctrl).insert_knots(interior)
    return lambda: f.remove_knots(interior, num=1)


def _reduce_degree(f: Bspline) -> Callable[[], object]:
    """Return a call reducing the degree of ``f`` by one: a copy goes at every breakpoint."""
    return lambda: f.reduce_degree(1)


_CASES: dict[str, Callable[[int], Callable[[], object]]] = {
    "reduce_degree_open": lambda n: _reduce_degree(_c2_cubic(n, periodic=False)),
    "reduce_degree_periodic": lambda n: _reduce_degree(_c2_cubic(n, periodic=True)),
    "remove_knots": lambda n: _remove_every_interior_knot(_c2_cubic(n, periodic=False)),
    "remove_knots_explicit_tol": lambda n: _remove_every_interior_knot(
        _c2_cubic(n, periodic=False), tol=1.0e-9
    ),
    "remove_knots_paired": _remove_inserted_paired_knots,
}
"""For each operation, a factory from the interval count to the call to time."""


@pytest.mark.skipif(
    "PYTEST_XDIST_WORKER" in os.environ,
    reason="as test_periodic_elevation_runs_in_linear_time: workers sharing the cores spread the "
    "ratio of a linear time past _TIME_RATIO_LIMIT; it runs where the suite runs serially",
)
@pytest.mark.parametrize("case", sorted(_CASES))
def test_removal_cost_is_linear_in_the_intervals(case: str) -> None:
    """Doubling the intervals less than triples the time of the removals.

    Linear time doubles it and quadratic time quadruples it; ``_TIME_RATIO_LIMIT`` sits between
    them. The ratio is measured, never a time.
    """
    t_small, t_large = _fastest_seconds([_CASES[case](_SMALL), _CASES[case](2 * _SMALL)])
    ratio = t_large / t_small
    assert ratio < _TIME_RATIO_LIMIT, (
        f"{2 * _SMALL} intervals took {t_large:.3g} s, {ratio:.2f}x the {t_small:.3g} s of "
        f"{_SMALL} (bar {_TIME_RATIO_LIMIT}x)"
    )
