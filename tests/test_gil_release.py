"""Long compiled calls release the GIL, so other Python threads run meanwhile; short ones keep it.

Each long case runs one call long enough to take a visible time while a second thread, the ticker,
wakes every millisecond and records when it ran. The test counts the ticks strictly inside the call
and finds the longest gap between them, and passes a try that shows at least ``_N_MIN`` ticks with
no gap past ``_gap_limit``.

What a held GIL allows. Compiled code that holds the GIL lets no other thread run, so the ticker
cannot tick while it runs. It gets in only at a bytecode boundary of the Python around the compiled
call: at the start, if its wake is already pending, and at the end, when the GIL it has waited for
is handed over before the try ends. After a tick it sleeps a wake period, longer than that Python
takes, so there is usually no second tick at either end, and a held call shows ``_HELD_TICKS``
ticks, whatever its duration. That is not a bound on the count: the calling thread then waits for
the GIL back, and where the operating system deschedules it meanwhile, or a tracer such as coverage
lengthens the Python around the call, the ticker wakes again and again before the call resumes, a
tick per wake, as many as the wait is long. All of those ticks come after the compiled call has
returned, so the ticker was silent throughout it: a held call leaves one gap of nearly its whole
duration, however many ticks bunch behind it, and the gap is what the judgement reads beside the
count. ``_N_MIN`` is four times ``_HELD_TICKS``, a heuristic margin, not derived, for the Python
between the compiled stretches: a thread waiting for the GIL gets it from running bytecode once per
switch interval, so that Python yields about one tick per switch interval and a wake, and the
margin lets through a held call whose Python part is shorter than about thirty milliseconds.

What a released call shows, and the floor. The ticker wakes every ``p``, a wake period and the
machine's oversleep, except that a loaded or shared host deschedules it for a stall ``S`` that no
wake period predicts (the CI runners of #109 do, for tens of milliseconds). Both are measured in the
same session, on a control that certainly does not hold the GIL: a sleeping call under the same
ticker (``_control``). ``S`` is the largest gap over several tries and ``p`` the median gap. A
released call of duration ``D`` with one stall of at most ``S`` in it shows about ``(D - S) / p``
ticks, so a try tells only if ``D`` is at least ``S + _TICK_MARGIN * _N_MIN * p`` (``_floor``, and
never under ``_MIN_DURATION``): then it shows ``_TICK_MARGIN * _N_MIN`` ticks, twice what the test
asks for. The factor ``_TICK_MARGIN`` is a heuristic, not derived: the control is one finite sample
of a stall with a tail, so it leaves room for a second stall of the size of ``_N_MIN`` wakes and
bounds no more. The floor grows with one stall, not with a multiple of it, which is what lets a call
of a few hundred milliseconds, all that the cases' memory and doubling caps allow, tell on a runner
whose stalls run to many wake periods.

What a released call's gap is, and the limit. Its longest gap is a stall of the machine, or a
serial part of the call: the Python around the compiled call, and any compiled stretch that keeps
the GIL beside those that release it. ``_gap_limit`` is the larger of two terms, one for each. For
the stall, the floor: ``S`` and the room the tick margin leaves for a second one, so a gap longer
than the floor is longer than the control and its margin explain. For the serial part,
``_HOLD_SHARE`` of the try, a heuristic, not derived: measured on the cases, a released call's gap
stays well under half of a try that is not barely over the floor, where the floor term governs,
and a held call leaves a gap of nearly the whole, so a half stands between the two. A try whose
gap passes the limit does not show a release, whatever the ticks behind the gap, and a call that
holds the GIL for most of its try is judged blocked.

What the control cannot see. A sleeping call leaves its core free, so the control measures what the
host does to the ticker, not what a call that keeps cores busy does to it. Where every core is busy,
the ticker can get none for most of a released call, and the floor does not cover that: on the
Windows wheel runner a stdlib call releasing the GIL on every CPU starved it, and so did the
parallel suite around this test, probably for the same reason (#17), which is why the wheel job
runs the test alone.

What it gives up. The criterion asks for ``_N_MIN`` ticks and a gap under the limit, not for ticks
throughout. A call that releases the GIL for only part of its duration passes if that part is long
enough to show them and the rest is under the limit. The test shows that a call releases the GIL,
not that it releases it for all of its work. For the same reason each case builds its input outside
the timed call: a NumPy generator releases the GIL while it fills an array, so ticks drawn there
would count for the call. The one exception is ``quasi_interpolate_bspline``, which samples the
user's function, Python, inside the call itself.

How long a call takes depends on the machine, by far more for one bound by memory, whose speed
follows the cache, so no fixed input is long enough on every machine: each case builds its input at
a scale, starts at one where the call is already above the work at which the binding releases the
GIL (``gil_release_min_ops`` in ``bindings/src/arrays.hpp``), or builds a high-degree exact
reduction operator the process table does not hold yet, and is grown on the machine that runs it
until the call is long enough to tell, which is at least the floor.

The cases cover the Bezier operations that reach the thread pool, the reductions and fits that run
exact or dense solves, the grids' serial passes over their cells, and the B-spline refinements,
modifications and CAD constructions. ``l2_project_bspline`` releases it too but is absent: its
sum-factorised solves are short beside sampling the user's function, so the call does not tell a
held GIL from a released one.

A short call keeps the GIL: releasing it while another thread is CPU-bound costs the caller about
one switch interval before it gets the GIL back, which is far more than the call itself.
"""

from __future__ import annotations

import hashlib
import itertools
import math
import os
import statistics
import sys
import threading
import time
import tracemalloc
from collections.abc import Callable, Iterable, Iterator
from typing import Any, NamedTuple, NoReturn, cast

import numpy as np
import numpy.typing as npt
import pytest

from pantr._ext import ext
from pantr._testing import oslo_rows, reduction_cache_clear
from pantr.bezier import Bezier, fit_bezier
from pantr.bspline import (
    Bspline,
    BsplineSpace,
    BsplineSpace1D,
    create_uniform_space,
    fit_bspline,
    quasi_interpolate_bspline,
)
from pantr.cad import (
    create_coons_surface,
    create_coons_volume,
    create_revolution,
    create_ruled,
    join,
    make_compat,
)
from pantr.geometry import AABB
from pantr.grid import cell_quadrature, partition_grid, uniform_grid
from pantr.quad import gauss_legendre_quadrature
from tests.test_bincoeff_envelope import ELEVATION_LIMIT_MSG

_WAKE_PERIOD = 0.001
_MIN_DURATION = 0.02  # the floor never goes under this: a shorter call is within a few wakes
# What a held GIL usually allows (module docstring): a tick at each end of the compiled call.
_HELD_TICKS = 2
# A try passes with at least this many ticks: four times what a held GIL usually allows, a heuristic
# margin, not derived, for the Python between the compiled stretches of a call.
_N_MIN = 4 * _HELD_TICKS
# A try tells only if it is long enough for this many times ``_N_MIN`` ticks after the control's
# stall: a heuristic, not derived (module docstring), over one finite sample of a stall with a tail.
_TICK_MARGIN = 2
# A try may leave the ticker silent for this share of its duration, or for the floor if longer: the
# share a released call's serial parts may hold the GIL for, a heuristic, not derived (module
# docstring). A held call leaves a gap of nearly the whole try, whatever ticks bunch behind it.
_HOLD_SHARE = 0.5
# A long case is grown until one try lasts one and a half times the floor: a heuristic margin, not
# derived, so that a later try, run only when the ones before it failed, and which a drop in the
# machine's load can make faster, stays above the floor; one that falls below it costs a doubling.
# Each doubling past the floor costs a try and an input of the larger scale (#143).
_TARGET_FACTOR = 1.5
# A case is judged on at most this many tries at a scale; one is made only while every telling try
# before it failed: a heuristic, not derived, against a stall that takes one try's ticks.
_TRIES = 3
# The control: this many sleeping calls of this duration under the ticker, each long beside the
# wake period, so that its sample of stalls is of the size of a case's try: a heuristic, not
# derived. Their largest gap is the stall, their median gap the period.
_CONTROL_DURATION = 0.1
_CONTROL_TRIES = 5
# Growth doubles the scale at most this often: a heuristic bound, not derived, on how much faster
# than the machine the cases were sized on another may run them. It catches a case whose call does
# not lengthen with its scale, and bounds what the memory cap below cannot see.
_MAX_DOUBLINGS = 6
# The memory tracemalloc sees, NumPy's buffers and Python's objects, that a case may reach while its
# input is built and its call runs: a heuristic cap, not derived, small beside a CI runner's memory
# with a worker per CPU each at it. It does not see the library's own allocations: its copy of a
# B-spline's or a Bezier's net, of the order of the traced array it was built from, nor an output it
# allocates, which for the grids' passes is most of the memory. Those grow with the scale too, so
# the doubling cap bounds them at ``2**_MAX_DOUBLINGS`` times their size at scale 1.
_MAX_TRACED_BYTES = 1 << 29

type _Setup = Callable[[], Callable[[], object]]
"""Builds a call's arguments, outside the timed call, and returns the call."""
type _Sized = Callable[[int], _Setup]
"""The setup of a case at a scale, which multiplies its input and, most often alike, its work."""


class _Try(NamedTuple):
    """One call, timed under the ticker."""

    duration: float
    """The call's duration, in seconds."""
    ticks: int
    """The ticker's wakes strictly inside the call."""
    gap: float
    """The longest stretch of the call, in seconds, in which the ticker did not run."""
    period: float
    """The median stretch between two ticks, in seconds."""


class _Control(NamedTuple):
    """What the machine does to the ticker where nothing holds the GIL."""

    stall: float
    """The largest gap, in seconds."""
    period: float
    """The longest median gap of a try, in seconds."""


_NO_STALL = _Control(stall=0.0, period=_WAKE_PERIOD)
"""A control on a machine that never stalls the ticker and wakes it on time."""


def _ticked(call: Callable[[], object]) -> _Try:
    """Run ``call`` while a ticker thread wakes; return its duration and what the ticker did.

    Args:
        call (Callable[[], object]): The call to time.

    Returns:
        _Try: The call's duration, the ticks strictly inside it, the largest gap and the median gap,
        in seconds. The call's result is destroyed after all are taken.
    """
    stamps: list[float] = []
    stop = threading.Event()

    def tick() -> None:
        while not stop.is_set():
            stamps.append(time.perf_counter())
            time.sleep(_WAKE_PERIOD)

    ticker = threading.Thread(target=tick)
    ticker.start()
    try:
        time.sleep(0.02)  # the ticker is running before the call starts
        t0 = time.perf_counter()
        result = call()
        t1 = time.perf_counter()
    finally:
        stop.set()
        ticker.join()
    del result  # destroyed under the GIL: after the window, which it would otherwise lengthen
    ticks = [s for s in stamps if t0 < s < t1]
    gaps = [b - a for a, b in itertools.pairwise([t0, *ticks, t1])]
    return _Try(t1 - t0, len(ticks), max(gaps), statistics.median(gaps))


def _control() -> _Control:
    """Measure the stall and the period of the ticker where nothing holds the GIL.

    The control is a sleeping call, which releases the GIL throughout, so every gap it shows is the
    machine's: the ticker descheduled, or woken late.

    Returns:
        _Control: The largest gap, and the longest median gap, over ``_CONTROL_TRIES`` calls of
        ``_CONTROL_DURATION``.
    """
    tries = [_ticked(lambda: time.sleep(_CONTROL_DURATION)) for _ in range(_CONTROL_TRIES)]
    return _Control(max(t.gap for t in tries), max(t.period for t in tries))


def _floor(control: _Control) -> float:
    """The shortest try that tells a held GIL from a stalled ticker, given the control."""
    return max(_MIN_DURATION, control.stall + _TICK_MARGIN * _N_MIN * control.period)


def _gap_limit(duration: float, control: _Control) -> float:
    """The longest gap, in seconds, that a try of ``duration`` seconds may show and pass.

    The larger of the floor, which the stall of a released call and the room the tick margin leaves
    for another stay under, and ``_HOLD_SHARE`` of the try, for the serial parts of a call that
    releases the GIL only in some of its stretches (module docstring).

    Args:
        duration (float): The try's duration, in seconds.
        control (_Control): The stall and the period measured on the control (``_control``).

    Returns:
        float: The limit, in seconds.
    """
    return max(_floor(control), _HOLD_SHARE * duration)


def _shows_release(t: _Try, control: _Control) -> bool:
    """Whether a try shows another thread running during the call: ticks, and no long gap.

    The count alone passes a held call whose caller waits for the GIL back while the ticker ticks
    every wake: those ticks all follow the compiled call, so they come behind a gap of nearly the
    try, which is past the limit (``_gap_limit``).

    Args:
        t (_Try): The try.
        control (_Control): The stall and the period measured on the control (``_control``).

    Returns:
        bool: Whether the try shows ``_N_MIN`` ticks and a longest gap within the limit.
    """
    return t.ticks >= _N_MIN and t.gap <= _gap_limit(t.duration, control)


def _rng() -> np.random.Generator:
    return np.random.default_rng(20261109)


def _tries(first: _Try, call: Callable[[], object]) -> Iterator[_Try]:
    """Yield ``first``, then up to ``_TRIES - 1`` more tries of ``call``, each made when asked for.

    Args:
        first (_Try): The try already made.
        call (Callable[[], object]): The call to try again (``_ticked``).

    Yields:
        _Try: ``first``, then each new try.
    """
    yield first
    for _ in range(_TRIES - 1):
        yield _ticked(call)


def _judge(name: str, tries: Iterable[_Try], tried: list[str], control: _Control) -> bool:
    """Judge a case's tries: pass on a telling try that shows a release, fail where all tell.

    A try shows a release with ``_N_MIN`` ticks and a longest gap within the limit
    (``_shows_release``). A held GIL leaves a handful of ticks, short of ``_N_MIN``, or, where its
    caller waits for the GIL back, ticks bunched behind a gap of nearly the try, past the limit; so
    it fails on every try. A released call can still lose ticks, or leave a gap, to a stall of the
    machine's, which is why one clean try suffices. The tries are taken one at a time and no more
    once one passes, which leaves the verdict as it would be on all of them: a try after a passing
    one cannot change it.

    A try shorter than the floor tells nothing. A first try lengthened by a stall, or slower cold
    than the later ones are warm, can reach the floor where they fall short of it, which leaves one
    try that told: a stall that takes its ticks, or leaves a gap past the limit, would fail a
    released call on it. So the case fails only where every try reached the floor; where one fell
    short and none passed, the scale is left untold, and the caller grows the case on.

    Args:
        name (str): The case, for the failure message.
        tries (Iterable[_Try]): The tries, the first of them at least ``_floor(control)`` long.
        tried (list[str]): The scales grown through, for the failure message.
        control (_Control): The stall and the period measured on the control (``_control``).

    Returns:
        bool: Whether a try passed: ``False`` where none did and one fell short of the floor.

    Raises:
        AssertionError: If every try reached the floor and none showed a release.
    """
    floor = _floor(control)
    seen: list[_Try] = []
    for t in tries:
        seen.append(t)
        if t.duration >= floor and _shows_release(t, control):
            return True
    if any(t.duration < floor for t in seen):
        return False
    raise AssertionError(
        f"{name}: blocked: ticks per try {[t.ticks for t in seen]} against {_N_MIN} needed, "
        f"longest gap {[round(t.gap, 4) for t in seen]} s against at most "
        f"{[round(_gap_limit(t.duration, control), 4) for t in seen]} s (duration "
        f"{[round(t.duration, 4) for t in seen]} s) in a try of at least {floor:.4f} s; control "
        f"stall {control.stall:.4f} s, period {control.period:.4f} s; grown through {tried}"
    )


def _grown(
    name: str, sized: _Sized, control: _Control
) -> tuple[Callable[[], object], _Try, list[str]]:
    """Double a case's scale from 1 until a try lasts the target, and judge the case there.

    The floor is ``_floor(control)`` and the target ``_TARGET_FACTOR`` times it.

    Each scale's input is built and its call tried (``_ticked``) under ``tracemalloc``. At the
    first scale whose try reaches the floor but not the target, the case is judged there
    (``_judge``, on at most ``_TRIES`` tries) before it grows on: a call that holds the GIL at
    that scale and releases it at a larger one, as an estimate too low would make it, still fails.
    Growing past it cannot hide a held GIL: it only lengthens the block. At the first scale whose
    try reaches the target the case is judged again, and returned once it passes. A scale the
    judgement leaves untold, its later tries short of the floor, is grown past: the next telling
    scale is judged in its place.

    A large stall can put the target past what the caps allow. Where growth has to stop, by the
    memory cap or the last doubling, at a scale whose try reached the floor, the case is judged
    there and returned once it passes: that scale tells, and only the target's margin for the later
    tries is missing.

    Args:
        name (str): The case, for the failure message.
        sized (_Sized): The case.
        control (_Control): The stall and the period measured on the control (``_control``).

    Returns:
        tuple[Callable[[], object], _Try, list[str]]: The call at the scale that passed, the first
        long enough or the last one growth reached, its arguments built; that scale's first try;
        and each scale tried, with its try's duration and traced memory.

    Raises:
        pytest.skip.Exception: With each scale tried, if the doublings are spent or the next one
            would pass ``_MAX_TRACED_BYTES`` before a scale told, but a try reached the floor of a
            machine that does not stall the ticker (``_stop``).
        pytest.fail.Exception: The same, where no try reached even that floor.
        AssertionError: If a judged scale fails the judgement (``_judge``).
    """
    floor = _floor(control)
    target = _TARGET_FACTOR * floor
    tried: list[str] = []
    judged = False
    fell = ""  # names the later tries in the stop message where the last scale was left untold
    longest = 0.0
    scale = 1
    for doubling in range(_MAX_DOUBLINGS + 1):
        # Already on when Python runs with ``-X tracemalloc``: then it is left on, and only what
        # this scale adds is counted.
        tracing = tracemalloc.is_tracing()
        if tracing:
            tracemalloc.reset_peak()
        else:
            tracemalloc.start()
        try:
            base = tracemalloc.get_traced_memory()[0]
            call = sized(scale)()
            first = _ticked(call)
            peak = tracemalloc.get_traced_memory()[1] - base
        finally:
            if not tracing:
                tracemalloc.stop()
        tried.append(f"scale {scale}: {first.duration:.4f} s, {peak / 2**20:.1f} MiB")
        longest = max(longest, first.duration)
        capped = 2 * peak > _MAX_TRACED_BYTES  # the input grows about in proportion to the scale
        last = first.duration >= target or capped or doubling == _MAX_DOUBLINGS
        untold = False
        if first.duration >= floor and (last or not judged):
            passed = _judge(name, _tries(first, call), tried, control)
            if passed and last:
                return call, first, tried
            judged = judged or passed
            untold = not passed
        del call  # the next scale's input is not built beside this one
        fell = ", the later tries of the last scale" if untold else ""
        if capped:
            _stop(
                name,
                f"a doubling would pass the memory cap of {_MAX_TRACED_BYTES} bytes{fell}",
                longest,
                tried,
                control,
            )
        scale *= 2
    _stop(name, f"after {_MAX_DOUBLINGS} doublings{fell}", longest, tried, control)


def _stop(name: str, why: str, longest: float, tried: list[str], control: _Control) -> NoReturn:
    """Stop a case whose growth ended before a scale told: skip it if only the machine is to blame.

    A case whose longest try reached the floor of a machine that does not stall the ticker
    (``_floor(_NO_STALL)``) would tell there: it is the stall that put the floor out of reach, or
    the later tries of the last scale that fell short of it, and nothing about the GIL was learned,
    so the case is skipped, loudly. A case short of that floor too is sized wrong, or does not
    lengthen with its scale, and fails.

    Args:
        name (str): The case, for the message.
        why (str): What stopped the growth, and what fell short of the floor where it was not the
            longest try.
        longest (float): The longest try's duration, in seconds.
        tried (list[str]): Each scale tried, for the message.
        control (_Control): The stall and the period measured on the control.

    Raises:
        pytest.skip.Exception: If ``longest`` reached ``_floor(_NO_STALL)``.
        pytest.fail.Exception: Otherwise.
    """
    message = (
        f"{name}: {why}, short of the floor of {_floor(control):.4f} s (control stall "
        f"{control.stall:.4f} s, period {control.period:.4f} s); tried {tried}"
    )
    if longest >= _floor(_NO_STALL):
        pytest.skip(f"cannot tell on this machine: {message}")
    pytest.fail(message)


def _check_case(name: str, sized: _Sized) -> None:
    """Measure the control, then grow a case until a try tells and judge it (``_grown``).

    Args:
        name (str): The case, for the failure message.
        sized (_Sized): The case.

    Raises:
        AssertionError: If the judgement fails at a judged scale (``_judge``).
        pytest.skip.Exception: If only the machine keeps the case from telling (``_stop``).
        pytest.fail.Exception: If growth ends short of the floor otherwise (``_stop``).
    """
    _grown(name, sized, _control())


def _untimed(call: Callable[[int], object]) -> _Sized:
    """A case whose call builds its own arguments, timed with them.

    Only for a case with nothing to build: a random input built in the call would count the ticks
    NumPy's generator lets through while it fills, which a call holding the GIL could pass on.
    """
    return lambda scale: lambda: lambda: call(scale)


def _wider(shape: tuple[int, ...], scale: int) -> tuple[int, ...]:
    """``shape`` with its last extent, a net's coordinates, multiplied by ``scale``."""
    return (*shape[:-1], shape[-1] * scale)


def _scattered_fit(scale: int) -> _Setup:
    def setup() -> Callable[[], object]:
        space = create_uniform_space(2, [7, 7, 7])
        pts = _rng().random((8000 * scale, 3))
        values = np.ones(8000 * scale)
        return lambda: fit_bspline(values, pts, space)

    return setup


def _tensor_fit(scale: int) -> _Setup:
    def setup() -> Callable[[], object]:
        space = create_uniform_space(3, [600, 600])
        nodes = [np.linspace(0.0, 1.0, 1500 * scale), np.linspace(0.0, 1.0, 1500)]
        values = _rng().random((1500 * scale, 1500))
        return lambda: fit_bspline(values, nodes, space)

    return setup


def _qi(scale: int) -> object:
    space = create_uniform_space(3, [800 * scale, 800])
    return quasi_interpolate_bspline(lambda pts: np.ones(pts.shape[0]), space)


def _bezier_scattered_fit(scale: int) -> _Setup:
    def setup() -> Callable[[], object]:
        pts = _rng().random((20000 * scale, 2))
        values = np.ones(20000 * scale)
        return lambda: fit_bezier(values, pts, degree=[25, 25])

    return setup


def _bezier_tensor_fit(scale: int) -> _Setup:
    def setup() -> Callable[[], object]:
        nodes = [np.linspace(0.0, 1.0, 400), np.linspace(0.0, 1.0, 400)]
        values = _rng().random((400, 400, 50 * scale))
        return lambda: fit_bezier(values, nodes, degree=[60, 60])

    return setup


def _on(cp: Callable[[], npt.NDArray[np.float64]], op: Callable[[Bezier], object]) -> _Setup:
    """Build the Bezier outside the timed call (its constructor holds the GIL) and time ``op``."""

    def setup() -> Callable[[], object]:
        b = Bezier(cp())
        return lambda: op(b)

    return setup


_NET = (31, 120000, 3)
_REDUCIBLE_SHAPE = (66, 2)  # above the reduction table's cached degrees: built per call


def _net(shape: tuple[int, ...]) -> Callable[[], npt.NDArray[np.float64]]:
    """Defer a random net to the setup, so collecting the module allocates nothing large."""
    return lambda: _rng().random(shape)


def _reduction_error(scale: int) -> _Setup:
    def setup() -> Callable[[], object]:
        b = Bezier(_rng().random(_wider(_REDUCIBLE_SHAPE, scale))[:62])

        def call() -> object:
            reduction_cache_clear()  # the exact operators are built in the call, not found
            return b.degree_reduction_error(1)

        return call

    return setup


def _minimize(scale: int) -> _Setup:
    def setup() -> Callable[[], object]:
        b = Bezier(_rng().random((61, 2 * scale)))

        def call() -> object:
            reduction_cache_clear()  # the first trial's exact operator is built in the call
            return b.minimize_degree()

        return call

    return setup


def _compose(scale: int) -> _Setup:
    """Compose a surface of ``scale`` coordinates with a surface."""

    def setup() -> Callable[[], object]:
        outer = Bezier(_rng().random((16, 16, scale)))
        inner = Bezier(_rng().random((6, 6, 2)))
        return lambda: outer.compose(inner)

    return setup


def _multiply(scale: int) -> _Setup:
    """Multiply a surface of ``scale`` coordinates by itself."""

    def setup() -> Callable[[], object]:
        square = Bezier(_rng().random((80, 80, scale)))
        return lambda: square.multiply(square)

    return setup


_UNIT_SQUARE = [[0.0, 1.0], [0.0, 1.0]]


def _collect_cell_bounds(cells: int | list[int]) -> _Setup:
    """Collect the corners of a tensor-product grid's cells (``2 * ndim`` stores per cell)."""

    def setup() -> Callable[[], object]:
        grid = uniform_grid(_UNIT_SQUARE, cells)
        return grid.collect_cell_bounds

    return setup


def _selected_cell_quadrature(cells: int | list[int]) -> _Setup:
    """Map a one-point rule onto every cell of a tensor-product grid, given as a selection."""

    def setup() -> Callable[[], object]:
        grid = uniform_grid(_UNIT_SQUARE, cells)
        ids = np.arange(grid.num_cells)
        rule = gauss_legendre_quadrature(2, 1)
        return lambda: cell_quadrature(grid, rule, ids)

    return setup


def _cell_quadrature(cells: int | list[int]) -> _Setup:
    """Map a one-point rule onto every cell of a tensor-product grid, without a selection."""

    def setup() -> Callable[[], object]:
        grid = uniform_grid(_UNIT_SQUARE, cells)
        rule = gauss_legendre_quadrature(2, 1)
        return lambda: cell_quadrature(grid, rule)

    return setup


def _block_partition(cells: int | list[int]) -> _Setup:
    """Partition a tensor-product grid into four blocks."""

    def setup() -> Callable[[], object]:
        grid = uniform_grid(_UNIT_SQUARE, cells)
        return lambda: partition_grid(grid, 4, backend="block")

    return setup


def _first_query(cells: int | list[int]) -> _Setup:
    """Query a new grid, so that the call builds its BVH."""

    def setup() -> Callable[[], object]:
        box = AABB([0.1, 0.1], [0.2, 0.2])  # made here: one held by the module outlives nanobind
        return lambda: uniform_grid(_UNIT_SQUARE, cells).query_aabb(box)

    return setup


# The B-spline refinements, modifications and CAD constructions. Each estimate named below is the
# binding's lower bound on the call's work (``bindings/src/bspline_refine.cpp``,
# ``bspline_modify.cpp``, ``cad.cpp``); ``n`` is a direction's control points, ``rest`` the values
# of the other extents and the coordinates.


type _Spec = tuple[int | list[int], list[int]]
"""A B-spline of uniform knots: its degree, one for all directions or one for each, and its
intervals per direction."""


def _spline(
    degree: int | list[int], intervals: list[int], rank: int, *, periodic: bool = False
) -> Bspline:
    """A B-spline of uniform knots and random control points."""
    space = create_uniform_space(degree, intervals, periodic=periodic)
    return Bspline(space, _rng().random((*space.num_basis, rank)))


def _on_spline(
    degree: int,
    intervals: list[int],
    rank: int,
    op: Callable[[Bspline], object],
    *,
    periodic: bool = False,
) -> _Setup:
    """Build the B-spline outside the timed call and time ``op`` on it."""

    def setup() -> Callable[[], object]:
        b = _spline(degree, intervals, rank, periodic=periodic)
        return lambda: op(b)

    return setup


def _to_periodic(intervals: int, continuity: int | None = None) -> _Setup:
    """Convert the open form of a periodic cubic curve back to periodic form."""

    def setup() -> Callable[[], object]:
        opened = _spline(3, [intervals], 3, periodic=True).to_open_bspline()
        return lambda: opened.to_periodic(continuity)

    return setup


def _remove_knots(intervals: int, values: int, *, rank: int = 3) -> _Setup:
    """Try to remove ``values`` interior knots of direction 0 of a random cubic surface."""

    def setup() -> Callable[[], object]:
        b = _spline(3, [intervals, intervals], rank)
        knots = np.arange(1, values + 1) / intervals
        return lambda: b.remove_knots([knots, None])

    return setup


def _refine_to_common(
    degree: int, intervals: int, intervals_b: int, other: int, *, rank: int = 3
) -> _Setup:
    """Refine two surfaces to the union of their knots in direction 0."""

    def setup() -> Callable[[], object]:
        a = _spline(degree, [intervals, other], rank)
        b = _spline(degree, [intervals_b, other], rank)
        return lambda: ext.bspline.refine_to_common_space_1d(a._h, b._h, 0)

    return setup


def _prepared[T](build: Callable[[], T], op: Callable[[T], object]) -> _Setup:
    """Build the arguments outside the timed call and time ``op`` on them."""

    def setup() -> Callable[[], object]:
        args = build()
        return lambda: op(args)

    return setup


def _refused(setup: _Setup, match: str) -> _Setup:
    """Time the call ``setup`` prepares, which refuses its arguments, and check that it does."""

    def refusing_setup() -> Callable[[], object]:
        call = setup()

        def refused() -> object:
            with pytest.raises(ValueError, match=match):
                call()
            return None

        return refused

    return refusing_setup


def _refused_after_work(setup: _Setup, match: str) -> _Setup:
    """Time the call ``setup`` prepares, which does real work and then refuses its arguments.

    The refusal is checked with no Python call after the compiled one returns. ``pytest.raises``
    makes several, and a held call hands the GIL to the ticker at the first, which has waited for it
    throughout: the ticker gets one tick in, and while the calling thread waits for the GIL back,
    probably descheduled, it can get in enough more to pass the held call on a loaded host (seen
    with the mutant of the break-it runs, not explained). ``match`` is a plain substring of the
    message, not a pattern.
    """

    def refusing_setup() -> Callable[[], object]:
        call = setup()

        def refused() -> object:
            try:
                call()
            except ValueError as error:
                if match not in error.args[0]:
                    raise
                return None
            raise AssertionError(f"not refused, as it must be (message with {match!r})")

        return refused

    return refusing_setup


def _linear_space(intervals: int) -> BsplineSpace1D:
    """A clamped degree-1 space of uniform knots."""
    return BsplineSpace1D(np.concatenate(([0.0], np.linspace(0.0, 1.0, intervals + 1), [1.0])), 1)


def _inserted_knot_vector(intervals: int, inserted: int, *, shuffled: bool) -> _Setup:
    """Merge ``inserted`` knots, shuffled or sorted, into a uniform degree-1 knot vector.

    The binding is called directly: no wrapper calls it, `BsplineSpace1D.insert_knots` going
    through ``insert_knots_space``.
    """

    def setup() -> Callable[[], object]:
        space = _linear_space(intervals)
        knots, tol = np.asarray(space.knots, dtype=np.float64), space.tolerance
        new = np.linspace(0.0, 1.0, inserted + 2)[1:-1]
        if shuffled:
            new = _rng().permutation(new)
        return lambda: ext.bspline.compute_inserted_knot_vector(knots, 1, new, tol)

    return setup


def _inserted_space(intervals: int, inserted: int, *, periodic: bool) -> _Setup:
    """Insert ``inserted`` sorted knots into a uniform degree-1 space, open or periodic.

    The binding is called, not the wrapper: it builds the refined space inside the call.
    """

    def setup() -> Callable[[], object]:
        space = create_uniform_space(1, intervals, periodic=periodic).spaces[0]
        h = space._h
        new = np.linspace(0.0, 1.0, inserted + 2)[1:-1]
        return lambda: ext.bspline.insert_knots_space(h, new)

    return setup


def _subdivision_knots(intervals: int, count: int = 2) -> _Setup:
    """The knots that split every interval of a degree-1 knot vector in ``count`` (the binding)."""

    def setup() -> Callable[[], object]:
        space = _linear_space(intervals)
        knots, tol = np.asarray(space.knots, dtype=np.float64), space.tolerance
        return lambda: ext.bspline.compute_uniform_subdivision_knots(knots, 1, tol, count, None)

    return setup


def _make_compat(
    first: _Spec, second: _Spec, axes: list[int] | None = None, *, rank: int = 3
) -> _Setup:
    """Make two B-splines compatible, each given as its degree and its intervals per direction."""

    def setup() -> Callable[[], object]:
        a = _spline(first[0], first[1], rank)
        b = _spline(second[0], second[1], rank)
        return lambda: make_compat(a, b, axes=axes)

    return setup


def _join_pair(first: _Spec, second: _Spec, *, axis: int = 0, rank: int = 3) -> _Setup:
    """Join two B-splines along direction ``axis``, each given as its degree and its intervals."""

    def setup() -> Callable[[], object]:
        a = _spline(first[0], first[1], rank)
        b = _spline(second[0], second[1], rank)
        return lambda: join(a, b, axis)

    return setup


def _ruled_pair(first: _Spec, second: _Spec, *, rank: int = 3) -> _Setup:
    """Ruled construction between two B-splines, each given as its degree and its intervals."""

    def setup() -> Callable[[], object]:
        a = _spline(first[0], first[1], rank)
        b = _spline(second[0], second[1], rank)
        return lambda: create_ruled(a, b)

    return setup


def _ruled(intervals: int, more: int, *, rank: int = 3) -> _Setup:
    """The ruled volume between cubic surfaces of ``intervals`` and ``intervals + more``."""
    return _ruled_pair((3, [intervals] * 2), (3, [intervals + more] * 2), rank=rank)


def _revolution(intervals: int, *, stretch: int = 1) -> _Setup:
    """A cubic surface, of ``stretch`` times the intervals in direction 0, revolved about z."""

    def setup() -> Callable[[], object]:
        b = _spline(3, [intervals * stretch, intervals], 3)
        return lambda: create_revolution(b, [0.0, 0.0, 0.0])

    return setup


def _coons_surface(intervals: int, *, rank: int = 3) -> _Setup:
    """The Coons patch of the four boundary curves of a random cubic surface."""

    def setup() -> Callable[[], object]:
        s = _spline(3, [intervals, intervals], rank)
        curves = ((s.boundary(0, 0), s.boundary(0, 1)), (s.boundary(1, 0), s.boundary(1, 1)))
        return lambda: create_coons_surface(curves)  # type: ignore[arg-type]

    return setup


def _coons_volume(intervals: int, *, rank: int = 3) -> _Setup:
    """The Coons volume of the six boundary faces of a random cubic volume."""

    def setup() -> Callable[[], object]:
        v = _spline(3, [intervals, intervals, intervals], rank)
        faces = tuple((v.boundary(a, 0), v.boundary(a, 1)) for a in range(3))
        return lambda: create_coons_volume(faces)  # type: ignore[arg-type]

    return setup


def _surface_and_curves(intervals: int) -> list[Bspline]:
    """A random cubic surface followed by three of its boundary curves."""
    s = _spline(3, [intervals, intervals], 3)
    return [s, *(cast("Bspline", s.boundary(a, side)) for a, side in [(0, 1), (1, 0), (1, 1)])]


def _volume_and_faces(intervals: int) -> list[Any]:
    """A random cubic volume's handle followed by five of its boundary faces' handles."""
    v = _spline(3, [intervals] * 3, 3)
    sides = [(0, 1), (1, 0), (1, 1), (2, 0), (2, 1)]
    return [v._h, *(cast("Bspline", v.boundary(a, side))._h for a, side in sides)]


def _join(intervals: list[int], *, rank: int = 3, degree: int = 3) -> _Setup:
    """Join the two halves of a random B-spline split along direction 0, a cubic by default."""

    def setup() -> Callable[[], object]:
        left, right = _spline(degree, intervals, rank).split(0, 0.5)
        return lambda: join(left, right, 0)

    return setup


def _join_elevated(intervals: int, *, rank: int) -> _Setup:
    """Join a degree-19 curve to a degree-20 one, which elevates the first inside the call."""

    def setup() -> Callable[[], object]:
        left, right = _spline(19, [intervals], rank).split(0, 0.5)
        higher = right.elevate_degree(1)
        return lambda: join(left, higher, 0)

    return setup


@pytest.mark.parametrize("degree", range(1, 7))
def test_refinement_bound_holds_below_an_unclamped_start(degree: int) -> None:
    """The Oslo bands of a refinement hold the entries ``refinement_ops`` counts.

    ``refinement_ops`` (``bindings/src/arrays.hpp``) takes each refined row's band as
    ``degree + 1`` old rows less ``degree (degree + 1)`` in all, the most an unclamped start can
    cut. Each start class of ``s`` knots is given the ``degree + 1 - s`` new knots below it,
    within the tolerance, that the cut is largest with. Oracle: the kernel's own bands
    (``oslo_rows``), counted where they fall inside the old net. Bug caught: the ``degree^2``
    subtracted before, one entry short at degrees 1 and 2.
    """
    p = degree
    for s in range(1, p + 1):
        knots = np.concatenate(
            [-1.0 - np.arange(p - s + 1)[::-1], np.zeros(s), [0.5], np.ones(p + 1)]
        )
        space = BsplineSpace1D(knots, p)
        old = np.asarray(space.knots, dtype=np.float64)
        k = p + 1 - s
        new = np.concatenate([-space.tolerance * np.arange(1, k + 1) / (k + 1), [0.25]])
        refined = ext.bspline.compute_inserted_knot_vector(old, p, new, space.tolerance)
        _, first = oslo_rows(p, old, np.asarray(refined, dtype=np.float64))
        cols = first[:, None] + np.arange(p + 1)[None, :]
        inside = int(((cols >= 0) & (cols < len(old) - p - 1)).sum())
        rows = len(refined) - p - 1
        assert inside >= rows * (p + 1) - p * (p + 1), f"start class of {s}: {inside} entries"


# Each case takes its scale, ``s``, which multiplies one extent of its input, the one written with
# it: most often the coordinates (a net's last extent, or a B-spline's rank), else the points, the
# knots or one direction's cells or intervals. The work and the input then grow about in proportion
# to it, and each estimate written beside a case is at ``s = 1``. Two kinds of case grow less: the
# reductions' exact operators, the bulk of their calls, do not grow with the coordinates, nor can
# they with the degree, which ``bincoeff_max_n`` caps; and compose's products of the outer basis
# with the inner one do not depend on the coordinates. For those the doubling cap is what would
# catch a machine too fast to tell.
SETUPS: dict[str, _Sized] = {
    "split": lambda s: _on(_net(_wider(_NET, s)), lambda b: b.split(0, 0.3)),
    "slice": lambda s: _on(_net(_wider(_NET, s)), lambda b: b.slice(0, 0.3)),
    "slice_point": lambda s: _on(_net(_wider((1201, 3000), s)), lambda b: b.slice(0, 0.3)),
    "restrict": lambda s: _on(_net(_wider(_NET, s)), lambda b: b.restrict([(0.2, 0.7), None])),
    "multiply": _multiply,
    # Its estimate (``compose_ops``, ``bindings/src/bezier.cpp``) is above the threshold: the
    # composition's outer.size() * (sum(outer degrees) * inner degree + 1)^2 = 256 * 151^2, plus
    # the basis products, 256 * 76^2 * 76^2, which do not grow with the coordinates.
    "compose": _compose,
    "reduce_degree": lambda s: _on(_net(_wider(_REDUCIBLE_SHAPE, s)), lambda b: b.reduce_degree(1)),
    "degree_reduction_error": _reduction_error,
    "minimize_degree": _minimize,
    "fit_bezier scattered": _bezier_scattered_fit,
    "fit_bezier tensor": _bezier_tensor_fit,
    "fit_bspline scattered": _scattered_fit,
    "fit_bspline tensor": _tensor_fit,
    "quasi_interpolate_bspline": _untimed(_qi),
    # 2500^2 cells of 4 stores each, 4500^2 of 4 operations each, and 1500^2 and 1000^2 cells of
    # 4 + 5 operations each: above the threshold.
    "collect_cell_bounds": lambda s: _collect_cell_bounds([2500 * s, 2500]),
    "partition_grid": lambda s: _block_partition([4500 * s, 4500]),
    "cell_quadrature": lambda s: _cell_quadrature([1500 * s, 1500]),
    "cell_quadrature selection": lambda s: _selected_cell_quadrature([1000 * s, 1000]),
    # A BVH of 600^2 cells: 4 operations per cell for its corners and each of its 19 full levels.
    "query_aabb first": lambda s: _first_query([600 * s, 600]),
    # rest * ((n + inserted) * (degree + 1) - degree (degree + 1)) for the knots inserted into each
    # direction of a 600^2 degree-7 net of rank 3, rest read off the input:
    # 2 * 1800 * (1600 * 8 - 56).
    "insert_knots": lambda s: _on_spline(
        7, [593, 593], 3 * s, lambda b: b.insert_knots([np.linspace(0.0, 1.0, 1002)[1:-1]] * 2)
    ),
    # refinement_ops with nothing inserted, for each of the two periodic directions of an 800^2
    # cubic net: 2 * 2400 * (800 * 4 - 12).
    "to_open_bspline": lambda s: _on_spline(
        3, [800, 800], 3 * s, lambda b: b.to_open_bspline(), periodic=True
    ),
    # (2 / 3) (k^3 - k) for the QR of a curve of 1403 open points, k = 1403 - 3. The points grow
    # with the cube root of the scale, so that the QR's work grows with the scale.
    "to_periodic": lambda s: _to_periodic(round(1400 * s ** (1 / 3))),
    # As insert_knots, for one knot halving each of the 840 intervals of each direction:
    # 2 * 2541 * (1687 * 8 - 56).
    "subdivide": lambda s: _on_spline(7, [840, 840], 3 * s, lambda b: b.subdivide([2, 2])),
    # The net's 1303^2 * 3 values, inserted at the bounds or copied, along direction 1.
    "Bspline.restrict": lambda s: _on_spline(
        3, [1300, 1300], 3 * s, lambda b: b.restrict([None, (0.2, 0.7)])
    ),
    # Three passes over the 1407^2 * 3 values of a degree-7 net.
    "Bspline.split": lambda s: _on_spline(7, [1400, 1400], 3 * s, lambda b: b.split(0, 0.3)),
    # 2 (n + m), n = 1.5e6 + 3 knots and m = 1e6 new ones, which the call also sorts.
    "compute_inserted_knot_vector": lambda s: _inserted_knot_vector(
        1_500_000 * s, 1_000_000 * s, shuffled=True
    ),
    # 2 (n + m), as compute_inserted_knot_vector, n = 1.5e6 + 3 knots and m = 1e6 new ones; the
    # periodic space also opens and closes them, which the estimate leaves out.
    "insert_knots_space": lambda s: _inserted_space(1_500_000 * s, 1_000_000 * s, periodic=False),
    "insert_knots_space periodic": lambda s: _inserted_space(
        1_500_000 * s, 1_000_000 * s, periodic=True
    ),
    # The 4.5e6 + 3 knots, each read for the classes.
    "compute_uniform_subdivision_knots": lambda s: _subdivision_knots(4_500_000 * s),
    # rest * (n + increment * intervals) + (rest + 2) * blends + 2 * rest * averaged = 3000 * (1000
    # + 997) + 3002 * 1992 + 2 * 3000 * 1995, the blends ``elevation_blends`` and the averaged rows
    # ``elevation_averaged_rows`` (``bindings/src/arrays.hpp``) count for a cubic on 997 uniform
    # intervals.
    "elevate_degree": lambda s: _on_spline(
        3, [997, 997], 3 * s, lambda b: b.elevate_degree([1, 0])
    ),
    # At high degree the blends dominate: 12 s * (220 + 200) + (12 s + 2) * 189468 + 2 * 12 s * 418
    # for a degree-20 curve on 200 uniform intervals. Counting the stored rows alone, 12 s * 420,
    # would keep the GIL over every scale this case grows to. The scale multiplies the coordinates
    # by 12, not 3: the work that grows with them is small beside the rest, and at 3 the call was
    # barely long enough to tell at the last doubling.
    "elevate_degree degree 20": lambda s: _on_spline(
        20, [200], 12 * s, lambda b: b.elevate_degree(1)
    ),
    # No blends (``elevation_blends`` counts none while every interior multiplicity exceeds the
    # degree less 2, as on simple knots at degree 2), so the estimate is the stored rows and the
    # averaging of the new control points, ``elevation_ops``: 3 s * (4003 + 20 * 4000) + 2 * 3 s *
    # 920000 for a quadratic on 4000 uniform intervals raised by 20. Counting the rows alone
    # would keep the GIL over every scale this case grows to.
    "elevate_degree degree 2": lambda s: _on_spline(
        2, [4000], 3 * s, lambda b: b.elevate_degree(20)
    ),
    # As elevate_degree degree 20, for the degree-20 hodograph of a degree-21 curve on 200 uniform
    # intervals re-elevated to degree 21: (12 s + 2) * 189468 blends.
    "derivative keep_degree degree 21": lambda s: _on_spline(
        21, [200], 12 * s, lambda b: b.derivative(0, keep_degree=True)
    ),
    # rest * (intervals * (q + 1) (p + 1) + removals * (q + intervals)), one forced removal at each
    # of the 214 interior knots: 654 * (215 * 12 + 214 * 217).
    "Bspline.reduce_degree": lambda s: _on_spline(
        3, [215, 215], 3 * s, lambda b: b.reduce_degree([1, 0])
    ),
    # rest * (n + sum_k (n - 3 k)) for the copy and the 36 removals' working copies:
    # 1800 * (600 + 36 * 600 - 3 * 630).
    "remove_knots": lambda s: _remove_knots(597, 36, rank=3 * s),
    # 2 * rest * (n - 1) = 2 * 3300 * 1099, along direction 1, which flattens the net (a
    # transposed copy) and restores it.
    "derivative": lambda s: _on_spline(3, [1097, 1097], 3 * s, lambda b: b.derivative(1)),
    # As derivative, plus rest * (n - 1 + intervals) for the elevation: 2700 * (2 * 899 + 1796).
    # ``elevation_blends`` counts no blends for the quadratic hodograph on simple knots.
    "derivative keep_degree": lambda s: _on_spline(
        3, [897, 897], 3 * s, lambda b: b.derivative(0, keep_degree=True)
    ),
    # refinement_ops for the 800 in-domain knots the coarser degree-7 one lacks:
    # 9021 * (1607 * 8 - 56).
    "refine_to_common_space_1d": lambda s: _refine_to_common(7, 800, 1600, 3000, rank=3 * s),
    # Per direction, the coarser surface lacks one interior knot: 2 * 1509 * (504 * 4 - 12), with
    # the merge's searches beside it.
    "make_compat": lambda s: _make_compat((3, [500, 500]), (3, [501, 501]), rank=3 * s),
    # Two equal curves lack no knot, so only the merge counts: each input's interior classes, each
    # searched for in the union of them all (``std::lower_bound``, at least floor(log2(M + 1))
    # comparisons over M >= 499999 entries): 2 * 499999 * 18.
    "make_compat knots": lambda s: _make_compat((1, [500_000 * s]), (1, [500_000 * s])),
    # The quadratic surface is elevated, ``rest * (n + intervals)`` per direction (with no blends
    # counted: ``elevation_blends`` counts none at degree 2 on simple knots) and the averaging of
    # its new control points, 2 * 2406 * 1600 per direction, and the cubic then receives a copy of
    # each of its 799 interior knots: 2 * (2406 * 1602 + 2 * 2406 * 1600 + 2409 * (1602 * 4 - 12)),
    # with the merge's searches beside them.
    "make_compat elevated": lambda s: _make_compat((3, [800, 800]), (2, [800, 800]), rank=3 * s),
    # make_compat's estimate (above) for surfaces of 500^2 and 501^2 intervals, plus twice their
    # two nets, stacked and copied.
    "create_ruled": lambda s: _ruled(500, 1, rank=3 * s),
    # 16 * points * 9 for the full turn, 383^2 points. A revolution needs three coordinates, so
    # the intervals of direction 0 grow instead.
    "create_revolution": lambda s: _revolution(380, stretch=s),
    # 3 * 1203^2 * 3: three terms added into the patch.
    "create_coons_surface": lambda s: _coons_surface(1200, rank=3 * s),
    # 7 * 73^3 * 3: seven terms added into the volume.
    "create_coons_volume": lambda s: _coons_volume(70, rank=3 * s),
    # Four times the larger half's net, 503 * 1703 * 3 values: the joined net written and copied,
    # then copied twice by the junction's knot removal.
    "join": lambda s: _join([1000, 1700], rank=3 * s),
    # As join, for the two halves of a curve of 1.2e6 intervals: 4 * 600003 * 3, where the joined
    # net alone, without the knot removal, is below the threshold.
    "join curves": lambda s: _join([1_200_000], rank=3 * s),
    # As elevate_degree degree 20, for the degree-19 half, of 200 intervals, of a curve on 400
    # uniform intervals, elevated by one to join the degree-20 half: (12 s + 2) * 163522 blends,
    # and 2 * 12 s * 417 averaged rows.
    "join elevated": lambda s: _join_elevated(400, rank=12 * s),
    # Two inputs of one degree above the elevation limit are not refused, whatever the degree: no
    # elevation is asked, so each call does its ordinary work, and its estimate counts it.
    # refinement_ops for the 29998 interior knots the two-interval curve lacks, 3 s * ((64 + 29998)
    # * 63 - 3906), with the merge's searches beside it.
    "make_compat degree 62": lambda s: _make_compat((62, [30_000]), (62, [2]), rank=3 * s),
    # Four times the larger half's net, 50062 * 40 values, as join does at degree 3.
    "join degree 62": lambda s: _join([100_000], rank=40 * s, degree=62),
    # Calls refused after real work: ``make_compat_ops`` and ``join_ops`` (``bindings/src/cad.cpp``)
    # count what ran before the refusal. Bug caught: an estimate of 0 for any call that ends in
    # the refusal, which holds the GIL over that work. Where the refused input comes first nothing
    # runs before it, and the call is short (SHORT_CALLS).
    # Spline 0, of degrees 40 and 62 on 40 by 1 intervals, is raised to degree 60 along direction 0;
    # then spline 1, of degrees 60 and 5, to degree 62 along direction 1: refused. The elevation
    # counts 189 s * (80 + 20 * 40) + (189 s + 2) * 752406 blends (``elevation_blends``,
    # ``bindings/src/arrays.hpp``) and 2 * 189 s * 9960 for the averaged rows, for 63 * 3 s values
    # per row.
    "make_compat refused after an elevation": lambda s: _refused_after_work(
        _make_compat(([40, 62], [40, 1]), ([60, 5], [40, 1]), rank=3 * s), ELEVATION_LIMIT_MSG
    ),
    # ``join`` makes the pair compatible along direction 1 first, then raises the degree-0 spline
    # along direction 0 to degree 62: refused. Neither of 30000 and 30005 uniform intervals holds
    # the other's knots, so each is refined with the other's, and the estimate counts the five
    # the first lacks, ``refinement_ops`` for 32 * 3 s values per row: 96 s * ((30003 + 5) * 4 -
    # 12), above the threshold, with the merge's searches beside it.
    "join refused after the other axes' compatibility": lambda s: _refused_after_work(
        _join_pair(([0, 3], [32, 30_000]), ([62, 3], [1, 30_005]), rank=3 * s), ELEVATION_LIMIT_MSG
    ),
    # A 3D join along direction 2 makes the pair compatible along directions 0 and 1 first
    # (``join_ops``' first refusal): spline 0, of degrees 40 and 62 there, is raised to degree 60
    # along direction 0, then spline 1, of degrees 60 and 5, to degree 62 along direction 1:
    # refused. The elevation counts 378 s * (80 + 20 * 40) + (378 s + 2) * 752406 blends + 2 * 378
    # s * 9960 averaged rows, for 63 * 2 * 3 s values per row.
    "join refused after the compatibility of three directions": lambda s: _refused_after_work(
        _join_pair(([40, 62, 1], [40, 1, 1]), ([60, 5, 1], [40, 1, 1]), axis=2, rank=3 * s),
        ELEVATION_LIMIT_MSG,
    ),
    # ``create_ruled`` makes its pair compatible, which is refused as in ``make_compat refused
    # after an elevation``, whose estimate ``ruled_ops`` returns without the stacked net.
    "create_ruled refused after an elevation": lambda s: _refused_after_work(
        _ruled_pair(([40, 62], [40, 1]), ([60, 5], [40, 1]), rank=3 * s), ELEVATION_LIMIT_MSG
    ),
}


@pytest.mark.skipif(
    sys.platform == "win32" and "PYTEST_XDIST_WORKER" in os.environ,
    reason="on the Windows wheel runner the ticker was starved under xdist workers and not when "
    "the test ran alone, and a stdlib call that releases the GIL on every CPU starved it too "
    "(#17), so busy cores rather than a held GIL are the likely cause: the wheel job runs this "
    "test alone instead (tools/wheel_test.py)",
)
@pytest.mark.slow
@pytest.mark.parametrize("name", SETUPS)
def test_long_call_lets_other_threads_run(name: str) -> None:
    """Another Python thread runs during the call, in some try, and is not held off for long.

    A try shows it with ``_N_MIN`` ticks and no gap past the limit (``_shows_release``). The case is
    grown until a try is long enough to tell (``_grown``), which is the first, and judged on it and,
    while none has passed, on more, up to ``_TRIES`` (``_judge``); a scale whose later tries fall
    short of the floor tells nothing, and the case grows on.
    """
    _check_case(name, SETUPS[name])


def _refusing(message: str) -> Callable[[], object]:
    """A call that refuses with ``message``."""

    def call() -> object:
        raise ValueError(message)

    return call


def test_a_call_refused_after_work_passes_with_its_message() -> None:
    """The wrapper of a call refused after work returns once the call refuses with the message."""
    refused = _refused_after_work(lambda: _refusing("the limit is 61"), "limit is 61")()

    assert refused() is None


@pytest.mark.parametrize(
    ("call", "error"),
    [
        pytest.param(lambda: None, AssertionError, id="not refused"),
        pytest.param(_refusing("another refusal"), ValueError, id="refused with another message"),
    ],
)
def test_a_call_refused_after_work_fails_without_its_refusal(
    call: Callable[[], object], error: type[Exception]
) -> None:
    """The wrapper fails a call that does not refuse, and one that refuses with another message.

    Bug caught: a case that stops refusing, or refuses for another reason, and goes on measuring
    the GIL of a call that is no longer the one it names.
    """
    refused = _refused_after_work(lambda: call, "limit is 61")()

    with pytest.raises(error):
        refused()


def _instant(scale: int) -> _Setup:
    """A case whose call does not lengthen with its scale."""
    return lambda: lambda: scale


def _swelling(scale: int) -> _Setup:
    """An instant call whose input, a tenth of the memory cap per scale, would pass it at 16."""

    def setup() -> Callable[[], object]:
        buffer = np.empty(scale * (_MAX_TRACED_BYTES // 10), dtype=np.uint8)  # never touched
        return lambda: buffer.size

    return setup


_STALLED = _Control(stall=0.086, period=0.0011)
"""A control whose stall is several times ``_MIN_DURATION``, as the CI runners of #109 show."""


def _released(
    control: _Control, duration: Callable[[int], float]
) -> Callable[[Callable[[], object]], _Try]:
    """A stand-in for ``_ticked`` on a call that releases the GIL, for a case built on ``_instant``.

    The call returns its scale; its try lasts ``duration(scale)``, and the ticker wakes every
    ``control.period`` but for one stall of ``control.stall``, the released call the module
    docstring models. The meta-tests below use it so that what they check, the floor, the growth and
    the judgement, does not hang on what the machine running them does to a real ticker.

    Args:
        control (_Control): The stall and the period the ticker shows.
        duration (Callable[[int], float]): The try's duration at a scale, in seconds.

    Returns:
        Callable[[Callable[[], object]], _Try]: The stand-in.
    """

    def ticked(call: Callable[[], object]) -> _Try:
        d = duration(cast(int, call()))
        ticks = max(0, math.floor((d - control.stall) / control.period))
        return _Try(d, ticks, min(d, max(control.stall, control.period)), control.period)

    return ticked


def _machine(
    monkeypatch: pytest.MonkeyPatch, control: _Control, duration: Callable[[int], float]
) -> None:
    """Replace ``_control`` and ``_ticked`` by a synthetic machine, for the test's duration.

    Args:
        monkeypatch (pytest.MonkeyPatch): The test's, which undoes the replacement.
        control (_Control): What ``_control`` returns, and the ticker ``_released`` models.
        duration (Callable[[int], float]): The try's duration at a scale, in seconds.
    """
    module = sys.modules[__name__]
    monkeypatch.setattr(module, "_control", lambda: control)
    monkeypatch.setattr(module, "_ticked", _released(control, duration))


def _unskipped[T](run: Callable[[], T]) -> T:
    """Run ``run``, failing where it skips: for a meta-test whose case must be judged, not skipped.

    Args:
        run (Callable[[], T]): The run.

    Returns:
        T: What ``run`` returns.
    """
    try:
        return run()
    except pytest.skip.Exception as skip:
        pytest.fail(f"skipped where the case must be judged: {skip}")


def test_growth_returns_a_telling_scale_the_memory_cap_stops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A case that reaches the floor where the memory cap stops its growth is returned, not failed.

    A stall of many wake periods raises the target past what a case's memory allows; the scale that
    reached the floor still tells. Its try lasts a quarter more than the floor, strictly between the
    floor and the target, beside an input of six tenths of the cap. A skip fails the test: growth
    that does not return the capped scale ends at the cap and skips there.
    """
    floor = _floor(_STALLED)
    assert floor < 1.25 * floor < _TARGET_FACTOR * floor
    _machine(monkeypatch, _STALLED, lambda _scale: 1.25 * floor)

    def heavy(scale: int) -> _Setup:
        def setup() -> Callable[[], object]:
            buffer = np.empty(scale * (6 * _MAX_TRACED_BYTES // 10), dtype=np.uint8)  # untouched
            return lambda: scale + 0 * buffer.size

        return setup

    _call, first, tried = _unskipped(lambda: _grown("heavy", heavy, _STALLED))
    assert len(tried) == 1, tried
    assert first.duration >= floor


def test_growth_skips_a_case_only_the_stall_keeps_from_telling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A case the caps stop short of a stalled floor, but past a steady one, is skipped, not failed.

    Its try lasts half the stalled floor at every scale, which tells nothing on that machine and
    would tell on one that does not stall; the same case under a steady control is judged.
    """
    half = 0.5 * _floor(_STALLED)
    assert half >= _floor(_NO_STALL)
    _machine(monkeypatch, _STALLED, lambda _scale: half)
    with pytest.raises(pytest.skip.Exception, match="cannot tell on this machine") as info:
        _grown("stalled", _instant, _STALLED)
    assert f"scale {2**_MAX_DOUBLINGS}:" in str(info.value)
    _machine(monkeypatch, _NO_STALL, lambda _scale: half)
    _unskipped(lambda: _grown("steady", _instant, _NO_STALL))


@pytest.mark.parametrize("control", [_NO_STALL, _STALLED], ids=["steady", "stalled"])
def test_growth_returns_the_first_scale_long_enough(
    control: _Control, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Growth doubles from 1 and returns the call at the first scale whose try reaches the target.

    A scale's try lasts ``0.01 * scale`` s, so the scale returned is the first power of two whose
    try reaches ``_TARGET_FACTOR`` floors, wherever the control puts the floor. With the floor held
    at ``_MIN_DURATION`` the stalled case failed on the macOS wheel job of #109.
    """
    _machine(monkeypatch, control, lambda scale: 0.01 * scale)
    target = _TARGET_FACTOR * _floor(control)
    expected = 2 ** math.ceil(math.log2(target / 0.01))
    call, first, tried = _unskipped(lambda: _grown("released", _instant, control))
    assert call() == expected
    assert len(tried) == round(math.log2(expected)) + 1, tried
    assert first.duration >= target
    assert first.ticks >= _N_MIN


def test_the_judgement_fails_a_held_call_however_long() -> None:
    """A try at the held-GIL bound fails at any duration; one short of the floor never passes.

    One try of ``_N_MIN`` ticks at the floor passes, whatever the other tries showed. Tries short of
    the floor leave the judgement untold, beside a held try too: neither passed nor failed.
    """
    floor = _floor(_STALLED)
    held = _Try(10 * floor, _HELD_TICKS, 10 * floor, 10 * floor)
    with pytest.raises(AssertionError, match="held: blocked"):
        _judge("held", [held] * 3, [], _STALLED)
    short = _Try(0.99 * floor, 10 * _N_MIN, _STALLED.stall, _STALLED.period)
    assert not _judge("short", [short] * 3, [], _STALLED)
    assert not _judge("held then short", [held, short, short], [], _STALLED)
    assert not _judge("short between held", [held, short, held], [], _STALLED)
    released = _Try(floor, _N_MIN, _STALLED.stall, _STALLED.period)
    assert _judge("released", [held, held, released], [], _STALLED)


_DYADIC = _Control(stall=0.25, period=2.0**-10)
"""A control whose floor, 0.265625 s, and the limits below are exact in binary."""


@pytest.mark.parametrize(
    ("duration", "ticks", "gap", "limit", "shows"),
    [
        (1.0, _N_MIN, 0.5, 0.5, True),
        (1.0, _N_MIN, 0.5 + 2.0**-20, 0.5, False),
        (0.5, _N_MIN, 0.265625, 0.265625, True),
        (0.5, _N_MIN, 0.265625 + 2.0**-20, 0.265625, False),
        (1.0, _N_MIN - 1, 0.25, 0.5, False),
        (1.0, 30 * _N_MIN, 0.9, 0.5, False),
    ],
    ids=[
        "gap-at-the-share-of-a-long-try",
        "gap-past-the-share-of-a-long-try",
        "gap-at-the-floor-of-a-short-try",
        "gap-past-the-floor-of-a-short-try",
        "one-tick-short",
        "many-ticks-behind-a-gap-of-nearly-the-try",
    ],
)
def test_a_try_shows_a_release_with_the_ticks_and_a_gap_within_the_limit(
    duration: float, ticks: int, gap: float, limit: float, shows: bool
) -> None:
    """A try shows a release with ``_N_MIN`` ticks and a longest gap within ``_gap_limit``.

    Oracle: the limit written out, the larger of the floor, ``S + 2 * _N_MIN * p`` for the dyadic
    control, and half the try, at values whose comparison is exact, so that one step over the limit
    fails. Bug caught: a judgement on the count alone, which passed the last row, a held call whose
    caller waited for the GIL back while the ticker ticked every wake.
    """
    assert _floor(_DYADIC) == 0.265625
    assert _gap_limit(duration, _DYADIC) == limit
    assert _shows_release(_Try(duration, ticks, gap, _DYADIC.period), _DYADIC) is shows


def test_the_judgement_fails_a_held_call_whose_ticks_bunch_behind_its_gap() -> None:
    """A try of many ticks behind a gap of nine tenths of it fails; one without that gap passes.

    The tries are long beside the stall of ``_STALLED``, as a case's are grown to be. Bug caught:
    the held call of ``test_a_held_compiled_call_leaves_the_ticker_short_of_a_pass`` passed on a
    loaded host, in the one try of five whose caller waited long for the GIL back.
    """
    floor = _floor(_STALLED)
    bunched = _Try(10 * floor, 10 * _N_MIN, 9 * floor, _STALLED.period)
    with pytest.raises(AssertionError, match="bunched: blocked"):
        _judge("bunched", [bunched] * 3, [], _STALLED)
    released = _Try(10 * floor, 10 * _N_MIN, _STALLED.stall, _STALLED.period)
    assert _judge("released", [bunched, bunched, released], [], _STALLED)


_HELD_ITEMS = 10_000_000
"""The length of a range summed in compiled code, which keeps the GIL throughout: the try is long
beside the floor, so the ticks a caller's wait for the GIL lets in at its end are a small part of
it."""
_RELEASE_AT_THE_END = 0.04
"""How long, in seconds, a held call sleeps at its end: many wake periods, short beside the held
stretch."""


def test_a_held_call_that_releases_the_gil_at_its_end_is_judged_blocked() -> None:
    """A held call that sleeps at its end shows ticks behind a gap of its held part, and fails.

    The call keeps the GIL in compiled code for most of the try and then sleeps, so the ticker,
    starved through the compiled stretch, ticks through the sleep: as many ticks as a caller that
    waits for the GIL back lets in, deterministically. The count alone passes that try. Bug caught:
    the judgement on the count alone, whose held-call meta-test failed on a loaded host.
    """

    def held_then_released() -> object:
        sum(range(_HELD_ITEMS))
        time.sleep(_RELEASE_AT_THE_END)
        return None

    timed = _ticked(held_then_released)

    assert timed.ticks >= _N_MIN, f"the sleep showed too few ticks to tell: {timed}"
    assert timed.gap > _gap_limit(timed.duration, _NO_STALL), f"held part within the limit: {timed}"
    with pytest.raises(AssertionError, match="held then released: blocked"):
        _judge("held then released", [timed], [], _NO_STALL)


def _held_until(scale: int) -> _Setup:
    """A call that holds the GIL for 7 ms per unit of scale up to scale 4, then sleeps as long.

    Held, its first try at least ``_MIN_DURATION`` long is at scale 4 unloaded, or earlier, and
    every scale it holds at is well short of the target that
    ``test_growth_judges_the_first_telling_scale`` sets.
    """

    def hold() -> int:
        end = time.perf_counter() + 0.007 * scale
        while time.perf_counter() < end:  # bytecode alone: the ticker cannot run until it yields
            pass
        return scale

    def sleep() -> int:
        time.sleep(0.007 * scale)
        return scale

    return lambda: sleep if scale > 4 else hold


def test_growth_judges_the_first_telling_scale(monkeypatch: pytest.MonkeyPatch) -> None:
    """A call that blocks the ticker at the first telling scale fails, though it releases later.

    The target is set to ten floors, 0.2 s with no stall, so that a held try of 28 ms that a loaded
    machine lengthens still falls between the floor and the target and is judged there; at the
    file's own target of 30 ms it could pass the target and be returned unjudged.
    """
    monkeypatch.setattr(sys.modules[__name__], "_TARGET_FACTOR", 10)
    previous = sys.getswitchinterval()
    sys.setswitchinterval(1.0)  # longer than any try: the spinning call keeps the GIL throughout
    try:
        with pytest.raises(AssertionError, match="held: blocked"):
            _unskipped(lambda: _grown("held", _held_until, _NO_STALL))
    finally:
        sys.setswitchinterval(previous)


_STOPPED = (pytest.fail.Exception, pytest.skip.Exception)
"""What ``_stop`` raises."""


def test_growth_fails_at_the_doubling_cap() -> None:
    """A case that stays short fails once the doublings are spent, naming each scale tried."""
    # A skip is caught too, so that a case skipped where it should fail fails this test.
    with pytest.raises(_STOPPED, match=rf"after {_MAX_DOUBLINGS} doublings") as info:
        _grown("instant", _instant, _NO_STALL)
    assert info.type is pytest.fail.Exception, info.value
    assert f"scale {2**_MAX_DOUBLINGS}:" in str(info.value)
    assert f"scale {2 ** (_MAX_DOUBLINGS + 1)}:" not in str(info.value)


def test_growth_fails_at_the_memory_cap() -> None:
    """A case whose input would outgrow the memory cap fails before it is built."""
    with pytest.raises(_STOPPED, match="memory cap") as info:
        _grown("swelling", _swelling, _NO_STALL)
    assert info.type is pytest.fail.Exception, info.value
    assert "scale 8:" in str(info.value)
    assert "scale 16:" not in str(info.value)


class _HoldsTheGilWhenDestroyed:
    """A result whose destruction runs a compiled call that keeps the GIL for a while."""

    def __init__(self, items: int) -> None:
        self._items = items

    def __del__(self) -> None:
        sum(range(self._items))  # compiled and without a release: no other thread runs meanwhile


def test_the_results_destruction_is_not_timed() -> None:
    """The window ``_ticked`` times ends before the call's result is destroyed.

    The result's destruction runs under the GIL: a bare ``call()`` destroys it inside the window,
    where a call that releases the GIL meanwhile is charged a gap that is not its own. Bug caught:
    part of the ``derivative`` case's gap on Linux was the destruction of its result.
    """
    items = 10_000_000
    t0 = time.perf_counter()
    sum(range(items))
    held = time.perf_counter() - t0
    assert held >= 0.04, f"the destruction holds the GIL for {held:.4f} s: too short to tell"

    timed = _ticked(lambda: _HoldsTheGilWhenDestroyed(items))

    assert timed.duration < 0.5 * held, f"{timed}; the destruction held {held:.4f} s"
    assert timed.gap < 0.5 * held, f"{timed}; the destruction held {held:.4f} s"


def _holding(scale: int) -> object:
    """Hold the GIL in a compiled call, for ``scale`` times the time ``_HELD_ITEMS`` takes."""
    return sum(range(scale * _HELD_ITEMS))


def test_a_compiled_call_that_holds_the_gil_fails() -> None:
    """A case whose compiled call keeps the GIL for its whole duration fails the judgement.

    ``sum`` over a range runs in C without a release or a check for another thread, so the ticker
    cannot tick during it on any try, whatever stall the machine shows; the ticks that a caller's
    wait for the GIL back can let in at its end come behind a gap of nearly the try, past the limit.
    The call lasts long beside the floor at scale 1, so that wait is a small part of the try.
    """
    with pytest.raises(AssertionError, match="holding: blocked"):
        _check_case("holding", _untimed(_holding))


def test_a_held_compiled_call_leaves_the_ticker_short_of_a_pass() -> None:
    """A call that keeps the GIL through compiled code leaves a gap past the limit on every try.

    The module docstring's argument: ticks at the ends of the compiled call, at a bytecode boundary
    of the Python around it, and none while it runs, however long that is, so a gap of nearly the
    try. The count is not asserted, as it once was, at most ``_HELD_TICKS`` or short of ``_N_MIN``:
    a descheduled caller lets in more under load or coverage, which this test met, all of them
    behind that gap. The limit is that of a control that never stalls the ticker, the lowest any
    control gives for a try this long.
    """
    tries = [_ticked(lambda: sum(range(_HELD_ITEMS))) for _ in range(5)]
    assert all(t.duration >= 0.04 for t in tries), f"too short to tell: {tries}"
    assert all(t.gap > _gap_limit(t.duration, _NO_STALL) for t in tries), (
        f"gap of a held GIL: {tries}"
    )


def test_a_stalled_ticker_does_not_fail_a_call_that_releases_the_gil(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A call that releases the GIL passes where the ticker stalls as the CI runners stall it.

    The stall is more than half of a 20 ms call, of the size #109 reports for the macOS wheel job,
    where the largest gap against half the call failed every try.
    """
    _machine(monkeypatch, _Control(stall=0.013, period=_WAKE_PERIOD), lambda scale: 0.01 * scale)
    _unskipped(lambda: _check_case("released", _instant))


def test_a_stall_of_several_floors_does_not_fail_a_call_that_releases_the_gil(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A call that releases the GIL passes where one stall is several times a short call's floor.

    A stall of 80 ms is four times the 20 ms a call needs where the machine does not stall. The call
    cannot grow past 0.12 s, as a case held by a cap cannot: past its floor, short of its target,
    so growth ends at the doubling cap and returns that scale. Judging the largest gap against a
    floor that is a multiple of such a stall asked for a longer call than it can be. A skip fails
    the test: such a floor, or growth that does not return the capped scale, would skip the case.
    """
    control = _Control(stall=0.08, period=_WAKE_PERIOD)
    assert _floor(control) < 0.12 < _TARGET_FACTOR * _floor(control)
    _machine(monkeypatch, control, lambda scale: 0.01 * min(scale, 12))
    _unskipped(lambda: _check_case("capped", _instant))


def _scripted(monkeypatch: pytest.MonkeyPatch, failing: set[int]) -> list[int]:
    """A released call on the stalled machine whose telling tries in ``failing`` show no tick.

    A scale's try lasts ``0.0075 * scale`` s. With ``_STALLED``'s floor of 0.1036 s and target of
    0.1554 s, scale 16 (0.12 s) is the first telling scale and short of the target, so ``_grown``
    judges it, and scale 32 (0.24 s) reaches the target, so ``_grown`` judges it again: both places
    that take tries one at a time are reached. The telling tries are counted from 0 across both.

    Args:
        monkeypatch (pytest.MonkeyPatch): The test's, which undoes the replacement.
        failing (set[int]): The indices of the telling tries whose ticks are taken away.

    Returns:
        list[int]: The scale of each try, in the order the tries were made.
    """
    _machine(monkeypatch, _STALLED, lambda scale: 0.0075 * scale)
    module = sys.modules[__name__]
    released: Callable[[Callable[[], object]], _Try] = module._ticked
    floor = _floor(_STALLED)
    assert floor < 0.0075 * 16 < _TARGET_FACTOR * floor <= 0.0075 * 32
    scales: list[int] = []
    telling = 0

    def scripted(call: Callable[[], object]) -> _Try:
        nonlocal telling
        t = released(call)
        scales.append(cast(int, call()))
        if t.duration >= floor:
            if telling in failing:
                t = t._replace(ticks=0)
            telling += 1
        return t

    monkeypatch.setattr(module, "_ticked", scripted)
    return scales


_GROWN = [1, 2, 4, 8, 16]
"""The scales ``_scripted`` tries once each, up to and including its first telling one, 16."""


@pytest.mark.parametrize(
    ("failing", "expected"),
    [
        (set(), [*_GROWN, 32]),
        ({0}, [*_GROWN, 16, 32]),
        ({0, 1}, [*_GROWN, 16, 16, 32]),
        ({1}, [*_GROWN, 32, 32]),
        ({1, 2}, [*_GROWN, 32, 32, 32]),
    ],
    ids=[
        "pass",
        "first-scale-pass-second",
        "first-scale-pass-third",
        "last-scale-pass-second",
        "last-scale-pass-third",
    ],
)
def test_a_case_is_tried_again_only_while_its_telling_tries_fail(
    failing: set[int], expected: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A telling try that passes ends the judgement at its scale; one that fails is tried again.

    The judgement passes on any telling try with ``_N_MIN`` ticks, so a try after a passing one
    cannot change it. Bug caught (#143): two more tries at the first telling scale and two at the
    last ran on every case, each at least a floor long. A judgement that stopped at a failed try
    would fail a released call whose first try a stall took.
    """
    scales = _scripted(monkeypatch, failing)
    _unskipped(lambda: _check_case("released", _instant))
    assert scales == expected


@pytest.mark.parametrize(
    ("failing", "expected"),
    [({0, 1, 2}, [*_GROWN, 16, 16]), ({1, 2, 3}, [*_GROWN, 32, 32, 32])],
    ids=["first-scale", "last-scale"],
)
def test_three_failed_telling_tries_fail_the_case(
    failing: set[int], expected: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A scale whose three telling tries all fail fails the case, after those three and no more."""
    scales = _scripted(monkeypatch, failing)
    with pytest.raises(AssertionError, match="released: blocked"):
        _unskipped(lambda: _check_case("released", _instant))
    assert scales == expected


def _uneven(
    monkeypatch: pytest.MonkeyPatch,
    first: Callable[[int], float],
    later: Callable[[int], float],
    starved: Callable[[int], bool],
    *,
    held: bool = False,
) -> list[int]:
    """A stalled machine whose first try at a scale lasts longer, or shorter, than the later ones.

    A first try can last several times the later ones at its scale, cold where they are warm, or
    lengthened by a stall that also takes its ticks, while the later ones fall short of the floor,
    as a case's tries did on the macOS wheel job (#143).

    Args:
        monkeypatch (pytest.MonkeyPatch): The test's, which undoes the replacement.
        first (Callable[[int], float]): The first try's duration at a scale, in seconds.
        later (Callable[[int], float]): A later try's duration at a scale, in seconds.
        starved (Callable[[int], bool]): Whether the first try at a scale shows no tick.
        held (bool): Whether every try shows no tick, as on a call that holds the GIL.

    Returns:
        list[int]: The scale of each try, in the order the tries were made.
    """
    module = sys.modules[__name__]
    monkeypatch.setattr(module, "_control", lambda: _STALLED)
    scales: list[int] = []

    def ticked(call: Callable[[], object]) -> _Try:
        scale = cast(int, call())
        is_first = scale not in scales
        scales.append(scale)
        duration = first(scale) if is_first else later(scale)
        t = _released(_STALLED, lambda _scale: duration)(call)
        return t._replace(ticks=0) if held or (is_first and starved(scale)) else t

    monkeypatch.setattr(module, "_ticked", ticked)
    return scales


@pytest.mark.parametrize(
    ("first", "later", "starved", "expected"),
    [
        (
            lambda s: 0.12 if s == 8 else 0.0075 * s,
            lambda s: 0.0075 * s,
            lambda s: s == 8,
            [1, 2, 4, 8, 8, 8, 16, 32],
        ),
        (
            lambda s: 0.0075 * s,
            lambda s: 0.09 if s == 32 else 0.0075 * s,
            lambda s: s == 32,
            [*_GROWN, 32, 32, 32, 64],
        ),
    ],
    ids=["first-telling-scale", "last-scale"],
)
def test_a_scale_whose_later_tries_fall_short_does_not_fail_a_released_call(
    first: Callable[[int], float],
    later: Callable[[int], float],
    starved: Callable[[int], bool],
    expected: list[int],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A starved first try whose later tries fall short of the floor grows the case on.

    The later tries tell nothing, so the starved try is the only one that told: judging the case on
    it fails a released call on one stall. The case grows on, and passes at the next telling scale.
    Bug caught (#143): ``to_open_bspline`` failed so on the macOS wheel job.
    """
    floor = _floor(_STALLED)
    assert floor <= 0.12 < _TARGET_FACTOR * floor <= 0.0075 * 32
    assert 0.09 < floor <= 0.0075 * 32
    scales = _uneven(monkeypatch, first, later, starved)
    _unskipped(lambda: _check_case("released", _instant))
    assert scales == expected


def test_a_held_call_whose_later_tries_fall_short_fails_at_a_larger_scale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A held call whose later tries fall short of the floor still fails, where they reach it."""
    scales = _uneven(
        monkeypatch,
        lambda s: 0.12 if s == 8 else 0.0075 * s,
        lambda s: 0.0075 * s,
        lambda _s: True,
        held=True,
    )
    with pytest.raises(AssertionError, match="held: blocked"):
        _unskipped(lambda: _check_case("held", _instant))
    assert scales == [1, 2, 4, 8, 8, 8, 16, 16, 16]


def test_a_case_whose_later_tries_always_fall_short_is_skipped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A case whose later tries fall short of the floor at every scale is skipped, loudly.

    Its first tries tell and are starved, so it is judged at every scale and never told: neither a
    pass nor a failure is shown. Growth ends at the doubling cap and skips there.
    """
    scales = _uneven(monkeypatch, lambda _s: 0.12, lambda _s: 0.05, lambda _s: True)
    with pytest.raises(pytest.skip.Exception, match="cannot tell on this machine") as info:
        _check_case("uneven", _instant)
    assert "the later tries of the last scale" in str(info.value)
    assert scales == [2**d for d in range(_MAX_DOUBLINGS + 1) for _ in range(_TRIES)]


def test_a_case_left_untold_at_the_memory_cap_is_skipped(monkeypatch: pytest.MonkeyPatch) -> None:
    """A scale left untold where a doubling would pass the memory cap ends growth there, loudly.

    Its input is six tenths of the cap, so the case is judged at scale 1 and does not grow past it.
    """
    _uneven(monkeypatch, lambda _s: 0.12, lambda _s: 0.05, lambda _s: True)

    def heavy(scale: int) -> _Setup:
        def setup() -> Callable[[], object]:
            buffer = np.empty(scale * (6 * _MAX_TRACED_BYTES // 10), dtype=np.uint8)  # untouched
            return lambda: scale + 0 * buffer.size

        return setup

    with pytest.raises(pytest.skip.Exception, match="memory cap") as info:
        _check_case("heavy", heavy)
    assert "the later tries of the last scale" in str(info.value)
    assert "scale 2:" not in str(info.value)


def test_the_floor_grows_with_one_stall() -> None:
    """The floor grows by the control's stall, once, and by ``2 * _N_MIN`` periods.

    Oracle: the module docstring's floor, ``S + 2 * _N_MIN * p``, at dyadic values whose sums are
    exact in binary, so the comparison is exact. A floor of several stalls, one that no longer
    grows with the period, or one no longer held at ``_MIN_DURATION`` for a short control fails it.
    """
    period = 2.0**-10
    assert 16 * period < _MIN_DURATION
    assert _floor(_Control(stall=0.0, period=period)) == _MIN_DURATION
    assert _floor(_Control(stall=0.25, period=period)) == 0.25 + 16 * period
    assert _floor(_Control(stall=0.5, period=period)) == 0.5 + 16 * period
    assert _floor(_Control(stall=0.25, period=2 * period)) == 0.25 + 32 * period


_SWITCH_INTERVAL = 0.02  # long beside a short call, so a release shows as a wait of about this
_SHORT_TRIES = 10


def _small_compose() -> Callable[[], object]:
    outer, inner = Bezier(_rng().random((4, 1))), Bezier(_rng().random((4, 4, 1)))
    return lambda: outer.compose(inner)


_SMALL = _net((4, 4, 2))


def _cold_reduction_error(b: Bezier) -> object:
    """Reduce a curve whose exact operator is built in the call: a short build at a low degree."""
    reduction_cache_clear()
    return b.degree_reduction_error(1)


def _cold_reduction(b: Bezier) -> object:
    """Reduce as ``_cold_reduction_error`` does, returning the reduced Bezier."""
    reduction_cache_clear()
    return b.reduce_degree(1)


def _cold_minimization(b: Bezier) -> object:
    """Minimize a curve whose first trial's exact operator is built in the call."""
    reduction_cache_clear()
    return b.minimize_degree()


def _cold_zero_tol_minimization(b: Bezier) -> object:
    """Minimize with ``tol=0``, which runs no trial and builds nothing, up to ``bincoeff_max_n``."""
    reduction_cache_clear()
    return b.minimize_degree(0.0)


def _refused_minimization(b: Bezier) -> object:
    """Minimize a curve of degree above ``bincoeff_max_n`` (61), which the call refuses at once."""
    reduction_cache_clear()  # unrefused, the call would build an operator above the threshold
    with pytest.raises(ValueError, match="binomial coefficients"):
        b.minimize_degree()
    return None


SHORT_CALLS: dict[str, _Setup] = {
    "split": _on(_SMALL, lambda b: b.split(0, 0.3)),
    "multiply": _on(_SMALL, lambda b: b.multiply(b)),
    # 784 points of rank 3: 3 * 784^2 products, below the threshold, where counting every
    # coordinate pair (9 * 784^2) would be above it.
    "multiply rank 3": _on(_net((28, 28, 3)), lambda b: b.multiply(b)),
    "compose": _small_compose,
    "reduce_degree": _on(_SMALL, lambda b: b.reduce_degree(1)),
    "degree_reduction_error": _on(_SMALL, lambda b: b.degree_reduction_error(1)),
    # A cold build at degree 10 is estimated at 16 * 2290 operations, two orders below the
    # threshold; at degree 61 with ``tol=0`` the call builds nothing and copies the net, wide
    # enough here that the call is not trivially short.
    "degree_reduction_error cold": _on(_net((11, 1)), _cold_reduction_error),
    "reduce_degree cold": _on(_net((11, 1)), _cold_reduction),
    "minimize_degree": _on(_SMALL, lambda b: b.minimize_degree()),
    "minimize_degree cold": _on(_net((11, 1)), _cold_minimization),
    "minimize_degree tol 0 cold": _on(_net((62, 2000)), _cold_zero_tol_minimization),
    "minimize_degree refused": _on(_net((63, 1)), _refused_minimization),
    "fit_bezier tensor": lambda: lambda: fit_bezier(
        _rng().random((5, 5)), [np.linspace(0.0, 1.0, 5)] * 2, degree=[3, 3]
    ),
    "fit_bezier scattered": lambda: lambda: fit_bezier(
        np.ones(20), _rng().random((20, 2)), degree=[2, 2]
    ),
    "fit_bspline tensor": lambda: lambda: fit_bspline(
        _rng().random((8, 8)), [np.linspace(0.0, 1.0, 8)] * 2, create_uniform_space(2, [4, 4])
    ),
    "fit_bspline scattered": lambda: lambda: fit_bspline(
        np.ones(40), _rng().random((40, 2)), create_uniform_space(1, [2, 2])
    ),
    "quasi_interpolate_bspline": lambda: lambda: quasi_interpolate_bspline(
        lambda pts: np.ones(pts.shape[0]), create_uniform_space(2, [4, 4])
    ),
    # Sized so that each estimate is at most a tenth of the threshold while the call is not
    # trivially short: 300^2 cells of 4 stores, 300^2 of 4 operations, 100^2 of 4 + 5, and a BVH
    # of 40^2 cells at 4 operations per cell for its corners and each of its 11 full levels.
    "collect_cell_bounds": _collect_cell_bounds(300),
    "partition_grid": _block_partition(300),
    "cell_quadrature selection": _selected_cell_quadrature(100),
    "query_aabb first": _first_query(40),
    # Each estimate at most a tenth of the threshold (the long entry's formula, at these sizes),
    # with the call not trivially short.
    "insert_knots": _on_spline(
        3, [97, 97], 3, lambda b: b.insert_knots([np.linspace(0.0, 1.0, 202)[1:-1], None])
    ),
    "to_open_bspline": _on_spline(3, [100, 100], 3, lambda b: b.to_open_bspline(), periodic=True),
    "to_periodic": _to_periodic(80),
    "subdivide": _on_spline(3, [120, 120], 3, lambda b: b.subdivide([2, 1])),
    "Bspline.restrict": _on_spline(3, [300, 300], 3, lambda b: b.restrict([(0.2, 0.7), None])),
    "Bspline.split": _on_spline(3, [200, 200], 3, lambda b: b.split(0, 0.3)),
    "compute_inserted_knot_vector": _inserted_knot_vector(100_000, 50_000, shuffled=False),
    # Smaller than compute_inserted_knot_vector's: building the space, which the estimate leaves
    # out (no space construction releases the GIL), costs several times the merge.
    "insert_knots_space": _inserted_space(20_000, 10_000, periodic=True),
    "compute_uniform_subdivision_knots": _subdivision_knots(100_000),
    "elevate_degree": _on_spline(3, [140, 140], 3, lambda b: b.elevate_degree([1, 0])),
    "Bspline.reduce_degree": _on_spline(3, [40, 40], 3, lambda b: b.reduce_degree([1, 0])),
    "remove_knots": _remove_knots(97, 4),
    "derivative": _on_spline(3, [197, 197], 3, lambda b: b.derivative(1)),
    "derivative keep_degree": _on_spline(
        3, [147, 147], 3, lambda b: b.derivative(0, keep_degree=True)
    ),
    # Knots that do not nest: each receives about 120, the estimate counts the one of difference.
    "refine_to_common_space_1d": _refine_to_common(3, 120, 121, 97),
    "make_compat": _make_compat((3, [100, 100]), (3, [101, 101])),
    "create_ruled": _ruled(170, 0),
    "create_revolution": _revolution(37),
    "create_coons_surface": _coons_surface(147),
    "create_coons_volume": _coons_volume(17),
    "join": _join([200, 200]),
    # Refused before any work, by an argument the estimate reads, on inputs whose estimate would
    # otherwise be above the threshold (the long entries' sizes at scale 1, or ones of the long
    # entry's formula above it), so each counts no work and keeps the GIL: one per refining,
    # modifying and CAD call that has such a refusal. Where the Python wrapper refuses the argument
    # itself, the entry calls the binding, whose refusal it pins.
    # The knots are made outside the timed call, since NumPy releases the GIL to compute them.
    "insert_knots refused": _refused(
        _prepared(
            lambda: (_spline(7, [593, 593], 3), np.linspace(0.0, 1.0, 1002)[1:-1]),
            lambda bk: bk[0]._h.insert_knots([bk[1]]),
        ),
        "sequence length",
    ),
    "to_open_bspline refused": _refused(
        _on_spline(3, [800, 800], 3, lambda b: b.to_open_bspline()), "already open"
    ),
    "to_periodic refused": _refused(_to_periodic(1400, continuity=9), "continuity must be in"),
    # Regularity -2, not one above the degree, for which the unmirrored estimate is negative.
    "subdivide refused": _refused(
        _on_spline(7, [840, 840], 3, lambda b: b.subdivide([2, 2], -2)), "regularity must be in"
    ),
    "Bspline.restrict refused": _refused(
        _on_spline(3, [1300, 1300], 3, lambda b: b.restrict([(0.7, 0.2), None])), "strictly less"
    ),
    # Both bounds on the ends of a clamped direction: nothing to restrict.
    "Bspline.restrict full domain refused": _refused(
        _on_spline(3, [1300, 1300], 3, lambda b: b.restrict([(0.0, 1.0), None])),
        "nothing to restrict",
    ),
    "Bspline.split refused": _refused(
        _on_spline(7, [993, 993], 3, lambda b: b.split(0, 1.5)), "strictly inside"
    ),
    # 2 (n + 0) for n = 2.2e6 + 3 knots: above the threshold, which the long entry's knots alone,
    # at scale 1, are not.
    "compute_inserted_knot_vector refused": _refused(
        _inserted_knot_vector(2_200_000, 0, shuffled=False), "must not be empty"
    ),
    # No new knot: zero, for a space whose 2.2e6 + 3 knots alone put the estimate above it.
    "insert_knots_space refused": _refused(
        _inserted_space(2_200_000, 0, periodic=True), "must not be empty"
    ),
    "compute_uniform_subdivision_knots refused": _refused(
        _subdivision_knots(4_500_000, count=1), "must be >= 2"
    ),
    "elevate_degree refused": _refused(
        _on_spline(3, [997, 997], 3, lambda b: b.elevate_degree([59, 0])),
        "B-spline elevation accepts",
    ),
    # The first direction refused, the second reducible: unmirrored, the second would count.
    "Bspline.reduce_degree refused": _refused(
        _on_spline(3, [215, 215], 3, lambda b: b._h.reduce_degree([4, 1])), "exceeds current degree"
    ),
    "remove_knots refused": _refused(
        _on_spline(
            3, [597, 597], 3, lambda b: b._h.remove_knots([np.arange(1, 37) / 597], None, None)
        ),
        "sequence length",
    ),
    "derivative refused": _refused(
        _on_spline(3, [1097, 1097], 3, lambda b: b._h.derivative(5)), "direction must be in"
    ),
    "derivative keep_degree refused": _refused(
        _on_spline(3, [897, 897], 3, lambda b: b._h.derivative_keep_degree(5)),
        "direction must be in",
    ),
    # A cubic surface of 803^2 points beside a curve of 3003: of different dimension, refused. Read
    # as if direction 0 were common to both, the surface would receive the curve's 2200 extra knots,
    # 2409 * ((803 + 2200) * 4 - 12), about 2.9e7, above the threshold; an out-of-range direction is
    # refused too, but counted as no work whether or not it is refused, so it pins nothing here.
    "refine_to_common_space_1d refused": _refused(
        _prepared(
            lambda: (_spline(3, [800, 800], 3), _spline(3, [3000], 3)),
            lambda ab: ext.bspline.refine_to_common_space_1d(ab[0]._h, ab[1]._h, 0),
        ),
        "same dimension",
    ),
    "make_compat refused": _refused(
        _make_compat((3, [500, 500]), (3, [501, 501]), axes=[9]), "out of range"
    ),
    # A degree-0 curve of 20000 intervals against one of degree 62: the elevation to 62 is refused
    # before any work, so the estimate counts none of it, where its averaged rows alone, about 4e7,
    # would put it above the threshold.
    "make_compat refused above the degree limit": _refused(
        _make_compat((0, [20_000]), (62, [1]), rank=1), ELEVATION_LIMIT_MSG
    ),
    "join refused above the degree limit": _refused(
        _prepared(
            lambda: (_spline(0, [20_000], 1), _spline(62, [1], 1)), lambda pair: join(*pair, 0)
        ),
        ELEVATION_LIMIT_MSG,
    ),
    # A 2D join along direction 0, refused in direction 1 at its first input, a degree-0 surface of
    # 1100 by 1500 intervals against a degree-62 one: nothing runs before the refusal, so the
    # estimate is zero. An estimate that went on past it, to four times the larger half's net (both
    # are cubic along the axis: no elevation there), 4 * 1103 * 1500 values, about 6.6e6, would be
    # above the threshold.
    "join refused above the degree limit in the other direction": _refused(
        _join_pair(([3, 0], [1100, 1500]), ([3, 62], [1, 1]), rank=1), ELEVATION_LIMIT_MSG
    ),
    # A degree-0 surface of 1600^2 intervals against a degree-62 one: refused at the first, before
    # any work, so the estimate is zero. An estimate that went on to the stacked net, 2 * (1600^2 +
    # 63^2) values, about 5.1e6, would be above the threshold.
    "create_ruled refused above the degree limit": _refused(
        _ruled_pair((0, [1600, 1600]), (62, [1, 1]), rank=1), ELEVATION_LIMIT_MSG
    ),
    # Two cubic volumes of 73^3 points: twice their nets alone is above the threshold.
    "create_ruled refused": _refused(
        _prepared(
            lambda: (_spline(3, [70, 70, 70], 3), _spline(3, [70, 70, 70], 3)),
            lambda pair: create_ruled(*pair),
        ),
        "requires dim <= 2",
    ),
    "create_revolution refused": _refused(
        _on_spline(3, [380, 380], 3, lambda b: create_revolution(b, [0.0] * 3, axis=[0.0] * 3)),
        "must be non-zero",
    ),
    # The first curve is the surface itself, whose extents alone put the estimate above it. The
    # other curves are taken outside the timed call, as the faces below are.
    "create_coons_surface refused": _refused(
        _prepared(
            lambda: _surface_and_curves(1200),
            lambda sc: create_coons_surface(((sc[0], sc[1]), (sc[2], sc[3]))),
        ),
        "must be 1D",
    ),
    # The first face is the volume itself. The faces are taken outside the timed call: with
    # them inside, the mutant that releases the GIL for every call passed this entry.
    "create_coons_volume refused": _refused(
        _prepared(
            lambda: _volume_and_faces(70),
            lambda vf: ext.cad.create_coons_volume(*vf),
        ),
        "must be 2D",
    ),
    "join refused": _refused(
        _prepared(lambda: _spline(3, [1000, 1700], 3).split(0, 0.5), lambda h: join(*h, 7)),
        "axis must be in",
    ),
}


def _fastest_under_contention(call: Callable[[], object]) -> float:
    """Time ``call`` while another thread spins in bytecode; return the fastest of several tries.

    Args:
        call (Callable[[], object]): The call to time.

    Returns:
        float: The shortest duration, in seconds.
    """
    call()  # warm: the reduction operators enter the process table, the imports are done
    stop = threading.Event()

    def spin() -> None:
        x = 0
        while not stop.is_set():
            x += 1

    previous = sys.getswitchinterval()
    sys.setswitchinterval(_SWITCH_INTERVAL)
    spinner = threading.Thread(target=spin)
    spinner.start()
    try:
        durations = []
        for _ in range(_SHORT_TRIES):
            t0 = time.perf_counter()
            call()
            durations.append(time.perf_counter() - t0)
    finally:
        stop.set()
        spinner.join()
        sys.setswitchinterval(previous)
    return min(durations)


@pytest.mark.parametrize("name", list(SHORT_CALLS))
def test_short_call_keeps_the_gil(name: str) -> None:
    """A short call is not delayed by a switch interval when another thread is CPU-bound.

    A call that releases the GIL hands it to the spinning thread, which keeps it until its switch
    interval expires, so every try lasts about that interval; one that keeps it returns in far less.
    The wrapper's own bytecode also yields the GIL to the spinner once per interval, so a try that
    straddles that moment waits too, whatever the compiled call does; the fastest of ten tries must
    be under half the interval, so those tries, and a descheduled one, do not decide it. Rarely a
    whole batch of tries waits (the cause is not established), so the best of three batches, each
    with its own spinning thread, is taken; a call that releases waits in every batch.
    """
    setup = SHORT_CALLS[name]
    fastest = min(_fastest_under_contention(setup()) for _ in range(3))
    assert fastest < 0.5 * _SWITCH_INTERVAL, f"{name}: fastest {fastest:.4f} s under contention"


# How many times as long as the refusal of an elevation by one the refusal of the largest increment
# may take: a heuristic margin, not derived. The refusal reads the knots once whatever the
# increment, so the two differ by the noise of one call, where an estimate that walks the knots at
# each step takes about the square of the increment times as long.
_INCREMENT_FACTOR = 10


def _refusal_time(b: Bspline, increment: int) -> float:
    """The fastest of ``_SHORT_TRIES`` refusals of ``b.elevate_degree(increment)``, in seconds."""
    fastest = math.inf
    for _ in range(_SHORT_TRIES):
        t0 = time.perf_counter()
        with pytest.raises(ValueError, match="needs a clamped knot vector"):
            b.elevate_degree(increment)
        fastest = min(fastest, time.perf_counter() - t0)
    return fastest


def test_the_estimate_of_an_elevation_does_not_walk_the_knots_at_every_step() -> None:
    """A refusal after the estimate takes as long at the largest increment as at one.

    A quadratic of 200000 uniform intervals on unclamped knots is refused in one pass over its
    knots, after the estimate, which runs first and holds the GIL. Its interior knots are simple,
    so each multiplicity exceeds the degree less 2 and no blend is counted at any increment: the
    estimate must not walk the knots to find that out. Oracle: the call's own duration at an
    increment of 1, where the estimate walks one step. Bug caught: a walk of the knots at each of
    the 59 steps, which holds the GIL for as long as the refusal takes.
    """
    p = 2
    knots = np.arange(-p, 200_000 + p + 1, dtype=np.float64) / 200_000
    space = BsplineSpace1D(knots, p)
    b = Bspline(BsplineSpace([space]), _rng().random((space.num_basis, 1)))

    largest = 61 - p
    one, many = _refusal_time(b, 1), _refusal_time(b, largest)

    assert many < _INCREMENT_FACTOR * one, f"{many:.4f} s at {largest}, {one:.4f} s at 1"


# Batches of the pool-call test, each with its own spinner. Every counted batch must show the
# hand-over, so a batch more is one more chance of a false failure and one more chance to count a
# batch at all: three is a heuristic balance between the two, not a derived number.
_BATCHES = 3
# The buffer the control's duration is measured on, long enough for the timer to resolve it; the
# control's own buffer is scaled from it, and never below CPython's ``HASHLIB_GIL_MINSIZE``
# (2048 bytes, ``Modules/hashlib.h``), under which ``hashlib`` keeps the GIL.
_CONTROL_PROBE_BYTES = 1 << 20
_CONTROL_MIN_BYTES = 1 << 12


def _releasing_control(call: Callable[[], object]) -> Callable[[], object]:
    """Return a stdlib call that releases the GIL and runs about twice as long as ``call``.

    ``hashlib.sha256`` releases the GIL while it digests a buffer of at least
    ``HASHLIB_GIL_MINSIZE`` bytes, and is not pantr. Its duration is measured on a 1 MiB probe
    and its buffer scaled by the ratio of the two calls' unloaded durations, times 2 (a heuristic
    margin, not derived), so the control is not the shorter of the two, which would give the
    spinner less time to be scheduled than the pantr call gives it, nor much the longer, which
    would let it hand over where the pantr call could not.

    Args:
        call (Callable[[], object]): The call the control stands beside, already warm.

    Returns:
        Callable[[], object]: The control.
    """

    def fastest(f: Callable[[], object]) -> float:
        f()  # warm
        durations = []
        for _ in range(_SHORT_TRIES):
            t0 = time.perf_counter()
            f()
            durations.append(time.perf_counter() - t0)
        return min(durations)

    probe = bytes(_CONTROL_PROBE_BYTES)
    ratio = fastest(call) / fastest(lambda: hashlib.sha256(probe).digest())
    size = max(_CONTROL_MIN_BYTES, math.ceil(2 * ratio * _CONTROL_PROBE_BYTES))
    buffer = bytes(size)
    return lambda: hashlib.sha256(buffer).digest()


def _interleaved_medians(
    call: Callable[[], object], control: Callable[[], object]
) -> tuple[float, float]:
    """Time ``call`` and ``control`` in turn while another thread spins; return both medians.

    Args:
        call (Callable[[], object]): The call under test, already warm.
        control (Callable[[], object]): A call that certainly releases the GIL.

    Returns:
        tuple[float, float]: The median durations of ``call`` and ``control``, in seconds.
    """
    stop = threading.Event()

    def spin() -> None:
        x = 0
        while not stop.is_set():
            x += 1

    previous = sys.getswitchinterval()
    sys.setswitchinterval(_SWITCH_INTERVAL)
    spinner = threading.Thread(target=spin)
    spinner.start()
    try:
        durations: tuple[list[float], list[float]] = ([], [])
        for _ in range(_SHORT_TRIES):
            for f, out in zip((call, control), durations, strict=True):
                t0 = time.perf_counter()
                f()
                out.append(time.perf_counter() - t0)
    finally:
        stop.set()
        spinner.join()
        sys.setswitchinterval(previous)
    call_median, control_median = (sorted(d)[len(d) // 2] for d in durations)
    return call_median, control_median


@pytest.mark.skipif(
    "PYTEST_XDIST_WORKER" in os.environ
    or not hasattr(os, "sched_getaffinity")
    or len(os.sched_getaffinity(0)) < 2,
    reason="the call is shorter than the time the spinning thread needs to be scheduled, so it "
    "takes the released GIL only from a free core; under xdist workers or on one CPU it often has "
    "none and the release cannot be seen (the serial coverage run has one)",
)
def test_pool_call_releases_the_gil() -> None:
    """A call that reaches the pool releases the GIL, however short.

    A curve of 20 control points evaluated at 8000 points is ``160000`` operations, above the pool's
    threshold (``parallel_min_ops``, ``2**17``) and far below ``gil_release_min_ops`` (``2**22``),
    so it releases only because it reaches the pool. A released call hands the GIL to the spinning
    thread and waits for its switch interval, so the median try lasts about that interval; one that
    kept it would return in far less. Bug caught: pool calls gated on the non-pool threshold, which
    made Python threads that each run such calls serialize.

    The hand-over shows only if the spinner is scheduled and takes the GIL before the short call
    returns, which a shared host does not always allow (issue #18). So each
    batch also times a control that certainly releases, interleaved with the pantr call, and only
    a batch whose control hands over decides: the pantr call must hand over in every such batch,
    and the test skips, with the control's medians, when no batch does.
    """
    curve = Bezier(_rng().random((20, 1)))
    pts = _rng().random(8000)
    curve.evaluate(pts)  # warm
    control = _releasing_control(lambda: curve.evaluate(pts))
    batches = [_interleaved_medians(lambda: curve.evaluate(pts), control) for _ in range(_BATCHES)]
    if all(ctrl < 0.5 * _SWITCH_INTERVAL for _, ctrl in batches):
        controls = ", ".join(f"{ctrl:.4f}" for _, ctrl in batches)
        pytest.skip(
            f"the host cannot show a release: the control's median was below half the switch "
            f"interval ({_SWITCH_INTERVAL} s) in every batch: {controls} s"
        )
    kept = [
        (p, c) for p, c in batches if c >= 0.5 * _SWITCH_INTERVAL and p < 0.5 * _SWITCH_INTERVAL
    ]
    assert not kept, (
        f"(pantr, control) medians {', '.join(f'({p:.4f}, {c:.4f})' for p, c in kept)} s: the "
        f"control handed the GIL over (switch interval {_SWITCH_INTERVAL} s) and the pantr call "
        f"kept it"
    )
