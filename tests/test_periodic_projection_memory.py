"""The conversion to periodic form runs in time and memory linear in the number of control points.

``elevate_degree`` on a periodic direction raises the open form and projects it back onto the
periodic space (``to_periodic_1d``), a least-squares problem with one row per open control point and
one column per periodic one. Held dense, its matrix alone is ``8 N (N - q)`` bytes for ``N`` open
control points of degree ``q``: about 29 GB for 2e4 cubic intervals elevated by two, where ``N`` is
about 6e4. Held by its nonzeros it is ``O(N q)``.

Each memory test elevates in a child process whose address space is capped at what it maps already
plus ``_budget``, so a dense matrix fails its allocation at once and takes nothing from the machine.
"""

import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from tests._tree_env import subprocess_env

_VALUES_PER_ROW = 24
"""Eight-byte values the budget allows per open control point, besides its row's nonzeros.

Alive at once, per open control point: the knot vectors and the nets of the open, clamped and
periodic forms and of the elevation's own steps, the right-hand side in its coordinate units, the
residuals and the solution (two coordinates each), some of them in vectors grown to twice their
size. That is about twelve values; the rest is a margin, admitted as a heuristic."""

_VALUES_PER_ENTRY = 2
"""Eight-byte values the budget allows per entry of a row of the change of basis, ``q + 1`` of them.

Each nonzero is held as its value and its column. A budget linear in ``q`` refuses a footprint
quadratic in it at the larger degree tested, where ``(q + 1)^2`` passes ``_VALUES_PER_ROW +
_VALUES_PER_ENTRY (q + 1)`` several times over."""

_FIXED_BUDGET = 32 << 20
"""Bytes allowed whatever the size, for the allocator's and Python's own growth: a heuristic."""

_KNOT_ROUNDING = 4
"""Factor on ``q eps |t| / h`` in the deviation an elevation may show, admitted as a heuristic.

The knots ``i / n`` are rounded by up to ``eps |t|``, and a coefficient of the change of basis is a
ratio of knot differences of size ``h = 1 / n``, so each carries a relative error of ``eps |t| /
h``; a point of the curve sums ``q + 1`` of them."""

_CHILD = textwrap.dedent(
    """
    import resource

    import numpy as np

    from pantr.bspline import (
        Bspline,
        BsplineSpace,
        BsplineSpace1D,
        create_uniform_periodic_knots,
    )


    def curve(n):
        knots = create_uniform_periodic_knots(n, {degree}, continuity={degree} - 1)
        space = BsplineSpace([BsplineSpace1D(knots, {degree}, periodic=True)])
        return Bspline(space, np.random.default_rng(7).random((n, 2)))


    # Loads what the call needs before the cap.
    curve(16).elevate_degree({increment}).evaluate(np.linspace(0.0, 1.0, 11))
    original = curve({n})
    with open("/proc/self/statm") as statm:
        mapped = int(statm.read().split()[0]) * resource.getpagesize()
    _, hard = resource.getrlimit(resource.RLIMIT_AS)
    resource.setrlimit(resource.RLIMIT_AS, (mapped + {budget}, hard))
    try:
        elevated = original.elevate_degree({increment})
    except MemoryError:
        print("MemoryError")
        raise SystemExit
    resource.setrlimit(resource.RLIMIT_AS, (hard, hard))
    space = elevated.space.spaces[0]
    # Every interval, at its midpoint.
    x = (np.arange({n}) + 0.5) / {n}
    deviation = np.abs(elevated.evaluate(x) - original.evaluate(x)).max()
    print(space.degree, space.periodic, deviation)
    """
)


def _budget(n: int, degree: int, increment: int) -> int:
    """Return the bytes an elevation of ``n`` intervals may map: linear in ``n`` and the degree.

    Args:
        n (int): Intervals of the maximally smooth periodic curve.
        degree (int): Its degree.
        increment (int): The degree elevation.

    Returns:
        int: ``_FIXED_BUDGET`` plus, for each of the open form's rows, ``_VALUES_PER_ROW``
        eight-byte values and ``_VALUES_PER_ENTRY`` for each of its ``q + 1`` entries; the open
        form has ``increment + 1`` rows per interval and ``degree`` more at the ends.
    """
    rows = (increment + 1) * n + degree
    per_row = _VALUES_PER_ROW + _VALUES_PER_ENTRY * (degree + increment + 1)
    return _FIXED_BUDGET + 8 * per_row * rows


@pytest.mark.skipif(
    sys.platform != "linux",
    reason="the cap reads /proc and needs RLIMIT_AS to be enforced, which only Linux does",
)
@pytest.mark.parametrize(
    ("n", "degree", "increment"),
    [(10_000, 3, 2), (20_000, 3, 2), (100_000, 3, 2), (100_000, 10, 3)],
)
def test_periodic_elevation_runs_in_linear_memory(n: int, degree: int, increment: int) -> None:
    """Elevating ``n`` periodic intervals fits ``_budget`` and gives the same periodic curve.

    Oracle: the original curve, which elevation must not change, at the midpoint of every interval,
    within ``4096 eps M`` plus ``_KNOT_ROUNDING q eps |t| / h`` times ``M``, with ``M <= 1`` the
    largest control point, ``|t| <= 2`` and ``h = 1 / n``; and the elevated degree, periodic.
    """
    budget = _budget(n, degree, increment)
    rows = (increment + 1) * n
    assert 8 * rows * rows > 10 * budget, "the cap would let a dense matrix through"
    # One thread: each further thread of the pool maps its own stack.
    env = {**subprocess_env(), "PANTR_NUM_THREADS": "1"}
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            _CHILD.format(n=n, degree=degree, increment=increment, budget=budget),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    detail = f"exit {proc.returncode}; stdout {proc.stdout!r}; stderr tail {proc.stderr[-400:]!r}"
    assert proc.returncode == 0, detail
    assert proc.stdout.strip() != "MemoryError", f"cap {budget / 2**20:.0f} MiB: {detail}"
    elevated_degree, periodic, deviation = proc.stdout.split()
    elevated = degree + increment
    assert (int(elevated_degree), periodic) == (elevated, "True"), detail
    eps = float(np.finfo(np.float64).eps)
    tol = (4096 + _KNOT_ROUNDING * elevated * 2.0 * n) * eps
    assert float(deviation) <= tol, detail


_TIME_CHILD = textwrap.dedent(
    """
    import resource
    import time

    import numpy as np

    import pantr
    from pantr.bspline import (
        Bspline,
        BsplineSpace,
        BsplineSpace1D,
        create_uniform_periodic_knots,
    )


    def curve(n):
        knots = create_uniform_periodic_knots(n, 3, continuity=2)
        space = BsplineSpace([BsplineSpace1D(knots, 3, periodic=True)])
        return Bspline(space, np.random.default_rng(7).random((n, 2)))


    curve(16).elevate_degree(2)  # loads what the call needs before the cap
    small, large = curve({small}), curve({large})
    with open("/proc/self/statm") as statm:
        mapped = int(statm.read().split()[0]) * resource.getpagesize()
    resource.setrlimit(resource.RLIMIT_AS, (mapped + {budget},) * 2)
    best = {{"small": float("inf"), "large": float("inf")}}
    with pantr.num_threads(1):
        for _ in range({rounds}):
            for name, c in (("small", small), ("large", large)):
                start = time.perf_counter()
                c.elevate_degree(2)
                best[name] = min(best[name], time.perf_counter() - start)
    print(best["small"], best["large"])
    """
)


_TIME_ROUNDS = 9
"""Rounds of the timing child, the best of which counts: more rounds narrow the spread of the ratio
on a loaded host, at the cost of a longer test."""

_TIME_RATIO_LIMIT = 3.0
"""The ratio of the two times above which the elevation is taken for superlinear.

A time ``L n + Q n^2`` has the ratio ``2 + 2 q / (1 + q)`` from ``n`` to ``2 n``, ``q = Q n / L``
the quadratic share at the smaller size: 2 for a linear time, 4 for a quadratic one, and 3 where
``q = 1``, a quadratic term as large as the linear one at the smaller size, the smallest this test
catches. The limit was checked against a quadratic mutant at ``q`` about 1, which exceeds it. That
the ratio of a linear time stays below it on a loaded host, the side of a false failure, is
observed, not proved."""


@pytest.mark.skipif(
    sys.platform != "linux",
    reason="the child caps its memory through /proc and RLIMIT_AS, which only Linux has",
)
@pytest.mark.skipif(
    "PYTEST_XDIST_WORKER" in os.environ,
    reason="on a CI wheel runner with four xdist workers the ratio of a linear time exceeded "
    "_TIME_RATIO_LIMIT, and the workers sharing its cores are the likely cause, not measured: it "
    "runs where the suite runs serially (make coverage)",
)
def test_periodic_elevation_runs_in_linear_time() -> None:
    """Doubling the intervals of a periodic elevation less than triples its time.

    Linear time doubles it and quadratic time quadruples it; ``_TIME_RATIO_LIMIT`` sits between
    them. The best of ``_TIME_ROUNDS`` rounds on one thread, the two sizes alternating within each
    round so that a change of the host's load reaches both, keeps the noise below the gap. The child
    runs under the memory cap of the larger size, so a dense solve fails its allocation rather than
    taking the machine.
    """
    small, large = 50_000, 100_000
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            _TIME_CHILD.format(
                small=small, large=large, budget=_budget(large, 3, 2), rounds=_TIME_ROUNDS
            ),
        ],
        env=subprocess_env(),
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    detail = f"exit {proc.returncode}; stdout {proc.stdout!r}; stderr tail {proc.stderr[-400:]!r}"
    assert proc.returncode == 0, detail
    t_small, t_large = (float(t) for t in proc.stdout.split())
    assert t_large < _TIME_RATIO_LIMIT * t_small, f"{t_small=:.4f}s {t_large=:.4f}s"
