"""The binding's estimates of degree elevation's work against the kernel's own counts.

``bindings/src/arrays.hpp`` estimates the rows, averaged rows, blends and window rows of the
elevation kernel (``include/pantr/bspline/degree.hpp``) from the interior multiplicities alone, for
the GIL decision of every call that elevates. Oracle: the kernel run on the same knot vector with
its counters on (``elevation_kernel_counts``), a count of what it did, not a formula; each estimate
is derived as the kernel's exact count, so the two must agree to the unit wherever the estimate is
below the release threshold, where it saturates. A dropped term, or a term from the kernel before
it shared its insertions, changes some count on these vectors.
"""

from __future__ import annotations

import math
from typing import Final

import numpy as np
import numpy.typing as npt
import pytest

from pantr._testing import (
    GIL_RELEASE_MIN_OPS,
    elevation_kernel_counts,
    elevation_work_estimate,
)

SEED: Final = 20261221
"""The seed of the random clamped knot vectors."""

CASES: Final = 400
"""Random knot vectors drawn; each takes milliseconds."""


def _clamped(
    rng: np.random.Generator, degree: int, values: int
) -> tuple[npt.NDArray[np.float64], list[int]]:
    """A clamped knot vector on ``[0, 1]`` with ``values`` interior values of random multiplicity.

    Args:
        rng (np.random.Generator): The generator.
        degree (int): The degree.
        values (int): The distinct interior values.

    Returns:
        tuple[npt.NDArray[np.float64], list[int]]: The knots and the interior multiplicities, each
        from 1 to ``degree + 1``, in order.
    """
    inner = np.sort(rng.choice(np.arange(1, 64), size=values, replace=False)) / 64.0
    mults = [int(m) for m in rng.integers(1, degree + 2, size=values)]
    knots = np.concatenate(
        [np.zeros(degree + 1), np.repeat(inner, mults), np.ones(degree + 1)]
    ).astype(np.float64)
    return knots, mults


@pytest.mark.parametrize("chunk", range(4))
def test_estimates_equal_the_kernel_counts(chunk: int) -> None:
    """Each estimate equals the kernel's count on random clamped vectors, increments 1 to 3.

    Degrees from 0 to 24 reach every term: copied points, a missing copy of the smallest value,
    missing copies of the largest, and shared refinements of up to a dozen inner values, whose
    recursion is several levels deep. Bug caught: any term dropped from, or miscounted in,
    ``elevation_rows``, ``elevation_averaged_rows`` or ``elevation_walk``.
    """
    rng = np.random.default_rng([SEED, chunk])
    for _ in range(CASES // 4):
        degree = int(rng.integers(0, 25))
        values = int(rng.integers(0, 12))
        increment = int(rng.integers(1, 4))
        knots, mults = _clamped(rng, degree, values)
        counted = elevation_kernel_counts(knots, degree, increment)
        estimated = elevation_work_estimate(mults, degree, increment)
        assert max(estimated.blends, estimated.window_rows) < GIL_RELEASE_MIN_OPS
        assert estimated == counted, (degree, mults, increment)


def test_estimates_saturate_at_the_threshold() -> None:
    """Where the blends pass the release threshold, the estimate stops there, below the count.

    Oracle: the kernel's count, which keeps counting. A degree-40 curve on 2000 simple knots forms
    more blends than the threshold. Bug caught: a walk that does not stop, or stops above the count.
    """
    degree, intervals = 40, 2000
    knots = np.concatenate(
        [np.zeros(degree), np.linspace(0.0, 1.0, intervals + 1), np.ones(degree)]
    )
    counted = elevation_kernel_counts(knots, degree, 1)
    estimated = elevation_work_estimate([1] * (intervals - 1), degree, 1)
    assert counted.blends > GIL_RELEASE_MIN_OPS
    assert GIL_RELEASE_MIN_OPS <= estimated.blends <= counted.blends


@pytest.mark.parametrize("degree", [4, 8, 12, 16, 20, 24, 30, 40, 50, 60])
def test_blends_per_point_are_quadratic_times_log(degree: int) -> None:
    """The blends per averaged point stay under ``p (p + 2 + D ceil(log2 D))``.

    Derived bound: a point inserts the missing copy of its smallest value, at most ``p`` copies of
    its largest, and its ``D <= (p - 1) / 2`` inner values through the shared refinements, at most
    ``D ceil(log2 D)`` insertions, then one more; an insertion blends at most ``p`` control points.
    Oracle: the kernel's count, on simple knots, where every point but the two at the ends averages
    and ``D`` reaches its largest. Bug caught: a kernel that re-inserts the common knots once per
    refinement, ``O(p^3)``, which exceeds this bound from degree 30 on.
    """
    intervals = 3 * degree
    knots = np.concatenate(
        [np.zeros(degree), np.linspace(0.0, 1.0, intervals + 1), np.ones(degree)]
    )
    counted = elevation_kernel_counts(knots, degree, 1)
    inner = (degree - 1) // 2
    shared = inner * math.ceil(math.log2(inner)) if inner > 1 else 0
    assert counted.blends <= counted.averaged_rows * degree * (degree + 2 + shared)
