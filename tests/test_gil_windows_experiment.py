"""Temporary experiment for issue #17: held GIL or starved ticker on Windows?

Scaffolding: removed before the pull request opens. It runs the harness of
``tests/test_gil_release.py`` (``_check_case``) on two pantr cases that failed on the Windows wheel
leg, ``split`` (reaches the pool) and ``multiply`` (serial), and on two stdlib controls that
certainly release the GIL: ``hashlib.sha256`` over a large buffer on one thread, and the same on one
thread per CPU, which keeps every core busy as the pool does. A control that fails where the pantr
case fails points at the ticker's scheduling; a pantr case failing beside passing controls points
at pantr.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import pytest

from tests.test_gil_release import SETUPS, _check_case, _Setup, _Sized

# hashlib releases the GIL for a buffer of at least 2048 bytes; this one takes some milliseconds at
# scale 1 and grows by doubling until a try tells.
_CONTROL_BYTES = 32 << 20


def _hashing(scale: int) -> _Setup:
    """One thread hashing ``scale`` times ``_CONTROL_BYTES``."""

    def setup() -> Callable[[], object]:
        buffer = bytes(scale * _CONTROL_BYTES)
        return lambda: hashlib.sha256(buffer).digest()

    return setup


def _hashing_on_every_cpu(scale: int) -> _Setup:
    """One thread per CPU, each hashing the same ``scale`` times ``_CONTROL_BYTES``."""

    def setup() -> Callable[[], object]:
        buffer = bytes(scale * _CONTROL_BYTES)
        workers = os.cpu_count() or 1
        pool = ThreadPoolExecutor(workers)
        list(pool.map(lambda _: 0, range(workers)))  # the threads exist before the timed call

        def call() -> object:
            return list(pool.map(lambda _: hashlib.sha256(buffer).digest(), range(workers)))

        return call

    return setup


CASES: dict[str, _Sized] = {
    "split": SETUPS["split"],
    "multiply": SETUPS["multiply"],
    "control hashlib": _hashing,
    "control hashlib every cpu": _hashing_on_every_cpu,
}


@pytest.mark.slow
@pytest.mark.parametrize("name", CASES)
def test_experiment_long_call(name: str) -> None:
    """The ticker runs during the call, as ``test_long_call_lets_other_threads_run`` judges it."""
    _check_case(name, CASES[name])
