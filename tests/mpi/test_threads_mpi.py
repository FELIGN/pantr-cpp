"""Real-MPI tests of distributed calls from two Python threads of one rank (run under ``mpiexec``).

Skipped unless ``PANTR_RUN_MPI`` is set (and ``mpi4py`` is importable); see
``tests/mpi/test_distributed_mpi.py`` for the launch convention. The contract under test
(``docs/guide/distributed.md``, "Distributed calls from several Python threads"): at
``MPI_THREAD_SERIALIZED`` and ``MPI_THREAD_MULTIPLE`` two threads of a rank may each make
distributed calls, on different communicators, and a rank waiting for the others in a collective
lets its other Python threads run. At ``MPI_THREAD_SERIALIZED`` that rests on pantr making no MPI
call of its own outside its lock, so a distributed call reads no rank or size through ``mpi4py``.

The level MPI provides is fixed when ``mpi4py.MPI`` is first imported. The default run gets
``MPI_THREAD_MULTIPLE`` (mpi4py's default); run ``MPI4PY_RC_THREAD_LEVEL=serialized PANTR_RUN_MPI=1
mpiexec -n 2 python -m pytest tests/mpi/test_threads_mpi.py`` for ``MPI_THREAD_SERIALIZED``, as the
CI ``mpi`` job does.
"""

from __future__ import annotations

import faulthandler
import os
import threading
import time
from collections.abc import Iterator

import pytest

from pantr.bspline import create_uniform_space
from pantr.mpi import create_distributed_space, interpolate_bspline_distributed

MPI = pytest.importorskip("mpi4py.MPI")

pytestmark = pytest.mark.skipif(
    not os.environ.get("PANTR_RUN_MPI"),
    reason="MPI test: set PANTR_RUN_MPI=1 and run under mpiexec",
)

_ITERATIONS = 200
"""Calls per thread: enough overlapping calls that, before pantr serialized its MPI calls at
``MPI_THREAD_SERIALIZED``, every run crashed or hung on Intel MPI."""

_TIMEOUT_SECONDS = 60.0
"""Wall-clock bound of a test; a hang is turned into a failed run when it expires."""


@pytest.fixture
def watchdog(capfd: pytest.CaptureFixture[str]) -> Iterator[None]:
    """End the process with a traceback of every thread if the test outlasts the timeout.

    A hung MPI call cannot be interrupted from Python, and the timer of ``faulthandler`` runs on
    its own thread, so it fires whatever the hung call holds; ``mpiexec`` then ends the other
    ranks. Output capture is off for the test, since a capture file is lost when the process ends
    this way.

    Args:
        capfd (pytest.CaptureFixture[str]): pytest's file-descriptor capture, disabled here.

    Yields:
        None: Control to the test, under the timer.
    """
    with capfd.disabled():
        faulthandler.dump_traceback_later(_TIMEOUT_SECONDS, exit=True)
        try:
            yield
        finally:
            faulthandler.cancel_dump_traceback_later()


def _require_serialized_or_above() -> None:
    """Skip below ``MPI_THREAD_SERIALIZED``; fail when a requested ``serialized`` was not given.

    A run asked for ``serialized`` exists to test that level, so a library that provides another
    one fails the run rather than skipping it, which would read as the test having passed.
    """
    provided = MPI.Query_thread()
    if os.environ.get("MPI4PY_RC_THREAD_LEVEL") == "serialized":
        assert provided == MPI.THREAD_SERIALIZED, f"asked for serialized, MPI provides {provided}"
    if provided < MPI.THREAD_SERIALIZED:
        pytest.skip("two threads calling MPI need MPI_THREAD_SERIALIZED or above")


def test_two_threads_make_distributed_calls_at_once(watchdog: None) -> None:
    """Two threads call a pantr collective at once, on duplicated communicators.

    The threads are not coordinated, so the two ranks enter the two communicators' collectives in
    any order. At ``MPI_THREAD_SERIALIZED`` two calls inside MPI at once crashed a rank or hung the
    job (Intel MPI 2021.18), and a lock held across a blocking collective deadlocks the two ranks;
    every call must complete at both levels. A hang expires the ``watchdog`` timeout.
    """
    _require_serialized_or_above()
    comm = MPI.COMM_WORLD
    space = create_uniform_space([2, 2], [6, 6])
    create_distributed_space(space, comm)  # warm-up on the main thread
    comms = [comm.Dup(), comm.Dup()]
    done = [0, 0]
    errors: list[BaseException] = []

    def work(i: int) -> None:
        try:
            for _ in range(_ITERATIONS):
                create_distributed_space(space, comms[i])
                done[i] += 1
        except BaseException as e:
            errors.append(e)

    threads = [threading.Thread(target=work, args=(i,), daemon=True) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for c in comms:
        c.Free()
    assert errors == []
    assert done == [_ITERATIONS, _ITERATIONS]


def test_a_second_thread_runs_while_a_collective_waits(watchdog: None) -> None:
    """A rank waiting for the others in a collective does not hold the GIL.

    Rank 0 enters a collective on a thread that the other ranks reach only after a pause, and its
    main thread sleeps for a tenth of that pause. The main thread wakes while the collective still
    waits only if the call released the GIL.
    """
    _require_serialized_or_above()
    comm = MPI.COMM_WORLD
    if comm.size < 2:
        pytest.skip("needs at least two ranks, so that a rank waits for another")
    space = create_uniform_space([2, 2], [6, 6])
    create_distributed_space(space, comm)  # warm-up
    late, wake = 2.0, 0.2
    comm.Barrier()
    if comm.rank == 0:
        finished = threading.Event()
        errors: list[BaseException] = []

        def collective() -> None:
            try:
                create_distributed_space(space, comm)
            except BaseException as e:
                errors.append(e)
            finally:
                finished.set()

        thread = threading.Thread(target=collective, daemon=True)
        thread.start()
        time.sleep(wake)
        waiting = not finished.is_set()
        thread.join()
        assert errors == []
        assert waiting, "the main thread woke only after the collective returned"
    else:
        time.sleep(late)
        create_distributed_space(space, comm)


class _NoRankOrSize(MPI.Intracomm):  # type: ignore[misc,name-defined]
    """An mpi4py communicator whose rank and size reads raise.

    Each read is an ``MPI_Comm_rank`` or ``MPI_Comm_size`` call made outside the lock pantr's MPI
    calls take at ``MPI_THREAD_SERIALIZED``, so a distributed call over this communicator succeeds
    only if pantr takes the rank and size from somewhere else.
    """

    @property
    def rank(self) -> int:
        raise AssertionError("pantr read comm.rank through mpi4py")

    @property
    def size(self) -> int:
        raise AssertionError("pantr read comm.size through mpi4py")

    def Get_rank(self) -> int:
        raise AssertionError("pantr called comm.Get_rank() through mpi4py")

    def Get_size(self) -> int:
        raise AssertionError("pantr called comm.Get_size() through mpi4py")


def test_distributed_calls_read_no_rank_or_size_through_mpi4py() -> None:
    """Building a distributed space and interpolating on it read no rank or size through mpi4py.

    At ``MPI_THREAD_SERIALIZED`` no two MPI calls of a process may overlap, local ones included, so
    pantr's Python layer takes the rank and size the communicator table read under its lock rather
    than calling ``MPI_Comm_rank`` or ``MPI_Comm_size`` itself. Run at every level the job provides.
    """
    world = MPI.COMM_WORLD
    comm = _NoRankOrSize(world)
    space = create_uniform_space([2, 2], [6, 6])
    distributed = create_distributed_space(space, comm)
    assert distributed.rank == world.Get_rank()
    assert distributed.n_parts == world.Get_size()
    function = interpolate_bspline_distributed(lambda p: p[:, 0] + 2.0 * p[:, 1], distributed)
    assert function.rank == world.Get_rank()
