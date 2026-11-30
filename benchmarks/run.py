"""Time the benchmark cases in this process and write one JSON record.

Usage (one process; the interleaved protocol is ``compare.py``)::

    PYTHONPATH=<tree>/src python benchmarks/run.py --out FILE [--threads N] [--filter REGEX]
    PYTHONPATH=<tree>/src mpiexec -n R python -m mpi4py benchmarks/run.py --out FILE --mpi [...]

``PYTHONPATH`` must be absolute and name the tree to measure: the record says which ``pantr`` it
imported, and the caller checks it. Per case: one warm-up phase (a tree that runs Numba, such as
``main``, compiles and caches here, and its import's background warmup is awaited first), then a
loop count chosen so one repeat lasts at least ``--min-time``, then ``--repeats`` timed repeats with
``time.perf_counter_ns``. The record keeps every repeat's per-call time; the process statistic is
their median.

``--mpi`` times the S8 cases on ``mpi4py``'s ``COMM_WORLD`` (any other selected case is refused),
one process per rank under ``mpiexec``, through ``python -m mpi4py`` so that a rank that fails
aborts the others rather than leaving them in a collective. Every call is collective, so every
decision that sets how many calls a case gets, the warm-up's length and the loop count, is taken on
rank 0 and broadcast. Each repeat starts at a barrier, every rank times its loop, and the repeat's
cost is the slowest rank's. Rank 0 alone writes the record, which adds ``ranks`` and each rank's CPU
affinity.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import platform
import re
import statistics
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

THREAD_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "PANTR_NUM_THREADS",
    "PANTR_ISA",
)


def _git_commit(path: Path) -> str:
    """Return HEAD's SHA, suffixed ``-dirty`` when tracked files differ from it."""
    result = subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    sha = result.stdout.strip() or "unknown"
    status = subprocess.run(
        ["git", "-C", str(path), "status", "--porcelain", "--untracked-files=no"],
        capture_output=True,
        text=True,
        check=False,
    )
    return f"{sha}-dirty" if status.stdout.strip() else sha


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def _mpi_library() -> str:
    """Return the first line of the MPI library's version string."""
    from mpi4py import MPI  # noqa: PLC0415 -- only under --mpi

    return (MPI.Get_library_version().splitlines() or ["unknown"])[0]


def _governor() -> str:
    path = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    try:
        return path.read_text().strip()
    except OSError:
        return "unreadable"


WARMUP_CALLS = 3
"""Calls made before timing at the least (on a Numba tree, the first compiles a kernel)."""

WARMUP_SECONDS = 0.05
"""Time spent calling before timing at the least."""


def _time_case(
    fn: Callable[[], object],
    repeats: int,
    min_time: float,
    comm: Any = None,  # noqa: ANN401 -- an mpi4py communicator, imported only under --mpi
) -> dict[str, Any]:
    """Time ``fn``: warm up, choose a loop count, then take ``repeats`` timed repeats.

    With ``comm`` (every rank calling ``fn`` collectively) rank 0 decides each warm-up call and
    the loop count and broadcasts them, and a repeat costs the slowest rank's time.

    Args:
        fn (Callable[[], object]): The call to time.
        repeats (int): The number of timed repeats.
        min_time (float): The least duration of one repeat, in seconds, which sets the loop count.
        comm (Any): The communicator under ``--mpi``, else ``None``.

    Returns:
        dict[str, Any]: ``loops``, ``per_call_ns`` (one entry per repeat) and their median.
    """

    def on_rank0(value: Any) -> Any:  # noqa: ANN401
        return value if comm is None else comm.bcast(value, root=0)

    def slowest(elapsed_ns: float) -> float:
        if comm is None:
            return elapsed_ns
        from mpi4py import MPI  # noqa: PLC0415 -- only under --mpi

        return float(comm.allreduce(elapsed_ns, op=MPI.MAX))

    warm_until = time.perf_counter() + WARMUP_SECONDS
    calls = 0
    while on_rank0(calls < WARMUP_CALLS or time.perf_counter() < warm_until):
        fn()
        calls += 1
    t0 = time.perf_counter_ns()
    fn()
    one = max(time.perf_counter_ns() - t0, 1)
    loops = on_rank0(max(1, math.ceil(min_time * 1e9 / one)))
    per_call: list[float] = []
    for _ in range(repeats):
        if comm is not None:
            comm.Barrier()
        start = time.perf_counter_ns()
        for _ in range(loops):
            fn()
        per_call.append(slowest(float(time.perf_counter_ns() - start)) / loops)
    return {"loops": loops, "per_call_ns": per_call, "median_ns": statistics.median(per_call)}


def main() -> int:
    """Run the selected cases and write the record.

    Returns:
        int: 0 on success.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=1, help="pantr.set_num_threads value")
    parser.add_argument("--filter", default=".", help="regex on case names")
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--min-time", type=float, default=0.002, help="seconds per repeat")
    parser.add_argument(
        "--expect-src", type=Path, default=None, help="refuse to run unless pantr is under it"
    )
    parser.add_argument(
        "--mpi", action="store_true", help="time the S8 cases on COMM_WORLD (run under mpiexec)"
    )
    args = parser.parse_args()

    comm: Any = None
    if args.mpi:
        # Before pantr: pantr.mpi compares the MPI family of the library mpi4py loaded.
        from mpi4py import MPI  # noqa: PLC0415

        comm = MPI.COMM_WORLD

    import pantr  # noqa: PLC0415

    if args.expect_src is not None and not Path(pantr.__file__).resolve().is_relative_to(
        args.expect_src.resolve()
    ):
        raise SystemExit(f"pantr resolves to {pantr.__file__}, not under {args.expect_src}")

    # A tree that runs Numba (main) warms its kernels up on a background thread; a tree without
    # the module (the C++ port) has nothing to wait for.
    if importlib.util.find_spec("pantr._numba_compat") is not None:
        from pantr._numba_compat import wait_for_jit_warmup  # noqa: PLC0415

        wait_for_jit_warmup()
    pantr.set_num_threads(args.threads)

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from cases import all_cases  # noqa: PLC0415

    isa = "none"
    try:
        from pantr._ext import ext  # noqa: PLC0415

        isa = f"{ext.__name__} ({ext.isa}, {Path(ext.__file__).name})"
    except ImportError:
        pass

    pattern = re.compile(args.filter)
    selected = [c for c in all_cases(comm) if pattern.search(c.name)]
    if comm is not None:
        # The same on every rank, before any collective: all ranks exit together.
        others = [c.name for c in selected if c.stage != "S8"]
        if others:
            raise SystemExit(f"--mpi times the S8 cases only; selected too: {others}")
    results: dict[str, Any] = {}
    for case in selected:
        fn = case.setup()
        results[case.name] = {
            "what": case.what,
            "stage": case.stage,
            "size": case.size,
            **_time_case(fn, args.repeats, args.min_time, comm),
        }

    affinity = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    rank_affinity = [affinity] if comm is None else comm.gather(affinity, root=0)
    if comm is not None and comm.rank != 0:
        return 0

    tree = Path(pantr.__file__).resolve().parents[2]
    record = {
        # Relative to the measured tree: an absolute path would name this machine and session.
        "pantr_file": str(Path(pantr.__file__).resolve().relative_to(tree)),
        "commit": _git_commit(tree),
        "extension": isa,
        "threads": args.threads,
        "ranks": 1 if comm is None else comm.size,
        "mpi_library": None if comm is None else _mpi_library(),
        "rank_affinity": rank_affinity,
        "python": sys.version,
        "machine": {
            "cpu": _cpu_model(),
            "platform": platform.platform(),
            "affinity": affinity,
            "governor": _governor(),
        },
        "env": {k: os.environ.get(k) for k in THREAD_VARS},
        "repeats": args.repeats,
        "cases": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
