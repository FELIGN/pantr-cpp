"""Check the installed pantr wheel's contents, then run the suite under each rung it tests.

Usage::

    python tools/wheel_test.py <checkout> [-n WORKERS] [-- extra pytest arguments]
    python tools/wheel_test.py <checkout> --contents-only
    python tools/wheel_test.py <checkout> --mpi-wheel [--mpiexec RANKS]

Run it with the interpreter whose environment has pantr installed (a wheel) and the test
dependencies. It runs the suite of ``<checkout>/tests`` with ``PANTR_TEST_INSTALLED=1`` and
``-o pythonpath=``, so the checkout's ``src`` is never imported (``tests/conftest.py`` refuses to
start otherwise), first under the rung the default ladder picks, then under ``PANTR_ISA=generic``
when that is a different module. A tuned rung the CPU cannot run is not tested here: the ladder
would never load it. Under each rung the suite runs on the xdist workers, all but
``test_long_call_lets_other_threads_run``, which then runs alone (``SERIAL_TEST``). Each run lists
its failures, errors and skips, with the reason of each skip. Extra pytest arguments go to both
runs, after the tool's own, so an ``-r`` among them replaces that list.

Before the suite it checks what the wheel installed: exactly the extension modules of this
machine's rung ladder (``_pantr``, ``_pantr_cpu`` and one module per tuned rung of the
architecture, so a build that lost the multi-ISA ladder fails here), and in the distribution's
``.dist-info/licenses`` the ``LICENSE``, ``THIRD_PARTY_NOTICES.md`` and every file of the
checkout's ``licenses/``. With ``--contents-only`` it stops after that check.

With ``--mpi-wheel`` it checks the installed pantr-mpi wheel instead: the package holds only
``__init__.py``, ``_build_info.py`` and the one ``_pantr_mpi`` extension module, with no vendored
library (the MPI library is the user's, and a bundled copy would ship without its licence), and
``.dist-info/licenses`` holds the ``LICENSE`` and every file of ``bindings/mpi/licenses/``. With
``--mpiexec RANKS`` it then runs ``<checkout>/tests/mpi`` under ``mpiexec -n RANKS`` against the
installed wheels, with ``PANTR_RUN_MPI=1``, and fails on a skip as on a failure: a launcher that
does not match the MPI library starts single-rank processes, whose multi-rank tests skip.

The script is run as a file, not imported from the checkout, so ``import pantr`` below resolves to
the installed package.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import os
import shutil
import subprocess
import sys
from pathlib import Path

# The long-call GIL test counts the wakes of a second thread during a call. On the Windows wheel
# runner it passed run alone and failed under the xdist workers, and a stdlib call that releases the
# GIL while keeping every CPU busy withheld the wakes too, run alone (#17). That the workers starve
# the ticker by keeping the cores busy is a hypothesis, not measured. The test runs alone, after the
# parallel run, on every platform.
SERIAL_TEST = "tests/test_gil_release.py::test_long_call_lets_other_threads_run"
# pytest's exit code when it collected no test.
NOTHING_COLLECTED = 5
# The start of a line of pytest's ``-rs`` short summary, one per skip location and reason (pytest
# folds the skips sharing both into one ``SKIPPED [N]`` line).
SKIP_LINE = "SKIPPED ["
# The MPI launcher, found on PATH: in the pantr-mpi wheel job, the MPICH wheel's.
MPIEXEC = ("mpiexec",)
# The fewest MPI processes ``--mpiexec`` takes: tests/mpi skips its multi-rank tests on one.
MIN_RANKS = 2
# pytest against the installed wheels rather than the checkout's ``src``: ``pytest.ini``'s
# ``pythonpath`` emptied (with ``PANTR_TEST_INSTALLED=1``, see ``installed_env``), no cache written
# into the checkout, and the failures, errors and skips listed with their reasons, since the job's
# log is the only record of a run on its runner. An ``-r`` replaces pytest's default ``fE`` rather
# than adding to it, so ``fE`` is spelled out beside the ``s``.
INSTALLED_PYTEST = ("-m", "pytest", "-o", "pythonpath=", "-p", "no:cacheprovider", "-rfEs")


def rungs_to_test() -> list[str]:
    """Return the rungs to run the suite under: the default choice, then ``generic``.

    Returns:
        list[str]: One or two rung names.
    """
    from pantr import _isa  # noqa: PLC0415
    from pantr._ext import ext  # noqa: PLC0415

    rungs = [ext.isa]
    if ext.isa != _isa.GENERIC:
        rungs.append(_isa.GENERIC)
    return rungs


def expected_modules() -> set[str]:
    """Return the extension modules the wheel must install for this machine's architecture.

    Returns:
        set[str]: Module names relative to the package, such as ``_pantr_v3``.
    """
    from pantr import _isa  # noqa: PLC0415

    arch = _isa.machine_arch()
    tuned = _isa.X86_RUNGS if arch == "x86_64" else _isa.ARM_RUNGS if arch == "arm64" else ()
    return {"_pantr", "_pantr_cpu", *(f"_pantr_{rung}" for rung in tuned)}


def installed_modules() -> set[str]:
    """Return the extension modules installed in the pantr package directory.

    Returns:
        set[str]: Module names, the part of each ``_pantr*`` file name before its first dot.
    """
    import pantr  # noqa: PLC0415

    package = Path(pantr.__file__).parent
    return {
        path.name.split(".")[0]
        for path in package.iterdir()
        if path.name.startswith("_pantr") and path.suffix in (".so", ".pyd")
    }


def installed_licences(files: list[importlib.metadata.PackagePath]) -> set[str]:
    """Return the licence files a distribution installed, relative to its ``licenses`` directory.

    Args:
        files (list[importlib.metadata.PackagePath]): The distribution's recorded files.

    Returns:
        set[str]: POSIX paths such as ``LICENSE`` or ``licenses/Eigen-MPL-2.0.txt``.
    """
    # A licence file's record path is ``<name>.dist-info/licenses/<path>``.
    return {
        Path(*f.parts[2:]).as_posix()
        for f in files
        if f.parts[:1] and f.parts[0].endswith(".dist-info") and f.parts[1:2] == ("licenses",)
    }


def content_problems(checkout: Path) -> list[str]:
    """List what the installed wheel lacks or carries beyond what it should.

    Args:
        checkout (Path): The source checkout, whose ``licenses/`` the wheel must ship.

    Returns:
        list[str]: One line per problem; empty when the contents are as expected.
    """
    problems: list[str] = []
    expected, installed = expected_modules(), installed_modules()
    if installed != expected:
        problems.append(
            f"extension modules: expected {sorted(expected)}, installed {sorted(installed)}"
        )
    files = importlib.metadata.distribution("pantr").files or []
    licences = installed_licences(files)
    wanted = {"LICENSE", "THIRD_PARTY_NOTICES.md"}
    wanted |= {f"licenses/{p.name}" for p in (checkout / "licenses").iterdir()}
    if missing := sorted(wanted - licences):
        problems.append(f"licence files missing from .dist-info/licenses: {missing}")
    return problems


def mpi_content_problems(checkout: Path) -> list[str]:
    """List what the installed pantr-mpi wheel lacks or carries beyond what it should.

    Args:
        checkout (Path): The source checkout, whose ``bindings/mpi/licenses/`` the wheel must ship.

    Returns:
        list[str]: One line per problem; empty when the contents are as expected.
    """
    problems: list[str] = []
    files = importlib.metadata.distribution("pantr-mpi").files or []
    # The package's entries: its files and any subdirectory, ``__pycache__`` aside.
    package = sorted(
        {f.parts[1] for f in files if f.parts[0] == "pantr_mpi" and f.parts[1] != "__pycache__"}
    )
    modules = [name for name in package if name.startswith("_pantr_mpi")]
    others = [name for name in package if name not in modules]
    if len(modules) != 1 or others != ["__init__.py", "_build_info.py"]:
        problems.append(
            "pantr_mpi: expected __init__.py, _build_info.py and one _pantr_mpi extension, "
            f"installed {package}"
        )
    # auditwheel vendors into ``pantr_mpi.libs``; nothing but the package and its .dist-info belongs
    # beside it.
    stray = sorted(
        {
            f.parts[0]
            for f in files
            if f.parts[0] != "pantr_mpi" and not f.parts[0].endswith(".dist-info")
        }
    )
    if stray:
        problems.append(f"top-level entries beyond the package and its .dist-info: {stray}")
    wanted = {"LICENSE"}
    wanted |= {f"licenses/{p.name}" for p in (checkout / "bindings" / "mpi" / "licenses").iterdir()}
    if missing := sorted(wanted - installed_licences(files)):
        problems.append(f"licence files missing from .dist-info/licenses: {missing}")
    return problems


def installed_env(**variables: str) -> dict[str, str]:
    """Return the environment of a pytest run against the installed wheels.

    Args:
        **variables (str): Further variables to set.

    Returns:
        dict[str, str]: This process's environment with ``PANTR_TEST_INSTALLED=1`` and
        ``variables``, which ``tests/conftest.py`` reads to refuse a ``pantr`` from the checkout.
    """
    return dict(os.environ, PANTR_TEST_INSTALLED="1", **variables)


def log_launcher() -> None:
    """Print which MPI launcher ``MPIEXEC`` resolves to on ``PATH``, and its version."""
    print(f"== MPI launcher: {shutil.which(MPIEXEC[0])}", flush=True)
    subprocess.run([*MPIEXEC, "--version"], check=False)


def run_mpi_tests(root: Path, ranks: int) -> int:
    """Run ``<root>/tests/mpi`` under ``mpiexec -n ranks`` against the installed wheels.

    Each rank lists its skips (``-rs``), and the output is scanned as it streams, since pytest exits
    0 when it skipped tests and every rank prints its own summary.

    Args:
        root (Path): The source checkout holding ``tests/mpi``.
        ranks (int): The number of MPI processes.

    Returns:
        int: 0 when every rank passed and skipped nothing, else nonzero: the launcher's exit code
        when it failed, 1 when it passed with a skip.
    """
    # Plain text whatever PY_COLORS or FORCE_COLOR say: colour hides the skip lines counted.
    pytest = [sys.executable, *INSTALLED_PYTEST, "--color=no", str(root / "tests" / "mpi")]
    command = [*MPIEXEC, "-n", str(ranks), *pytest]
    # Unbuffered, so the ranks' progress reaches the job's log as it happens: a hung rank otherwise
    # leaves the log empty until the job's timeout.
    env = installed_env(PANTR_RUN_MPI="1", PYTHONUNBUFFERED="1")
    log_launcher()
    print(f"== {' '.join(command)}", flush=True)
    skipped = 0
    with subprocess.Popen(
        command, cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    ) as run:
        assert run.stdout is not None  # stdout=PIPE
        for line in run.stdout:
            print(line, end="", flush=True)
            # Ranks share the stream, so a line may carry another rank's text before the marker.
            skipped += SKIP_LINE in line
    if run.returncode != 0:
        return run.returncode
    if skipped:
        print(
            f"== MPI tests: {skipped} skip lines across the ranks, which fails the run", flush=True
        )
        return 1
    return 0


def run_suites(root: Path, rungs: list[str], workers: str, extra: list[str]) -> int:
    """Run, under each rung, the suite on the xdist workers, then ``SERIAL_TEST`` alone.

    Extra arguments that narrow the selection, such as ``-k``, can leave one run nothing to collect
    (``NOTHING_COLLECTED``), which is no failure of the wheel; when both runs of a rung collect
    nothing, the arguments selected no test at all, and that is a failure.

    Args:
        root (Path): The source checkout holding ``tests/``.
        rungs (list[str]): The rungs to run under, each set as ``PANTR_ISA``.
        workers (str): The number of xdist workers of the parallel run.
        extra (list[str]): Extra pytest arguments, passed to both runs after the tool's own; an
            ``-r`` among them replaces the tool's ``-rfEs``.

    Returns:
        int: 0 when every run passed, else the first nonzero pytest exit code.
    """
    status = 0
    base = [sys.executable, *INSTALLED_PYTEST]
    # ``--deselect`` drops every node id it prefixes: with the ``[`` it drops the cases of
    # ``SERIAL_TEST`` and not a test whose name extends it, which the serial run would not select.
    parallel = [*base, "-n", workers, str(root / "tests"), "--deselect", f"{SERIAL_TEST}[", *extra]
    serial = [*base, "-p", "no:xdist", str(root / SERIAL_TEST), *extra]
    for rung in rungs:
        env = installed_env(PANTR_ISA=rung)
        codes: list[int] = []
        for command in (parallel, serial):
            print(f"== PANTR_ISA={rung}: {' '.join(command)}", flush=True)
            codes.append(subprocess.run(command, cwd=root, env=env, check=False).returncode)
        if extra and NOTHING_COLLECTED in codes and codes.count(NOTHING_COLLECTED) < len(codes):
            empty = "parallel" if codes[0] == NOTHING_COLLECTED else "serial"
            print(
                f"== PANTR_ISA={rung}: the extra arguments select nothing of the {empty} run, "
                "which counts as passed",
                flush=True,
            )
            codes = [0 if code == NOTHING_COLLECTED else code for code in codes]
        status = status or next((code for code in codes if code != 0), 0)
    return status


def _ranks(text: str) -> int:
    """Parse ``--mpiexec``'s number of MPI processes.

    Args:
        text (str): The argument.

    Returns:
        int: The number, at least 2: a single rank skips the multi-rank tests.

    Raises:
        argparse.ArgumentTypeError: When it is not an integer of at least 2.
    """
    ranks = int(text)
    if ranks < MIN_RANKS:
        raise argparse.ArgumentTypeError(f"needs at least {MIN_RANKS} ranks, got {ranks}")
    return ranks


def main() -> int:
    """Check the installed wheel's contents, then run the suite under each rung or the MPI tests.

    Returns:
        int: 0 when the contents are as expected and every run passed, 1 for a contents problem or
        an MPI test skipped, else the first nonzero exit code of pytest or the MPI launcher.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkout", type=Path, help="the source checkout holding tests/")
    parser.add_argument("-n", "--workers", default="8", help="pytest-xdist workers (default 8)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--contents-only",
        action="store_true",
        help="check the installed pantr wheel's contents and run no suite",
    )
    mode.add_argument(
        "--mpi-wheel",
        action="store_true",
        help="check the installed pantr-mpi wheel's contents instead, running no suite",
    )
    parser.add_argument(
        "--mpiexec",
        type=_ranks,
        metavar="RANKS",
        help="with --mpi-wheel, then run tests/mpi under mpiexec -n RANKS, failing on any skip",
    )
    parser.add_argument("pytest_args", nargs="*", help="extra pytest arguments (after --)")
    args = parser.parse_args()
    if args.mpiexec is not None and not args.mpi_wheel:
        parser.error("--mpiexec needs --mpi-wheel")
    root = args.checkout.resolve()
    if args.mpi_wheel:
        mpi_problems = mpi_content_problems(root)
        for problem in mpi_problems:
            print(f"pantr-mpi wheel contents: {problem}", file=sys.stderr)
        if mpi_problems:
            return 1
        print("== pantr-mpi wheel contents: one extension, no vendored library, licences")
        return 0 if args.mpiexec is None else run_mpi_tests(root, args.mpiexec)
    problems = content_problems(root)
    for problem in problems:
        print(f"wheel contents: {problem}", file=sys.stderr)
    if problems:
        return 1
    print(f"== wheel contents: modules {sorted(installed_modules())}, licence files present")
    if args.contents_only:
        return 0
    return run_suites(root, rungs_to_test(), args.workers, args.pytest_args)


if __name__ == "__main__":
    raise SystemExit(main())
