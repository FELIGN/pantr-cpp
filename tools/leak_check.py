"""Run a command and fail when its output carries a nanobind leak report.

Usage::

    python tools/leak_check.py --step <CI step name> -- <command> [<argument>...]

nanobind prints ``nanobind: leaked N instances!`` (and the like for types and functions) to stderr
at interpreter exit when a bound object is still alive. That happens after pytest has returned, so
the report never changes pytest's exit status, and nothing inside the test session can see it. This
wrapper runs the command with its stderr merged into its stdout, echoes every line as it arrives,
and decides the exit status itself:

- the command's own status where it is nonzero, so every other failure keeps its status;
- 1 where the command exited 0 but printed nothing: a run that produced no output cannot be told
  from one that never ran, so it is not reported clean;
- 1 where any line contains ``nanobind: leaked``, after a one-line message naming the step and the
  first matching line;
- 0 otherwise.

A command that cannot be started raises, which exits nonzero too. Under pytest-xdist each worker
prints its own report on its own stderr, which reaches the controller's output, so one wrapper per
step covers the workers.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from collections.abc import Iterable, Sequence
from typing import Final

LEAK_MARKER: Final[str] = "nanobind: leaked"
"""The text every line of a nanobind leak report starts with."""


def scan(lines: Iterable[str]) -> tuple[int, str | None]:
    """Echo ``lines`` to stdout and find the first leak report among them.

    Args:
        lines (Iterable[str]): The command's merged output, line by line, each with its newline but
            perhaps the last.

    Returns:
        tuple[int, str | None]: The number of lines read, and the first line containing
        ``LEAK_MARKER``, from the marker on (pytest's progress dots can precede it on the line
        under xdist) and without its newline, or ``None``.
    """
    count = 0
    first: str | None = None
    line = "\n"
    for line in lines:
        count += 1
        sys.stdout.write(line)
        sys.stdout.flush()
        if first is None and LEAK_MARKER in line:
            first = line[line.index(LEAK_MARKER) :].rstrip("\n")
    if not line.endswith("\n"):
        # nanobind's report ends without a newline, and the verdict's message starts a line.
        sys.stdout.write("\n")
    return count, first


def verdict(step: str, status: int, lines_read: int, leak: str | None) -> int:
    """Return the wrapper's exit status, printing why where it fails a command that passed.

    Args:
        step (str): The CI step's name, for the message.
        status (int): The command's exit status.
        lines_read (int): How many lines the command printed.
        leak (str | None): The first leak-report line, or ``None``.

    Returns:
        int: ``status`` where it is nonzero, else 1 for no output or a leak report, else 0.
    """
    if status != 0:
        return status
    if lines_read == 0:
        print(f"leak_check: step {step!r} printed nothing, so it cannot be judged clean")
        return 1
    if leak is not None:
        print(f"leak_check: step {step!r} printed a nanobind leak report: {leak}")
        return 1
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command given after ``--`` and return the exit status ``verdict`` gives.

    Args:
        argv (Sequence[str] | None): The arguments, ``sys.argv[1:]`` where ``None``.

    Returns:
        int: The exit status.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--step", required=True, help="the CI step's name, for the message")
    parser.add_argument("command", nargs="+", help="the command and its arguments, after --")
    args = parser.parse_args(argv)
    with subprocess.Popen(
        args.command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
    ) as proc:
        assert proc.stdout is not None  # stdout=PIPE above
        lines_read, leak = scan(proc.stdout)
        status = proc.wait()
    return verdict(args.step, status, lines_read, leak)


if __name__ == "__main__":
    sys.exit(main())
