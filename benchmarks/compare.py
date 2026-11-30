r"""Measure several trees interleaved and apply the port's no-slower statistic.

Usage::

    python benchmarks/compare.py --out-dir DIR --side main=<tree>/src --side branch=<tree>/src \\
        [--reference main] [--k 10] [--threads 1 8] [--cpus 0-7] [--filter REGEX] \\
        [--ranks N --mpiexec CMD]

The protocol (design/port_design.md, section 9.2, with the plan's DR-3): K rounds; in each round
every side runs once per thread setting, each in a fresh process pinned to ``--cpus`` with BLAS and
OpenMP threads at 1 and the thread setting in both ``NUMBA_NUM_THREADS`` (read by ``main``, which
runs Numba) and ``PANTR_NUM_THREADS`` (read by the C++ pool), the side order rotating from round to
round so that no side always runs first. Per process the statistic is the median of its repeats. Per
side and case: the **statistic** is the median of its K process medians and the **range** the max
minus the min of them. A side is flagged on a case when its statistic exceeds the reference's
statistic plus the reference's range; a flag counts only when a fresh interleaved re-run flags it
again.

``--r6 ABI3,VERSIONED`` adds the stage-0 stable-ABI verdict on the ``tiny`` cases: the trigger is
an ABI3 statistic over the reference's statistic plus its range **and** more than the reference's
range above VERSIONED's statistic.

``--ranks N`` (N > 1) runs each process as ``taskset -c CPUS mpiexec -n N python -m mpi4py run.py
--mpi``: only the S8 cases can be selected then. ``-m mpi4py`` aborts every rank when one raises or
exits, where a plain ``python`` would leave the others waiting in a collective. Every rank times
each repeat between barriers, the repeat's cost is the slowest rank's, and ``--threads`` is the
thread count of each rank, so ``--cpus`` must hold ``N x`` the largest thread setting (refused
otherwise, at any ``--ranks``, ``1`` included). ``summary.json`` records the rank count, the
launcher's name and the CPUs each rank saw (the launcher may pin the ranks inside ``--cpus``).

Writes ``raw/`` (every process's record), ``summary.json`` and ``summary.md`` under ``--out-dir``.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

RUN = Path(__file__).resolve().parent / "run.py"


def _env(src: Path, threads: int) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(src)
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[var] = "1"
    # Each side reads one of the two and ignores the other: main's Numba the first, the C++
    # pool the second.
    env["NUMBA_NUM_THREADS"] = str(max(threads, 1))
    env["PANTR_NUM_THREADS"] = str(max(threads, 1))
    return env


def _cpu_list(cpus: str) -> list[int]:
    """Expand a ``taskset -c`` list such as ``0-3,8,10-11`` into its CPU numbers.

    Args:
        cpus (str): Comma-separated CPU numbers and inclusive ranges.

    Returns:
        list[int]: The CPU numbers, in the order given.
    """
    out: list[int] = []
    for part in cpus.split(","):
        lo, _, hi = part.partition("-")
        out.extend(range(int(lo), int(hi or lo) + 1))
    return out


def _run(side: str, src: Path, threads: int, round_: int, args: argparse.Namespace) -> Path:
    out: Path = args.out_dir / "raw" / f"{side}.t{threads}.k{round_}.json"
    launch = [args.mpiexec, "-n", str(args.ranks)] if args.ranks > 1 else []
    command = [
        "taskset",
        "-c",
        args.cpus,
        *launch,
        sys.executable,
        *(["-m", "mpi4py"] if args.ranks > 1 else []),
        str(RUN),
        "--out",
        str(out),
        "--threads",
        str(threads),
        "--filter",
        args.filter,
        "--repeats",
        str(args.repeats),
        "--expect-src",
        str(src),
        *(["--mpi"] if args.ranks > 1 else []),
    ]
    subprocess.run(command, env=_env(src, threads), check=True)
    return out


def _scrub_argv(argv: list[str], sides: list[tuple[str, Path]]) -> list[str]:
    """Return ``argv`` with each side's path and the script's own made machine-independent."""
    out = ["benchmarks/compare.py"]
    for arg in argv[1:]:
        scrubbed = arg
        for label, src in sides:
            if "=" in arg and Path(arg.split("=", 1)[1]).resolve() == src:
                scrubbed = f"{label}=<{label} src>"
        if Path(scrubbed).is_absolute():
            scrubbed = "<absolute path>"
        out.append(scrubbed)
    return out


def _summarize(records: dict[tuple[str, int], list[dict[str, Any]]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for (side, threads), recs in records.items():
        for name in recs[0]["cases"]:
            medians = [r["cases"][name]["median_ns"] for r in recs]
            entry = summary.setdefault(f"{name}@t{threads}", {"what": {}, "sides": {}})
            entry["what"][side] = recs[0]["cases"][name]["what"]
            entry["sides"][side] = {
                "statistic_ns": statistics.median(medians),
                "range_ns": max(medians) - min(medians),
                "process_medians_ns": medians,
            }
    return summary


def _flags(summary: dict[str, Any], reference: str, labels: list[str]) -> None:
    """Flag every side above the reference's bound; a case some side lacks is an error.

    Raises:
        ValueError: The reference is not a side, or a case is missing from a side (it would
            otherwise pass unflagged).
    """
    if reference not in labels:
        raise ValueError(f"reference {reference!r} is not one of the sides {labels}")
    for key, entry in summary.items():
        missing = [lab for lab in labels if lab not in entry["sides"]]
        if missing:
            raise ValueError(f"case {key} was not measured on {missing}")
        ref = entry["sides"][reference]
        bound = ref["statistic_ns"] + ref["range_ns"]
        for side, s in entry["sides"].items():
            if side != reference:
                s["flagged"] = s["statistic_ns"] > bound


def _r6(summary: dict[str, Any], reference: str, abi3: str, versioned: str) -> dict[str, Any]:
    verdicts: dict[str, Any] = {}
    for key, entry in summary.items():
        if not key.startswith("r6."):
            continue
        s = entry["sides"]
        ref, a, v = s[reference], s[abi3], s[versioned]
        over_main = a["statistic_ns"] > ref["statistic_ns"] + ref["range_ns"]
        over_versioned = a["statistic_ns"] - v["statistic_ns"] > ref["range_ns"]
        verdicts[key] = {
            "abi3_over_main_bound": over_main,
            "abi3_minus_versioned_over_main_range": over_versioned,
            "trigger": over_main and over_versioned,
        }
    return verdicts


def _markdown(summary: dict[str, Any], sides: list[str], reference: str) -> str:
    head = "| case | " + " | ".join(f"{s} stat (ns) | {s} range" for s in sides) + " | flags |"
    rule = "|" + "---|" * (2 * len(sides) + 2)
    lines = [head, rule]
    for key in sorted(summary):
        e = summary[key]["sides"]
        cells = []
        for s in sides:
            cells += (
                [f"{e[s]['statistic_ns']:.0f}", f"{e[s]['range_ns']:.0f}"] if s in e else ["", ""]
            )
        flags = ",".join(s for s in sides if s != reference and e.get(s, {}).get("flagged"))
        lines.append(f"| {key} | " + " | ".join(cells) + f" | {flags} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    """Run the interleaved protocol and write the summary.

    Returns:
        int: 0, or 1 when a side was flagged (or the R6 trigger fired). A failed measurement
        raises instead (a traceback and exit status 1 from the interpreter).
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--side", action="append", required=True, help="label=absolute src path")
    parser.add_argument("--reference", default="main")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 8])
    parser.add_argument("--cpus", default="0-7")
    parser.add_argument("--filter", default=".")
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--ranks", type=int, default=1, help="MPI ranks per process (S8 cases)")
    parser.add_argument("--mpiexec", default="mpiexec", help="the MPI launcher, for --ranks > 1")
    parser.add_argument("--r6", default=None, help="ABI3,VERSIONED side labels")
    args = parser.parse_args()
    if args.ranks < 1:
        raise SystemExit(f"--ranks must be >= 1, got {args.ranks}")
    n_cpus = len(_cpu_list(args.cpus))
    if args.ranks * max(args.threads) > n_cpus:
        raise SystemExit(
            f"--ranks {args.ranks} x --threads {max(args.threads)} needs more than the "
            f"{n_cpus} CPUs of --cpus {args.cpus}"
        )

    sides = [(lab, Path(path).resolve()) for lab, path in (s.split("=", 1) for s in args.side)]
    records: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for round_ in range(args.k):
        order = sides[round_ % len(sides) :] + sides[: round_ % len(sides)]
        for threads in args.threads:
            for label, src in order:
                out = _run(label, src, threads, round_, args)
                records.setdefault((label, threads), []).append(json.loads(out.read_text()))
        print(f"round {round_ + 1}/{args.k} done", flush=True)

    summary = _summarize(records)
    _flags(summary, args.reference, [lab for lab, _ in sides])
    labels = [lab for lab, _ in sides]
    result: dict[str, Any] = {
        "protocol": {
            "k": args.k,
            "repeats": args.repeats,
            "threads": args.threads,
            "cpus": args.cpus,
            "ranks": args.ranks,
            "mpiexec": Path(args.mpiexec).name if args.ranks > 1 else None,
            "reference": args.reference,
            # Each side's path replaced by its label: a local path names this machine and session.
            "argv": _scrub_argv(sys.argv, sides),
        },
        "sides": {
            lab: {
                "commit": records[(lab, args.threads[0])][0]["commit"],
                "extension": records[(lab, args.threads[0])][0]["extension"],
                "mpi_library": records[(lab, args.threads[0])][0].get("mpi_library"),
                "rank_affinity": records[(lab, args.threads[0])][0]["rank_affinity"],
            }
            for lab, src in sides
        },
        "machine": records[(labels[0], args.threads[0])][0]["machine"],
        "cases": summary,
    }
    flagged = any(s.get("flagged") for e in summary.values() for s in e["sides"].values())
    md = _markdown(summary, labels, args.reference)
    if args.r6:
        abi3, versioned = args.r6.split(",")
        # The verdict means something only if the labels name what they claim to.
        ext_of = {lab: result["sides"][lab]["extension"] for lab in (abi3, versioned)}
        if ".abi3." not in ext_of[abi3] or ".abi3." in ext_of[versioned]:
            raise ValueError(f"--r6 {args.r6}: the sides' modules are {ext_of}")
        result["r6"] = _r6(summary, args.reference, abi3, versioned)
        md += "\n| r6 case | abi3 > main stat + range | abi3 - versioned > main range | trigger |\n"
        md += "|---|---|---|---|\n"
        for key, v in sorted(result["r6"].items()):
            md += (
                f"| {key} | {v['abi3_over_main_bound']} | "
                f"{v['abi3_minus_versioned_over_main_range']} | {v['trigger']} |\n"
            )
        flagged = flagged or any(v["trigger"] for v in result["r6"].values())
    (args.out_dir / "summary.json").write_text(json.dumps(result, indent=1))
    (args.out_dir / "summary.md").write_text(md)
    print(md)
    return 1 if flagged else 0


if __name__ == "__main__":
    raise SystemExit(main())
