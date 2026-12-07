"""Tabulate the GIL experiment of issue #17 (temporary, removed before the pull request opens).

Usage::

    python tools/gil_experiment_table.py <directory of junit xml files>

Each file is named ``<invocation>-<repeat>-<rung>.xml``. Prints, as Markdown, the pass, fail and
skip counts of every long-call GIL case per invocation and rung, then each failure's message.
"""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

_TESTS = ("test_experiment_long_call", "test_long_call_lets_other_threads_run")


def main() -> int:
    """Print the table.

    Returns:
        int: 0.
    """
    counts: dict[tuple[str, str, str], Counter[str]] = defaultdict(Counter)
    failures: list[str] = []
    for path in sorted(Path(sys.argv[1]).glob("*.xml")):
        invocation, repeat, rung = path.stem.split("-", 2)
        for case in ET.parse(path).iter("testcase"):
            name = case.get("name", "")
            if not name.startswith(_TESTS):
                continue
            failed = case.find("failure")
            if failed is None:
                failed = case.find("error")
            if failed is not None:
                outcome = "fail"
                message = (failed.get("message") or "").splitlines()[0][:400]
                failures.append(f"- {invocation} #{repeat} {rung} `{name}`: {message}")
            elif case.find("skipped") is not None:
                outcome = "skip"
            else:
                outcome = "pass"
            counts[(name, invocation, rung)][outcome] += 1
    print("| case | invocation | rung | pass | fail | skip |")
    print("|---|---|---|---|---|---|")
    for (name, invocation, rung), c in sorted(counts.items()):
        print(f"| `{name}` | {invocation} | {rung} | {c['pass']} | {c['fail']} | {c['skip']} |")
    print()
    print(f"Failures ({len(failures)}):")
    print("\n".join(failures) or "none")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
