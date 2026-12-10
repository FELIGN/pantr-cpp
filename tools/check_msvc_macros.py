"""Fail when C++ code uses a name the Windows SDK headers define as a macro.

Usage::

    make msvc-macro-check    # python tools/check_msvc_macros.py <pathspec>...

Only CI compiles with MSVC, so these names otherwise fail a pull request after the push. Two
checks, over the tracked files the pathspecs match: the Makefile passes CLANG_FORMAT_PATTERNS,
the C and C++ files the clang-format check covers.

- **near and far.** ``<windows.h>`` defines both as empty macros, so a variable of either name
  compiles with GCC and Clang and fails under MSVC. Checked in every file.
- **min and max called unparenthesized.** ``<windows.h>`` defines function-like ``min`` and
  ``max`` unless ``NOMINMAX`` is defined, and a consumer may include it first without that, so a
  public header spells ``(std::max)(a, b)`` and ``(std::numeric_limits<T>::max)()``. Checked in
  the headers under ``include/`` only: pantr's own ``<windows.h>`` include defines ``NOMINMAX``
  around itself, so the tests and bindings cannot meet the macros.

Comments, string literals and character literals are blanked before matching, so prose and
messages may use the words. A name is matched as a whole token, so ``far_end`` and ``py_max``
pass. Exits 1 and lists every violation when one is found.
"""

from __future__ import annotations

import re
import subprocess
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Final

ROOT: Final[Path] = Path(__file__).resolve().parents[1]
"""The source tree checked."""

PUBLIC_HEADERS: Final[str] = "include/"
"""Prefix of the files a consumer includes, where the ``min``/``max`` check applies."""

_EMPTY_MACRO: Final[re.Pattern[str]] = re.compile(r"\b(near|far)\b")
"""A use of a name ``<windows.h>`` defines as an empty macro."""

_MINMAX_CALL: Final[re.Pattern[str]] = re.compile(r"\b(min|max)\s*\(")
"""A call the function-like ``min``/``max`` macros would expand."""

_RAW_STRING: Final[re.Pattern[str]] = re.compile(r'R"([^()\\\s]{0,16})\(')
"""The opening of a raw string literal, capturing its delimiter."""


def code_only(text: str) -> str:
    """Blank the comments, string literals and character literals of C++ source.

    Every blanked character becomes a space and every newline is kept, so line numbers and
    columns are unchanged. A ``'`` directly between two digits or letters of a number is a digit
    separator, not a character literal.

    Args:
        text (str): The source.

    Returns:
        str: The source with only code left.
    """
    out = list(text)
    i, n = 0, len(text)

    def blank(start: int, stop: int) -> None:
        for k in range(start, min(stop, n)):
            if out[k] != "\n":
                out[k] = " "

    while i < n:
        c = text[i]
        if text.startswith("//", i):
            stop = text.find("\n", i)
            stop = n if stop < 0 else stop
            blank(i, stop)
            i = stop
        elif text.startswith("/*", i):
            stop = text.find("*/", i + 2)
            stop = n if stop < 0 else stop + 2
            blank(i, stop)
            i = stop
        elif (raw := _RAW_STRING.match(text, i)) is not None and (
            i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_")
        ):
            close = ")" + raw.group(1) + '"'
            stop = text.find(close, raw.end())
            stop = n if stop < 0 else stop + len(close)
            blank(i, stop)
            i = stop
        elif c == "'" and _is_digit_separator(text, i):
            i += 1
        elif c in "\"'":
            k = i + 1
            while k < n and text[k] != c and text[k] != "\n":
                k += 2 if text[k] == "\\" else 1
            blank(i, k + 1)
            i = k + 1
        else:
            i += 1
    return "".join(out)


def _is_digit_separator(text: str, i: int) -> bool:
    """Say whether the ``'`` at ``i`` separates digits of a number literal, as in ``1'000``.

    Args:
        text (str): The source.
        i (int): The position of the ``'``.

    Returns:
        bool: True when the token before it is a number and an alphanumeric follows it.
    """
    if i + 1 >= len(text) or not text[i + 1].isalnum():
        return False
    k = i
    while k > 0 and (text[k - 1].isalnum() or text[k - 1] in "_.'"):
        k -= 1
    return k < i and text[k].isdigit()


def violations(path: str, text: str) -> Iterator[str]:
    """Yield one message per use of a Windows macro name in a file.

    Args:
        path (str): The file's path relative to :data:`ROOT`, which selects the checks.
        text (str): Its content.

    Yields:
        str: ``path:line: message``.
    """
    code = code_only(text)
    patterns = [(_EMPTY_MACRO, "is an empty macro under <windows.h>; rename it")]
    if path.startswith(PUBLIC_HEADERS):
        patterns.append(
            (_MINMAX_CALL, "is a macro under <windows.h> without NOMINMAX; parenthesize the name")
        )
    for pattern, message in patterns:
        for match in pattern.finditer(code):
            line = code.count("\n", 0, match.start()) + 1
            yield f"{path}:{line}: `{match.group(1)}` {message}"


def main(pathspecs: Sequence[str]) -> int:
    """Run the checks over the tracked files the pathspecs match.

    Args:
        pathspecs (Sequence[str]): Git pathspecs of the files to check.

    Returns:
        int: 0 when nothing is found, 1 otherwise.

    Raises:
        ValueError: If ``pathspecs`` is empty, which would check every tracked file, or matches
            no tracked file, which would check nothing (a typo, or quoting lost on the way).
    """
    if not pathspecs:
        raise ValueError("no pathspecs given: run it as `make msvc-macro-check`.")
    files = subprocess.run(
        ["git", "ls-files", "--", *pathspecs],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split()
    if not files:
        raise ValueError(f"the pathspecs {list(pathspecs)} match no tracked file.")
    found = [v for f in files for v in violations(f, (ROOT / f).read_text(encoding="utf-8"))]
    for v in found:
        print(v)
    if found:
        print(f"{len(found)} use(s) of a Windows SDK macro name; MSVC will not compile them.")
        return 1
    print(f"No Windows SDK macro name used as code in {len(files)} files.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
