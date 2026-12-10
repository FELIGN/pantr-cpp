"""Tests for ``tools/check_msvc_macros.py``, the gate for names the Windows SDK defines as macros.

Each rule is shown firing on a planted use and passing where the name is only prose, a message,
part of a longer identifier or the parenthesized form: a gate that cannot fail is no gate.
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys
from types import ModuleType

import pytest

_TOOL = pathlib.Path(__file__).resolve().parents[1] / "tools" / "check_msvc_macros.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_msvc_macros", _TOOL)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


check = _load()


def _found(path: str, text: str) -> list[str]:
    return list(check.violations(path, text))


@pytest.mark.parametrize("name", ["near", "far"])
def test_a_variable_named_near_or_far_is_refused(name: str) -> None:
    """The case that failed the msvc job: a local named ``far`` in a C++ test."""
    text = f"void f() {{\n  const double {name} = 2.0;\n}}\n"
    assert _found("cpp/tests/test_x.cpp", text) == [
        f"cpp/tests/test_x.cpp:2: `{name}` is an empty macro under <windows.h>; rename it"
    ]


@pytest.mark.parametrize(
    "text",
    [
        "// a point far from the origin\n",
        "/* near the knot\n   and far from it */\n",
        '  throw value_error("sits so far from the origin");\n',
        '  auto s = R"(far)";\n',
        '  auto s = R"x(a ")" far)x";\n',
        "  const double far_end = 1.0, near_knot = 0.5;\n",
        "  auto c = '\"'; double far_ = 1'000.0;\n",
    ],
)
def test_near_and_far_in_prose_messages_or_longer_names_pass(text: str) -> None:
    assert _found("cpp/tests/test_x.cpp", text) == []


def test_a_digit_separator_does_not_open_a_character_literal() -> None:
    """A ``'`` between digits is no literal, so the code after it is still checked."""
    assert _found("cpp/tests/test_x.cpp", "int a = 1'000; double far = 2;\n") == [
        "cpp/tests/test_x.cpp:1: `far` is an empty macro under <windows.h>; rename it"
    ]


@pytest.mark.parametrize(
    "call", ["std::max(a, b)", "std::min (a, b)", "std::numeric_limits<T>::max()"]
)
def test_an_unparenthesized_min_or_max_call_in_a_public_header_is_refused(call: str) -> None:
    found = _found("include/pantr/x.hpp", f"auto v = {call};\n")
    assert len(found) == 1
    assert "under <windows.h> without NOMINMAX; parenthesize the name" in found[0]


@pytest.mark.parametrize(
    "text",
    [
        "auto v = (std::max)(a, b);\n",
        "auto v = (std::numeric_limits<T>::max)();\n",
        "auto v = py_max(a, b);\n",
        "auto v = std::max<double>;\n",
        "/// `std::max(acc, NaN)` returns `acc`\n",
    ],
)
def test_parenthesized_or_longer_min_and_max_pass(text: str) -> None:
    assert _found("include/pantr/x.hpp", text) == []


def test_min_and_max_are_checked_only_in_public_headers() -> None:
    """Outside ``include/`` pantr's own ``<windows.h>`` include defines ``NOMINMAX``."""
    assert _found("cpp/tests/test_x.cpp", "auto v = std::max(a, b);\n") == []


# Whether the tree itself is clean is `make msvc-macro-check`'s, run by `make pre-pull-request` and
# CI's lint job over the Makefile's CLANG_FORMAT_PATTERNS: a test here would need `make`, which
# the wheel legs' Windows runner lacks, or a copy of that list.


def test_no_pathspecs_is_refused() -> None:
    """An empty pathspec list would check every tracked file."""
    with pytest.raises(ValueError, match="no pathspecs"):
        check.main([])


def test_pathspecs_matching_nothing_are_refused() -> None:
    """A pathspec that matches nothing, such as one whose quotes reached it, would check nothing."""
    with pytest.raises(ValueError, match="match no tracked file"):
        check.main(["'cpp/*.cpp'"])
